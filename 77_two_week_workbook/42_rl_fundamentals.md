# Reinforcement learning for LLMs: from one attempt to a reliable update

An LLM may know how to produce a correct answer without producing it reliably. Reinforcement learning changes the model's probabilities using feedback on its own attempts. The useful interview question is therefore: **what did the model try, how was it scored, and why should this update improve future attempts?**

We will follow one running example: an assistant solves a small arithmetic problem, optionally calls a calculator, then submits an answer. That gives us enough structure to explain both response-level training and multi-turn agents. All counts, rewards and probabilities below are illustrative. The two PyTorch examples are small CPU exercises; neither executes generated programs or implements a production trainer.

## 1. Start with an attempt, not an algorithm name

Suppose the request is “What is 17 times 23?” One attempt might contain a calculator call, the observation `391`, and a final answer. Another attempt might answer `381` directly. A **rollout** records one sampled interaction: its inputs, model actions, external observations, rewards and ending reason. Collecting a rollout is data collection; updating model weights is a separate operation.

The policy $\pi_\theta(a\mid h)$ is the model's probability of action $a$ given history $h$, with trainable parameters $\theta$. In a text-only model, an action can be one generated token. In an agent, a tool call consists of generated tokens interpreted by a tool interface. The tool result is an observation supplied by the environment.

A trajectory can be written

$$
\tau=(h_0,a_0,r_0,h_1,a_1,r_1,\ldots,h_T).
$$

Here $T$ is the number of action transitions, $h_t$ is the information available before action $a_t$, and $r_t$ is feedback associated with that transition. Some trajectories receive reward only at the end. Others receive intermediate costs or checks.

A Markov decision process (MDP) describes transitions using a state containing everything relevant to future dynamics. A transcript is often only an observation of a richer environment: tool state, hidden documents or remote systems may matter. Using history as policy input is useful without pretending that the latest message alone is a fully observed Markov state. A tool that changes a database also changes the future task, whereas a text-only completion leaves the external world unchanged.

**Say it aloud:** “A rollout is a sampled attempt with enough information to reconstruct what the policy saw and chose. For an agent that includes tool observations and stop reasons. Before choosing PPO or GRPO, I would define the action space, reward contract and environment boundaries.”

## 2. Design a reward that actually describes success

For the arithmetic request, a trusted exact checker can give reward 1 when the final submitted value is 391 and 0 otherwise. Parsing the designated final field is safer and clearer than checking whether the string `391` appears anywhere: “391 is wrong; use 381” contains that substring but is not a correct submission. Equivalent rational representations should be accepted when the task permits them; approximate numerical answers require an explicit tolerance and units policy.

For a coding task, success might mean passing all required tests within a declared time and memory budget. Keep compile errors, pass fraction and runtime as useful diagnostics. A program passing three easy tests out of ten has not necessarily solved 30% of the intended problem. If partial credit is used for training, evaluate complete task success independently. Run untrusted code in an isolated worker with a trusted result channel; a candidate printing “all tests passed” is not verification.

A reward and a verifier are different things. The verifier collects evidence; the reward maps that evidence to the training signal. If the verifier worker crashes, correctness is unknown. Giving zero creates a false label, while silently dropping failures can bias the sample toward short, easy-to-grade answers. Preserve the rollout and recover or exclude measurements under a predefined protocol.

Now add a calculator cost. An illustrative outcome-based reward is

$$
R=\mathbb1[\text{correct final answer}]-0.05\,n_{\mathrm{calls}},
$$

where $n_{\mathrm{calls}}$ counts tool calls. Correct with one call earns 0.95; correct without tools earns 1; wrong without tools earns 0. This creates an intended incentive to avoid unnecessary calls, but an excessive penalty can encourage cheap guessing. If direct answering succeeds only 40% of the time, expected reward is 0.40. If one calculator call succeeds 95% of the time, expected reward is $0.95-0.05=0.90$, so the tool is worthwhile in this simplified comparison.

Do not hide safety constraints inside a negotiable average if they must never be violated. Enforce authorization at the tool boundary and track prohibited actions separately. A high correctness reward cannot grant permission to read a private account.

## 3. Reward, return, value and advantage answer different questions

A reward is immediate feedback. A **return** adds future feedback:

$$
G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k,
$$

where $\gamma\in[0,1]$ discounts later rewards. Finite-response LLM recipes often use $\gamma=1$; discounting is a modeling choice, not a requirement.

Consider three transitions with rewards $[-0.05,0,1]$: pay for a calculator, continue, then submit correctly. With $\gamma=1$, returns are $[0.95,1,1]$. At the first action, the return includes both the tool cost and the eventual success. With $\gamma=0.9$, it becomes $[0.76,0.9,1]$. Discounting changes preferences about when reward arrives; it does not merely improve numerical stability.

The value $V^\pi(h_t)$ is expected future return from the current history under policy $\pi$. The action value $Q^\pi(h_t,a_t)$ additionally conditions on the chosen action. Their difference,

$$
A^\pi(h_t,a_t)=Q^\pi(h_t,a_t)-V^\pi(h_t),
$$

is the **advantage**: how much better the action is than the policy's ordinary expectation at that point. In data, we estimate it, for example with $G_t-V(h_t)$.

A successful answer with return 1 has advantage 0.1 if the baseline is 0.9, but advantage 0.8 if the baseline is 0.2. Both succeeded; one exceeded expectations more. A negative advantage does not necessarily mean the response is objectively unacceptable—it may simply be worse than alternatives available for that prompt.

**Credit assignment** asks which actions deserve credit for eventual success. Applying one final reward to every generated token supplies a learning signal, but it does not establish that every token was useful. A lucky answer after a bad calculation can reinforce the wrong path. Reliable intermediate checks can improve feedback, but an inaccurate step judge introduces new errors and incentives.

### Runnable exercise: returns and terminal-versus-cutoff advantages

The following code operates on one stored trajectory segment. It does not accept padding or concatenate reset episodes; a continuing segment needs its own final-state value.

```python
import torch

rewards = torch.tensor([-0.05, 0.0, 1.0], dtype=torch.float64)
returns = torch.zeros_like(rewards)
carry = torch.tensor(0.0, dtype=rewards.dtype)
for t in range(len(rewards) - 1, -1, -1):
    carry = rewards[t] + carry  # gamma = 1
    returns[t] = carry
assert torch.allclose(returns, torch.tensor([0.95, 1.0, 1.0], dtype=torch.float64))

@torch.no_grad()
def segment_gae(rewards, values, final_value, terminal, gamma=1.0, lam=1.0):
    # terminal means the task genuinely ended after the last stored action.
    next_value = torch.zeros_like(final_value) if terminal else final_value
    carry = torch.zeros_like(final_value)
    advantages = torch.zeros_like(rewards)
    for t in range(len(rewards) - 1, -1, -1):
        delta = rewards[t] + gamma * next_value - values[t]
        carry = delta + gamma * lam * carry
        advantages[t] = carry
        next_value = values[t]
    return advantages, advantages + values

values = torch.tensor([0.2, 0.4], dtype=torch.float64)
a, target = segment_gae(torch.tensor([0., 1.], dtype=torch.float64), values,
                        torch.tensor(99., dtype=torch.float64), terminal=True)
assert torch.allclose(a, torch.tensor([0.8, 0.6], dtype=torch.float64))
assert torch.allclose(target, torch.ones_like(values))
# Artificial collection cutoff: bootstrap from the same task's final observation.
a, target = segment_gae(torch.tensor([0.], dtype=torch.float64), values[:1],
                        torch.tensor(0.7, dtype=torch.float64), terminal=False)
assert torch.allclose(a, torch.tensor([0.5], dtype=torch.float64))
print("Return, terminal and cutoff checks passed")
```

## 4. How can a non-differentiable reward train a differentiable model?

We cannot differentiate through “sample token 17” or through an ordinary unit-test verdict. We can differentiate the log-probability the model assigned to its sampled action. For an undiscounted episodic objective, REINFORCE uses an estimate of the form

$$
\nabla_\theta J\approx\frac1M\sum_{i=1}^{M}\sum_t
\nabla_\theta\log\pi_\theta(a_{i,t}\mid h_{i,t})\,\hat A_{i,t}.
$$

Here $M$ is the number of sampled trajectories and $\hat A$ is a detached advantage estimate. Gradient ascent reinforces better-than-baseline sampled actions. In ordinary gradient-descent code, minimize the negative expression. For a discounted start-state objective, include the corresponding outer time discount or specify the discounted-state sampling convention.

An action-independent baseline can reduce estimator variance without changing the expected on-policy score-function gradient. That statement needs its assumptions: a baseline depending on the sampled action, clipping or reusing stale data changes the analysis. When a learned critic supplies the baseline, detach actor advantages so actor gradients do not accidentally optimize their own targets. Train the critic separately against appropriate return targets.

**Why not just SFT on correct attempts?** That is a useful rejection-sampling baseline. It imitates retained successes but discards some information about unsuccessful choices and about relative outcomes. RL can use graded feedback on sampled choices, at additional sampling and optimization cost. Neither approach automatically fixes a broken verifier.

## 5. PPO and GAE: stabilize updates and estimate advantages

Let $\pi_{\mathrm{old}}$ be the frozen policy that generated a rollout batch. The current trainable policy is $\pi_\theta$. Their probability ratio for a recorded token is

$$
\rho_t=\frac{\pi_\theta(a_t\mid h_t)}{\pi_{\mathrm{old}}(a_t\mid h_t)}.
$$

Proximal policy optimization (PPO) maximizes a clipped surrogate,

$$
L=\mathbb E_t\min\left(\rho_t\hat A_t,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\right).
$$

The parameter $\epsilon$ specifies a clipping interval. With $\epsilon=0.2$, advantage $+2$ and ratio 1.5, the minimum is $\min(3,2.4)=2.4$: increasing an already favored action further earns no extra surrogate reward. For advantage $-2$ at the same ratio, it is $\min(-3,-2.4)=-3$: the unfavorable increase is still penalized. The sign is essential.

Clipping does **not** guarantee probabilities stay within 20%. Shared parameters, other tokens and optimizer dynamics can move them beyond the interval. It removes some incentives in a sampled objective rather than projecting the whole policy into a hard constraint. [PPO](https://arxiv.org/abs/1707.06347) supports several minibatch updates on recent sampled data; it does not require new rollouts for every gradient step.

Generalized advantage estimation combines value residuals. Define

$$
\delta_t=r_t+\gamma V(h_{t+1})-V(h_t),\qquad
\hat A_t=\delta_t+\gamma\lambda\hat A_{t+1},
$$

with terminal and segment boundaries handled explicitly. The parameter $\lambda$ controls the weighting of later residuals and the bias–variance tradeoff. At true termination the next-state value is zero. At an artificial collection cutoff in a continuing task, bootstrap from the final pre-reset observation, then stop the stored trace before another episode. [GAE](https://arxiv.org/abs/1506.02438) motivates this residual-based estimator.

The example above makes the distinction concrete: a cutoff with reward 0, current value 0.2 and next-state value 0.7 has residual 0.5. Incorrectly treating it as terminal produces −0.2. But if exhausting the task's allowed budget is itself terminal failure, use that contract; do not invent a continuation value to make the outcome look better.

## 6. GRPO: compare several attempts at the same prompt

A separate critic costs memory, training and debugging. Group relative policy optimization (GRPO) uses a group of same-prompt completions to construct relative advantages instead. For rewards $r_1,\ldots,r_K$, one common outcome-reward convention is

$$
\bar r=\frac1K\sum_i r_i,\quad
\sigma=\sqrt{\frac1K\sum_i(r_i-\bar r)^2},\quad
A_i=\frac{r_i-\bar r}{\sigma+\varepsilon}.
$$

Here $K$ is group size and $\varepsilon$ is stabilization, distinct from PPO's clip threshold. This formula uses population standard deviation. Set advantages to zero explicitly if variance is zero, especially if stabilization is disabled.

Rewards $[1,1,0,0]$ give mean 0.5, standard deviation 0.5 and advantages approximately $[1,1,-1,-1]$. Rewards $[1,1,1,1]$ or $[0,0,0,0]$ provide no relative task gradient. A separate entropy or KL term may still act. Changing learning rate cannot create missing comparisons.

The outcome advantage is broadcast across response tokens in this recipe, followed by a token-level clipped policy loss. Standardization and loss reduction matter: dividing each response by its length weights tokens differently from averaging across all valid tokens. These choices change the effective objective. [DeepSeekMath](https://arxiv.org/abs/2402.03300) introduces GRPO; the name should not be treated as a guarantee of one universal implementation.

### Runnable exercise: see clipping and masks in the gradient

```python
import torch

# Three stored token actions; the last is an external observation, not an action.
new_logp = torch.tensor([-1.0, -1.2, -0.7], requires_grad=True)
old_logp = torch.tensor([-1.0, -1.2, -0.7])
action_mask = torch.tensor([True, True, False])
advantage = torch.tensor([1.0, -1.0, 100.0])
# Check the saturated surrogate for both advantage signs.
probe_ratio = torch.tensor([1.5, 1.5])
probe_advantage = torch.tensor([2.0, -2.0])
probe = torch.minimum(probe_ratio * probe_advantage,
                      probe_ratio.clamp(0.8, 1.2) * probe_advantage)
assert torch.allclose(probe, torch.tensor([2.4, -3.0]))

ratio = (new_logp - old_logp).exp()
surrogate = torch.minimum(ratio * advantage,
                           ratio.clamp(0.8, 1.2) * advantage)
loss = -surrogate[action_mask].mean()
loss.backward()
assert new_logp.grad[0] < 0  # Descent raises the favored log-probability.
assert new_logp.grad[1] > 0  # Descent lowers the disfavored log-probability.
assert new_logp.grad[2] == 0  # Observation is context, not a chosen action.

rewards = torch.tensor([[1., 1., 0., 0.], [1., 1., 1., 1.]])
centered = rewards - rewards.mean(-1, keepdim=True)
std = centered.square().mean(-1, keepdim=True).sqrt()
denominator = torch.where(std > 0, std, torch.ones_like(std))
group_advantages = centered / denominator
assert torch.allclose(group_advantages[0], torch.tensor([1., 1., -1., -1.]))
assert group_advantages[1].abs().sum() == 0
print("Clipping, gradient signs, action masks and zero-variance checks passed")
```

This exposes loss mechanics using independent log-probability tensors. It omits a neural network, rollout collection, reference KL and distributed reduction. A real policy's probabilities are coupled through softmax and shared parameters; a one-token gradient assertion is a local check, not a promise about every probability after an optimizer update.

## 7. KL: keep old policy and reference policy separate

The old policy collected a recent batch. The reference policy $\pi_{\mathrm{ref}}$ is a chosen anchor, often an SFT checkpoint. Refreshing the old policy each iteration is not equivalent to anchoring the learner to a fixed reference.

A common regularized objective is

$$
J(\theta)=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_\theta(\cdot\mid x)}[R(x,y)]
-\beta\,\mathbb E_x D_{\mathrm{KL}}(\pi_\theta(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)),
$$

where $x$ is a task prompt, $y$ a completion and $\beta>0$ the cost of movement relative to reward units. Fixing reward scale, a larger coefficient favors staying closer. Scaling raw rewards changes that balance in an unnormalized objective; standardizing rewards within groups can cancel a common positive scale factor, so inspect the implemented loss rather than copying a rule across algorithms.

One sampled log-ratio can be negative even though full KL is nonnegative. Its expectation equals the corresponding KL only under the appropriate sampling distribution. Old-policy samples are not automatically new-policy samples, and a per-prefix conditional regularizer is not the entire new-policy trajectory KL.

Most importantly, KL is a regularizer rather than a safety certificate. Reward hacking occurs when the model exploits a scoring shortcut: verbose explanations score highly without being correct, or code recognizes public test inputs. Watch for rising training reward alongside flat independent success, length changes or suspicious outputs. Repair the scoring contract and evaluate fresh tasks; adjusting beta alone cannot make an invalid reward measure truth.

## 8. When would you choose DPO instead of online RL?

Direct preference optimization (DPO) uses chosen/rejected response pairs and a reference-adjusted likelihood gap. For the same prompt, define $y_w$ as preferred and $y_l$ as rejected. Its standard loss is

$$
-\log\sigma\left(\beta\left[
\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right]\right).
$$

Here $\sigma$ is the logistic sigmoid; its role is unrelated to the group standard deviation above. Sequence log-probabilities sum response-token conditionals, excluding prompt and padding. [DPO](https://arxiv.org/abs/2305.18290) derives this objective by relating preference rewards to a KL-regularized optimal policy. Standard offline training does not generate fresh completions within each update.

Use a preference-data baseline when good comparisons already exist and online sampling is expensive. Online RL becomes attractive when the policy must explore its own evolving solutions, interact with an environment or obtain reliable verifiable outcomes. It also introduces sampling cost, distribution shift and more infrastructure. Iterative DPO can refresh data between rounds; neither family is inherently best for every task.

DPO may increase the preferred/rejected margin while lowering both absolute response probabilities. Its beta also changes the logistic gradient scale; interpreting it exactly like a learning-rate knob is misleading. Whatever method is selected, track independent behavior and compute, not just its training loss.

## 9. Multi-turn agents: external text is context, not an action label

Suppose the transcript contains user text, an assistant tool call, calculator output and a final answer. The action mask identifies tokens actually chosen by the policy: tool-call tokens and final-response tokens. User and tool-output tokens provide context but are not reinforced as though the policy generated them. Shift next-token targets consistently, including role delimiters and termination tokens according to the chat-template contract.

Masking token losses does not mean deleting tool observations from attention. The next action must still condition on those observations. It also does not imply every observation-position activation has zero gradient: later action predictions can backpropagate through contextual computation. The mask controls the directly scored decisions.

A trajectory-level reward can reinforce an entire workflow, but failures need localization. Did the agent choose the wrong tool, provide wrong arguments, misread the result, or submit the wrong answer? Outcome success and stage diagnostics answer different questions. Process rewards should reward verified progress rather than a specific reference wording or one exact valid plan.

Include realistic tool latency, token and call budgets. Unlimited retries can make training success look high while producing an unusably expensive agent. Conversely, an excessive call penalty can teach the policy to avoid necessary verification. Measure a success-versus-cost curve and enforce permissions independently of rewards.

## 10. Reliability and evaluation complete the learning loop

A useful rollout record includes task and sample IDs, behavior-policy version and log-probabilities, sampling settings, generated-action masks, raw observations, verifier version and ending reason. Temperature and top-p sampling change the behavior distribution. Using the wrong denominator in a probability ratio can silently turn a plausible-looking loss into a different estimator. Truncating sampling support also complicates exact off-policy correction.

When samplers lag behind the learner, track version lag, queue age and ratio distributions. Clipping does not repair arbitrary stale data or missing support. Bound accepted lag under the algorithm's protocol, apply backpressure and retain enough records to diagnose a failed update.

A timeout can be task failure or missing measurement depending on which component timed out. A program exceeding its declared budget is a defined outcome; a broken grading node is infrastructure failure. Preserve that distinction through storage and aggregation. A worker crash after a remote tool write also requires reconciliation or stable idempotency keys; deduplicating the recorded score cannot undo duplicate side effects.

Finally, evaluate on independent task families, sources or repositories, with comparable inference budgets. Hold out verifier-development examples as well as training prompts. Repeat stochastic tasks and quantify uncertainty using the task as a cluster when attempts share it. Report pass@1, actual selector-assisted success if applicable, cost, invalid outputs and critical safety failures. Pass@k means at least one of k attempts succeeds, not that a deployed selector knows which one.

**Say it aloud:** “I would accept a training improvement only after independent, budget-matched evaluation. First I would verify the action masks, reward attachment, rollout policy probabilities and ending semantics. Then I would check whether higher reward translates into better task success, rather than a better way to exploit our grader.”

## Follow-up questions with direct answers

**Is RLHF an alternative to PPO?** They name different things. RLHF describes learning from human feedback; PPO is one optimization approach. Verifiable-reward RL changes the feedback source; it can use PPO-style or group-relative objectives.

**Does GRPO require four attempts?** No. Group size is a budget and signal choice. With binary success probability $p$, K independent attempts produce a mixed group with probability $1-p^K-(1-p)^K$. Larger groups cost more generation and can reduce prompt coverage under a fixed budget.

**Why does a perfect group have zero advantage?** All outcomes equal the group baseline. There is no within-group evidence favoring one completion. A separate regularizer can still act; all-zero task advantages do not imply that the entire optimizer must stop.

**Can I replace the critic with the group average?** That supplies a prompt-level relative baseline, not a learned value at every intermediate state. It changes variance, compute and credit estimation. Evaluate the tradeoff rather than treating it as the same estimator with one model deleted.

**Is a clipped PPO loss enough to guarantee stable learning?** No. Incorrect rewards, bad masks, stale rollouts or overly large updates can still break training. Monitor actual behavior and run small end-to-end correctness checks before scaling.

**What if a correct answer receives a negative advantage?** It can be below its baseline after costs, noise or a richer reward. Inspect the reward and baseline definitions. Advantage indicates relative improvement; it is not a universal correctness label.

**Can a larger judge solve reward hacking?** It may improve measurement, but it can share shortcuts or be manipulated. Validate it against independent labels or executable outcomes, include adversarial cases, and audit both agreements and disagreements.

**What should I implement first in an interview exercise?** A tiny fixed-action problem with trusted rewards, a masked log-probability loss and gradient-sign assertions. Explain the sampled, detached and trainable tensors. Only then add a critic, clipping, grouping or a model wrapper.


## A focused practice pass

Spend 10 minutes explaining a rollout and designing a reward for a math or coding task. Spend 15 minutes computing returns, values and advantages for one three-step trajectory. Spend 20 minutes running the examples and explaining every detached, sampled and trainable quantity. Finish by comparing PPO, GRPO and DPO aloud, then diagnose a training run whose reward rises while held-out success falls.

Continue with [agentic evaluation fundamentals](43_agentic_eval_fundamentals.md) to test whether the trained behavior is useful. For rollout-serving costs, use [LLM systems fundamentals](41_llm_systems_fundamentals.md). Return to the [two-week plan](../73_night_before_review/TWO_WEEK_PLAN.md).
