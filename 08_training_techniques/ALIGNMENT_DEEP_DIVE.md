# Post-Training & Alignment: An Interview Guide You Can Explain and Implement

This page is organized around the questions you must be able to answer, not just method names: **What is a rollout? Where does reward come from? How does it change the model? How do you know the change is real?** It includes spoken answers, worked numbers, independent runnable examples and failure-to-fix stories. All toy numbers are illustrative.

## How to prepare from this one page

| Time available | What to do | What you should produce without notes |
|---|---|---|
| 30 minutes before an HR or screening call | Read the map, rollout definition, math/coding reward examples and interview rehearsal. | Explain rollout, advantage, verifier, SFT, DPO and GRPO in ordinary language; design one reward with an edge case. |
| Two focused hours | Add the SFT, policy-gradient, PPO, GAE, GRPO and DPO derivations and run the examples. | Write masked log-probabilities and a loss; explain which tensors are detached and why the gradient sign makes sense. |
| A full preparation day | Add systems, data, evaluation, variants and debugging. Do the drills at the end aloud. | Design the training pipeline, troubleshoot a failing run and defend a budget-matched experiment. |

Use this answer pattern: **define the mechanism → give a small example → name the equation → explain the implementation → state the failure and check**. You do not need to recite every equation in a short answer. Start with a clear answer, then let the interviewer choose the depth.

The code uses Python 3.10+ and, where imported, PyTorch. It runs on CPU with no model download. Code fixtures deliberately expose individual mechanisms; they are not a production distributed trainer. Every Python block is self-contained. Trusted handwritten coding examples are explicitly separated from executing untrusted generated programs.

### Quick navigation

- [The big picture and vocabulary](#the-post-training-map-and-vocabulary)
- [SFT: masks and teacher forcing](#sft-learn-from-demonstrations-and-mask-the-right-tokens)
- [What a rollout contains](#rollouts-what-the-training-system-actually-collects)
- [Designing rewards](#designing-rewards-specify-the-job-before-choosing-the-number)
- [Math verifier with code](#worked-math-reward-exact-answers-without-executing-model-text)
- [Coding reward with tests](#worked-coding-reward-passing-tests-under-a-fixed-contract)
- [A complete tiny learning loop](#tiny-loop)
- [Policy gradients](#policy-gradients-why-reward-return-and-advantage-are-different), [PPO](#ppo-clipping-removes-incentives-it-does-not-enforce-a-hard-probability-bound), [GAE](#gae-bootstrap-at-cutoffs-without-carrying-credit-into-another-episode)
- [GRPO, RLOO and variants](#group-based-reinforcement-learning-grpo-rloo-and-what-the-variants-change)
- [DPO derivation and code](#dpo-eliminate-the-explicit-reward-model-by-changing-the-parameterization)
- [Training infrastructure](#from-rollouts-to-a-training-system), [data and experiment design](#data-reward-audits-and-experiment-design)
- [Failure diagnosis](#debug-the-cause-before-changing-the-algorithm), [interview rehearsal](#interview-rehearsal-answer-then-handle-the-follow-up)

<a id="1-the-post-training-stack-end-to-end"></a>

## The post-training map and vocabulary

A pretrained language model predicts tokens. Post-training uses additional supervision to shape useful behavior: instruction following, task performance, tool use, preference alignment, calibration and safety. It can teach new domain knowledge or behaviors as well as elicit existing capabilities; how much it does either is an empirical question. There is no mandatory universal sequence.

A common **preference-based route** is demonstrations → SFT policy → comparisons → reward model → PPO-style optimization. Another uses SFT → preference pairs → DPO. A **verifiable-task route** starts from a capable policy, samples math/code attempts, runs verifiers and optimizes with a suitable RL objective. Demonstrations, rejection sampling and distillation may be interleaved. RLHF describes the feedback source/recipe; PPO is an optimizer family; RLVR describes using verifiable rewards; GRPO is one group-relative optimization approach. They are not all competing things at the same abstraction level.

| Term | Plain meaning | Concrete example |
|---|---|---|
| **Policy / actor** $\pi_\theta$ | The model being trained: a distribution over actions. | Probabilities of the next token given the conversation. |
| **Rollout / trajectory** | A recorded attempt produced by interacting with the task. | Reasoning, a code tool call, its returned output and the final answer. |
| **Reward** $r$ | Numerical feedback assigned under a scoring rule. | 1 if required tests pass; 0 if they fail. |
| **Return** $G_t$ | The future rewards accumulated from a step. | A terminal correctness reward propagated back to earlier tokens. |
| **Baseline / critic** $V$ | An estimate of how well the policy normally does from a state. | Expected success 0.4 before choosing the next step. |
| **Advantage** $A$ | Better or worse than the chosen baseline. | Reward 1 minus expectation 0.4 gives advantage 0.6. |
| **Behavior / old policy** | The policy distribution that collected these actions. | Sampler version 17, used for the importance-ratio denominator. |
| **Reference policy** | An anchor used for a defined regularizer or preference objective. | Frozen SFT checkpoint, not automatically sampler version 17. |
| **Verifier / reward model** | The program or learned scorer turning outcomes into feedback. | Hidden tests, an exact-answer checker, or a preference model. |
| **On-policy / off-policy** | Whether collected actions follow the target policy being considered. | Recent rollout snapshot versus a stale buffer collected many updates earlier. |

**Say it aloud:** “Post-training is a feedback loop. We sample behavior, score it under a trustworthy task definition, turn scores into a learning signal and update the policy. SFT learns demonstrations; preference methods learn comparisons; RL optimizes sampled behavior using rewards. I distinguish the algorithm from the reward source and from the system that collects the data.”

### One prompt through the loop

For “solve $3x+2=11$,” sample four answers: 2, 3, 4 and 3. A correct-answer verifier returns $[0,1,0,1]$. Centering within the group gives $[-0.5,0.5,-0.5,0.5]$. The policy loss tends to increase probabilities of the better-than-baseline sampled answers and decrease those of the worse ones. An optimizer step changes weights; a new rollout batch tests what those weights now generate. The verifier is not differentiated through.

**Memory aid:** **sample → score → compare → update → independently evaluate**. If training reward rises but independent quality does not, inspect the signal and data before declaring success.



<a id="14-loss-functions-in-code-whiteboardable-in-5-min-each"></a>

## Probability notation used in the code and equations

Throughout this section, $x$ is a prompt, $y=(y_1,\ldots,y_T)$ is a response, and $\pi_\theta(y\mid x)$ is the trainable model's conditional probability. Its sequence log-probability is the sum of its next-token log-probabilities, including the stop token if it belongs to the target:

$$
\log\pi_\theta(y\mid x)=\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{<t}).
$$

All numerical examples below are deliberately small teaching examples. The PyTorch blocks run independently on CPU, without downloading a model.

<a id="2-stage-1-sft-supervised-fine-tuning"></a>

## SFT: learn from demonstrations, and mask the right tokens

**The problem.** A base model may be able to answer a question while assigning too much probability to continuing the user's text, using the wrong chat format, or responding in an undesirable style. Supervised fine-tuning supplies examples of the behavior we want. Training uses the demonstrated previous tokens, which is called teacher forcing.

A common assistant-only SFT objective is

$$
\mathcal L_{\mathrm{SFT}}
=-\frac{\sum_{i,t}m_{i,t}\log\pi_\theta(z_{i,t}\mid z_{i,<t})}
{\sum_{i,t}m_{i,t}},
$$

where $z_i$ is the full tokenized conversation and $m_{i,t}=1$ for target assistant tokens and zero for prompt and padding tokens. This is a token mean across the batch. Averaging each response first and then averaging responses gives a different weighting: long answers no longer contribute proportionally more tokens. State the reduction you use.

**Why shifting matters.** If the input is `[BOS, user, assistant, A, B, EOS]`, the logits at `assistant` predict `A`; logits at `A` predict `B`. Masking positions before shifting can silently train the wrong targets. The mask describes **which target token is scored**, not which input position looks like an assistant token.

**A tiny causal example.** Suppose the demonstrated answer is two target tokens and the model assigns their correct conditional probabilities 0.5 and 0.25. Their mean negative log-likelihood is $-(\log0.5+\log0.25)/2\approx1.040$. The gradient increases those target probabilities, conditioned on the demonstrated prefix. It does not explicitly teach how to recover after an incorrect sampled prefix.

```python
import math
import torch
import torch.nn.functional as F

torch.manual_seed(0)
# Full conversation: BOS, user, assistant, A, B, EOS, PAD.
ids = torch.tensor([[0, 1, 2, 3, 4, 5, 6]])
assistant_target = torch.tensor([[0, 0, 0, 1, 1, 1, 0]], dtype=torch.bool)
# Stand-in for a causal LM's [batch, position, vocabulary] output.
logits = torch.zeros(1, 7, 7, requires_grad=True)

prediction_logits = logits[:, :-1, :]
target_ids = ids[:, 1:]
target_mask = assistant_target[:, 1:]
token_losses = F.cross_entropy(
    prediction_logits.reshape(-1, 7),
    target_ids.reshape(-1),
    reduction="none",
).reshape_as(target_ids)
loss = token_losses[target_mask].mean()
loss.backward()

assert target_mask.sum().item() == 3  # A, B, EOS
assert torch.allclose(loss, torch.tensor(math.log(7)))
assert logits.grad[0, :2].abs().sum().item() == 0
assert logits.grad[0, 2:5].abs().sum().item() > 0
assert logits.grad[0, 5:].abs().sum().item() == 0
print("SFT masked loss:", round(loss.item(), 4))
```

Prompt tokens remain visible as context. Removing their loss is different from removing their attention. For packed independent conversations, masking the loss alone also does not prevent one conversation from attending to another: specify appropriate attention boundaries or deliberately accept that training setup. In multi-turn training, decide whether all assistant turns or only the last one are supervised. Chat templates and special tokens are part of the data contract.

SFT can generalize beyond exact training examples; it is not limited to memorizing demonstrated responses. Its limitation is the **supervision provided**, rather than an inability to generalize: a standard positive-demonstration loss does not explicitly compare rejected alternatives. A carefully selected small dataset can be effective, but no universal rule says a particular small count beats any larger dataset.

**Say it aloud.** “SFT is next-token likelihood on demonstrations. I would verify target shifting, assistant-only loss masks, padding, stop tokens, and chat formatting before tuning the optimizer. Prompt tokens still provide context. Good demonstrations can generalize, but ordinary SFT does not directly learn which of two plausible answers users prefer.”



<a id="3-stage-2-the-bradley-terry-preference-model"></a>

## Reward modeling: learn a probability of preference

**The problem.** A reviewer often finds it easier to choose between two responses than to assign an absolute quality score. A reward model converts those comparisons into a scalar scoring rule.

For a chosen answer $y_w$ and rejected answer $y_l$ to the same prompt, the Bradley–Terry model assumes

$$
P(y_w\succ y_l\mid x)
=\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big),
\qquad \sigma(u)=\frac{1}{1+e^{-u}}.
$$

The model $r_\phi$ produces scores; the sigmoid turns their difference into a preference probability. Maximum likelihood minimizes

$$
\mathcal L_{\mathrm{RM}}
=-\mathbb E_{(x,y_w,y_l)}\log\sigma(r_\phi(x,y_w)-r_\phi(x,y_l)).
$$

**With numbers.** Scores 2 and 1 give a gap of 1, a predicted preference probability near 0.731, and loss near 0.313. Scores 102 and 101 give exactly the same probability. Adding a prompt-dependent constant to every answer's reward changes no comparisons. Multiplying both scores by 10 does change the sigmoid probability: **offset ambiguity is not scale invariance** when the sigmoid temperature is fixed. Reward scaling therefore affects the later tradeoff with KL regularization.

At a tied initialization, the gap is zero and loss is $\log2$. The loss derivative with respect to the gap is $-\sigma(-\text{gap})=-0.5$: gradient descent raises the winner relative to the loser. If the data are perfectly separable, the logistic objective alone may keep increasing gaps; regularization and validation matter.

### Runnable preference-loss check

This two-score toy exposes the Bradley–Terry gradient. In a reward network, the scalar scores would be outputs of the shared network on the chosen and rejected answers.

```python
import math
import torch
import torch.nn.functional as F

scores = torch.nn.Parameter(torch.tensor([0.0, 0.0]))
optimizer = torch.optim.SGD([scores], lr=0.1)
loss = -F.logsigmoid(scores[0] - scores[1])
assert abs(loss.item() - math.log(2)) < 1e-6
optimizer.zero_grad()
loss.backward()
assert torch.allclose(scores.grad, torch.tensor([-0.5, 0.5]))
optimizer.step()
assert scores[0] > scores[1]
print("Winner/rejected scores:", scores.detach().tolist())
```

A scalar score assumes a consistent ordering for a fixed prompt. Human populations can contain legitimate disagreements, and preference cycles or contextual effects can violate this simplification. Retain reviewer and task metadata, split related prompts together, and evaluate on held-out comparisons. Pairwise accuracy is useful but insufficient: inspect calibration, length/style shortcuts, language slices, and behavior on actual policy-generated answers.

**Say it aloud.** “A preference reward model is logistic classification on score differences. I trust its ability to predict comparisons only where we validate it; its absolute zero is arbitrary. I would watch for shortcuts and for the policy moving into regions the reward model never saw.” The demonstration-to-comparison-to-policy pipeline has an influential implementation in [InstructGPT](https://arxiv.org/abs/2203.02155).



## Rollouts: what the training system actually collects

### “What exactly is a rollout?”

A **rollout is one recorded attempt by a policy to perform a task through interaction**. It starts from an initial context, records the actions the model takes and the observations it receives, and ends with an explicit reason. Rewards describe how that attempt did under a specified scoring rule. In ordinary one-turn language-model RL, a rollout can be one sampled answer to one prompt. In an agent, it can include several model turns, tool calls, tool responses, and a final answer. It is more than the final text.

A policy maps the information available so far to a distribution over the next action. For an autoregressive model, the action is usually the next token. A complete tool call is a higher-level action composed of several such tokens. The **environment** executes the tool operation and returns an observation. The model did not choose those returned observation tokens.

The formal trajectory is often written

$$
\tau=(s_0,a_0,r_0,s_1,a_1,r_1,\ldots,s_T),
$$

where $s_t$ is the information used to choose action $a_t$, and $r_t$ is the reward after that action. In an agent, the real environment may have hidden state; the model conditions on its visible conversation/history, not an omniscient state description. Tool outputs become part of that history. Many tasks supply only a final outcome reward, leaving intermediate rewards zero.

**Answer aloud:** “A rollout is a sampled task attempt, not a gradient update. We store the prompt, generated actions, observations, rewards and ending reason, along with token masks and the policy version that generated it. We then score it, construct advantages, and use the appropriate objective to update the learner. One prompt can produce several rollouts, and one rollout can contain multiple tool turns.”

### Follow one attempt from start to finish

Suppose the task is: “What is the remaining budget after spending 37 from 100?”

| Step | Content | Who produced it? | Ordinary policy-gradient action mask |
|---|---|---|---|
| Initial context | User question and calculator tool specification | Dataset/runner | 0 |
| Tool request | `calculator({"expression":"100-37"})` | Policy | 1 on sampled tool-call tokens |
| Observation | `{"result":63}` | Tool/environment | 0 |
| Final answer | `The remaining budget is 63.` | Policy | 1 on sampled answer tokens |
| Scoring | Correctness 1, forbidden-action violation 0 | Trusted verifier | Separate reward metadata |

The full conversation remains input context, including the tool result. The **action/response mask** marks only sampled policy actions for the RL action loss; it does not remove observations from attention. A separate **attention mask** distinguishes usable context from padding. Different training objectives can intentionally use other masks; name which loss a mask controls.

A serializer may insert role delimiters automatically. Do not assume every assistant-looking token was sampled. Mark a delimiter or end token as an action only when it was actually generated under the recorded behavior distribution and belongs to the objective. Store rendered token IDs and tokenizer/chat-template versions: retokenizing a reconstructed string can change boundaries or special tokens.

**Toy chain:** Tool text accidentally receives action-mask 1 → inspect token IDs beside roles and mask values → exclude environment-supplied tokens from the RL action loss → verify that perturbing their stored action-logprob placeholders cannot change that loss, while the tool content still influences later action probabilities.

### What belongs in a rollout record?

Keep task, rollout and attempt IDs; prompt/source IDs; token IDs and attention/action masks; turn boundaries; tool arguments and observations; per-action behavior log probabilities; sampler policy version; sampling settings; reward components and scorer version; ending reason; lengths; and execution status. Store reference-policy log probabilities separately when needed. PPO-style systems may also store old value predictions for advantage estimation.

The **behavior policy** generated this sample. The **current policy** is being optimized now. The **reference policy** is a separately identified anchor, often frozen, used by a KL regularizer. The behavior policy changes as sampling versions advance; the reference need not. Replacing old behavior probabilities with reference probabilities changes the importance ratio into a different quantity.

Rewards are numerical feedback, not automatically ground truth. An executable test can have coverage gaps; a learned reward model can prefer superficial features. Keep the component scores so “correctness improved” can be distinguished from “format reward increased.” Preserve an invalid scorer response as an execution error rather than inventing a reward of zero.

### Executable fixture: inspect the action mask

This standard-library example uses **handmade illustrative token IDs and log probabilities**, not a real tokenizer or model. Two context tokens precede a three-token tool action; two tool-observation tokens precede a three-token final action, including its sampled end token. It validates alignment and summarizes only the six policy-action tokens.

```python
from dataclasses import dataclass
from math import exp, isfinite
from typing import Optional


@dataclass(frozen=True)
class Rollout:
    task_id: str
    policy_version: str
    tokenizer_version: str
    token_ids: tuple[int, ...]
    action_mask: tuple[bool, ...]
    behavior_logprobs: tuple[Optional[float], ...]
    reward: float
    end_reason: str

    def validate(self):
        assert len(self.token_ids) == len(self.action_mask)
        assert len(self.token_ids) == len(self.behavior_logprobs)
        assert any(self.action_mask)
        for active, logprob in zip(self.action_mask, self.behavior_logprobs):
            if active:
                assert logprob is not None and isfinite(logprob) and logprob <= 0
            else:
                assert logprob is None
        assert isfinite(self.reward)


sample = Rollout(
    task_id="budget-001",
    policy_version="sampler-v17",
    tokenizer_version="toy-tokenizer-v1",
    token_ids=(101, 102, 11, 12, 13, 201, 202, 21, 22, 2),
    action_mask=(False, False, True, True, True, False, False, True, True, True),
    behavior_logprobs=(None, None, -0.3, -0.4, -0.2, None, None, -0.2, -0.1, -0.1),
    reward=1.0,
    end_reason="task_complete",
)
sample.validate()
selected = [p for p in sample.behavior_logprobs if p is not None]
print("Action tokens:", len(selected))
print("Behavior action log-probability sum:", round(sum(selected), 3))

# For one action only: current log p = -0.25, behavior log p = -0.30.
print("One-token importance ratio:", round(exp(-0.25 - (-0.30)), 4))
```

Expected output is 6 action tokens, a log-probability sum of −1.3, and ratio 1.0513. The sum is over action conditionals **given the recorded observations**; it is not a claim to include the environment's transition probability. In model code, logits at position $t-1$ score token $t$; shift targets and masks consistently. Recompute current/reference probabilities by teacher-forcing the exact recorded sequence, with the training configuration's defined probability convention.



<a id="11-reward-model-design-subtleties"></a>

## Designing rewards: specify the job before choosing the number

**Interview question: “How would you design the reward for a math or coding task?”**

> “I would first define success, the output contract and the resource budget. Then I would implement a trusted verifier, keep task failure separate from verifier infrastructure failure, and test the verifier with both correct and adversarially wrong outputs. I would start with correctness as the main reward. Any format, process or efficiency shaping must have a clear purpose and must not let an incorrect solution outscore a correct one. Finally I would evaluate on independent problems and tests, because optimizing the training verifier is not the same as solving the real task.”

**Remember: spec → verify → score → attack → audit.** A reward is the scalar optimized during training. A verifier is the procedure producing evidence for that score. A metric measures behavior, and a release gate decides whether that behavior is acceptable. They can share signals without being interchangeable.

### Specify the contract

For math, specify whether success requires an exact rational value, a floating-point approximation, a symbolic expression, units, or a proof. For code, specify the function signature or input/output protocol, permitted libraries, time and memory limits, and behavior on edge cases. If the task says “return any valid solution,” checking only one reference string is wrong.

Separate at least three outcomes:

| Outcome | Example | What the learner receives |
|---|---|---|
| Validly evaluated success | Correct answer; all required tests pass | A task reward, often 1. |
| Validly evaluated failure | Wrong answer, syntax error, forbidden action, or exceeding the declared candidate budget | A defined task reward, often 0, plus diagnostic flags. |
| Invalid measurement | Grader worker crashes, corrupted reference, unavailable grading infrastructure | No fabricated correctness label. Mark unavailable, recover/regrade under the protocol, and track missing coverage. |

A transient verifier outage is not evidence that the answer is wrong. Silently dropping unavailable grades is also dangerous: if long answers are more likely to time out, the accepted sample is biased. Preserve the records, retry within a budget, and define whether an incomplete group is regenerated or excluded before inspecting the model comparison.

### Correctness, formatting and cost are different signals

A simple starting reward is $R=\mathbb{1}[\text{valid output and correct task outcome}]$. For a task where efficiency is genuinely part of the objective, one bounded design is:

$$
R(y)=g(y)c(y)\left[1-\lambda\min\left(\frac{\ell(y)}{L},1\right)\right],\qquad 0\leq\lambda<1.
$$

Here $g$ is output-contract validity, $c$ is correctness, $\ell$ is generated length, and $L$ is a declared length scale. At $\lambda=0.05$, a correct answer earns between 0.95 and 1; an incorrect answer earns 0. This is a **gated shaping term**: brevity matters only after correctness. It still changes preferences among correct answers and must be validated; shortening mathematical working may reduce reliability on harder questions. Use no efficiency term unless that tradeoff is intended.

**Toy failure:** award 0.4 for format, 0.4 for plausible reasoning and 0.2 for the final answer. A beautifully formatted wrong solution earns 0.8 while an unformatted correct answer earns 0.2. The policy is rewarded for the wrong tradeoff. First decide whether the format is truly required; then gate or bound auxiliary terms, inspect component rewards separately, and verify rankings on counterexamples. There is no universal weight vector that makes an underspecified reward correct.

### A deeper shaping follow-up: can shaping preserve the original task?

**Potential-based reward shaping** adds $F(s_t,s_{t+1})=\gamma\Phi(s_{t+1})-\Phi(s_t)$ for a state potential $\Phi$. Its discounted sum telescopes. For episodic MDP tasks with terminal potential zero, the shaped return differs only by $-\Phi(s_0)$, a constant for a fixed starting state; for infinite discounted tasks, bounded $\Phi$ and $\gamma<1$ make the boundary term vanish. Under these conditions it preserves optimal policies. This is a more specific claim than “dense rewards help.” [Original result](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf).

**Toy example:** with $\gamma=1$, initial potential 0, an intermediate potential 0.5 and terminal potential 0, the shaping rewards are +0.5 then −0.5. They give earlier feedback but add zero to the episode's total reward. Arbitrarily awarding +0.5 per reasoning step would instead reward generating extra steps. General PRM scores and length penalties do not automatically have this invariance property, and finite neural optimization or group normalization still needs separate analysis.

A learned reward model can capture qualities without an exact programmatic verifier, but inherits annotation and distribution errors. A rule-based verifier removes one source of learned approximation; it does **not** eliminate specification errors, weak tests, leaked answers or reward tampering. The [reward-tampering study](https://www.anthropic.com/research/reward-tampering) gives a concrete reason to protect the grader itself.

## Worked math reward: exact answers without executing model text

**Task A:** “Solve $3x+2=11$; give the final value in `<answer>...</answer>`.” The expected value is 3. **Task B:** “Compute $1/2+1/6$ exactly.” The expected value is $2/3$.

The tag is a deliberately simple teaching contract, not a universal requirement for reasoning models. A final answer of `2/3` and `4/6` should both pass Task B. Searching for the substring `3` would incorrectly reward `13`, a copied question, or a statement that 3 is wrong.

### Runnable exact-rational verifier

This example accepts a single final answer field containing a bounded integer, decimal or fraction. It parses numbers with `Fraction`; it never uses `eval` or executes candidate text. The trusted answer comes from the task dataset, not from the model. Each Python block in this page is self-contained unless explicitly described as pseudocode; PyTorch blocks require PyTorch.

```python
import re
from fractions import Fraction

# Small bounded numeric language: integers, decimals, or integer fractions.
NUMBER = r"[+-]?(?:\d+/\d+|\d+(?:\.\d+)?|\.\d+)"
FINAL = re.compile(r"<answer>\s*(.*?)\s*</answer>\s*\Z", re.DOTALL)


def math_reward(text, expected):
    if len(text) > 4096:
        return {"reward": 0.0, "reason": "output_too_long"}
    if text.count("<answer>") != 1 or text.count("</answer>") != 1:
        return {"reward": 0.0, "reason": "need_one_final_field"}
    match = FINAL.search(text)
    if match is None:
        return {"reward": 0.0, "reason": "missing_or_nonfinal_answer"}
    value_text = match.group(1).strip()
    if len(value_text) > 64 or re.fullmatch(NUMBER, value_text) is None:
        return {"reward": 0.0, "reason": "invalid_numeric_answer"}
    try:
        predicted = Fraction(value_text)
    except (ValueError, ZeroDivisionError):
        return {"reward": 0.0, "reason": "invalid_fraction"}
    # A bad trusted reference should raise, so the harness can flag infra/data error.
    gold = Fraction(expected)
    correct = predicted == gold
    return {"reward": float(correct), "reason": "correct" if correct else "wrong"}


examples = [
    ("Subtract 2, divide by 3. <answer>3</answer>", "3", 1.0),
    ("<answer>4/6</answer>", "2/3", 1.0),
    ("<answer>13</answer>", "3", 0.0),
    ("<answer>0.6667</answer>", "2/3", 0.0),  # Exact task, not approximate.
    ("<answer>1/0</answer>", "3", 0.0),
    ("<answer>3</answer><answer>4</answer>", "3", 0.0),
    ("<answer>float('nan')</answer>", "3", 0.0),
]
for answer, gold, expected_reward in examples:
    result = math_reward(answer, gold)
    assert result["reward"] == expected_reward
    print(result)
```

**Follow the cause:** raw exact text matching rejects `4/6` → canonical rational parsing identifies it as $2/3$ → equivalent values receive the same reward. In contrast, `0.6667` is deliberately rejected because this task requests an exact answer. Changing that decision requires changing the task contract, not quietly relaxing it after seeing low rewards.

### Floating-point, symbolic and proof tasks

For a numerical approximation, define a tolerance based on the task's required precision. One explicit rule is

$$
|\hat a-a|\leq\epsilon_{\mathrm{abs}}+\epsilon_{\mathrm{rel}}|a|.
$$

With $a=100$, $\epsilon_{\mathrm{abs}}=0.01$ and $\epsilon_{\mathrm{rel}}=0.001$, the tolerance is 0.11. Thus 100.05 passes and 100.2 fails. Reject non-finite values first. Units require dimension checks and declared conversions: `100 cm` may equal `1 m`; `100 m` does not.

For symbolic tasks, equality depends on assumptions and domain. The expressions $x/x$ and 1 differ at $x=0$ if the domain includes zero. Use a restricted parser and a resource-limited trusted symbolic checker with recorded assumptions; never pass arbitrary model output to a general-purpose evaluator. Random numerical substitutions are useful diagnostics but do not prove symbolic identity.

For proof tasks, a correct final number does not verify the proof. A formal proof checker can verify a statement under its formal specification; if the formalized statement is wrong or too weak, that remains a specification failure. For natural-language solutions, process labels or expert review provide additional evidence without certifying perfect reasoning.

### Outcome versus process rewards

An **outcome reward model/verifier (ORM)** scores the completed response. A **process reward model (PRM)** scores intermediate steps or transitions. A final outcome is cheap but sparse: every token shares the same eventual success signal. Step supervision offers more local feedback but requires reliable step definitions and labels, and a locally plausible step can still lead to an unproductive path.

**Toy example:** a solution makes two canceling arithmetic errors and ends at 3. A final-answer verifier passes it; a reliable step checker flags the first bad transformation. That explains why process supervision may help. It does not imply that an LLM marking steps “correct” gives a proof, nor that dense process rewards always improve training. [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) compares these approaches in a particular math setting; its results should not be treated as a universal guarantee.

**Interview answer:** “For exact math I would begin with a canonicalized final-answer verifier. For approximate or symbolic tasks I would make tolerance, units and assumptions explicit. If reasoning validity matters, I need process supervision or a proof checker as well. I would attack the parser with multiple answers, invalid values and equivalent expressions, then check performance on independent problems.”

## Worked coding reward: passing tests under a fixed contract

**Task:** implement `first_unique(text: str) -> int`, returning the index of the first character appearing exactly once, or −1 if none exists. The task is case-sensitive and indexes Python Unicode characters. This is not a byte-offset problem; a different indexing convention would need a different specification.

A useful training reward is binary: 1 if all required tests and constraints pass, else 0. Keep pass fraction, compile errors, runtime, memory and policy violations as diagnostics. Partial credit can improve early signal, but it also incentivizes the easiest tests; if used, specify category weights and evaluate full correctness independently.

### Runnable demonstration using trusted handwritten functions

The following functions are written here and trusted. The demo deliberately uses ordinary function calls to show scoring. **It is not a sandbox: do not substitute arbitrary generated code into this host-process runner.** In a real system, untrusted code runs in an isolated worker and a trusted grader outside its control supplies the result records.

```python
from collections import Counter


def first_unique_good(text):
    counts = Counter(text)
    return next((i for i, char in enumerate(text) if counts[char] == 1), -1)


def first_unique_bad(text):
    return 0  # Passes a few examples without solving the problem.


TESTS = [
    ("leetcode", 0), ("loveleetcode", 2), ("aabb", -1), ("", -1),
    ("a", 0), ("aA", 0), ("abac", 1), ("😀a😀", 1),
]


def trusted_toy_grade(function):
    results = []
    for text, expected in TESTS:
        try:
            actual = function(text)
            results.append(type(actual) is int and actual == expected)
        except Exception:  # Candidate failure in this trusted demonstration.
            results.append(False)
    return {
        "reward": float(all(results)),
        "passed": sum(results),
        "total": len(results),
        "pass_fraction": sum(results) / len(results),
    }


print("Correct:", trusted_toy_grade(first_unique_good))
print("Hardcoded:", trusted_toy_grade(first_unique_bad))
assert trusted_toy_grade(first_unique_good)["reward"] == 1.0
assert trusted_toy_grade(first_unique_bad)["passed"] == 3
assert trusted_toy_grade(first_unique_bad)["reward"] == 0.0
```

The hardcoded function passes 3 of 8 toy tests but receives reward 0. Merely checking that a program compiles would reward both implementations. More tests do not automatically mean a better reward: eight copies of the same easy test add little coverage.

### Build stronger tests and protect their results

**Coverage:** normal inputs, empty/no-solution cases, repeated values, Unicode behavior, type contracts and complexity stress tests. Use independently checked references. A bug shared by candidate and reference can make a wrong solution pass.

**Property-based testing:** generate many permitted inputs and check a property or independent oracle. For this task, a bijective renaming of characters preserves the answer index. That is a **metamorphic relation**: transform the input without changing the relevant answer. It catches hardcoded words; it does not prove general correctness.

**Held-out tests:** keep final evaluation problem families and tests out of training reward iteration. Training tests supply optimization feedback and therefore are not independent evidence of generalization. Deduplicate by underlying problem and repository/template as appropriate, not only by exact text.

**Execution boundary:** run generated programs, installations and tests with limited memory, CPU, process count, filesystem authority and wall time. Protect hidden tests and grader state from modification; do not trust a candidate printing `all tests passed` or returning its own score JSON. Capture results through a trusted channel and validate record schemas. No production credentials or unrestricted network unless required and tightly brokered.

**Timeout semantics:** exceeding the documented candidate time budget is a task outcome. A grading node crash is an infrastructure outcome. A checker bug should stop/regrade affected work, not generate a zero that teaches the policy to avoid a correct algorithm.

**Toy reward hack:** the public tests only use `leetcode`; `return 0` wins → add diverse hidden and generated cases, enforce trusted grading and test for artifact access → measure generalization on separate tasks. If reward rises while independent pass rate does not, inspect the verifier before spending more GPUs.

**Interview answer:** “I would define the code interface and resource budget, run diverse tests in a sandbox, and start with all-tests-pass reward plus detailed diagnostics. I would prevent the submission from editing the grader or reading hidden answers. Candidate runtime failures get defined task outcomes; infrastructure failures remain unavailable measurements. I would validate reward quality with mutations, valid alternative programs and a held-out test distribution.”

<a id="tiny-loop"></a>

## A complete tiny rollout → reward → update loop

This example makes the learning mechanism visible without downloading a language model. It is a **four-action bandit**, not a transformer: each action chooses one complete candidate answer to $3x+2=11$. The labels below are the task verifier's precomputed outcomes. For a language model, replace each action log-probability with the sum of response-token log-probabilities; multi-step environments also need their trajectory and credit-assignment handling.

```python
import torch
from torch.distributions import Categorical

torch.manual_seed(7)
answers = ["2", "3", "4", "I cannot determine it"]
verified_rewards = torch.tensor([0.0, 1.0, 0.0, 0.0])
logits = torch.nn.Parameter(torch.zeros(len(answers)))
optimizer = torch.optim.Adam([logits], lr=0.08)
initial = logits.softmax(dim=0)[1].item()

for step in range(80):
    policy = Categorical(logits=logits)
    actions = policy.sample((64,))               # Rollouts from the current policy.
    rewards = verified_rewards[actions]          # Non-differentiable task feedback.
    baseline = (rewards.sum() - rewards) / 63    # Leave-one-out baseline.
    advantages = (rewards - baseline).detach()
    loss = -(policy.log_prob(actions) * advantages).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

final = logits.softmax(dim=0)[1].item()
print(f"Probability of answer 3: {initial:.3f} -> {final:.3f}")
assert final > initial
```

**Explain the signs:** in a mixed correct/incorrect batch, correct samples have positive advantage and gradient descent encourages their log-probability; wrong samples below the baseline are discouraged. If all sampled rewards agree, this task-advantage term is zero. The verifier does not need gradients. The policy's log-probability does.

This toy deliberately has no reference KL, critic, distributed sampler or real tokenization. It teaches one mechanism. Adding them changes the objective and implementation; it does not turn four answer choices into an LLM. If you can explain which tensors are sampled, scored, detached and differentiated here, you can connect the larger PPO/GRPO code to actual learning rather than reciting names.


<a id="4-rlhf-full-pipeline-math"></a>

## Policy gradients: why reward, return, and advantage are different

For a generated trajectory, state $s_t$ is the prompt and previous tokens; action $a_t$ is the next token. A per-step reward $r_t$ can include a task reward and shaping terms. The return from step $t$ is future discounted reward,

$$
G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k,
$$

where $\gamma$ is a discount factor, often 1 in finite-response language-model setups. The likelihood-ratio identity yields a policy-gradient estimator proportional to

$$
\sum_t\gamma^t\nabla_\theta\log\pi_\theta(a_t\mid s_t)G_t.
$$

The outer $\gamma^t$ accounts for the discounted start-state objective; it disappears when $\gamma=1$. A reward is an observed signal; a return adds future signals; an advantage compares that return with what was expected from the state. Subtracting an action-independent baseline leaves the expected on-policy gradient unchanged under the usual conditions, while potentially reducing variance:

$$
A_t\approx G_t-V(s_t).
$$

**With numbers.** Two equally successful completions both receive terminal reward 1. One came from an easy state with expected return 0.9, giving advantage 0.1. The other came from a hard state with expected return 0.2, giving advantage 0.8. Both were successes, but the second was more surprising relative to its baseline. Negative advantage means worse than expected, not necessarily an objectively bad answer.

For reference-regularized language-model RL, a sampled token reward might be

$$
r_t^{\mathrm{shaped}}
=r_t^{\mathrm{task}}-\beta\left[\log\pi_{\mathrm{old}}(a_t\mid s_t)
-\log\pi_{\mathrm{ref}}(a_t\mid s_t)\right].
$$

Here `old` identifies the policy used to collect this rollout. This is a rollout-time estimator, not a claim that its frozen value remains the current policy's exact KL through many updates. Implementations can instead use explicit KL loss terms or other estimators; specify which one. Detach fixed rollout targets and advantages during the actor update rather than accidentally differentiating through the critic target construction.

**Say it aloud.** “Policy gradients increase log-probability in proportion to better-than-expected outcomes. The reward is the signal, the return includes the future, and the advantage removes a state baseline. That baseline helps variance; it does not make sparse credit assignment disappear.”



## PPO: clipping removes incentives; it does not enforce a hard probability bound

[PPO](https://arxiv.org/abs/1707.06347) reuses a recent batch of rollouts for several optimization minibatches. Let $\pi_{\mathrm{old}}$ be the frozen behavior policy that collected the batch, and define

$$
\rho_t(\theta)=\exp\left(\log\pi_\theta(a_t\mid s_t)-\log\pi_{\mathrm{old}}(a_t\mid s_t)\right).
$$

Its clipped surrogate to maximize is

$$
L_{\mathrm{clip}}=\mathbb E_t\left[\min\left(
\rho_t\hat A_t,\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t
\right)\right].
$$

The reference policy and old policy have distinct jobs. The reference anchors longer-term behavior; the old policy defines how far the current update has moved from the batch's sampling distribution. At the beginning of an iteration current equals old, but both may already differ substantially from reference.

**With numbers.** With $\epsilon=0.2$, positive advantage 2 and ratio 1.5, the surrogate is $\min(3,2.4)=2.4$: no additional reward for increasing this sampled token further. With advantage $-2$ and ratio 1.5, it is $\min(-3,-2.4)=-3$: the harmful increase is still penalized. In the other direction, negative advantage and ratio 0.5 gives $\min(-1,-1.6)=-1.6$, removing the incentive to keep decreasing an already sufficiently discouraged action.

```python
import torch

ratio = torch.tensor([1.5, 1.5, 0.5], requires_grad=True)
advantage = torch.tensor([2.0, -2.0, -2.0])
surrogate = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
assert torch.allclose(surrogate, torch.tensor([2.4, -3.0, -1.6]))
loss = -surrogate.mean()
loss.backward()
assert ratio.grad[0].item() == 0
assert ratio.grad[1].item() > 0
assert ratio.grad[2].item() == 0
print("PPO surrogate:", surrogate.detach().tolist())
```

These are objective plateaus, not a projection of the new policy into a guaranteed interval. Shared parameters, other sampled actions, entropy or value losses, and optimizer momentum can move ratios beyond the clip range. Monitor actual KL to the old and reference policies, clipping fraction, entropy, reward, and gradient behavior; some recipes stop an epoch early on excessive KL.

### The full actor–critic training loss

The clipped surrogate is only the actor's task term. A common combined minimization objective is

$$
\mathcal L=-L_{\mathrm{clip}}
+c_V\,\mathbb E\!\left[\tfrac12(V_\psi(s_t)-\hat G_t)^2\right]
-c_H\,\mathbb E[H(\pi_\theta(\cdot\mid s_t))],
$$

where $\hat G_t$ is a detached return/value target, $c_V$ weights critic fitting, and $c_H$ weights entropy. The token entropy is $H(p)=-\sum_vp_v\log p_v$; its negative sign in the minimized loss encourages exploration. Compute each mean over the intended valid positions, and state whether critic and actor share a backbone. This is one common form; some implementations add value clipping or use different reductions.

If a reference-KL penalty is already included in the rollout's shaped rewards, do not silently add a second full penalty to the loss as though nothing changed. An explicit KL loss is another design choice. **Gradient-norm clipping** caps the size of a gradient vector, for example through `torch.nn.utils.clip_grad_norm_`; it is different from PPO's probability-ratio surrogate clipping. Log which one you mean when diagnosing “clipping.”

PPO generally needs periodic fresh rollouts, not a new rollout for every gradient minibatch. Too much reuse makes the data stale and increases distribution mismatch. Also, “four models” describes logical roles—actor, reference, reward scorer, critic—not a requirement for four full identical copies in GPU memory. A critic can share a backbone, a reference can use frozen adapters or precomputed eligible scores, and components can be sharded or offloaded. Sharing also couples optimization and must be evaluated.

**Say it aloud.** “PPO compares current probabilities with the behavior policy that generated the batch. Clipping stops rewarding changes in the already helpful direction past a threshold, but it does not impose a hard trust-region constraint. The frozen reference is a separate anchor.”



## GAE: bootstrap at cutoffs without carrying credit into another episode

A critic estimates expected future return $V(s_t)$. The one-step temporal-difference residual is

$$
\delta_t=r_t+\gamma b_tV(s_{t+1})-V(s_t),
$$

and generalized advantage estimation combines residuals backward:

$$
\hat A_t=\delta_t+\gamma\lambda c_t\hat A_{t+1}.
$$

The parameter $\lambda$ controls how much future residual information is used. Lower values rely more on the learned value estimate; larger values pass more sampled reward information backward. GAE addresses a bias–variance tradeoff, not perfect causal attribution. The original method is developed in the [GAE paper](https://arxiv.org/abs/1506.02438).

Two masks make the implementation understandable. The **bootstrap mask** $b_t$ is zero at a genuine terminal transition; no future value remains. It is one at an artificial rollout cutoff if the underlying task continues. The **trace mask** $c_t$ is zero when the next array entry belongs to another episode or when this stored segment ends; otherwise it is one. A time-limit cutoff can therefore bootstrap from the final pre-reset observation while stopping the trace from entering the reset episode.

```python
import torch

@torch.no_grad()
def gae(rewards, values, next_values, terminated, segment_end, gamma=1.0, lam=1.0):
    """One flattened stream; mark every episode/segment boundary explicitly."""
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for t in range(len(rewards) - 1, -1, -1):
        bootstrap = (~terminated[t]).to(rewards.dtype)
        continue_trace = (~(terminated[t] | segment_end[t])).to(rewards.dtype)
        delta = rewards[t] + gamma * bootstrap * next_values[t] - values[t]
        carry = delta + gamma * lam * continue_trace * carry
        advantages[t] = carry
    return advantages, advantages + values

# Two-token completed response, reward only at EOS.
r = torch.tensor([0.0, 1.0])
v = torch.tensor([0.2, 0.4])
nv = torch.tensor([0.4, 99.0])  # Terminal next value must be ignored.
adv, targets = gae(r, v, nv, torch.tensor([False, True]), torch.tensor([False, True]))
assert torch.allclose(adv, torch.tensor([0.8, 0.6]))
assert torch.allclose(targets, torch.tensor([1.0, 1.0]))

# Segment A is artificially cut off; array entry B starts another episode.
# A bootstraps from its own final observation (0.7), never B's value (10).
adv, targets = gae(
    torch.tensor([0.0, 1.0]),
    torch.tensor([0.2, 10.0]),
    torch.tensor([0.7, 0.0]),
    torch.tensor([False, True]),
    torch.tensor([True, True]),
)
assert torch.allclose(adv, torch.tensor([0.5, -9.0]))
assert torch.allclose(targets, torch.tensor([0.7, 1.0]))
print("GAE terminal and cutoff checks passed")
```

In the first example, the terminal residual is $1-0.4=0.6$. The previous residual is $0+0.4-0.2=0.2$, so with $\gamma=\lambda=1$, its advantage is $0.2+0.6=0.8$. The critic targets become 1 at both positions. In the cutoff example, the advantage is $0+0.7-0.2=0.5$: treating the cutoff as terminal would incorrectly produce $-0.2$.

The terminal/cutoff distinction is also explained in the [Gymnasium time-limit documentation](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/). Use the **final pre-reset observation** to calculate a truncated transition's `next_values`; auto-reset environments may otherwise supply the next episode's first observation. Padding needs a separate valid-token mask and must not contribute to actor or critic means. The code accepts one stream without padding to keep these boundary rules visible.

A maximum response length is not automatically an artificial cutoff. If the benchmark defines exceeding the token budget as terminal failure, apply that contract and its reward; do not bootstrap as though unlimited continuation were allowed. If a rollout fragment merely stops collecting a continuing trajectory, bootstrapping is appropriate.

**Say it aloud.** “GAE propagates value residuals backward. I use one mask for whether a next-state value exists and another for whether the next stored step belongs to the same trace. Natural termination removes the bootstrap; an artificial cutoff retains the final-state value but must not leak credit across a reset.”


<a id="7-the-2024-2025-frontier-post-grpo-methods"></a>

## Group-based reinforcement learning: GRPO, RLOO, and what the variants change

The problem is simple to state: a model can produce several answers to the same question, and some answers are better. How do we move probability toward the better ones without paying for a separately trained value model? Group methods use the other sampled answers as a comparison point. They save critic memory; they do not make generation, grading, or stable optimization free.

### Derive the advantage before memorizing the acronym

An **advantage** is a reward relative to a baseline. A positive advantage means “reinforce this sampled behavior”; a negative one means “reduce its probability.” It is not an intrinsic truth score: a correct answer can have zero relative advantage when all its siblings also succeed.

For one prompt $x$, sample $K$ completions independently from a frozen rollout policy $\pi_{\mathrm{old}}$. Let their scalar rewards be $r_1,\ldots,r_K$. One outcome-reward GRPO convention uses:

$$
\mu=\frac1K\sum_{i=1}^K r_i,\qquad
\sigma=\sqrt{\frac1K\sum_{i=1}^K(r_i-\mu)^2},\qquad
A_i=\frac{r_i-\mu}{\sigma+\varepsilon_{\mathrm{std}}}.
$$

This explicitly uses the **population** standard deviation over the sampled group: denominator $K$, not $K-1$. Implementations can choose another convention, so state yours. The small nonnegative $\varepsilon_{\mathrm{std}}$ is numerical stabilization; it is different from the PPO clipping threshold.

If $\sigma=0$, every centered reward is zero. Define $A_i=0$, including when $\varepsilon_{\mathrm{std}}=0$; do not evaluate an undefined $0/0$. An all-success or all-failure binary-reward group gives **zero task-reward gradient**. An independent KL penalty or entropy term may still give a gradient.

**Worked example.** With $[1,1,0,0]$, $\mu=0.5$ and $\sigma=0.5$. With zero stabilization and the explicit zero-variance guard, the advantages are $[1,1,-1,-1]$. With stabilization $10^{-8}$ they are almost those values. Sample-standard-deviation code instead produces approximately $[0.866,0.866,-0.866,-0.866]$. Neither discrepancy is mysterious: the denominator changed.

This outcome-reward version gives the same $A_i$ to every response token. The [DeepSeekMath paper](https://arxiv.org/abs/2402.03300) introduced GRPO with group-relative reward comparisons and a clipped policy objective, avoiding the conventional critic. Its formulation also discusses process supervision; “GRPO” need not mean one universal reward design.

### From advantages to a token loss

Let $t$ index response tokens, excluding the prompt and padding. Compare the new and rollout policies on the **same sampled token and same prefix**:

$$
\rho_{i,t}(\theta)=
\exp\!\left[\log\pi_\theta(y_{i,t}\mid x,y_{i,<t})
-\log\pi_{\mathrm{old}}(y_{i,t}\mid x,y_{i,<t})\right].
$$

The clipped surrogate to maximize is:

$$
u_{i,t}=\min\!\left(\rho_{i,t}A_i,
\operatorname{clip}(\rho_{i,t},1-\epsilon_{\mathrm{low}},
1+\epsilon_{\mathrm{high}})A_i\right).
$$

The minimized task loss is a reduction of $-u$. For a positive advantage, increasing the sampled token's probability helps until the favorable increase is clipped. For a negative advantage, the favorable direction is decreasing its probability. Clipping is asymmetric in effect because of the minimum and the sign of $A$; it is not a command to zero every gradient whenever the ratio leaves the interval.

**Check the sign with numbers.** Take a clipping interval $[0.8,1.2]$. If $A=1$ and $\rho=1.5$, the unclipped value is 1.5 and the clipped value is 1.2: the minimum is 1.2, so the favorable probability increase stops earning extra surrogate reward. If $A=-1$ and $\rho=1.5$, the two values are −1.5 and −1.2: the minimum is −1.5. This unfavorable probability increase is still penalized, rather than being protected by clipping. If $A=-1$ and $\rho=0.5$, the minimum is −0.8, so the favorable decrease is clipped. This is why replacing the whole expression with `clipped_ratio * advantage` is wrong.

The ratio is token-level here. Summing log-probabilities across the response before exponentiating instead creates a sequence importance ratio, which can have very different variance and is a different objective.

Keep two frozen models conceptually separate. **Old** generated this rollout batch and supplies importance-ratio denominators. **Reference** anchors the policy to a chosen earlier model, often an SFT checkpoint. Updating old each rollout batch does not provide the same anchor as penalizing divergence from a fixed reference. A zero KL coefficient means that explicit penalty is absent.

### Three normalizations, three weighting choices

Write $L_i$ for valid response length and $N$ for the number of responses across the minibatch. Ignoring the optional KL term, compare:

$$
\mathcal L_{\mathrm{response}}=-\frac1N\sum_i\frac1{L_i}\sum_tu_{i,t},
\qquad
\mathcal L_{\mathrm{token}}=-\frac{\sum_{i,t}u_{i,t}}{\sum_iL_i},
\qquad
\mathcal L_{\mathrm{constant}}=-\frac1{NC}\sum_{i,t}u_{i,t}.
$$

The first gives each response equal weight, so an individual token in a long response gets less weight. The second gives each valid token equal weight, so longer responses contribute more terms. The third uses a fixed $C$, such as the configured response budget, avoiding a denominator that changes with sampled lengths. Token and constant reductions differ by a batch-dependent scale; that scale can affect optimization across batches. In distributed training, compute the intended global numerator and denominator, rather than averaging workers' local means when token counts differ.

Suppose two responses have lengths 2 and 8. Under response averaging, each short-response token has weight $1/4$ and each long-response token $1/16$. Under token averaging all have weight $1/10$. That is a genuine weighting change, not a formatting detail. Choosing a convention requires naming the objective, not just saying “take the mean.”

### A standalone PyTorch implementation you can explain

The following teaching implementation starts with logits for fixed sampled response prefixes. It implements the clipped loss, the three reductions, masking, detached rollout quantities, and an optional **exact categorical KL at each supplied prefix**. It is not a model, rollout engine, or distributed trainer. All logits must be finite; every response must contain at least one valid token.

```python
import torch
import torch.nn.functional as F


def grouped_policy_loss(new_logits, old_logp, token_ids, rewards, mask,
                        ref_logits=None, beta=0.0, standardize=True,
                        std_epsilon=1e-8, clip_low=0.2, clip_high=0.2,
                        reduction="response", constant=4):
    # new_logits: [B, K, T, V]; all other token tensors: [B, K, T].
    # rewards: [B, K]. mask is True only on generated response tokens.
    if std_epsilon < 0 or beta < 0 or not 0 <= clip_low < 1 or clip_high < 0:
        raise ValueError("Invalid stabilization, KL, or clipping setting")
    if new_logits.ndim != 4:
        raise ValueError("Expected logits [B, K, T, V]")
    shape = new_logits.shape[:-1]
    if (old_logp.shape != shape or token_ids.shape != shape
            or mask.shape != shape or rewards.shape != shape[:2]):
        raise ValueError("Incompatible tensor shapes")
    if mask.dtype != torch.bool:
        raise ValueError("mask must be boolean")
    lengths = mask.sum(-1)
    if (lengths == 0).any():
        raise ValueError("Every response needs a valid token")

    # Reward calculations are rollout statistics, never trainable targets.
    centered = rewards.detach() - rewards.detach().mean(1, keepdim=True)
    if standardize:
        std = centered.square().mean(1, keepdim=True).sqrt()
        denominator = torch.where(std > 0, std + std_epsilon,
                                  torch.ones_like(std))
        advantage = centered / denominator
    else:
        advantage = centered
    advantage = advantage.detach().unsqueeze(-1)

    log_probs = F.log_softmax(new_logits, dim=-1)
    logp = log_probs.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
    ratio = (logp - old_logp.detach()).exp()
    clipped = ratio.clamp(1 - clip_low, 1 + clip_high)
    token_loss = -torch.minimum(ratio * advantage, clipped * advantage)

    if beta:
        if ref_logits is None or ref_logits.shape != new_logits.shape:
            raise ValueError("Matching reference logits required for KL")
        ref_log_probs = F.log_softmax(ref_logits.detach(), dim=-1)
        # Exact KL(new || reference) over vocabulary at each stored prefix.
        kl = (log_probs.exp() * (log_probs - ref_log_probs)).sum(-1)
        token_loss = token_loss + beta * kl

    token_loss = torch.where(mask, token_loss, torch.zeros_like(token_loss))
    if reduction == "response":
        return (token_loss.sum(-1) / lengths).mean()
    if reduction == "token":
        return token_loss.sum() / mask.sum()
    if reduction == "constant" and constant > 0:
        return token_loss.sum() / (lengths.numel() * constant)
    raise ValueError("Unknown reduction or invalid constant")


torch.manual_seed(7)
new = torch.randn(1, 4, 3, 5, dtype=torch.float64, requires_grad=True)
tokens = torch.tensor([[[0, 1, 2], [1, 2, 0], [2, 3, 1], [3, 1, 0]]])
mask = torch.tensor([[[True, True, False], [True, True, True],
                      [True, False, False], [True, True, False]]])
old = new.detach().log_softmax(-1).gather(
    -1, tokens.unsqueeze(-1)).squeeze(-1).clone().requires_grad_()
rewards = torch.tensor([[1., 1., 0., 0.]], requires_grad=True)
reference = torch.zeros_like(new, requires_grad=True)
loss = grouped_policy_loss(new, old, tokens, rewards, mask,
                           reference, beta=0.02)
loss.backward()
assert torch.isfinite(loss)
assert new.grad[~mask].abs().sum() == 0  # No prompt/padding gradient.
assert old.grad is None and rewards.grad is None and reference.grad is None

# Equal rewards: zero task gradient even with std_epsilon=0.
new2 = new.detach().clone().requires_grad_()
zero_task = grouped_policy_loss(new2, old, tokens,
                                torch.ones(1, 4), mask, std_epsilon=0)
zero_task.backward()
assert new2.grad.abs().sum() == 0

# The same equal rewards do not remove the separate KL gradient.
new3 = new.detach().clone().requires_grad_()
regularized = grouped_policy_loss(new3, old, tokens,
                                  torch.ones(1, 4), mask,
                                  reference, beta=0.1, std_epsilon=0)
regularized.backward()
assert new3.grad.abs().sum() > 0
print("Masking, detached targets, zero-variance and KL checks passed.")
```

The exact conditional KL above is expensive because it uses the full vocabulary. Its prefixes come from the old-policy rollout batch: this is a regularizer on those stored contexts, not an exact expectation over all trajectories of the new policy. Production implementations often use sampled estimators; specify their sampling distribution and gradient convention. Simply averaging `logp_new - logp_ref` on old-policy samples is not automatically an unbiased new-policy KL estimator.

### RLOO: why leaving out the sample matters

RLOO uses the mean reward of the *other* completions as a baseline:

$$
b_{-i}=\frac1{K-1}\sum_{j\ne i}r_j,\qquad
A_i^{\mathrm{LOO}}=r_i-b_{-i}
=\frac{K}{K-1}(r_i-\mu),\qquad K\geq2.
$$

For $[1,1,0,0]$, this gives $[2/3,2/3,-2/3,-2/3]$. Thus leave-one-out and group-mean-centered rewards have the same direction, with a factor $K/(K-1)$ before any standardization or clipping.

A small implementation, with supplied per-token action log-probabilities, makes the leave-one-out baseline and reduction explicit. It uses an illustrative fixed rollout batch; a real actor supplies these log-probabilities by teacher forcing its recorded samples.

```python
import torch

logp = torch.full((1, 4, 3), -0.7, requires_grad=True)
mask = torch.tensor([[[1, 1, 0], [1, 1, 1], [1, 0, 0], [1, 1, 0]]],
                    dtype=torch.bool)
rewards = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
k = rewards.shape[1]
assert k >= 2
baseline = (rewards.sum(1, keepdim=True) - rewards) / (k - 1)
advantage = (rewards - baseline).detach()
sequence_logp = (logp * mask).sum(-1)
loss = -(sequence_logp * advantage).mean()  # Mean over sampled responses.
loss.backward()
assert torch.allclose(advantage, torch.tensor([[2/3, 2/3, -2/3, -2/3]]))
assert logp.grad[~mask].abs().sum() == 0
assert logp.grad[0, 0, 0] < 0 and logp.grad[0, 2, 0] > 0
print("RLOO advantages:", advantage.tolist())
```

The sequence log-probability is a **sum over action tokens**. Adding a division by each response's sampled length would change this estimator's weighting.

Why call the baseline unbiased? Conditional on the prompt, independent on-policy sibling samples do not depend on sample $i$'s sampled action. Treat their baseline as fixed during differentiation. The score-function identity gives $\mathbb E[b_{-i}\nabla\log\pi(y_i\mid x)]=0$, so baseline subtraction preserves the expected REINFORCE gradient. Including the sample itself in the group mean instead scales that expected gradient by $(K-1)/K$ in this simple fixed-$K$, unclipped setting. That is not the same statement as a completely unrelated direction of bias.

Sequence REINFORCE uses $A_i\sum_t\nabla\log\pi(y_{i,t}\mid x,y_{i,<t})$. It does not divide each sequence's gradient by its variable length unless that reweighting is intended. Clipping, sample-dependent normalization, nonindependent sibling generation and stale-data reuse require separate analysis; “leave-one-out” alone does not make a whole training system unbiased. The [RLOO paper](https://arxiv.org/abs/2402.14740) studies a critic-free sequence-level REINFORCE alternative. Its empirical results are not a theorem that RLOO wins at every rollout budget.

### What DAPO and Dr. GRPO actually contribute

The [DAPO paper](https://arxiv.org/abs/2503.14476) combines asymmetric clipping, dynamic sampling, token-level loss reduction and overlong-reward handling in its reported long-reasoning recipe. Its group advantage retains reward-standard-deviation normalization. Dynamic sampling filters binary-reward groups without a mixture of successes and failures; it does not merely “sample harder problems.” All-failure groups may be too hard. Filtering changes the training distribution and costs additional generation. Its reported configuration removes the explicit KL penalty; a refreshed rollout snapshot is not an equivalent substitute for that penalty.

The [Dr. GRPO paper](https://arxiv.org/abs/2503.20783) targets response-length and question-difficulty reweighting: remove group-standard-deviation scaling and use a fixed loss denominator instead of each response's sampled length. In the code above, `standardize=False` with `reduction="constant"` illustrates those choices, not the paper's entire training system. “Unbiased” must be read relative to the analyzed objective and estimator assumptions; clipping and finite-sample baseline details still need their own qualifications.

Do not explain difficulty reweighting as “all rewards agree, so division explodes.” Those groups have zero centered reward. For a mixed binary group, $\sigma=\sqrt{\hat p(1-\hat p)}$. Scaling by $1/\sigma$ changes a prompt's effective weight relative to an unnormalized objective, including near-all-success and near-all-failure groups. For continuous rewards, z-scoring can turn tiny but noisy differences into order-one relative signals. This can amplify the *importance of noise*, without implying arbitrarily large normalized advantages for every nearly constant group.

Neither paper establishes a universal default optimizer. Compare variants at matched total generation, grading and training cost, with the same verifier and independent evaluation.

<a id="12-online-vs-offline-rl-for-alignment"></a>

### Sequence-level and importance-weight variants: GSPO and CISPO

**GSPO** uses a length-normalized sequence-likelihood ratio and sequence-level clipping:

$$
s_i(\theta)=\exp\left[\frac1{L_i}\sum_t
\left(\log\pi_\theta(y_{i,t}\mid h_{i,t})-
\log\pi_{\mathrm{old}}(y_{i,t}\mid h_{i,t})\right)\right].
$$

Here $L_i$ counts response tokens and $h_{i,t}$ is the recorded prefix. **Implement:** sum masked log-ratio differences per response, divide by its valid length, exponentiate and use that response weight in the specified clipped objective. This is a geometric mean of token ratios; its length normalization is not exact unnormalized trajectory importance sampling. **Toy:** token ratios 2 and 0.5 produce sequence weight 1, while token-level GRPO sees two very different ratios. The objective and clipping unit have changed. See [GSPO](https://arxiv.org/abs/2507.18071); compare variants under matched budgets rather than assuming universal superiority.

**CISPO**, described in [MiniMax-M1](https://arxiv.org/abs/2506.13585), clips the importance **weight**, detaches that weight, and multiplies it by advantage and current token log-probability. A simplified minimized token term is $-\operatorname{stopgrad}(\operatorname{clip}(\rho_t,l,u))A_t\log\pi_\theta(a_t\mid h_t)$, with detached $A_t$. Its weighting/reduction is part of the recipe. **Toy:** positive advantage 1, ratio 1.5 and upper weight cap 1.2 still give a nonzero log-probability gradient weighted by 1.2, whereas PPO's favorable clipped branch is flat there. Clipping weights introduces bias; it does not guarantee stable training or repair arbitrary stale data.

### Choose the method by the signal and the bottleneck

| Method | Training signal | Main practical tradeoff |
|---|---|---|
| SFT | Demonstrated target responses | Directly teaches desired outputs; demonstration coverage limits what is supervised. |
| DPO | Preferred/rejected response pairs | No online rollout loop required for a fixed dataset; stale or biased pairs can limit progress. |
| PPO | On-policy rewards and usually a learned critic | More machinery and critic training, but supports value-based credit estimates. |
| GRPO | Relative rewards from same-prompt groups | Removes critic; needs useful within-group comparisons and careful normalization. |
| RLOO | Reward minus other samples' mean | Simple sequence-level baseline; needs multiple independent sibling samples. |

DPO still commonly uses a frozen reference or precomputed reference scores. It does not guarantee “one model's memory.” PPO and GRPO collect data from a rollout snapshot, then may reuse it for several updates; after the first update the current policy is already different from the sampling policy. Importance ratios and update limits address that mismatch imperfectly, not magically.

### Outcome rewards, process rewards, and credit assignment

An outcome reward grades the final result: did the program pass its tests? A process reward grades intermediate steps: was this transformation valid? Outcome supervision is often easier to automate but offers coarse credit. A correct final answer does not establish that every reasoning step was useful; repeating its scalar advantage over tokens does not reveal causal credit.

Process labels can locate mistakes earlier, but they require reliable step definitions and grading. A superficially plausible step can receive high reward while leading to a wrong answer. Summing step rewards may also encourage extra steps unless the objective handles that incentive. Neither reward type makes hacking impossible: programs can overfit incomplete tests, answer parsers can be exploited, and a process grader can prefer convincing explanations over correct reasoning. Validate verifiers independently and use fresh hidden tasks.

### Training compute, inference compute, and distillation

Online RL spends training compute generating, grading and updating. Best-of-$N$ spends inference compute generating candidates and selecting one; the weights need not change. Both depend on a selector that can actually identify a good candidate. A pass@N oracle that knows the answer is not a deployable selection algorithm.

Rejection-sampling fine-tuning keeps successful or high-scoring generations and trains on them with SFT. Distillation trains a student on a teacher's outputs or distributions; those outputs may themselves come from search or RL. These can move some expensive search behavior into a cheaper deployed policy, but success depends on the quality and diversity retained. Filtering all failures removes useful negative evidence, and a student's imitation loss is not a guarantee that it acquired the teacher's robust capabilities. Compare final held-out quality, cost and latency, not just training loss.

### Interview follow-ups you should be able to answer

**Why did entropy collapse while reward rose?** The policy may be concentrating on a narrow rewarded pattern. Check token entropy, distinct solutions, per-slice reward, held-out success, response length, clipping fraction and KL together. Verify the reward is not exploitable before tuning exploration. Smaller updates, better task coverage, altered clipping or entropy regularization are hypotheses to test, not guaranteed cures. Maximizing diversity alone can produce diverse nonsense.

**Does GRPO need SFT first?** Not by definition. It needs a starting policy that can sample useful, gradable behavior with a nonzero learning signal under the chosen reward. If every group fails, relative binary rewards supply no task gradient. Better demonstrations, an appropriate prompt template, easier training tasks or a more informative reliable reward may help. The best initialization is an empirical choice under a compute budget.

**What would you debug before changing the optimizer?** Confirm rewards match the sampled completions; inspect prompt/response masking and EOS handling; verify old log-probabilities use the actual rollout policy and sampling convention; test zero-variance groups, length reductions and detached statistics. Track truncation, stale rollout age, gradient norm and verifier errors. An impressive optimizer name cannot repair a reward attached to the wrong response.

**How would you compare two recipes fairly?** Fix initialization, task pool, verifier, evaluation protocol and inference budget; account for extra rollouts discarded by dynamic sampling. Run multiple seeds where feasible and report uncertainty across independent tasks. Include the simple baseline. A gain per update can disappear when measured per generated token or GPU-hour.


<a id="10-the-kl-anchor-more-than-a-regularization-term"></a>

## Derive the KL-regularized optimum instead of memorizing it

**The problem.** Maximizing an imperfect reward alone encourages exploiting the scorer. A reference distribution supplies a preference for staying near a chosen starting policy. For one prompt, write

$$
J(\pi)=\sum_y\pi(y)r(y)
-\beta\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)},
\qquad\beta>0.
$$

Here $\pi_{\mathrm{ref}}$ is usually a frozen SFT policy. The second sum is $D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})$, the KL from the current policy to the reference; naming conventions such as “forward” and “reverse” vary with which distribution is called the target. We suppress conditioning on $x$ to make the algebra readable, require probabilities to sum to one, and restrict to the reference's support. Assume $Z(x)$ is finite so the reweighted distribution can be normalized.

Introduce a multiplier $\alpha$ for normalization and differentiate with respect to $\pi(y)$:

$$
r(y)-\beta\left(\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)}+1\right)+\alpha=0.
$$

Rearranging and normalizing gives

$$
\pi^*(y\mid x)=\frac{\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta}}{Z(x)},
\quad
Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta}.
$$

This says: start from the reference probabilities and multiply each by an exponentiated reward. The normalizer makes the results sum to one. Equivalently,

$$
J(\pi)=\beta\log Z(x)-\beta D_{\mathrm{KL}}(\pi\|\pi^*),
$$

so the unrestricted distributional optimum is $\pi^*$. A finite neural network with finite training does not automatically reach it.

**With numbers.** Let the reference assign two answers probability 0.5 each, with rewards 1 and 0. For $\beta=0.5$, the better answer receives $e^2/(e^2+1)\approx0.881$. For $\beta=1$, it receives about 0.731. A larger coefficient means less movement for this fixed reward scale. Multiplying all rewards and $\beta$ by the same positive factor leaves the optimum unchanged.

KL is a regularizer, **not a guarantee** against reward hacking, safety failures, or capability loss. A small average divergence can still permit an important rare failure. Monitor held-out human or verified quality and task-specific regressions in addition to reward and KL.

The sampled quantity $\log\pi_\theta(y\mid x)-\log\pi_{\mathrm{ref}}(y\mid x)$ can be negative for one response. Its expectation is the nonnegative KL only when sampled under the corresponding current policy. A stale rollout batch measures a different expectation unless the estimator accounts for that difference.

**Say it aloud.** “The KL-regularized optimum is the reference reweighted by exponential reward. Beta trades off reward and movement relative to that reward's units. It discourages drift but cannot certify alignment. I would always separate the reference anchor from the policy that collected the latest rollouts.”



<a id="5-dpo-the-elegant-collapse"></a>

## DPO: eliminate the explicit reward model by changing the parameterization

Solve the previous expression for reward:

$$
r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x).
$$

For two answers to the **same prompt**, the $\beta\log Z(x)$ terms cancel in the reward difference. Substitute into Bradley–Terry and parameterize the optimal policy with $\pi_\theta$:

$$
\mathcal L_{\mathrm{DPO}}
=-\mathbb E\log\sigma\left(\beta\left[
\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right]\right).
$$

The trainable policy now supplies an implicit reward difference. Standard offline DPO trains on fixed preference pairs without sampling a fresh completion inside each optimization step. It removes the explicit learned reward model and critic from this training loop. It does not remove the need for good preference data or independent evaluation. This parameterization is the central result of the [DPO paper](https://arxiv.org/abs/2305.18290).

**With numbers.** Suppose chosen and rejected policy log-probabilities are $-3$ and $-5$, while both reference log-probabilities are $-4$. The difference of log-ratios is $(1)-(-1)=2$. With $\beta=0.1$, the logistic input is 0.2 and loss is about 0.598. At policy equals reference, the input is zero and loss is $\log2$, even if the chosen answer was already more probable in absolute terms.

The following complete example uses a tiny token-transition model to expose the masking and gradient. A real transformer replaces its embedding lookup; the sequence likelihood calculation stays the same.

```python
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(3)
policy = nn.Embedding(6, 6)  # Each input token predicts a next-token distribution.
reference = copy.deepcopy(policy).requires_grad_(False)
# 0,1,2 are prompt tokens; 3 or 5 is the answer; 4 is EOS.
chosen = torch.tensor([[0, 1, 2, 3, 4]])
rejected = torch.tensor([[0, 1, 2, 5, 4]])
response_mask = torch.tensor([[0, 0, 0, 1, 1]], dtype=torch.bool)

def sequence_logp(model, ids, target_mask):
    logits = model(ids[:, :-1])
    logps = logits.log_softmax(-1)
    selected = logps.gather(-1, ids[:, 1:, None]).squeeze(-1)
    return (selected * target_mask[:, 1:]).sum(-1)

def dpo_loss():
    chosen_lp = sequence_logp(policy, chosen, response_mask)
    rejected_lp = sequence_logp(policy, rejected, response_mask)
    with torch.no_grad():
        ref_chosen_lp = sequence_logp(reference, chosen, response_mask)
        ref_rejected_lp = sequence_logp(reference, rejected, response_mask)
    margin = (chosen_lp - ref_chosen_lp) - (rejected_lp - ref_rejected_lp)
    return -F.logsigmoid(0.1 * margin).mean(), margin

optimizer = torch.optim.Adam(policy.parameters(), lr=0.05)
initial_loss, _ = dpo_loss()
assert abs(initial_loss.item() - math.log(2)) < 1e-6
optimizer.zero_grad()
initial_loss.backward()
optimizer.step()
new_loss, margin = dpo_loss()
assert margin.item() > 0
assert new_loss < initial_loss
assert all(p.grad is None for p in reference.parameters())
print("DPO loss:", round(initial_loss.item(), 4), "->", round(new_loss.item(), 4))
```

Use summed response log-probabilities for this standard objective. Dividing each by its response length changes the objective; it can be an intentional variant, but should not be slipped in as a harmless implementation detail. Prompt log-probabilities and padding are excluded. Include the exact reference prompt/template and a consistently handled EOS.

DPO improves a **relative margin**; it does not guarantee the chosen response's absolute probability increases. Both answers can lose probability while the rejected one loses more. Its beta appears inside a logistic loss, changing gradient scale as well as the implied reward-policy mapping. At initialization, a larger beta gives a larger margin derivative; this is compatible with the theoretical optimum moving less under a fixed external reward. Do not infer a universal training-aggressiveness rule without specifying objective, scaling, optimizer, and stopping behavior.

**Say it aloud.** “DPO substitutes the KL-optimal policy form into a pairwise preference likelihood, so the prompt normalizer cancels. The practical loss is logsigmoid of a reference-adjusted log-probability gap. It is simpler than an online actor–critic loop, but fixed-data coverage and reward shortcuts remain concerns.”



## From rollouts to a training system

<div class="posttraining-diagram">
<svg xmlns="http://www.w3.org/2000/svg" width="900" height="620" viewBox="0 0 900 620" style="max-width:100%;height:auto" role="img" aria-labelledby="pt-title pt-desc"><title id="pt-title">Online post-training data flow</title><desc id="pt-desc">Versioned tasks go to a behavior-policy sampler, trusted verifier, learner and independent evaluation. Updated policy versions return to samplers. The reference is a separate anchor.</desc><defs><marker id="pt-arrow" markerWidth="9" markerHeight="9" refX="8" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 Z" fill="#335a80"/></marker></defs><rect width="900" height="620" rx="14" fill="#f4f8fc"/><g font-family="Arial,sans-serif" fill="#172e46"><text x="450" y="35" text-anchor="middle" font-size="24" font-weight="700">Online post-training: sample, score, update, evaluate</text>
<rect x="60" y="65" width="740" height="74" rx="9" fill="white" stroke="#47779e" stroke-width="2"/><text x="430" y="93" text-anchor="middle" font-size="21" font-weight="700">Versioned tasks + isolated starting state</text><text x="430" y="119" text-anchor="middle" font-size="17">Task IDs, prompt mix, tokenizer/template and environment</text>
<rect x="60" y="167" width="740" height="74" rx="9" fill="white" stroke="#47779e" stroke-width="2"/><text x="430" y="195" text-anchor="middle" font-size="21" font-weight="700">Behavior-policy sampler + tools</text><text x="430" y="221" text-anchor="middle" font-size="17">Record actions, observations, masks and behavior log-probabilities</text>
<path d="M430,139 L430,162" fill="none" stroke="#335a80" stroke-width="2.5" marker-end="url(#pt-arrow)"/>
<rect x="60" y="269" width="740" height="74" rx="9" fill="white" stroke="#47779e" stroke-width="2"/><text x="430" y="297" text-anchor="middle" font-size="21" font-weight="700">Trusted verifier / reward workers</text><text x="430" y="323" text-anchor="middle" font-size="17">Store task scores separately from infrastructure failures</text>
<path d="M430,241 L430,264" fill="none" stroke="#335a80" stroke-width="2.5" marker-end="url(#pt-arrow)"/>
<rect x="60" y="371" width="740" height="74" rx="9" fill="white" stroke="#47779e" stroke-width="2"/><text x="430" y="399" text-anchor="middle" font-size="21" font-weight="700">Learner: current policy + specified objective</text><text x="430" y="425" text-anchor="middle" font-size="17">Detach rollout targets; optimize; publish a new weight version</text>
<path d="M430,343 L430,366" fill="none" stroke="#335a80" stroke-width="2.5" marker-end="url(#pt-arrow)"/>
<rect x="60" y="473" width="740" height="74" rx="9" fill="white" stroke="#47779e" stroke-width="2"/><text x="430" y="501" text-anchor="middle" font-size="21" font-weight="700">Independent checkpoint evaluation</text><text x="430" y="527" text-anchor="middle" font-size="17">Fresh tasks, trusted scoring, matched budgets and regressions</text>
<path d="M430,445 L430,468" fill="none" stroke="#335a80" stroke-width="2.5" marker-end="url(#pt-arrow)"/>
<path d="M800,408 L855,408 L855,204 L805,204" fill="none" stroke="#335a80" stroke-width="2.5" marker-end="url(#pt-arrow)"/><text x="875" y="308" text-anchor="middle" font-size="16" transform="rotate(-90 875 308)">sync published policy versions</text><text x="450" y="584" text-anchor="middle" font-size="17">The reference is a separate anchor; the verifier is not differentiated through.</text></g></svg>
</div>

### Three jobs with different hardware needs

The **sampler** runs generation and tool interactions. The **scorer** computes rewards and verifies outcomes. The **learner** recomputes policy probabilities, constructs the loss and backpropagates. A PPO critic adds value evaluation/training; some group-relative methods avoid a learned critic. Separating the jobs makes bottlenecks visible: idle learner GPUs can mean insufficient rollouts, not slow backpropagation.

A synchronous iteration samples with version $v$, scores those samples, performs the prescribed learner updates, then publishes version $v+1$. This is easier to reason about but may idle resources. An asynchronous system overlaps these jobs using a bounded rollout queue; it improves utilization only if the collected trajectories remain useful and the scorer/environment keeps up.

The data flow is: **versioned prompts → sampler replicas ↔ isolated tool environments → immutable rollout store → reward/verification workers → learner → versioned policy publication → sampler replicas**. A separate evaluator tests published checkpoints on held-out tasks. Add queue age, accepted rollout count and policy lag as telemetry. The diagram keeps sampling, scoring, optimization and independent evaluation separate.

### Why generation can dominate

**Prefill** processes the prompt/context and builds the KV cache. **Decode** generates new tokens sequentially, one conditional step after another. Sampling eight answers to one long prompt can reuse compatible prefix computation in an inference engine, but each answer still needs its own continuation computation and growing cache.

For a standard attention architecture, a rough unsharded KV-memory estimate is

$$
M_{\mathrm{KV}}\approx2\,L\,N\,T\,H_{\mathrm{KV}}\,d_h\,b,
$$

where $L$ is layer count, $N$ concurrent sequences, $T$ cached tokens/sequence, $H_{\mathrm{KV}}$ KV heads, $d_h$ head dimension, and $b$ bytes/element. The factor 2 covers keys and values. Sharding, shared prefixes, quantization, sliding windows and architecture-specific caches modify actual usage. Weights, activations and runtime overhead also consume memory.

Increasing concurrent sequences or context length can exhaust cache capacity. Diagnose prompt and response length distributions, prefill/decode time, cache occupancy, queue waiting and active-sequence count. Prefix caching saves compatible repeated **prefill** work; it does not remove the serial decode steps. The [vLLM prefix-caching documentation](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) discusses that distinction.

**Toy chain:** Learner waits while samplers process a few extremely long answers → length and stage traces reveal decode-heavy stragglers → use measured token-budget scheduling and a justified response budget → compare accepted rollout throughput and held-out quality. Silently clipping hard responses can create faster but different training data.

### What should be distributed or batched?

Use sampler replicas for independent prompts/continuations and tensor parallelism when an inference model needs multiple GPUs or benefits from it. Learner data parallelism processes distinct training examples; sharding parameters, gradients or optimizer states reduces per-device memory at communication cost. The best allocation depends on model size, sequence lengths, interconnect and relative sampling/scoring/learning rates.

Batch inference requests dynamically when supported. Bucket training sequences by length to reduce padding, or pack sequences with attention boundaries and masks that prevent unintended cross-example conditioning. Balance by **tokens**, not just example count: one 20,000-token agent trajectory can cost far more than ten short answers.

Group-based algorithms require preserving which completions came from the same prompt. Moving examples between minibatches must not silently change the reward-normalization group. Loss normalization also matters: averaging per sequence and averaging across all action tokens weight long responses differently. State the chosen objective instead of treating all reductions as interchangeable. [DeepSeekMath](https://arxiv.org/abs/2402.03300) introduces GRPO's group-relative approach; current [TRL GRPO documentation](https://huggingface.co/docs/trl/grpo_trainer) exposes multiple implementation variants, so pin the version and configuration.

## Asynchrony: stale samples are not fixed by a magic ratio

For a sampled action at recorded history $h_t$, define the behavior distribution $\mu$ and current policy $\pi_\theta$. A token-level importance ratio is

$$
r_t(\theta)=\frac{\pi_\theta(a_t\mid h_t)}{\mu(a_t\mid h_t)}
=\exp\bigl(\log\pi_\theta(a_t\mid h_t)-\log\mu(a_t\mid h_t)\bigr).
$$

If a sampled token had probability 0.1 and now has probability 0.2, its ratio is 2. It is **not** the current-versus-reference ratio. PPO uses a clipped surrogate with advantages; clipping trades away unrestricted reweighting and is not a guarantee that old trajectories become fresh. Sequence-level distribution shift and unseen actions remain issues. See the [original PPO paper](https://arxiv.org/abs/1707.06347).

A single rollout generated several updates ago may have very different action probabilities now. Track policy-version lag, wall-clock age, ratio distributions, effective sample size where meaningful, clip fraction, KL metrics and held-out outcomes. Bound queue depth or accepted lag; resample data outside the algorithm's supported regime. Off-policy correction needs support and manageable variance. A token ratio alone does not repair arbitrary old state distributions, missing rewards or a different environment.

**Sampling convention matters.** Temperature rescales logits; top-k/top-p truncate and renormalize support. The distribution that actually samples tokens may differ from the raw temperature-1 model. If $\mu$ means actual behavior, its stored denominator must reflect that distribution, and the numerator must follow the objective's defined target convention. Top-p sampling can remove actions needed by the target distribution, violating support requirements for exact importance correction. Some practical trainers intentionally use surrogate conventions rather than exact full correction. Record them explicitly; do not mix inference-engine “logprob” fields with learner probabilities without checking what each represents.

Publish weight versions atomically and acknowledge when sampler replicas switch. Prefer one well-defined policy snapshot per rollout; if the system permits changing weights mid-trajectory, record the actual behavior version/probabilities per action and use an algorithm designed for that setting. A version label alone cannot reconstruct probabilities if decoding settings or tokenization were different.

**Toy chain:** Training becomes unstable after queue depth increases → lag and importance ratios rise while rewards stay similar → cap stale queue residence and synchronize sampling more frequently → verify ratio/clip metrics and independent quality recover. A nicer ratio histogram alone does not prove useful learning.

## Reward failures, endings and recovery

### “The verifier crashed. Is that reward zero?”

Not automatically. A wrong answer receiving reward zero is an observed task outcome. A scorer timeout is missing evidence. Store `scorer_error`, preserve the rollout and retry scoring under a bounded, versioned policy. If a task's contract explicitly penalizes a genuine response deadline miss, that is a separate defined outcome. Do not punish a model because an internal reward-service node died.

**Toy chain:** A reward worker runs out of memory on long outputs → zeros correlate with scorer OOM events → repair scorer capacity and re-score saved outputs → verify completion and reward distributions by length before resuming updates. If bad zeros already influenced training, corrected future scores do not erase those past gradients; resume from an appropriate checkpoint or assess the impact explicitly.

### “Does every stopped rollout represent a terminal state?”

No. Store distinct reasons: task complete, explicit failure, sampled EOS, token/tool/time budget exhausted, cancellation and infrastructure error. EOS is a generation event; whether it means successful task completion depends on the task. A truncated answer is not automatically a valid negative example or a successful episode.

In value-based advantage estimation, a TD residual has the form

$$
\delta_t=r_t+\gamma b_tV(s_{t+1})-V(s_t).
$$

Here $b_t=0$ at a true terminal boundary; a collection truncation may use $b_t=1$ and bootstrap from a valid final observation, under the chosen continuing-task formulation. If exhausting the budget is itself terminal under the task definition, there is no continuation to invent. Group-reward methods without a critic do not acquire a value bootstrap by renaming truncation. The [GAE paper](https://arxiv.org/abs/1506.02438) explains value-based advantage estimation. Declare truncation treatment, and monitor budget exhaustion separately to detect reward/length artifacts.

### “What must a checkpoint contain?”

Save policy and critic states where applicable, optimizer states, scheduler and step counters, mixed-precision scaler where used, RNG states, data-sampler position, tokenizer/template versions, reward/reference versions, and the complete training configuration. A model-weight export supports inference, not necessarily faithful training continuation.

Also checkpoint the boundary with the outside system: published sampler version, queue/in-flight rollout identities, accepted result IDs and outstanding tool operations. Decide whether recovery drains, validates or discards partially collected trajectories. Restore RNG and sample identities to avoid unintentional duplicate trials, but do not promise bitwise replay across changed distributed kernels, world sizes or remote services.

Run generated code and mutable tool tasks in appropriately isolated environments. Clean local snapshots do not roll back external writes. Use scoped test services, idempotency keys and reconciliation for ambiguous operations. Fencing at result storage prevents stale result acceptance; a broker rejecting new stale calls cannot stop an already-forwarded remote write from finishing. Downstream fencing or explicit in-flight reconciliation is needed where that matters.

**Toy chain:** Worker crashes after a test booking succeeds but before acknowledgment → query/reconcile the operation or retry its stable idempotency key → record one logical outcome and reset the test environment safely → fault-inject the same crash boundary to verify no duplicate booking and no stale result acceptance.

<a id="13-evaluation-how-do-you-know-it-worked"></a>

## Evaluation: did post-training improve the behavior users receive?

Keep held-out prompts and trustworthy verifiers separate from reward-development data. Compare checkpoints on the same tasks, with the same context, tools, time/token budgets and decoding configuration, unless a deliberate budget change is being evaluated. Report task success, important safety constraints, invalid outputs, tool side effects, latency and total sampling/selection cost. Inspect task/language/difficulty slices and uncertainty using the task as the cluster when multiple attempts share it.

**Pass@1** measures one-sample success under the stated protocol. **Pass@k** measures at least one correct among $k$ samples, not whether a deployed selector finds it. For $n$ sampled candidates with $c$ correct and $n\geq k$, the standard per-task estimator is

$$
\widehat{\operatorname{pass@k}}=1-\frac{\binom{n-c}{k}}{\binom nk},
$$

taking the numerator as zero when fewer than $k$ candidates are incorrect. The [HumanEval paper](https://arxiv.org/abs/2107.03374) introduces this estimator. State the sampling assumptions and average per-task estimates under the intended task weighting.

With independent attempts of success probability 0.6, three attempts give an idealized at-least-one-success probability $1-0.4^3=93.6\%$. A product making one attempt still offers 60%, not 93.6%. A three-attempt product needs its actual selector, verifier failures and total budget evaluated. Repeated tasks may share failures, so the constant-independent-$p$ calculation is illustrative, not a universal prediction.

**Toy chain:** Training reward rises while held-out pass@1 is flat and outputs become longer → audit reward components, masks and independent verifiers for verbosity shortcuts or grading defects → repair the measured cause on development data → compare fresh held-out, budget-matched runs. Higher reward is evidence about the scoring system; general capability improvement requires independent evidence.


## Data, reward audits and experiment design

### Build the supervision for the decision you want

Start with a task mixture and evaluation contract, then create the necessary demonstrations, preference comparisons or verifiable problems. Separate train, reward-development and final evaluation by the relevant source unit: underlying math template, original question, repository, document or time period. Different wording does not guarantee independence. Keep provenance, permitted use, reference versions, duplicate clusters and collection dates so a bad label can be corrected without losing experiment history.

**Preference data:** collect comparisons to the same prompt with relevant context; blind model identity, randomize presentation and allow ties/ambiguity when real. Review disagreements by criterion. A preference for a confidently wrong answer teaches the scorer exactly that mistake. Use appropriately qualified reviewers, calibrate any model judge against independent labels and inspect length/style shortcuts. A larger judge is not an oracle.

**Verifiable data:** test the verifier against known good answers, subtly wrong answers, valid alternatives and malformed or adversarial outputs. Code benchmarks need trustworthy tests and task environments, not merely many repositories. Math problems need correct references and clearly defined answer types. Audit both successful and failed model outputs; reviewing only disagreements misses shared errors.

**Toy chain:** all positive examples are long and all negative ones short → a reward model learns length as a shortcut → use matched-length comparisons and correctness counterexamples → check that held-out preference quality improves without rewarding irrelevant verbosity. Removing all long examples would instead damage coverage; the fix targets the confound.

### Curriculum, zero-signal groups and mixed rewards

With a binary success probability $p$ and $K$ independent samples, the probability a prompt gives a mixed success/failure group is

$$
P(\text{mixed})=1-p^K-(1-p)^K.
$$

At $p=0.5,K=4$, it is 87.5%; at $p=0.01,K=4$, it is about 3.94%. Extremely easy or hard tasks may generate little group-relative task signal. Dynamic sampling can focus useful comparisons, but changes the prompt distribution and can waste many generations. Better SFT initialization, task difficulty, reliable partial feedback or exploration are alternatives to test. Keep genuinely difficult evaluation tasks; a curriculum is not permission to remove failures from reporting.

When mixing math, code, dialogue and tool tasks, raw reward magnitudes are not automatically comparable. A code score in $[0,100]$ can dominate a math score in $[0,1]$ before normalization. Track task sampling weights, component reward scales, advantage distributions and gradient norms. Group normalization changes some scaling but does not automatically produce the intended cross-task tradeoff. Keep safety and authorization requirements as explicit checks rather than hiding them in one score.

**Toy chain:** in a mean-centered-only recipe without reward-standard-deviation normalization, a reward version multiplies all math rewards by 100 while keeping KL fixed → the task-gradient scale changes relative to KL → inspect component scales and rescale deliberately → compare reward, KL, capability retention and independent quality. In standardized same-prompt GRPO, common positive reward scaling largely cancels between numerator and standard deviation, apart from stabilization effects; do not predict the same gradient change there. There is no universally correct beta independent of reward units, token/sequence reduction and optimizer.

### A fair experiment measures more than “score after 100 steps”

State the hypothesis before choosing a method: “group-standard-deviation normalization hurts this mixture,” or “our bottleneck is rollout decode.” Fix initialization, data pool, verifier, task budgets and evaluation. Change one factor when feasible; report multiple seeds or uncertainty where affordable. Count **generated tokens, discarded rollouts, verifier cost, learner time and total wall time**, not just accepted updates. Dynamic sampling that discards 70% of generations has paid for those generations.

Evaluate at matched **training and inference budgets**. A policy answering once should not be compared to a baseline given an oracle best-of-64 unless that is the explicit product comparison. Pair tasks across checkpoints and cluster repeated samples by task. For binary paired outcomes, McNemar's test can assess equal pass probabilities, while paired confidence intervals estimate the effect size. Neither substitutes for critical-slice analysis or an agreed practical improvement threshold.

Track capability retention, instruction following, factuality/grounding, appropriate refusal, unnecessary refusal, multilingual behavior and resource cost where relevant. A policy that refuses everything can look safe on harmful-only prompts; include benign requests near the boundary. “Alignment tax” means a measured capability/utility cost from some behavioral change; it is not a necessary fixed loss from every post-training method.

**A release decision:** require a meaningful verified gain or justified cost reduction, no unacceptable critical regression, complete measurements and suitable uncertainty. Use independent human/executable evidence and staged rollout where applicable. Reward-model score alone is a development metric, not a release certificate.

<a id="6-the-alphabet-soup-of-preference-methods"></a>

## Other preference and alignment methods: know what changes

The core interview skill is deriving SFT, DPO and policy-gradient/group methods. For additional names, describe the signal and the changed assumption rather than memorizing a claim that one recipe is always best.

| Method | One-line mechanism | What you should question |
|---|---|---|
| **IPO** | Uses an identity-based preference formulation with a finite target for a reference-adjusted preference gap. | Which gap, loss and regularization assumptions are being optimized? It is not simply DPO with probabilities clipped. [Paper](https://arxiv.org/abs/2310.12036). |
| **KTO** | Learns from individual desirable/undesirable labels rather than requiring a chosen/rejected pair for each prompt. | Label balance, utility/baseline choices and coverage still matter. Unpaired labels do not remove feedback bias. [Paper](https://arxiv.org/abs/2402.01306). |
| **ORPO** | Combines an SFT term with an odds-ratio preference penalty, without a separate reference model in its objective. | It is a particular combined loss, not a promise that every training recipe can omit its demonstrations or anchor. [Paper](https://arxiv.org/abs/2403.07691). |
| **SimPO** | Uses length-averaged response log-probability as a reference-free reward with a target preference margin. | Length normalization is an intentional objective change; it is not a neutral replacement inside standard DPO. [Paper](https://arxiv.org/abs/2405.14734). |
| **Iterative / online DPO** | Collect new responses/preferences from updated policies, then run further preference optimization. | Pair collection and judge changes cost compute and can amplify mistakes. The inner DPO loss need not become an on-policy policy-gradient loss. |
| **Step-level preference learning** | Compare good/bad next steps under a shared reasoning prefix. | Arbitrarily splitting entire solutions at newlines does not create valid matched step preferences. |
| **Self-rewarding / self-play approaches** | Use model-generated feedback or comparisons involving policy-generated samples to iterate training. | Self-consistency is not correctness. Shared blind spots can compound without external checks. |
| **Preference-game approaches** | Model pairwise competition or population preferences more directly than one global scalar utility. | Nontransitive preferences, opponent distribution and equilibrium objectives differ from ordinary reward maximization. |

<a id="8-constitutional-ai-and-rlaif"></a>

**Constitutional AI and RLAIF:** AI feedback can be guided by written principles instead of relying entirely on human labels. Constitutional AI's published recipe includes critique/revision data for supervised learning and AI-generated preferences for reinforcement learning; it is not merely “turn every rewrite into an unquestionable winner.” RLAIF names the AI-feedback source and can appear in different optimization pipelines. Principles and judges still need validation, and a model producing the critique is not proof that the critique is correct. See the [original Constitutional AI paper](https://arxiv.org/abs/2212.08073).

**Adapter-based tuning:** LoRA trains low-rank parameter updates rather than all backbone weights, reducing trainable state. It does not remove rollout KV memory, sequence-length cost or optimizer/reward-design problems. If the frozen reference includes an SFT adapter, disabling the adapter usually gives the base model, not that SFT reference. Preserve the intended reference parameters and test its log-probabilities. Parameter-efficient training and the learning objective are separate choices.

<a id="9-failure-modes-and-how-to-detect-them"></a>

## Debug the cause before changing the algorithm

Read metrics together. Token entropy measures uncertainty in next-token distributions, not the number of correct strategies. KL depends on direction, sampling distribution, units and reduction. Clip fraction depends on the chosen clipping diagnostic. There is no universal healthy KL of “under 10” or failure threshold of “over 30” across all tasks, lengths and estimators.

| Symptom | First hypotheses and discriminating checks | Intervention and verification |
|---|---|---|
| Reward rises, independent quality falls | Reward hacking, weak tests, label shortcuts or overoptimization; inspect paired raw outputs and reward components. | Repair/validate the scorer, constrain optimization if warranted, then rerun fresh held-out evaluation. A second correlated reward model is not sufficient proof. |
| Reward is zero for every rollout | Tasks too hard, wrong answer parser, shifted response boundary or scorer outage. Inspect a known-good fixture end to end. | Fix plumbing first; otherwise change curriculum/initialization/reward informativeness and monitor signal coverage. |
| All group advantages are zero | Every sibling has the same reward, or rewards were accidentally copied. Inspect raw answer/reward alignment and group IDs. | Correct grouping or obtain useful comparisons; a different learning rate cannot create missing task signal. KL may still update the policy. |
| KL/ratios jump immediately | Wrong old/reference mapping, tokenizer or sampling convention mismatch, stale data or overly large update. | Compare log-probabilities on a fixed batch before an update; isolate configuration drift, then adjust lag/LR/epochs/regularization as indicated. |
| Loss becomes NaN | Zero denominators, empty action masks, invalid logits, overflow in exponentiated ratios or numerical precision issues. | Assert finite tensors, inspect reductions, use stable log-softmax/logsigmoid and appropriate precision, then replay the failing minibatch. Arbitrary ratio clamps change the objective. |
| Entropy/diversity collapses | Genuine concentration on better solutions, or premature shortcut/mode collapse. Check independent success and distinct valid strategies. | Validate the cause before changing exploration, clipping, KL or entropy terms; more random text is not a quality fix. |
| Answers grow without quality gains | Reward/style bias, verbosity or loss-length weighting, truncation artifacts. Plot success and reward components by length. | Audit the scorer and reduction; test justified budget/shaping changes at matched evaluation budgets. |
| Correct answers are consistently shortened or unfinished | Length penalty is too strong or truncation is treated incorrectly. Inspect stop reasons, reward gates and budget curves. | Repair the incentive/ending treatment; rerun difficult tasks and check useful completion, not only shorter latency. |
| Learner GPUs idle | Sampler, sandbox or verifier is the bottleneck, not necessarily training kernels. Time each queue and stage. | Reallocate resources/batch compatible work with backpressure; check accepted useful rollouts per GPU-hour. |
| GPU out-of-memory | Sampler KV cache versus learner activations/parameters/optimizer have different causes. Inspect which process and memory term peaks. | For sampling reduce cache pressure/concurrency or shard; for learning consider microbatching, activation checkpointing or state sharding. Verify equal effective objective/budget. |
| Results depend on run order | Leaked task state, changing references or stale/corrupted caches. Compare fresh isolated runs and version manifests. | Reset environment/state scope, correct keys and regrade affected data; quantify whether training already consumed bad signals. |

**A real debugging story** should identify the decision affected, the evidence that separated hypotheses, the root cause, the repair and the verification. Do not present one of these toy examples as your own experience.

<a id="15-the-12-most-asked-alignment-interview-questions"></a>

## Interview rehearsal: answer, then handle the follow-up

These are short answers to practice after understanding the worked sections. When interrupted, connect the question to the appropriate tensor, equation or system invariant.

### Screening questions and the first technical follow-up

**1. What is a rollout?** One sampled task attempt with actions, observations and an ending reason; in text-only RL it may be one completion, while an agent rollout can include tool turns. Store behavior probabilities, masks, versions and reward metadata. **Follow-up:** a rollout is data collection, not a gradient step.

**2. How do you design a math reward?** Declare answer type, canonicalization, precision, units and validity. Start with trusted correctness feedback; test equivalent and malformed answers. **Follow-up:** $2/3$ and $4/6$ are equal numerically, but a correct final number does not verify a proof.

**3. How do you design a coding reward?** Declare interface, tests, constraints and resource budgets; grade in isolation through a trusted channel. Track pass fraction diagnostically but distinguish it from all-tests success. **Follow-up:** infrastructure errors do not automatically become wrong-code rewards.

**4. Is a rollout the chain of thought?** No. It is the recorded interaction; it can include internal/generated reasoning where available, tool actions, observations and an answer. Training on a rationale does not establish that it faithfully explains the model's internal causal process.

**5. What is the difference between reward and advantage?** Reward is feedback; advantage compares return with a baseline. A successful sample can have zero or negative advantage relative to a high baseline. **Follow-up:** group baselines are prompt-relative; they are not labels of absolute correctness.

**6. Why can you train with a non-differentiable verifier?** The score-function gradient differentiates policy log-probabilities, weighted by detached feedback. We do not backpropagate through unit tests or sampled token IDs. **Follow-up:** describe the sign of the update in the tiny four-answer example.

### Objectives, gradients and coding details

**7. Derive DPO in one minute.** Solve the KL-regularized reward optimum, rearrange reward as a reference-adjusted log-probability plus a prompt constant, and substitute into Bradley–Terry. The shared prompt constant cancels. **Follow-up:** name the assumptions and explain why it does not guarantee perfect learning from finite biased pairs.

**8. Why are old and reference different?** Old supplies the behavior probability for the rollout's likelihood ratio. Reference supplies an anchor or comparison term. **Follow-up:** refreshing old after each batch does not impose fixed-reference KL regularization.

**9. Does PPO enforce a maximum 20% probability change?** No. It flattens parts of the sampled surrogate in the favorable direction. The negative-advantage case and shared parameters matter. **Follow-up:** calculate the surrogate for ratio 1.5 with advantages +1 and −1.

**10. Can you use an entire answer's reward for each token?** Yes as one policy-gradient estimator, but it gives coarse credit and does not prove every token caused success. **Follow-up:** compare sequence-summed gradients with response-normalized loss; the weighting changes.

**11. Why a critic in PPO, and why not in GRPO?** PPO commonly learns state values to reduce variance and construct GAE. GRPO uses same-prompt samples for a relative baseline. **Follow-up:** a critic costs training; groups cost additional generations and need informative comparisons.

**12. What happens when every GRPO reward is 1?** Centered task advantages are zero; this batch provides no group-relative task gradient. A separate KL/entropy term can still act. **Follow-up:** do not confuse zero variance with exploding advantages.

**13. Why does dividing by group standard deviation matter?** It changes prompt weighting and can elevate tiny noisy differences. **Follow-up:** state population versus sample standard deviation and contrast it with reward-centering alone.

**14. Where do you detach?** Old/behavior probabilities, fixed reference targets and sampled advantages/returns do not receive actor gradients. Current policy probabilities do. Critic training has its own target convention. **Follow-up:** use a gradient assertion to catch accidental reference or padded-token gradients.

**15. How do you handle a time limit?** Distinguish true terminal task-budget failure from collection truncation in a continuing task. Only the latter has a meaningful value bootstrap. **Follow-up:** use the final pre-reset observation and stop the GAE trace before the next episode.

**16. What does beta do?** In a reward-minus-beta-KL objective, it scales the cost of movement relative to reward units. In DPO it also enters the logistic loss and affects gradients. **Follow-up:** avoid importing one universal learning-rate intuition between objectives or reward scales.

**17. Can DPO lower the chosen answer's probability?** Yes; it can improve the reference-adjusted chosen/rejected gap while both absolute probabilities fall. **Follow-up:** consider adding or mixing an appropriate likelihood objective only if that serves the intended behavior, and evaluate it.

**18. Does an average log-ratio equal KL?** Only under the correct sampling distribution and estimator convention. One sampled log-ratio can be negative; the full KL is nonnegative. **Follow-up:** old-policy contexts/samples and current-policy expectations are different.

### Research judgment and system design

**19. What if RLVR reward rises but code generalization does not?** Check weak or leaked tests, reward tampering, sample selection and train/eval overlap before optimizer tweaks. **Follow-up:** use new problem families, trusted graders and budget-matched independent evaluation.

**20. Is process reward always better?** No. It can provide earlier feedback but introduces step-label cost, aggregation incentives and grader errors. **Follow-up:** distinguish faithful reasoning, locally valid steps and globally useful plans.

**21. How many rollouts per prompt?** Choose based on success probability, useful comparison rate, sample diversity and total cost. More samples can improve relative estimates but reduce prompt coverage under a fixed budget. **Follow-up:** count discarded generations and run a budget-matched ablation rather than naming one universal $K$.

**22. Can a small model learn from a stronger one?** Distillation or rejection-sampling SFT can transfer useful outputs/distributions, but the student may inherit errors and lose diversity. **Follow-up:** independent student task performance and serving cost matter more than imitation loss.

**23. How do you choose DPO versus RL?** Start from available signals, sampling/verification costs, initial model success and environment interaction needs. Fixed preference data favors simpler offline baselines; verifiable interactive tasks can favor online exploration. **Follow-up:** compare under the same budget; neither is inherently superior on every task.

**24. What do you do if the judge is unreliable?** Audit against independent labels/outcomes, inspect ambiguity and slices, and improve the task/rubric before optimizing it harder. **Follow-up:** cheap-judge routing is an evaluated risk–coverage policy, not “95% agreement means replace 95%.”

**25. How do you prevent catastrophic forgetting?** Measure broad capability retention; consider representative data mixtures, suitable regularization or training limits. **Follow-up:** KL discourages drift but cannot guarantee preservation of every rare capability.

**26. What causes rollout staleness?** The learner advances while samplers or queues still produce/use older trajectories. Track actual behavior versions and probabilities. **Follow-up:** ratios and clipping do not restore missing support or arbitrary off-policy state coverage.

**27. What should survive a crash?** Training state plus data position, versions, rollout identities and outstanding tool operations. **Follow-up:** model weights alone are not a faithful training checkpoint, and local sandbox reset does not undo external writes.

**28. What ablation would you run first?** State a concrete hypothesis from the symptoms—masking, reward reliability, group normalization, stale lag or bottleneck—and isolate it against a simple baseline. **Follow-up:** report effect uncertainty, compute and negative findings as well as the best run.

<a id="16-recommended-drill-plan"></a>

## Practice plan: turn recognition into delivery

**Pass 1 — explain.** Close the page and define rollout, reward, return, advantage, old policy and reference policy. Use the same budget-calculator or $3x+2=11$ example throughout. If you cannot explain the action mask without saying “just mask it,” revisit the rollout fixture.

**Pass 2 — derive and code.** Reproduce response-only log-probabilities; derive the DPO cancellation; calculate PPO's three clipping examples; derive $[1,1,-1,-1]$ from binary group rewards. Implement the math verifier and list three attacks it rejects. Run the coding example and explain why the hardcoded candidate receives 0 despite passing some tests.

**Pass 3 — diagnose.** Have a partner choose a symptom from the debugging table. Give two competing causes, one discriminating measurement and the invariant your fix must preserve. “Tune beta” is not enough unless the evidence implicates the reward/KL balance.

**A 45-minute mock:** 5 minutes defining post-training and a rollout; 10 designing math/code rewards; 10 deriving DPO or policy gradients; 10 coding masking/group advantages; 10 debugging and defending an experiment. Ask the interviewer to change one constraint: the verifier is noisy, every group fails, tool calls mutate state, rollout data are stale or the compute budget is halved.

### Final memory card

- **Rollout:** one recorded sampled interaction, with behavior version and action masks.
- **Reward design:** spec → verify → score → attack → audit.
- **Gradient:** current log-probability times a detached better-than-baseline signal.
- **PPO:** compare to old; clip incentives; do not claim a hard probability bound.
- **GRPO:** compare siblings; handle zero signal and state normalization/reduction choices.
- **DPO:** reference-adjusted preference gap; same-prompt constants cancel.
- **Evaluation:** independent tasks, trustworthy scoring, uncertainty and matched budgets.
- **Systems:** separate sampling, scoring and learning; preserve identities, versions and recovery semantics.

The most convincing answer connects a tensor or equation to a concrete outcome and a test. Practicing that connection is more valuable than memorizing a longer list of optimizer names.


<a id="17-further-reading"></a>

## Primary references and implementation reading

The explanations and toy exercises are self-contained. These sources support the method definitions; implementation documentation can change, so pin the version of any trainer you actually use.

- [InstructGPT](https://arxiv.org/abs/2203.02155): demonstrations, preference reward modeling and policy optimization.
- [PPO](https://arxiv.org/abs/1707.06347), [GAE](https://arxiv.org/abs/1506.02438), and [DPO](https://arxiv.org/abs/2305.18290): core objectives and derivations.
- [DeepSeekMath](https://arxiv.org/abs/2402.03300), [DeepSeek-R1](https://arxiv.org/abs/2501.12948), and [RLOO](https://arxiv.org/abs/2402.14740): published reasoning and critic-free/group training recipes.
- [DAPO](https://arxiv.org/abs/2503.14476) and [Dr. GRPO](https://arxiv.org/abs/2503.20783): particular clipping, sampling and normalization changes.
- [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050), [HumanEval](https://arxiv.org/abs/2107.03374), and [reward tampering](https://www.anthropic.com/research/reward-tampering): scoring and evaluation concerns.
- [TRL GRPO documentation](https://huggingface.co/docs/trl/grpo_trainer), [vLLM prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/), and [time-limit handling](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/): implementation details to verify against the selected runtime.
