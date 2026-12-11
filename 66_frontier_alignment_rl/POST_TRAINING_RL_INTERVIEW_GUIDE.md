# LLM Post-Training RL: Interview Study Guide

## How to use this guide

If you remember one idea, make it this one. Every LLM RL algorithm is the same loop: sample answers, score them, and push up the log-probability of good answers in proportion to how much better than expected they were. The algorithms differ only in how they compute "better than expected" (the advantage) and in how they stop the update from going too far (KL, clipping).

The guide is built from Cameron Wolfe's [Reinforcement Learning for LLMs: The Complete Guide](https://cameronrwolfe.substack.com/p/llm-rl) (Aug 2026). Each section gives the standard answer first, then the modern variant. Every section ends with **Say it out loud** lines you can practice saying.

Study order:

1. Read sections 2 to 5 once (the basics). Don't memorize them yet.
2. Learn the algorithm family tree: REINFORCE → RLOO → PPO → GRPO → GRPO fixes.
3. Type out the code in section 10 from memory twice.
4. Drill the rapid-fire Q&A in section 11 out loud.
5. The night before, read only the cheat sheet in section 12.

### The 60-second story (your opening answer)

> RL post-training treats the LLM as a policy. The prompt is the starting state, each token is an action, and the full completion is a trajectory. We sample completions, score them with a reward (a learned reward model in RLHF, or a verifier like a unit test in RLVR), and then use a policy gradient to raise the probability of above-average completions. The core gradient is the log-prob gradient times an advantage. REINFORCE uses the raw reward minus a simple baseline. RLOO uses a leave-one-out average of the other samples as the baseline. PPO adds a learned critic, GAE and a clipped importance ratio so updates stay in a trust region. GRPO drops the critic and uses group-normalized rewards as the advantage. That is why it became the default for reasoning RL. Newer work fixes GRPO's biases (Dr. GRPO, DAPO), moves the ratio to the sequence level (GSPO), and corrects trainer/inference mismatch (TIS). A KL penalty to a reference model keeps the policy from drifting and reward hacking.

## RL vocabulary mapped to LLMs

The LLM is the policy, the prompt is the first state, and each generated token is an action. The state transition is deterministic: you just append the token.

| RL term | Plain meaning | In LLM training |
| --- | --- | --- |
| Policy π_θ | The agent's "brain" that outputs a probability over actions | The LLM being trained |
| Initial state s_0 | Where an episode starts | The prompt |
| State s_t | What the agent sees now | Prompt + tokens generated so far |
| Action a_t | One choice | One token (MDP view) or the whole completion (bandit view) |
| Transition $P(s_{t+1} \mid s_t, a_t)$ | How the world changes after an action | Deterministic: append the token |
| Reward $r_t$ | Score for a step or outcome | Reward model score (RLHF) or verifier pass/fail (RLVR) |
| Trajectory τ | The full episode | The prompt + full completion |
| Return $R(\tau)$ or $G_t$ | Sum of rewards (optionally discounted by $\gamma$) | Usually just the final reward, $\gamma = 1$ |
| Value V(s) | Expected return from state s | Predicted by a critic, per token |
| Q(s, a) | Expected return after taking a in s | Estimated by the sampled return G_t |
| Advantage A(s, a) = Q − V | How much better this action was than usual | The number that scales each update |

### MDP vs bandit

- **MDP (token-level):** each token is an action. It is natural for PPO, which uses a per-token critic.
- **Bandit (completion-level):** the whole response is one action with one reward. It is natural for REINFORCE and RLOO. People write the prompt as x and the response as y.
- Both are valid, because you can compute the log-prob of a token and of a full completion (the sum of token log-probs).

### Discounting

The discount γ ∈ \[0, 1\] shrinks future rewards. LLM post-training usually uses a finite length with γ = 1, because the reward comes at the end. Two exceptions: the KL penalty is often given per token, and GAE uses γ and λ.

### Say it out loud

- "For an LLM, the environment is trivial: the next state is just the old state plus the token. All the difficulty is in the reward and in credit assignment."
- "The advantage answers one question: was this action better or worse than what the policy usually does from here?"

## The RL objective and the policy gradient

The goal is to maximize expected return. Its gradient is "log-prob gradient times a score", and everything else in this guide is a way to pick a better, lower-variance score.

### The objective

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[ R(\tau) \right] \approx \frac{1}{N}\sum_{i=1}^{N} R(\tau_i)
$$

You can't sum over every possible completion, so you take a Monte Carlo estimate: sample N rollouts and average their rewards.

### Deriving the policy gradient (whiteboard version)

You need two facts:

1. **Log-derivative trick:** ∇p(x) = p(x) · ∇log p(x).
2. **Trajectory probability:** $P(\tau) = d_0(s_0)\prod_t \pi_\theta(a_t \mid s_t)\, P(s_{t+1} \mid s_t, a_t)$. Taking the log turns the product into a sum. The $d_0$ and $P$ terms do not depend on $\theta$, so their gradient is zero.

$$
\nabla_\theta J = \nabla_\theta \int P_\theta(\tau) R(\tau)\,d\tau = \int P_\theta(\tau)\,\nabla_\theta \log P_\theta(\tau)\,R(\tau)\,d\tau = \mathbb{E}_{\tau}\Big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, R(\tau)\Big]
$$

That result is the **Vanilla Policy Gradient (VPG)**.

### The general form

$$
\nabla_\theta J = \mathbb{E}\Big[\sum_t \Psi_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)\Big]
$$

- ∇log π is the direction that makes the action more likely.
- Ψ_t is the scale and sign. If Ψ > 0, the action becomes more likely. If Ψ < 0, it becomes less likely. If Ψ ≈ 0, almost nothing changes.

| Choice of Ψ_t | Name | Why |
| --- | --- | --- |
| R(τ) | Vanilla PG | Simplest, highest variance |
| Sum of rewards after t | Reward-to-go | An action can't cause rewards that came before it |
| R − b(s_t) | Baselined PG | Lower variance, still unbiased if b doesn't depend on the action |
| $A(s_t, a_t) = Q - V$ | Advantage PG | Best credit signal; used by almost every modern algorithm |

### Why a baseline doesn't add bias

$\mathbb{E}\big[\nabla\log\pi(a \mid s)\, b(s)\big] = b(s)\,\nabla\textstyle\sum_a \pi(a \mid s) = b(s)\,\nabla 1 = 0$. So subtracting any action-independent $b$ leaves the expected gradient unchanged and only lowers its variance.

### Loss, not gradient

In code you never write the gradient directly. You write a loss whose negative gradient is the policy gradient, loss = −(seq_logprob × advantage).mean(), and let autograd do the rest. PPO and GRPO are defined as losses (surrogate objectives) for the same reason.

### Two problems VPG leaves open

1. **High variance** from a few noisy rollouts. Baselines, critics and group normalization fix this.
2. **No limit on step size,** so one bad update can wreck the policy. Trust regions, clipping and KL fix this.

### Say it out loud

- "The policy gradient is the expected log-prob gradient weighted by advantage. I get it from the log-derivative trick, and the environment terms drop out because they don't depend on θ."
- "A baseline is free variance reduction, because the expected score function is zero."

## Rewards: RLHF vs RLVR, outcome vs process

The reward comes from a learned preference model (RLHF) or from a deterministic checker (RLVR). RLVR scales better because a checker is much harder to hack.

|  | RLHF | RLVR |
| --- | --- | --- |
| Reward source | Reward model trained on (prompt, chosen, rejected) pairs | Rule or verifier: exact or symbolic match for math, unit tests for code |
| Reward model architecture | LLM + scalar regression head, one score per completion | No model, just a function |
| Main risk | Reward hacking: the policy exploits RM blind spots | Narrow domain: needs a checkable answer |
| Typical use | Helpfulness, style, safety | Reasoning models, math, code, agents |

DeepSeek-R1-Zero skipped neural reward models on purpose. The team found them prone to reward hacking at scale, and retraining them added cost and complexity.

### Outcome vs process rewards

- **Outcome reward:** one score for the whole answer. It is the most common choice. It is sparse, so credit assignment is hard.
- **Process reward:** scores at intermediate steps. It gives denser credit assignment, but you need a process reward model or step labels.
- In a token-level setup you add process rewards at their token positions, then compute reward-to-go.

### Reward model vs value model (a common trick question)

|  | Reward model | Value model (critic) |
| --- | --- | --- |
| Output | One score for the full (prompt, completion) | One expected-future-return estimate per token |
| Trained when | Before RL, then frozen | During RL, alongside the policy (on-policy) |
| Loss | Preference loss (Bradley–Terry) | MSE vs observed returns |
| Architecture | LLM + scalar head | LLM + scalar head; a causal model gives all positions in one forward pass |

### The RL training loop (every algorithm)

1. **Rollouts:** sample completions for a batch of prompts and score them.
2. **Policy update:** compute advantages and a loss, then take gradient steps.

### Say it out loud

- "A reward model is frozen and scores whole answers. A critic is trained online and predicts per-token expected return. Same shape, different job."
- "RLVR is popular because a unit test or a math checker can't be sweet-talked, so RL can run much longer before reward hacking."

## KL divergence and importance sampling

The KL penalty keeps the policy close to a frozen reference model. The importance ratio corrects for training on samples drawn from a slightly different policy. These two ideas show up in every algorithm below.

### KL-regularized RLHF objective

$$
\max_\theta\; \mathbb{E}_{x, y \sim \pi_\theta}\big[r(x,y)\big] - \beta\, D_{KL}\big(\pi_\theta(\cdot|x)\,\|\,\pi_{ref}(\cdot|x)\big)
$$

- **Why:** it stops drift from the reference model, protects fluency and limits reward hacking.
- **Two places to put it:** (a) subtract it from the reward, as in classic PPO-RLHF, or (b) add it to the loss, as in original GRPO.
- **KL isn't symmetric:** KL(p‖q) ≠ KL(q‖p).

### Estimating KL cheaply

The exact KL needs the full vocabulary distribution at every position, which costs too much compute and memory. Instead you use only the log-probs of the sampled tokens, with r = π_ref(a) / π_θ(a).

| Estimator | Formula (per token) | Unbiased? | Always ≥ 0? | Variance |
| --- | --- | --- | --- | --- |
| k1 | $\log\pi_\theta(a) - \log\pi_{ref}(a) = -\log r$ | Yes | No, can be negative | High |
| k3 | r − log r − 1 | Yes | Yes | Lower |

You sum per-token estimates over the completion (with a mask) to get a sequence-level KL.

### Importance sampling

$$
\mathbb{E}_{x\sim f}[h(x)] = \mathbb{E}_{x\sim g}\Big[\tfrac{f(x)}{g(x)}\,h(x)\Big]
$$

You sample from g (the policy that generated the data) and reweight by f/g to get an expectation under f (the policy you're training).

Where it appears in LLM RL:

- **PPO:** several gradient steps reuse the same rollouts, so the data goes slightly stale. The ratio is π_θ / π_old.
- **Async RL:** rollouts come from a checkpoint a few steps old.
- **Engine mismatch:** vLLM or SGLang sampling probabilities differ slightly from the trainer's (FSDP or Megatron) probabilities. See TIS in section 8.
- **The danger:** ratios can blow up. Clipping or truncating them adds a little bias for much lower variance.

### Two policies you must not mix up

|  | π_old | π_ref |
| --- | --- | --- |
| What it is | Policy that generated this batch | Frozen pre-RL checkpoint |
| Refreshed? | Every new batch of rollouts | Never |
| Used for | Importance ratio, clipping | KL penalty |

### Say it out loud

- "k3 is my default KL estimator: it is unbiased, never negative and lower variance than k1, and it only needs log-probs of the sampled tokens."
- "π_old fixes stale data. π_ref stops long-term drift. Different jobs."

## REINFORCE and RLOO

REINFORCE is the vanilla policy gradient estimated from a batch of samples, with a cheap baseline. RLOO swaps that baseline for the average reward of the *other* samples to the same prompt.

### REINFORCE in one line

$$
\nabla_\theta J \approx \frac{1}{N}\sum_{i=1}^{N} \big(R(x_i, y_i) - b\big)\, \nabla_\theta \log \pi_\theta(y_i \mid x_i)
$$

- **Baseline b:** the batch mean or a moving average of rewards.
- **Strictly on-policy:** samples come from the policy you're updating, so there's no importance ratio.
- **Usually bandit form:** one advantage for the whole completion, applied to every token. A token-level form with reward-to-go also exists.
- **KL:** usually subtracted from the reward (k1, detached), so the reward stays a constant during backprop.

**Why people like it:** you train only one model (the policy), with no critic. You can use 1 rollout per prompt. It saves a lot of memory and is simple.

**The acronym (a fun trivia question):** REward Increment = Nonnegative Factor × Offset Reinforcement × Characteristic Eligibility.

- Nonnegative factor = learning rate.
- Offset reinforcement = reward minus baseline.
- Characteristic eligibility = ∇log π, which handles credit assignment.

### RLOO (REINFORCE Leave-One-Out)

Sample K completions per prompt. Each completion's baseline is the mean reward of the other K − 1:

$$
A_i = r_i - \frac{1}{K-1}\sum_{j \ne i} r_j
$$

- It leaves itself out, so the baseline doesn't depend on its own action and the estimator stays **unbiased**.
- The baseline is prompt-specific, so variance is much lower than with a global batch mean.
- **Cost:** K times more sampling.
- **Link to GRPO:** RLOO's advantage equals Dr. GRPO's advantage up to a constant factor, K/(K − 1).

**REINFORCE++** combines REINFORCE-style advantages, global advantage normalization and a PPO-style clipped loss.

### Say it out loud

- "REINFORCE is a Monte Carlo policy gradient with a baseline. It is cheap, on-policy and has no critic, but it's noisy."
- "RLOO fixes the noise with a per-prompt, leave-one-out baseline that stays unbiased because a sample never sees its own reward."

## TRPO, PPO, clipping and GAE

PPO = a learned critic for a low-variance advantage + a clipped importance ratio, so you can take several safe gradient steps on the same rollouts.

### Step 1: actor-critic

Replace the cheap baseline with a learned value function: $A_t \approx G_t - V(s_t)$. The **critic** is an LLM with a scalar head that predicts value per token. It is trained online with MSE against the observed returns, because the value function depends on the current policy.

### Step 2: TRPO (the predecessor)

$$
\max_\theta\; \mathbb{E}_t\Big[\tfrac{\pi_\theta(a_t|s_t)}{\pi_{old}(a_t|s_t)} A_t\Big] \quad \text{s.t.}\quad \mathbb{E}_t\big[D_{KL}(\pi_{old}\,\|\,\pi_\theta)\big] \le \delta
$$

- It is a **surrogate objective** with an importance ratio $r_t(\theta) = \pi_\theta / \pi_{old}$.
- A hard KL constraint creates a trust region. The theory gives monotonic improvement, but it is hard to optimize because it needs second-order, constrained optimization.

### Step 3: PPO = drop the constraint, clip the ratio

$$
L^{CLIP}(\theta) = \mathbb{E}_t\Big[\min\big(r_t(\theta) A_t,\; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\, A_t\big)\Big]
$$

- It optimizes with plain gradient ascent. A typical ε is 0.2.
- The min makes it a **pessimistic lower bound**: you can always make the objective worse, but you can't get extra credit for pushing the ratio far from 1.
- You take 2 to 4 (sometimes more) gradient steps per batch, so the data is **nearly on-policy**. π_old refreshes every batch.

### The four clipping cases (very commonly asked)

| Case | Advantage | Ratio | What happens |
| --- | --- | --- | --- |
| 1 | A > 0 (good action) | r ≤ 1 + ε | Normal update: make it more likely |
| 2 | A > 0 | r > 1 + ε | Clipped: gradient = 0, it's already likely enough |
| 3 | A < 0 (bad action) | r ≥ 1 − ε | Normal update: make it less likely |
| 4 | A < 0 | r < 1 − ε | Clipped: gradient = 0, it's already unlikely enough |

To remember the rule: clipping only switches off the gradient when the update would go *too far in the helpful direction*. It never protects you from a change that makes the objective worse.

### PPO for LLMs: 4 models in memory

| Model | Trained? | Job |
| --- | --- | --- |
| Policy (actor) | Yes | Generates and gets updated |
| Critic (value model) | Yes | Per-token V(s) for the advantage |
| Reference policy | No (frozen) | KL penalty |
| Reward model | No (frozen) | Scores completions |

Rules of thumb: inference needs about 2 GB per 1B params (bf16). Training needs about 16 GB per 1B params (weights + grads + Adam states), plus activations. Two trained models is the expensive part.

Classic PPO-RLHF details:

- The KL (k1, vs π_ref) is put into the **per-token reward**, computed once and frozen.
- The outcome reward goes on the **last token**.
- Token-level MDP: each token gets its own advantage.
- Total loss = policy loss + c × critic MSE (for example, c = 0.5).
- Compute the ratio as exp(logp_new − logp_old) for numerical stability.

### GAE (Generalized Advantage Estimation)

The TD residual is a one-step advantage estimate. It has low variance but is biased, because it trusts the critic.

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t), \qquad \hat{A}_t^{GAE} = \sum_{l \ge 0} (\gamma\lambda)^l\, \delta_{t+l}
$$

- λ = 0 means a one-step TD estimate: low variance, high bias.
- λ = 1 means the full Monte Carlo return minus V: low bias, high variance.
- The usual setting is λ = 0.95 (and γ = 1 for LLMs). If training is unstable, **lower λ**.
- Compute it backward in time: $A_t = \delta_t + \gamma\lambda A_{t+1}$. Critic targets = advantages + values.

### Say it out loud

- "PPO is TRPO made practical. Instead of a hard KL constraint, it clips the importance ratio inside a min, so pushing too far earns zero gradient."
- "GAE is an exponentially weighted mix of n-step advantage estimates, and λ trades bias for variance."
- "PPO's real cost is the critic: a second trainable LLM, roughly doubling training memory."

## GRPO and its fixes

GRPO is PPO with the critic replaced by a group baseline. You sample G answers per prompt and z-score their rewards. Most 2025–26 work tweaks its details: how the loss is averaged, how rewards are normalized, which samples count, how clipping works, token vs sequence ratios, and trainer/inference mismatch.

### GRPO (DeepSeekMath, made famous by DeepSeek-R1)

$$
A_i = \frac{r_i - \text{mean}(r_1..r_G)}{\text{std}(r_1..r_G) + \epsilon}
$$

- Every token in completion i gets the same A_i: a sequence-level advantage plugged into a token-level loss.
- The loss is the PPO clipped surrogate with the same ratio and clip, **plus a k3 KL to π_ref added directly to the loss**. So the KL is recomputed and gets gradients, unlike PPO, which puts KL in the reward.
- **No critic:** you train one model instead of two, which is a big memory saving. The price is more samples per prompt (often 8 to 64).
- Original aggregation: average over tokens within each sequence, then average over sequences.
- **Process rewards:** normalize all step rewards in the group, then each token's advantage = the sum of normalized rewards for the steps after it.

### The fixes at a glance

| Method | Problem it fixes | The change |
| --- | --- | --- |
| Dr. GRPO | (1) Length bias: per-sequence averaging makes long wrong answers cheap. (2) Difficulty bias: dividing by std inflates very easy or very hard prompts | Sum token losses and divide by a constant MAX_TOKENS. Drop the std: A = r − mean |
| DAPO: clip-higher | Entropy collapse: the upper clip blocks low-probability exploratory tokens | Asymmetric clip \[1 − 0.2, 1 + 0.28\] |
| DAPO: dynamic sampling | Groups where all answers are right or all wrong have A = 0, so the effective batch shrinks | Filter those groups; keep sampling until the batch is full |
| DAPO: token-level loss | Long sequences are underweighted | Average over all tokens in the batch |
| DAPO: overlong handling | Truncated answers give a noisy reward | Mask truncated samples (overlong filtering) + a soft length penalty that ramps up near the max length |
| GSPO (used for Qwen3) | Per-token ratios are noisy; one token can dominate. Worst for long outputs and MoE | Sequence-level ratio = geometric mean of token ratios, clipped per sequence |
| TIS | vLLM/SGLang (often fp8) and FSDP/DeepSpeed give slightly different probabilities for the same weights | Multiply the gradient by $\min(\pi_{learner} / π_sampler, ρ): a one-sided truncation |
| CISPO (MiniMax-M1) | Clipping zeroes the gradient of rare "fork" tokens like "wait", which matters with 16 updates per batch | Clip the IS weight and stop its gradient. Every token still contributes; the weight is just capped |

### GSPO's sequence ratio

$$
s_i(\theta) = \Big(\frac{\pi_\theta(y_i|x)}{\pi_{old}(y_i|x)}\Big)^{1/|y_i|} = \exp\Big(\frac{1}{|y_i|}\sum_t \log\frac{\pi_\theta(y_{i,t}|\cdot)}{\pi_{old}(y_{i,t}|\cdot)}\Big)
$$

The geometric mean makes ratios comparable across lengths. Doing it in log space keeps it numerically stable.

### Three "ratios" interviewers like to confuse

| Ratio | Compares | Fixes |
| --- | --- | --- |
| PPO/GRPO ratio | π_θ vs π_old | Staleness from several updates per batch |
| TIS ratio | Learner engine vs sampler engine | System mismatch, even with identical weights |
| CISPO weight | $\pi_\theta$ vs $\pi_{old}$ (same as PPO), but clipped + stop-gradient | Keeps clipped tokens contributing |

**Bias vs variance:** token-level TIS is biased compared with the true sequence-level correction. Sequence-level ratios have higher variance. Neither is strictly better.

**Comparing aggregation:** DAPO weights each token equally across the batch, so long answers still get more total weight. Dr. GRPO divides by a fixed constant, which fully separates the weighting from length.

### Say it out loud

- "GRPO = PPO − critic + group z-score. It trades extra sampling for one fewer trained model, and that's why it took over reasoning RL."
- "Dr. GRPO removes two biases: divide by a constant, not by length, and drop the std. Then it's RLOO up to a scale factor."
- "DAPO is a recipe: clip-higher against entropy collapse, dynamic sampling against zero-advantage groups, token-level loss, and soft overlong penalties."
- "GSPO moves the ratio and the clipping to the sequence level to match the sequence-level reward."

## Frontier topics (expect 1 or 2 "what do you think about" questions)

Each topic below has a one-line answer and the key insight to mention.

| Topic | One-line answer | Key insight to mention |
| --- | --- | --- |
| Online vs offline | Online (PPO, GRPO) samples fresh on-policy data; offline (DPO) trains on a fixed dataset | On-policy data consistently wins, especially when good answers are rare under the start policy, because you need exploration. Semi-online (refreshing data periodically) recovers most of the gain |
| Continual learning | On-policy RL forgets much less than SFT when tasks are learned one after another | RL updates stay close to what the model already does (small KL shift), and small KL shift correlates with less forgetting. Example: sequential RL stages in Nemotron-Cascade |
| Rubric rewards | Extend RL to non-verifiable tasks (writing, research) | Write a prompt-specific checklist, have an LLM judge score each item, then aggregate. Best when rubrics are specific, comprehensive and grounded in expert or reference answers |
| RL scaling laws | RL improves predictably with compute, but the curves are messier than in pretraining | The metrics are downstream accuracy (noisy), not loss. Compute is split between rollouts and updates. Early-run curves can be extrapolated to choose recipes. Knobs: batch size, data reuse, samples per prompt |
| Agentic RL | Multi-turn rollouts with tools, observations and environments | Mask tool/env tokens out of the loss. Use process rewards for long horizons. Normalize advantages per environment. Use async infrastructure for very uneven rollout times. Scale environment orchestration |

### Say it out loud

- "My default is online RL. The improvement comes from the model exploring its own distribution, and that same on-policy property is why RL forgets less than SFT."
- "In agentic RL, the first bug to check is whether tool-output tokens are masked out of the policy loss."

## Code you should be able to write

These seven small functions cover almost every "implement X" request. Each one is tested and runs. Practice typing them from memory. In the interview, always state the shapes out loud: B = batch, G = group size, L = length.

### 1. Per-token log-probs (the building block of everything)

```python
import torch

def token_logps(logits, input_ids):
    # logits: (B, L, V), input_ids: (B, L)
    logits = logits[:, :-1, :]          # position t predicts token t+1
    targets = input_ids[:, 1:]          # (B, L-1)
    logp = torch.log_softmax(logits, dim=-1)
    return logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # (B, L-1)
```

Remember to multiply by a `completion_mask` so prompt and padding tokens never count.

### 2. Advantages: GRPO, Dr. GRPO, RLOO

```python
def grpo_adv(rewards, G, use_std=True, eps=1e-6):
    r = rewards.view(-1, G)                       # (B, G)
    a = r - r.mean(-1, keepdim=True)
    if use_std:                                   # vanilla GRPO
        a = a / (r.std(-1, keepdim=True) + eps)
    return a.view(-1)                             # Dr. GRPO: use_std=False

def rloo_adv(rewards, K):
    r = rewards.view(-1, K)
    loo_mean = (r.sum(-1, keepdim=True) - r) / (K - 1)  # mean of the others
    return (r - loo_mean).view(-1)
```

Sanity check: if all rewards in a group are equal, the advantage is 0 and that group teaches nothing (this is why DAPO uses dynamic sampling).

### 3. KL estimator (k3)

```python
def kl_k3(logp, ref_logp):
    log_r = ref_logp - logp          # log(pi_ref / pi_theta) on sampled tokens
    return torch.exp(log_r) - log_r - 1   # >= 0, unbiased, low variance
```

### 4. PPO / GRPO clipped loss (with the DAPO clip-higher option)

```python
def clipped_pg_loss(logp, old_logp, adv, mask,
                    eps_low=0.2, eps_high=0.2, agg="seq_mean", max_tokens=None):
    ratio = torch.exp(logp - old_logp)                  # (B, L)
    clipped = torch.clamp(ratio, 1 - eps_low, 1 + eps_high)
    loss = -torch.min(ratio * adv, clipped * adv)       # minus: we minimize
    return aggregate(loss, mask, agg, max_tokens)
```

adv has shape (B, 1) for GRPO (broadcast to every token) or (B, L) for PPO.

### 5. Loss aggregation (a hot topic)

```python
def aggregate(loss, mask, agg, max_tokens=None):
    if agg == "seq_mean":    # vanilla GRPO: mean per seq, then mean over seqs
        return ((loss * mask).sum(-1) / mask.sum(-1)).mean()
    if agg == "token_mean":  # DAPO: every token in the batch weighted equally
        return (loss * mask).sum() / mask.sum()
    if agg == "constant":    # Dr. GRPO: divide by a fixed MAX_TOKENS
        return ((loss * mask).sum(-1) / max_tokens).mean()
```

### 6. GAE (PPO)

```python
def gae(rewards, values, mask, gamma=1.0, lam=0.95):
    B, L = rewards.shape
    adv = torch.zeros_like(rewards)
    last = torch.zeros(B)
    for t in reversed(range(L)):
        next_v = values[:, t + 1] if t < L - 1 else torch.zeros(B)  # terminal V = 0
        delta = rewards[:, t] + gamma * next_v - values[:, t]        # TD residual
        last = delta + gamma * lam * last
        adv[:, t] = last
    returns = adv + values            # critic regression targets
    return adv * mask, returns * mask
```

### 7. One GRPO step, end to end (talk through it)

```python
# 1) rollouts (no grad): G samples per prompt
with torch.no_grad():
    ids = policy.generate(prompts, n=G)                  # (B*G, L)
    rewards = reward_fn(ids)                             # (B*G,)  verifier or RM
    old_logp = token_logps(policy(ids), ids)             # fixed for all inner steps
    ref_logp = token_logps(ref_policy(ids), ids)
adv = grpo_adv(rewards, G).unsqueeze(-1)                 # (B*G, 1)

# 2) a few update epochs on the same rollouts
for _ in range(num_epochs):
    logp = token_logps(policy(ids), ids)
    pg = clipped_pg_loss(logp, old_logp, adv, mask, agg="token_mean")
    kl = (kl_k3(logp, ref_logp) * mask).sum() / mask.sum()
    loss = pg + beta * kl
    opt.zero_grad(); loss.backward(); opt.step()
```

**Bonus, TIS in one line:** `w = torch.clamp(torch.exp(trainer_logp - sampler_logp), max=rho).detach()`, then multiply the per-token loss by w.

### Common bugs to mention (interviewers love these)

- You forgot the causal shift, so logits and targets are misaligned by one.
- You didn't mask prompt, padding or tool-output tokens.
- You let gradients flow through the advantage or a reward-side KL. Use `.detach()`.
- You computed the ratio from raw probabilities instead of `exp(logp - old_logp)`.
- You recomputed `old_logp` inside the inner loop. It must be fixed per batch.
- You used `std` on a group where all rewards are equal. Add eps, or filter the group (DAPO).

## Rapid-fire interview Q&A

Read the question, say your answer out loud, then open the toggle to check it. Each answer fits in about 20 seconds.

### Fundamentals

- 1\. Map RL terms onto LLM generation.

  Policy = the LLM. State = the prompt plus the tokens so far. Action = the next token (or the whole completion in the bandit view). The transition is deterministic: append the token. The trajectory is the full completion. The reward comes from an RM or a verifier, usually at the end.
- 2\. What is the advantage, and why use it instead of the reward?

  A = Q(s, a) − V(s): how much better this action did than the policy's average from that state. It centers the signal, so the gradient has much lower variance, and it gives clear credit: positive means push up, negative means push down.
- 3\. Derive the policy gradient.

  $\nabla\mathbb{E}[R] = \nabla\int P(\tau)R = \int P\,\nabla\log P \cdot R = \mathbb{E}[\nabla\log P(\tau) \cdot R]$. And $\log P(\tau) = \log d_0 + \sum_t \log\pi(a_t \mid s_t) + \sum_t \log P(s_{t+1} \mid \cdot)$. Only the $\pi$ terms depend on $\theta$, so ∇J = E\[Σ_t ∇log π(a_t|s_t) · R\].
- 4\. Why doesn't a baseline add bias?

  $\mathbb{E}_a[\nabla\log\pi(a \mid s)] = \nabla\sum_a \pi(a \mid s) = \nabla 1 = 0$. Multiplying by any $b(s)$ that does not depend on $a$ keeps that expectation at zero, so the mean gradient is unchanged and the variance drops.
- 5\. MDP vs bandit formulation?

  MDP: each token is an action with its own advantage (PPO with a per-token critic). Bandit: the whole completion is one action with one reward (REINFORCE, RLOO). GRPO mixes them: a sequence-level advantage broadcast into a token-level loss.
- 6\. RLHF vs RLVR?

  RLHF scores with a reward model trained on preference pairs. It is flexible but hackable. RLVR scores with deterministic checks (math answer match, unit tests). It is hard to hack, so it scales to long RL runs, and it drives reasoning models.
- 7\. Reward model vs value model?

  Both are an LLM plus a scalar head. The RM is trained before RL, frozen, and gives one score per completion. The critic is trained during RL with MSE to returns and predicts expected future return at every token.

### KL and importance sampling

- 8\. Why a KL penalty, and to which model?

  KL to the frozen reference (pre-RL) model. It keeps outputs fluent, limits reward hacking and stops drift. You can put it in the reward (PPO) or in the loss (GRPO).
- 9\. k1 vs k3 KL estimators?

  Both use only the log-probs of the sampled tokens, and both are unbiased. k1 $= \log\pi - \log\pi_{ref}$: high variance and can be negative. k3 $= r - \log r$ − 1 with r = π_ref/π: always ≥ 0 and lower variance. GRPO uses k3.
- 10\. What is importance sampling, and where does it show up?

  You estimate an expectation under f using samples from g, weighted by f/g. It shows up in PPO/GRPO ($\pi_\theta/\pi_{old}$ across several updates), async RL (stale rollouts) and TIS (learner vs sampler engine). Large ratios mean high variance, so people clip or truncate them.

### Algorithms

- 11\. Why does REINFORCE have high variance, and how do you fix it?

  It uses a Monte Carlo estimate from a few noisy rollouts. Fix it with a baseline: the batch mean, RLOO's leave-one-out mean, or a learned critic.
- 12\. Why is RLOO's baseline unbiased when a group mean isn't exactly?

  The leave-one-out mean excludes the sample's own reward, so it does not depend on that action. A mean that includes $r_i$ is correlated with that action, which adds a small bias (the K/(K−1) scaling).
- 13\. Walk me through PPO.

  Generate rollouts with $\pi_{old}$. Compute per-token rewards (KL to ref + final reward). Get critic values and GAE advantages. Then for a few epochs: ratio = exp(logp − old_logp), loss = −min(rA, clip(r, 1±ε)A), plus the critic MSE. Then refresh π_old.
- 14\. Explain the PPO clip, all four cases.

  A > 0 and r ≤ 1+ε: update normally. A > 0 and r > 1+ε: zero gradient. A < 0 and r ≥ 1−ε: update normally. A < 0 and r < 1−ε: zero gradient. It only stops you from gaining too much; it is a pessimistic bound.
- 15\. PPO vs TRPO?

  TRPO maximizes the ratio-weighted advantage under a hard $\mathrm{KL}(\pi_{old} \,\|\, \pi) \le \delta$ constraint, which needs a constrained, second-order optimizer. PPO replaces that with ratio clipping, which works with plain SGD or Adam.
- 16\. What does λ in GAE do?

  It trades bias against variance. λ = 0 gives the one-step TD estimate (low variance, biased by the critic). λ = 1 gives the Monte Carlo return minus V (unbiased, high variance). The default is 0.95. Lower it if training is unstable.
- 17\. GRPO vs PPO: what changes and what stays?

  Changes: no critic. The advantage is the group z-score of G samples per prompt, and the KL (k3) moves into the loss. Stays: the ratio, clipping and multiple epochs. Net effect: one fewer trained model, at the cost of more sampling.
- 18\. How much memory does dropping the critic save?

  Training costs about 16 GB per 1B params (weights, grads, Adam states) versus about 2 GB per 1B for inference only. Removing a trained model saves far more than removing a frozen one.
- 19\. What are the two biases Dr. GRPO fixes?

  (1) Length: dividing each sequence's loss by its length makes long wrong answers cheap, so outputs get longer. Fix: divide by a constant. (2) Difficulty: dividing by the group std blows up prompts that are almost all right or almost all wrong. Fix: drop the std.
- 20\. What is entropy collapse, and how does DAPO fix it?

  The policy becomes near-deterministic and stops exploring. Symmetric clipping caps how fast low-probability tokens can rise. Clip-higher raises the upper bound (ε_high = 0.28) so rare exploratory tokens can grow.
- 21\. Why dynamic sampling?

  Groups where every answer gets the same reward have zero advantage and give zero gradient, so the effective batch shrinks as the model improves. Filter them out and keep sampling until the batch is full.
- 22\. GSPO in one sentence?

  Use a length-normalized sequence-level ratio (the geometric mean of token ratios), clipped per sequence, to match the sequence-level reward. This cuts token-ratio noise. It is especially important for long outputs and MoE, and it was used for Qwen3.
- 23\. What is TIS, and how is it different from PPO's ratio?

  The sampler (vLLM, possibly fp8) and the trainer (FSDP) give slightly different probabilities even with the same weights. TIS weights the gradient by min(π_trainer/π_sampler, ρ): one-sided and truncated. PPO's ratio compares two policy versions (π_θ vs π_old) for staleness, not engines.
- 24\. CISPO vs PPO clipping?

  In PPO, a clipped token contributes zero gradient. CISPO clips the importance weight and stops its gradient, so every token still contributes, just with a capped weight. This keeps rare "wait"/"aha" fork tokens learning across many updates per batch.

### Practical and judgement

- 25\. Your reward keeps going up but the outputs get worse. What happened?

  Reward hacking. Check the KL to ref (rising fast?), the length (exploding?) and sample outputs. Fixes: raise β, fix or retrain the RM, switch to verifiable or rubric rewards, add length control, and use Dr. GRPO-style aggregation.
- 26\. Training is unstable or diverging. What do you try?

  Lower the LR. Check the logprob mismatch between sampler and trainer (add TIS). Tighten the clip or try GSPO. Lower GAE λ (PPO). Use fewer epochs per batch. Make sure masking and detach are correct.
- 27\. When would you pick PPO over GRPO?

  Pick PPO when you need per-token credit from a critic (dense or process rewards, long horizons), when sampling many completions per prompt is too costly, or when a good value model exists. Pick GRPO for outcome-reward reasoning tasks where you can afford G samples.
- 28\. DPO vs online RL?

  DPO is offline: a closed-form preference loss on a fixed dataset. It is simple and cheap. Online RL samples on-policy and explores, and it usually wins, especially on hard tasks where good answers are rare at the start. Semi-online DPO recovers much of the gap.
- 29\. Why does RL forget less than SFT?

  On-policy data keeps updates near what the model already does, so the KL shift is small, and a small KL shift correlates with less forgetting. SFT forces imitation of fixed outputs and moves the model more.
- 30\. How do you do RL where there is no verifier?

  Use rubric rewards: a prompt-specific checklist, each item scored by an LLM judge, then aggregated. Ground the rubrics in expert or reference answers. Or use RLHF with a preference RM, while watching for hacking.
- 31\. What is special about agentic RL?

  Rollouts are multi-turn and include tool calls and observations. Mask env/tool tokens out of the loss. Use process rewards for credit assignment. Normalize advantages per environment. Use async infrastructure for uneven rollout lengths, with staleness handled by IS.
- 32\. How would you connect this to your own work?

  Tie it to your RLVR and chain-of-thought background. For example: "I used verifiable rewards for X. The issues I hit map to Y (length bias, zero-advantage groups), and the fix I'd apply is Z." Have one concrete story ready.

## Cheat sheet for the night before

One formula: **gradient = Σ ∇log π(token) × advantage**. Every algorithm is a different way to get the advantage and to limit the step.

### The family tree, in order

1. **VPG:** ∇log π × R. Correct, but noisy and unbounded.
2. **REINFORCE:** a Monte Carlo VPG with a mean baseline. One model, on-policy.
3. **RLOO:** K samples per prompt with a leave-one-out baseline. Unbiased, lower variance.
4. **TRPO:** an importance ratio + a hard KL trust region. Stable but hard to optimize.
5. **PPO:** the clipped ratio + a critic + GAE. Several epochs per batch. 4 models in memory.
6. **GRPO:** PPO minus the critic. A group z-score advantage and k3 KL in the loss.
7. **Fixes:** Dr. GRPO (no length or std bias), DAPO (clip-higher, dynamic sampling, token-mean, overlong), GSPO (sequence ratio), TIS (engine mismatch), CISPO (clipped tokens still count).

### Algorithm comparison

| Algorithm | Advantage | Critic? | Samples per prompt | Step limiter | KL placement |
| --- | --- | --- | --- | --- | --- |
| REINFORCE | R − batch mean | No | 1+ | None | Reward |
| RLOO | r_i − mean of the others | No | K | None | Reward |
| PPO | GAE from the critic | Yes | 1+ | Ratio clip ε = 0.2 | Reward (per token) |
| GRPO | (r − mean) / std of group | No | G (8–64) | Ratio clip | Loss (k3) |
| Dr. GRPO | r − mean of group | No | G | Ratio clip | Optional |
| GSPO | Group-relative | No | G | Sequence-ratio clip | Optional |

### Numbers to remember

| Thing | Value |
| --- | --- |
| PPO / GRPO clip ε | 0.2 |
| DAPO clip-higher ε_high | 0.28 |
| GAE λ / γ for LLMs | 0.95 / 1.0 |
| PPO epochs per batch | 2–4 (MiniMax-M1 used 16) |
| Inference memory | ~2 GB per 1B params (bf16) |
| Training memory | ~16 GB per 1B params |

### Formulas to write on the whiteboard

$$
r_t = \exp(\log\pi_\theta - \log\pi_{old}), \quad L = -\min(r_t A,\ \text{clip}(r_t, 1\pm\epsilon) A)
$$

$$
A^{GRPO}_i = \frac{r_i - \mu_G}{\sigma_G}, \quad A^{RLOO}_i = r_i - \tfrac{1}{K-1}\textstyle\sum_{j\ne i} r_j, \quad \delta_t = r_t + \gamma V_{t+1} - V_t
$$

$$
k_3 = \rho - \log\rho - 1,\ \ \rho = \pi_{ref}/\pi_\theta
$$

### Three sentences to land in any answer

- "It's a bias–variance trade-off." (baselines, GAE λ, token vs sequence ratios)
- "Fresh on-policy data matters." (online vs offline, forgetting, staleness → IS)
- "At scale, the small details decide stability." (loss aggregation, clipping, masking, engine mismatch)

Source: [Cameron R. Wolfe, Reinforcement Learning for LLMs: The Complete Guide](https://cameronrwolfe.substack.com/p/llm-rl), Aug 24, 2026. The code in section 10 was rewritten and tested independently.
