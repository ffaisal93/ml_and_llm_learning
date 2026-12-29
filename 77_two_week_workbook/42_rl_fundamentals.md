# Reinforcement learning for LLMs: interview questions, examples and follow-ups

Each question has an answer you can say aloud, one concrete example, and an answered follow-up. Start with the answer, then use the example when the interviewer asks how it works. All numbers are toy examples.

For a first pass, read questions **1–4, 7–12 and 16–20**. Our running task is an assistant answering arithmetic questions, sometimes using a calculator. The same learning principles extend to coding and tool-using agents.

## 1. What does reinforcement learning change in an LLM?

**Answer.** It changes the probabilities of the model's actions using feedback on its own sampled attempts. A reward tells us how an attempt performed, and an update makes better-than-expected choices more likely. This differs from simply asking the unchanged model to try again.

**Example.** The model answers “17 times 23” correctly on 4 of 10 attempts. Training scores its attempts and updates its weights; we then test fresh attempts to see whether correctness improves. Generating 10 answers and selecting the correct one without an update is search, not reinforcement learning.

**Follow-up: Is RLHF an alternative to PPO?** They name different things. RLHF describes learning from human feedback; PPO is one optimization approach. Verifiable-reward RL instead uses checkable outcomes and can also use PPO-style updates.

<a id="1-start-with-an-attempt-not-an-algorithm-name"></a>

## 2. What is a rollout, policy and trajectory?

**Answer.** A policy is the distribution over actions given what the model has seen. A rollout is one sampled attempt; its trajectory records actions, observations, rewards and how the attempt ended. In text generation an action is commonly a token; an agent's generated tool-call tokens also choose actions.

**Example.** The assistant requests `multiply(17, 23)`, observes `391`, and submits “391.” The rollout contains the prompt, generated call, calculator result and final answer. The calculator result is an observation, not a token choice made by the assistant.

**Follow-up: Is the latest message the full state?** Not necessarily. In a Markov decision process (MDP), the state contains the information needed to determine future transition probabilities. Hidden tool state may matter, so an agent often conditions on a history of observations rather than a fully observed state.

<a id="2-design-a-reward-that-actually-describes-success"></a>

## 3. How would you design a math reward?

**Answer.** I would specify the answer type, valid output format, units and precision before writing the checker. I would start with trusted correctness feedback and test equivalent answers as well as plausible wrong answers. A correct final number verifies that outcome; it does not verify every reasoning step.

**Example.** For an exact-answer task expecting $2/3$, a rational parser accepts `4/6` and rejects `0.6667`. A substring check would be unreliable because a response can mention the right number while submitting something else.

**Follow-up: What about approximate answers?** Declare an absolute/relative tolerance and reject non-finite values. Changing the tolerance after seeing the candidate's results changes the benchmark contract.

**Follow-up: Would you reward neat formatting?** Only if it is required or useful. Keep its contribution bounded or gated so attractive formatting cannot make a wrong answer outrank a correct one.

## 4. How would you design a coding reward?

**Answer.** I would define the interface, permitted behavior and resource budget, then run diverse trusted tests in isolation. All-tests-pass can supply the task reward, while pass fraction, compilation errors and runtime help diagnose failures. I would keep independent tasks and tests for final evaluation.

**Example.** A hardcoded function returning 0 passes 3 of 8 tests for finding the first unique character. It receives reward 0 under an all-tests-pass contract. Adding seven copies of an already passed test would inflate its pass fraction without improving test coverage.

**Follow-up: What if the grader crashes?** That is missing evidence, not automatically incorrect code. Preserve the attempt and recover under a predefined policy. A candidate exceeding its documented runtime budget is a different, defined task outcome.

## 5. How do tool costs change the reward?

**Answer.** Costs make the objective reflect resources as well as success. I would choose them deliberately because a large penalty can teach the model to guess instead of verifying. Authorization and other mandatory constraints should also be enforced independently of a negotiable reward average.

**Example.** Direct answering succeeds with probability 0.4 and earns expected reward 0.4. A calculator succeeds with probability 0.95 and costs 0.05 per call, giving $0.95-0.05=0.90$. Under this simplified reward, using the calculator is worthwhile.

**Follow-up: Should every unnecessary call get a penalty?** Possibly, if efficiency is part of the task. Validate the resulting success-versus-cost tradeoff; a cheaper agent that abandons difficult cases may fail the product goal.

<a id="3-reward-return-value-and-advantage-answer-different-questions"></a>

## 6. What is the difference between reward and return?

**Answer.** Reward is feedback at a particular transition. Return adds the future rewards that follow an action, optionally discounting later ones. With $G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k$, $r_k$ is reward at step $k$, $T$ is the ending step, and $\gamma$ controls discounting.

**Example.** Rewards `[-0.05, 0, 1]` mean paying for a tool and later answering correctly. With $\gamma=1$, returns are `[0.95, 1, 1]`. With $\gamma=0.9$, they become `[0.76, 0.9, 1]`, so the first action receives less credit for delayed success.

**Follow-up: Is discounting required for LLM responses?** No. Finite-response recipes often use 1. Discounting changes the objective's treatment of delay; it is not just a numerical trick.

## 7. What are value and advantage?

**Answer.** Value estimates the future return expected from the current situation under the policy. Advantage measures how much better an action performed than that baseline. An estimated advantage is often return minus predicted value, so it expresses relative improvement rather than absolute correctness.

**Example.** A successful answer with return 1 has advantage 0.1 when value is 0.9, but advantage 0.8 when value is 0.2. Both succeeded; the second exceeded its baseline more.

**Follow-up: Why subtract a baseline?** A suitable action-independent baseline can reduce policy-gradient variance without changing the expected on-policy gradient. That claim does not automatically hold for a baseline that depends on the sampled action.

**Follow-up: Can a correct answer have negative advantage?** Yes, if its scored return, including costs, is below the baseline. Inspect the reward and baseline before treating advantage as a correctness label.

<a id="4-how-can-a-non-differentiable-reward-train-a-differentiable-model"></a>

## 8. How can a non-differentiable verifier train the model?

**Answer.** We differentiate the probability of the sampled actions, not the verifier or the sampled token IDs. In an undiscounted policy-gradient update, minimize $-\sum_t\log\pi_\theta(a_t\mid h_t)\hat A_t$, averaged over attempts. Here $h_t$ is the available history, $a_t$ the chosen action and $\hat A_t$ a detached advantage estimate.

**Example.** A sampled action has advantage +1. Minimizing its negative log-probability increases its likelihood locally; advantage −1 reverses the gradient direction. A unit-test result can supply that feedback without unit tests supporting backpropagation.

**Follow-up: What should be detached?** Fixed rewards, advantages, rollout probabilities and reference targets during the actor update. Current-policy log-probabilities remain trainable; a critic has its own target and loss.

## 9. Does a final reward identify which reasoning tokens were useful?

**Answer.** It provides learning signal but not exact causal credit. Broadcasting a final success signal across tokens can reinforce useful steps, irrelevant text and lucky mistakes together. Intermediate rewards can help when the checks are reliable, but they introduce their own grading errors and incentives.

**Example.** A solution makes two canceling arithmetic mistakes and reaches the correct final number. An outcome checker rewards the number; a reliable process checker can flag the first invalid transformation. The two rewards measure different properties.

**Follow-up: Is process supervision always better?** No. Step definitions, label quality, aggregation and cost matter. Rewarding every plausible-looking step may encourage long, convincing solutions without improving correctness.

<a id="5-ppo-and-gae-stabilize-updates-and-estimate-advantages"></a>
<a id="runnable-exercise-see-clipping-and-masks-in-the-gradient"></a>

## 10. What does PPO clipping actually do?

**Answer.** Proximal policy optimization (PPO) compares current probabilities with those of the policy that collected the rollout batch. It clips parts of the surrogate objective so an already helpful change stops earning additional surrogate reward. It does not enforce a hard maximum probability change; the advantage's sign determines which direction is clipped.

**Example.** With clipping interval `[0.8, 1.2]`, probability ratio 1.5 and advantage +2 give $\min(1.5\times2,1.2\times2)=2.4$. With advantage −2, the minimum is −3, so the unfavorable probability increase remains penalized.

**Follow-up: Can the ratio exceed 1.2?** Yes. Shared parameters, other actions and optimizer dynamics can move it beyond the interval. Monitor actual policy changes and quality; see the [PPO paper](https://arxiv.org/abs/1707.06347).

<a id="runnable-exercise-returns-and-terminal-versus-cutoff-advantages"></a>

## 11. What is GAE, and why do terminal boundaries matter?

**Answer.** Generalized advantage estimation combines value-prediction residuals across future steps. Its residual is $\delta_t=r_t+\gamma V(h_{t+1})-V(h_t)$, with the next value removed at true termination. It trades reliance on the critic against sampled future feedback; stored traces must stop before a different episode.

**Example.** At a collection cutoff, reward 0, current value 0.2 and continuing-state value 0.7 give residual 0.5 with $\gamma=1$. Treating that cutoff as terminal would give −0.2. The boundary decision reverses the learning signal.

**Follow-up: What if the response exhausted its allowed budget?** If the task defines that as terminal failure, use that outcome. Artificial collection truncation is different; bootstrap from the final pre-reset observation. [GAE paper](https://arxiv.org/abs/1506.02438).

<a id="6-grpo-compare-several-attempts-at-the-same-prompt"></a>

## 12. How does GRPO avoid a learned critic?

**Answer.** Group relative policy optimization (GRPO) compares several completions of the same prompt to construct relative advantages. One outcome-reward convention centers each reward by the group mean and divides by the group's standard deviation plus stabilization. A token-level PPO-style objective can then reinforce the relatively better completions without learning a state-value critic.

**Example.** Rewards `[1, 1, 0, 0]` have mean 0.5 and population standard deviation 0.5. Their standardized advantages are approximately `[1, 1, -1, -1]`. The comparison is within this prompt's group, not a claim that every positive advantage represents globally good behavior.

**Follow-up: Is the whole recipe fixed by the name?** No. Standard-deviation convention, KL, clipping and token/response reduction matter. [DeepSeekMath](https://arxiv.org/abs/2402.03300) introduces GRPO; implementations vary.

## 13. What happens if every GRPO completion gets the same reward?

**Answer.** Centered rewards are zero, so there is no relative task gradient. Define zero advantages explicitly when standard deviation is zero instead of evaluating an undefined division. A separate KL regularizer or entropy term, which encourages action diversity, can still change the policy.

**Example.** Four attempts all receive 0. Their mean is 0 and none is better than its siblings. Raising the learning rate cannot create a comparison signal that the reward did not provide.

**Follow-up: How would you obtain useful signal?** First check the parser and reward attachment. Then test better initialization, a suitable curriculum, more diverse attempts or reliable partial feedback; count all generation cost.

**Follow-up: Does reward scaling change GRPO?** Multiplying all group rewards by a positive constant largely cancels under standardization, apart from stabilization. Mean-centered-only or raw-reward objectives behave differently.

<a id="7-kl-keep-old-policy-and-reference-policy-separate"></a>

## 14. Why are the old policy and reference policy different?

**Answer.** The old policy generated a recent rollout batch and supplies the probability-ratio denominator. The reference policy is a chosen anchor, often a frozen supervised fine-tuning (SFT) checkpoint. Refreshing the old policy each batch does not provide the same constraint as penalizing divergence from that fixed reference.

**Example.** A sampled token had old probability 0.1 and current probability 0.2, so its PPO ratio is 2. If its reference probability is 0.05, current/reference is 4. Substituting 4 for 2 changes the update.

**Follow-up: What does beta control?** KL divergence measures how different the policy distributions are. In reward-minus-beta-KL, beta scales the cost of movement relative to reward units. Its effect depends on reward scaling, normalization and the implemented objective; there is no universal healthy coefficient.

## 15. Does KL prevent reward hacking?

**Answer.** KL discourages movement from the reference but does not certify correctness or safety. Reward hacking means exploiting a scoring shortcut rather than improving the intended behavior. I would compare training reward with independent outcomes and inspect suspicious changes before optimizing harder.

**Example.** A judge rewards long confident answers, so responses become longer and receive higher reward while factual accuracy stays flat. The policy improved its score, but the score did not establish better answers.

**Follow-up: Does a sampled log-ratio equal KL?** Its expectation corresponds to KL only under the appropriate distribution and estimator. One sampled log-ratio may be negative even though full KL is nonnegative; stale samples need separate treatment.

<a id="8-when-would-you-choose-dpo-instead-of-online-rl"></a>

## 16. When would you choose DPO instead of online RL?

**Answer.** Direct preference optimization (DPO) is a useful baseline when good chosen/rejected comparisons already exist and online sampling is expensive. It trains a reference-adjusted likelihood gap using a preference loss, without fresh rollouts inside each standard offline update. Online RL may suit evolving exploration or interactive tasks, but adds sampling and infrastructure costs.

**Example.** A support team already has expert rankings of alternative replies. I would compare a DPO baseline against an online approach under the same training and evaluation budgets, rather than collecting expensive new rollouts by default.

**Follow-up: Must DPO increase the chosen answer's probability?** No. It can improve the reference-adjusted gap while both absolute probabilities fall. Judge it by independent behavior, not loss alone. [DPO paper](https://arxiv.org/abs/2305.18290).

<a id="9-multi-turn-agents-external-text-is-context-not-an-action-label"></a>

## 17. Which tokens should an agent's policy loss score?

**Answer.** Score the tokens actually chosen by the policy, including generated tool calls and answers under the chosen template. User messages, tool observations and padding are context rather than generated actions. Shift next-token labels and masks consistently so each score belongs to the intended target token.

**Example.** The assistant generates a calculator call, receives `391`, and generates a final answer. Its tool-call and final-answer tokens receive policy-loss terms. The calculator's `391` remains visible as context but is not reinforced as though the assistant generated it.

**Follow-up: Does masking an observation mean zero gradient everywhere at that position?** No. Later action predictions can backpropagate through contextual computation. The mask controls which decisions are directly scored, not every internal gradient path.

## 18. What would you do if training suddenly became unstable?

**Answer.** I would first check data and loss correctness: reward attachment, action masks, ending reasons and behavior-policy probabilities. Then I would examine rollout lag, ratios, gradient norms and the actual update size. Samplers can fall behind the learner, and clipping cannot make arbitrarily stale data on-policy again.

**Example.** Increasing queue depth causes older rollout versions to reach the learner. Probability ratios jump even though reward distributions look similar. I cap accepted lag under the training protocol and test whether independent quality and update behavior recover.

**Follow-up: Can I use the inference engine's log-probability field directly?** Verify its convention. Temperature and top-p alter the behavior distribution; mixing transformed sampling probabilities with incompatible learner probabilities changes the estimator and may lose required support.

## 19. How should rollout failures and retries be handled?

**Answer.** Separate task failure from missing measurement and preserve the original records. Retry recoverable infrastructure work under a bounded policy without silently replacing failed attempts until they pass. For mutable tools, score recovery and side effects as well as the final text.

**Example.** A test booking commits, but its response times out. A retry using a new operation identity creates a duplicate. The workflow needs status reconciliation or a stable idempotency identity; deduplicating its stored score cannot undo the duplicate booking.

**Follow-up: What must a checkpoint preserve?** Model and optimizer state plus relevant RNG/data position, policy/reward versions, rollout identities and outstanding operations. Weights alone do not reproduce a distributed training run or undo external writes.

<a id="10-reliability-and-evaluation-complete-the-learning-loop"></a>
<a id="follow-up-questions-with-direct-answers"></a>

## 20. How do you know reinforcement learning actually helped?

**Answer.** Compare checkpoints on independent tasks with trustworthy graders and matched inference budgets. Measure success, critical failures, invalid outputs and resource costs, repeating stochastic tasks where useful. Quantify uncertainty at the appropriate task/source level rather than treating related attempts as independent problems.

**Example.** Training reward rises, but fresh coding tasks have unchanged pass@1 and longer outputs. I inspect weak tests, leakage and verbosity incentives before declaring a capability gain. Selecting the best of many attempts must include the selector's actual success and total cost.

**Follow-up: What does pass@k tell you?** Whether at least one of k sampled attempts succeeds under the protocol. It does not show that a deployed selector can identify it, or that repeated actions are safe.

<a id="a-focused-practice-pass"></a>

## A two-minute answer to practice

“Reinforcement learning starts with the model's own attempts. I would define the environment, allowed actions, resource budget and trusted reward before choosing an optimizer. For math that might be a canonical final-answer check; for code it means isolated execution with reliable tests. A grader outage stays separate from a wrong answer.

“The update reinforces sampled actions that perform better than a baseline. Return includes future feedback; advantage compares it with expected return. PPO controls incentives relative to the behavior policy, but clipping is not a hard probability bound. GRPO uses same-prompt comparisons instead of a learned critic and needs informative reward differences. The fixed reference used for KL is distinct from the policy that collected the latest batch.

“For agents, I would preserve action masks, tool observations and ending semantics, then diagnose failures using the actual trace. I would track rollout staleness and side effects as well as loss. Finally, I would require independent, budget-matched task improvement. Higher reward alone may mean we trained a better grader exploit.”

Continue with [agent evaluation questions](43_agentic_eval_fundamentals.md), review [LLM systems questions](41_llm_systems_fundamentals.md), or return to [the two-week plan](../73_night_before_review/TWO_WEEK_PLAN.md).
