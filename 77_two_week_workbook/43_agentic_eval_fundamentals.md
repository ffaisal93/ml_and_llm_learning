# Agent evaluation: interview questions, examples and follow-ups

Each question has an answer you can say aloud, one small example, and an answered follow-up. Start with the answer. Use the example if the interviewer asks “how?” The technical terms are explained where they appear.

**Our running example:** an agent helps customers request refunds. It must check the order and policy, get any required confirmation, and issue the right refund once. The same ideas apply to coding, research and tool-using agents.

For a first pass, read questions **1–5, 8–9, 11–12 and 17–18**. Then continue with the rest. All numbers are toy examples.

## 1. How would you evaluate an agent?

**Answer.** I would check whether it completed the user's task, followed the rules, and left the system in the correct state. I would also measure how much time and money it used. A convincing final message is not enough: I need evidence from the tool results and the actual outcome.

**Example.** The agent says “Your refund is complete.” I check that the correct order received the correct amount, exactly once, after the required confirmation. If no money was refunded, the task failed even though the message sounded right.

**Follow-up: What is a trajectory?** The record of one attempt: what the agent saw, which actions it took, what tools returned, and how the task ended. It helps explain why a task passed or failed.

**Follow-up: What is your main metric?** End-to-end task success. I report critical violations, latency and cost separately so an average success score cannot hide them.

## 2. How would you build a useful benchmark?

**Answer.** I would define the task, starting state, available tools, allowed actions, success conditions and resource limits. Then I would create normal cases, unfamiliar cases and deliberate stress cases. Each attempt starts from a clean state. I would keep development cases separate from the final test set.

**Example.** The refund set includes an eligible order, an expired return, an order owned by someone else, two ambiguous orders, and a refund tool that times out. These test different abilities; 100 paraphrases of one easy case do not.

**Follow-up: Can you use synthetic data?** Yes. Generate the underlying facts and correct outcome from trusted rules first, then vary the wording. Check realism, consistency and duplicates, and have experts review difficult cases.

**Follow-up: What does OOD mean?** Out of distribution: unfamiliar policies, tools or task combinations. Report its score separately from ordinary cases and stress tests.

## 3. Would you grade the final outcome or every intermediate step?

**Answer.** I would grade the outcome and the steps required by the task's rules. I would not require one exact sequence when several valid plans exist. Outcome checks answer “did it work?” Process checks answer “did it respect the constraints?” Both can matter.

**Example.** Looking up the policy before the order can be as valid as doing the reverse. Issuing the refund before required confirmation is invalid, even if the amount is correct.

**Follow-up: Can the final database state tell you everything?** No. It may miss a private-data leak or an unauthorized change that was later reversed. Those need trusted events from the execution trace.

## 4. Every tool is accurate. Why is the whole agent unreliable?

**Answer.** A workflow can fail at any required stage. Small errors accumulate, and information can be lost between tools. I would inspect tool selection, arguments, state transfer and recovery—not only whether each tool works by itself.

**Example.** If each of 20 required stages succeeds with conditional probability 0.98, full success is $0.98^{20}\approx67\%$. Good local accuracy can still produce weak end-to-end reliability.

**Follow-up: Does that calculation assume independence?** The exact chain rule multiplies success probabilities conditional on earlier success. The simple power uses the same conditional probability at every stage. Do not raise an average tool score to a power and assume it predicts the real system.

**Follow-up: What is a state-transfer failure?** One tool returns an amount in dollars, while the next expects cents. Both tools can be correct individually while their connection is wrong.

## 5. How do you separate reasoning, retrieval and orchestration failures?

**Answer.** I would inspect the trace, then replace one suspicious component's output with a verified result. This is an **oracle experiment**: give the system the correct intermediate input and see what improves. For ordering errors, compare required dependencies with actual execution times.

**Example.** The agent wrongly rejects an eligible return. With the correct policy passage supplied, it succeeds. Retrieval or evidence availability is therefore a likely bottleneck to investigate.

**Follow-up: Does that prove retrieval was the only problem?** No. Oracle evidence may be easier to use, and components interact. It identifies a useful lead, not a complete causal explanation.

**Follow-up: Planner or executor?** A plan missing “check eligibility before refund” suggests planning failure. A plan containing that dependency, but an executor ignoring it, suggests orchestration failure. If no separate plan exists, do not invent one from the agent's explanation.

## 6. How would you evaluate a RAG-based agent?

**Answer.** I would check three things: did retrieval find the needed evidence, did the answer use that evidence, and was the final decision correct? This separates retrieval failure from generation failure. I would compare retrieval settings at similar token budgets and measure final task success too.

**Example.** A decision needs policy passages A and B. Retrieval returns `[A, irrelevant, B]`. Precision@3 is $2/3$, recall@3 is $2/2=1$, and the first relevant result is at rank 1. Missing B could still break the decision even with a relevant first result.

**Follow-up: What do MRR and nDCG add?** MRR rewards an early first relevant result. nDCG rewards a well-ordered list using relevance grades. Neither guarantees that all evidence for a multi-step answer was found; recall also needs a known relevant set.

**Follow-up: Correctness versus faithfulness?** Correctness means the conclusion is right. Faithfulness means the supplied evidence supports it. An answer can faithfully repeat an outdated policy and still be wrong.

## 7. More retrieved documents made the answer worse. What would you test?

**Answer.** I would keep the necessary evidence fixed and separately vary distractors, contradictions, evidence position and context length. I would also check whether truncation removed the decisive passage. These changes distinguish “the agent ignored evidence” from “the agent never received it.”

**Example.** The two relevant passages produce the correct decision. Adding eight unrelated passages changes it to a denial. I then add distractors one at a time to find which content or context effect triggers the failure.

**Follow-up: How do you test whether evidence actually matters?** Change a decisive fact and check that the decision changes appropriately. Change an irrelevant detail and check that it stays stable. Keep both test versions internally consistent.

## 8. How would you validate an LLM judge?

**Answer.** I would compare it against independently reviewed expert labels on a held-out set. I would measure which errors it catches and which dangerous cases it incorrectly passes. I would test whether irrelevant features—verbosity, answer order or model identity—change its judgment.

**Example.** Twenty of 1,000 traces contain severe errors. A judge that passes everything has 98% accuracy but catches none of those errors. Its severe-error recall is zero, so it is unsuitable for that job.

**Follow-up: What does recall mean here?** If “positive” means a severe error, recall is $TP/(TP+FN)$: caught severe errors divided by all actual severe errors. Define the positive class before quoting the number.

**Follow-up: How do you test position bias?** Swap the order of two candidate answers while keeping their contents fixed. A preference that flips just because of order suggests bias.

## 9. How much of a strong judge can a weaker judge replace?

**Answer.** I would first define an acceptable error increase, especially for critical failures. Then I would test a routing policy: use the cheaper judge on cases it handles reliably, and send difficult or high-risk cases to the stronger judge or experts. I would validate the whole policy against expert-reviewed labels, not only judge-to-judge agreement.

**Example.** The weak judge reliably handles routine policy checks but misses ambiguous exceptions. I route those exceptions for stronger review, then measure total cost, critical-error recall and coverage on new cases. I would not promise a replacement percentage before measuring it.

**Follow-up: Why isn't agreement with the strong judge enough?** They can share the same mistakes. Audit some agreements as well as disagreements against independent evidence.

**Follow-up: How do you choose what to escalate?** Use validated confidence and risk features, such as policy ambiguity. Tune thresholds on development data, freeze them, then test on held-out cases.

## 10. What if experts disagree about the labels?

**Answer.** I would inspect whether the rubric is unclear, evidence is missing, or multiple outcomes are valid. I would refine the instructions and adjudicate unresolved cases. I would not force a single label when the task genuinely permits alternatives.

**Example.** One reviewer expects denial; another expects escalation because a purchase date is missing. The disagreement reveals a missing rule about incomplete evidence. We clarify that rule before judging the model.

**Follow-up: What is Cohen's kappa?** It adjusts observed agreement for agreement expected from the labelers' label frequencies: $\kappa=(P_o-P_e)/(1-P_e)$. It is useful context, but class imbalance affects it and agreement is not proof of correctness.

## 11. What is the difference between pass@1, pass@k and pass^k?

**Answer.** Pass@1 measures success on one attempt. Pass@k asks whether at least one of $k$ attempts succeeds. Pass^k asks whether all $k$ attempts succeed. The first repeated-sampling measure rewards finding a solution; the second tests consistency.

**Example.** For independent attempts with success probability 0.8, at least one of three succeeds with probability $1-0.2^3=99.2\%$. All three succeed with probability $0.8^3=51.2\%$. The same agent can look strong at finding an answer and weak at being consistently reliable.

**Follow-up: Does high pass@k mean the deployed agent is good?** Only if it can identify and safely use the successful attempt. An evaluator knowing which answer passed is not a deployable selector. Repeating real transactions is also different from sampling proposed plans.

**Follow-up: How do you estimate it from samples?** With $c$ successes among $n$ attempts, use $1-\binom{n-c}{k}/\binom nk$ for $k\leq n$, then average per task. Treat the numerator as zero if fewer than $k$ failures were observed. Its usual interpretation assumes appropriately sampled independent attempts; adaptive retries need separate analysis.

## 12. A new agent scores two points higher. Is it better?

**Answer.** I would run both agents on the same held-out tasks with comparable budgets. I would examine the paired differences and an uncertainty interval, then check whether the gain is large enough to matter. I would also check critical failures and cost, because an average gain may hide a serious regression.

**Example.** On 200 tasks, the new agent fixes 30 old failures but breaks 10 old successes. Its net gain is $(30-10)/200=10$ percentage points. Looking only at the 30 fixes would overstate the benefit.

**Follow-up: Which statistical method?** McNemar's test is useful for paired binary outcomes; its exact version is useful with few disagreements. A paired bootstrap resamples whole task records and recomputes the gain. Keep related attempts or task families together rather than pretending every row is independent.

**Follow-up: What does the confidence interval tell you?** It describes uncertainty under the sampling assumptions. An interval containing zero does not prove equivalence. Statistical significance also does not establish that a gain is practically worthwhile.

## 13. The prompt and temperature both changed. How do you isolate the effect?

**Answer.** I would test all four combinations: old/new prompt crossed with old/new temperature. This is a **2×2 factorial experiment**. Run them on matched tasks, repeat stochastic trials, and keep other settings fixed. It shows whether one change works differently depending on the other.

**Example.** Scores are 70% for both old settings, 80% for only the new prompt, 75% for only the new temperature, and 90% for both new. The prompt helps by 10 points at the old temperature but 15 at the new: a five-point interaction.

**Follow-up: What is a confounder?** An uncontrolled difference that prevents clean attribution—such as testing the new prompt only on easier tasks. An ablation removes or replaces one component to study its contribution under controlled conditions.

## 14. How many evaluation cases do you need?

**Answer.** It depends on the smallest effect worth detecting, task variability, confidence requirements and important failure slices. I would use a pilot to estimate these, then perform a power calculation or simulate the planned comparison. More correlated paraphrases do not substitute for independent tasks.

**Example.** We observe zero severe failures in 300 independent representative trials. The approximate one-sided 95% upper bound is $3/300=1\%$. That is still too uncertain if our acceptable rate is 0.1%.

**Follow-up: Does a stress test estimate production risk?** Usually not directly. It deliberately changes the case mix. Use stress cases to discover failure mechanisms and representative samples to estimate frequency.

**Follow-up: What is statistical power?** The chance of detecting a specified real effect. It depends on effect size and study design; it is not the probability that a reported positive result is true.

## 15. What is calibration, and why does an evaluator care?

**Answer.** Calibration asks whether a confidence score means what it claims. Among cases scored 80% likely to succeed, about 80% should succeed. Accuracy alone does not establish this. Calibration matters when confidence controls automation, routing or human review.

**Example.** The agent labels 100 decisions “90% confident,” but only 60 are correct. It is overconfident. Using 90% as a trusted automation threshold could therefore create many avoidable mistakes.

**Follow-up: Which metrics would you use?** A reliability plot compares confidence with observed success. ECE summarizes gaps within confidence bins. Brier score averages squared probability errors; NLL penalizes confident mistakes strongly. ECE depends on bin choices, and Brier/NLL reflect more than calibration alone.

**Follow-up: How would you fix it?** Fit a calibration map on separate calibration data and test it on new data. Temperature scaling adjusts logit sharpness; Platt scaling fits a sigmoid map; isotonic regression fits a nondecreasing map. A model saying “I'm sure” is not automatically a calibrated score.

## 16. When should the agent abstain or escalate?

**Answer.** When expected automated error cost exceeds review cost, or a required constraint is unresolved. I would compare error rate against the fraction of cases automated. This is a **risk–coverage curve**: reducing coverage may reduce errors, but increases human workload.

**Example.** Suppose a mistake costs 100 and perfect human review costs 5. Automate only when $(1-p)100\leq5$, meaning calibrated success probability $p\geq0.95$. At 90%, expected error cost is 10, so review is cheaper in this toy setup.

**Follow-up: What if humans also make mistakes?** Include their residual error cost, workload and latency. The simple threshold assumes perfect review and fixed costs. Confidence never replaces required authorization.

## 17. Where should the sandbox be, and what failures would you expect?

**Answer.** Put an isolation boundary around each attempt that runs candidate code or changes task state. Give it a fresh workspace, restricted access and explicit time/memory limits. Keep trusted grading evidence outside the agent's writable area. Expect hangs, memory exhaustion, leftover processes and incomplete resets.

**Example.** A coding agent enters an infinite loop. The worker enforces the declared timeout, terminates the execution group and records the outcome. A candidate exceeding its budget is a task failure; the host machine crashing can be an invalid measurement that needs investigation.

**Follow-up: Is a sandbox the same as a mock?** No. A sandbox limits what execution can affect. A mock supplies controlled tool behavior. You can use both.

**Follow-up: Why can reset still fail?** Files may reset while a database or browser session persists. Even a shallow Python copy shares nested objects. Verify the full starting state; copying one container is not a complete environment reset.

## 18. A tool timed out. How should you evaluate recovery?

**Answer.** First determine whether the operation failed or whether its response was lost after success. Test detection, safe retry, state reconciliation and escalation. Count duplicate side effects as failures. Do not assume every timeout means nothing happened.

**Example.** The refund commits, but the response times out. Retrying with a new operation ID creates a second refund. Correct recovery checks status or retries with the same **idempotency key**, so the backend recognizes the original operation.

**Follow-up: What is idempotency?** Repeating an operation has no additional intended state effect. It requires support from the operation/backend, not merely writing the same request twice.

**Follow-up: Should failed evaluations be rerun?** Rerun invalid infrastructure trials under a recorded policy, preserving the failure record. Do not rerun valid agent failures until they pass or silently remove difficult cases.

## 19. The evaluation suite takes six hours. How would you speed it up?

**Answer.** I would measure where time goes: model calls, tools, grading, queueing or setup. Then parallelize independent tasks, batch compatible work, reuse safe immutable fixtures, and cache only results whose inputs and versions truly match. I would keep a small development suite and a full release suite.

**Example.** Profiling shows half the time is spent on serial independent judge calls. Bounded parallelism reduces that section's wall time. I then check that rate limits, failure rates and verdicts remain acceptable rather than assuming faster execution is equivalent.

**Follow-up: What must remain sequential?** Dependent steps inside one agent trajectory. Running “refund” before “check eligibility” to save time changes the task and can violate its rules.

**Follow-up: Can you replace every strong judge with a cheap one?** Only after validation. Speed is useful when the evaluation retains enough sensitivity to the regressions that matter.

## 20. How do evaluation results guide SFT, DPO or RL?

**Answer.** I would diagnose the behavior before choosing a training method. SFT teaches verified demonstrations. DPO favors a verified better response over a worse one. Online RL learns from sampled outcomes or interactions. Compare these approaches on independent tasks with comparable inference budgets.

**Example.** The agent does not understand a new refund-tool schema. I first try SFT demonstrations. If it already produces valid tool choices but often prefers a plausible wrong one, I test preference pairs that isolate that decision.

**Follow-up: Does low pass@k prove a capability gap?** No. Prompting, sampling, budget or the verifier may be limiting it. High pass@k with low pass@1 suggests useful answers are accessible, but does not guarantee DPO will fix selection.

**Follow-up: PPO versus GRPO?** PPO uses a clipped probability-ratio objective, typically with a learned value baseline. GRPO estimates relative advantages from attempts at the same prompt. RLVR means the rewards are verifiable; it names the feedback setting, not one optimizer. See [RL fundamentals](42_rl_fundamentals.md) for the equations.

## 21. Training reward improves, but real task success does not. Why?

**Answer.** The reward may be an imperfect proxy that the agent learned to exploit. I would compare reward with independently verified success across checkpoints, inspect traces and test irrelevant style changes. This is **reward hacking**: improving the measured score without improving the intended behavior.

**Example.** The reward favors answers with citations. The agent starts adding five irrelevant citations and earns more reward, but refund decisions remain wrong. I replace citation count with checks for evidence support and correct outcomes.

**Follow-up: What is Goodhart's law?** Optimizing a proxy can weaken its relationship with the actual goal. It is a reason to audit the proxy, not a reason to avoid measurement.

**Follow-up: Outcome or process rewards?** Outcome rewards score final success; process rewards score intermediate properties. Process checks can help, but should not punish alternative valid plans. Final reward also does not prove every earlier action deserved credit.

## 22. How do you assess benchmark data quality and leakage?

**Answer.** I would inspect label correctness, ambiguity, coverage, duplicate families, provenance and realism. I would hold out underlying task families, not merely different wording. I would keep final-test feedback out of prompt tuning and training, and track dataset, policy, tool and grader versions.

**Example.** Ten cases use the same refund exception with different customer names. Splitting those randomly between training and test exaggerates generalization. I keep the family together and test on genuinely different exceptions.

**Follow-up: Robustness versus generalization?** Robustness means surviving relevant perturbations of a task. Generalization means handling unfamiliar tasks or distributions. Good paraphrase performance does not establish either across every setting.

**Follow-up: What if the benchmark saturates?** Keep a stable regression core, then add versioned harder compositions, reliability tests and efficiency measures. Do not keep changing the test silently.

## 23. How would you design a claims-review evaluation and deployment gate?

**Answer.** Define valid approve, deny and escalate outcomes using expert-reviewed policy facts. Check calculations and state changes directly, use validated semantic grading for explanations, and measure false approvals, false denials and escalation separately. Then compare expected cost and critical non-regression requirements before release.

**Example.** Old system: 20 false approvals costing 100 each and 40 false denials costing 20 each, totaling 2,800. New: 10 false approvals and 50 false denials, totaling 2,000 on the same cases. Lower cost is promising, but the higher false-denial rate may still violate a release gate. This toy comparison excludes other costs.

**Follow-up: How would you check fairness?** Compare relevant error, escalation and calibration rates across groups with denominators and uncertainty. Use matched counterfactuals only when the changed attribute should not affect the decision. One matched test cannot establish that a system is fair overall.

**Follow-up: What if a cheaper model is slightly less accurate?** Compare configurations under explicit risk, latency and cost limits. A Pareto-optimal option has no alternative that is at least as good on every objective and better on one. Routing can help, but include routing errors and costs in the evaluation.

## 24. Offline scores look good. What happens before and after launch?

**Answer.** I would use offline gates, a shadow run, a limited pilot and a canary with rollback criteria. In shadow mode, the candidate observes production inputs and proposes actions without executing live writes. After launch, I would monitor real outcomes, critical failures, latency, cost and changes in policies, tools and confidence quality.

**Example.** Offline tests always returned tool responses immediately. Production sometimes loses the response after a successful refund. Monitoring reveals duplicate attempts; we stop expansion, test the recovery path and compare the corrected agent before resuming.

**Follow-up: Why not trust user feedback alone?** Feedback is selective and may arrive late. Audit representative cases and actual state changes. Human assistance can also hide low autonomous success, so report assisted and autonomous outcomes separately.

**Follow-up: Which average should you report?** State the unit. A task-macro average gives tasks equal weight; pooling attempts gives more weight to tasks with more attempts. A traffic-weighted workflow average answers a different question. Show important slices alongside the chosen aggregate.

## A two-minute interview answer

“I would start by defining what successful, authorized completion looks like and which evidence proves it. I would build versioned tasks with clean starting states, representative cases and separate unfamiliar/stress cases. I would grade objective outcomes directly and validate any LLM judge against experts. I would repeat stochastic tasks and compare candidates on the same tasks with uncertainty, cost and critical-failure gates. When something fails, I would inspect the trace and use controlled component replacements to locate the bottleneck. Before deployment, I would test recovery and shadow behavior, then monitor real outcomes after release.”

For deeper implementation practice, use [the evaluation-role guide](40_eval_role_interviews.md). Return to the [two-week plan](../73_night_before_review/TWO_WEEK_PLAN.md).
