# Evaluation-role interviews: one-page preparation guide

**Plan: 20–25 minutes to read, then 15 minutes to practice aloud.** Start with the four main questions. The short follow-ups cover the same domain from other angles, so you can handle an interviewer changing the scenario.

Think of an evaluation as a measuring instrument. You need to trust **what you test, how you score it, and the system running the test**. Then you decide whether the evidence is strong enough to act on.

All numbers below are teaching examples. The debugging story is illustrative; use your own real experience when asked what you personally did.

## 1. Strong judge versus weak judge: how much can you replace?

### Understand the problem

The strong judge costs more. The cheap judge may miss subtle errors. Your goal is to find **how much work can move to the cheap judge while keeping mistakes within an agreed limit**. This might be 80% for simple questions and 0% for high-risk ones. It is a property of the tasks and routing policy, not a universal property of the model.

### Answer you can say aloud

> “I would define the grading task and the mistakes we cannot afford. Then I would compare both judges on the same answers using independently reviewed human labels. I would inspect false passes, difficult categories and uncertainty, rather than only their agreement. I would try a policy where the cheap judge handles validated cases and uncertain or high-risk cases go to the strong judge or a human. I would choose the routing rule on development data and test the frozen policy on untouched data. That gives me the replaceable fraction, its error bound, cost and latency. I would roll it out gradually and keep randomly auditing cheap-accepted cases.”

### Walk through the solution

**First, define the errors.** Suppose the judge checks whether a support answer is backed by company documents. A **false pass** approves an unsupported answer. A **false fail** rejects a supported answer. The former may cause customer harm; the latter creates unnecessary review. Report both, with their denominators.

**Second, create a trustworthy comparison.** Have reviewers apply a clear rubric to representative examples, blinded to model identity. Resolve factual disputes using evidence and retain genuinely ambiguous cases. Keep related conversations or documents in the same split. Use development examples to tune the judge and router; reserve separate examples for final validation. The strong judge is a comparison baseline, not ground truth.

**Third, measure replacement as a policy.** For example: cheap judge first; escalate sensitive account questions, missing-evidence cases and cases a validated error predictor flags. A model saying “I am confident” is not enough: its confidence must predict actual correctness on held-out examples.

**Fourth, put a bound on the added error.** Imagine 2,000 independent test cases. Strong-only makes 120 mistakes; the replacement policy makes 130. The policy adds **0.5 percentage points** of error. Suppose 40 cases become wrong and 30 become correct; the remaining cases have unchanged correctness. Because these are paired observations, those changes and the total sample count determine the uncertainty.

In this example, an approximate one-sided 95% upper bound on added error is **1.19 percentage points**. If the predeclared acceptable loss is 1.5 points, this overall check passes; if it is 1 point, it does not. This is **noninferiority**: showing the plausible loss is smaller than a meaningful limit. “The difference was not statistically significant” does not establish that.

Critical categories still need separate gates. A good overall result cannot excuse dangerous false passes. Correlated examples, small samples and rare events require suitable confidence methods rather than blindly using a normal approximation.

**Finally, calculate actual savings.** If the cheap judge runs on every item and 20% also go to the strong judge:

$$
C_{\text{policy}}=C_{\text{cheap}}+0.2C_{\text{strong}}.
$$

With illustrative costs of 0.002 and 0.04 per judgment, the policy costs 0.010 rather than 0.040: **75% less cost, with 80% fewer strong calls**. Those percentages differ because the cheap judge still runs on everything. Include routing, retries and human review in the real calculation. Escalation can also increase tail latency because two calls happen in sequence.

**What the interviewer should hear:** “At this validated error limit, this fraction can be replaced, with these savings and these exceptions.”

## 2. What was your last benchmark infrastructure failure, and how did you debug it?

### Understand the problem

They want evidence that you can distinguish a model getting worse from a broken measurement system. Tell a real story using: **symptom → evidence → root cause → fix → verification → prevention**. If you have no matching experience, say so and walk through your investigation approach.

### A debugging example to understand

A benchmark's reported pass rate drops from about 80% to 72% after worker concurrency increases. Instead of changing the model prompt, inspect completion and errors first.

There are 10,000 expected cases. Only 9,000 finish; 7,200 pass. The other 1,000 exhaust provider rate-limit retries. The reporter incorrectly treats them as wrong model answers:

$$
\text{reported score}=7200/10000=72\%,\qquad
\text{completed-case score}=7200/9000=80\%.
$$

**Coverage is only 90%.** The completed-case score does not prove the whole benchmark would score 80%: missing cases could be longer or harder.

### How to investigate and solve it

**Contain the problem.** Mark the report incomplete and stop using it for release decisions. Preserve the dataset, model, prompt, judge, environment and runner versions, plus logs and raw outputs.

**Trace affected cases.** Give each run, case, requested sample and attempt an ID. Inspect queue waiting, provider time, parsing, judging and storage separately. Compare failure timing with the concurrency change. Check rate-limit responses, token usage, retries and whether failures concentrate in long examples. Replay a small affected sample at the old concurrency to test the hypothesis.

**Fix execution and reporting.** Bound concurrent calls, enforce shared request/token quotas, and use limited retries with increasing randomized delays. Check whether both the SDK and worker retry: three attempts at each layer can produce nine provider calls. Store `infra_error` separately from completed model pass/fail outcomes.

**Recover safely.** Save results as they arrive and rerun only missing logical tasks. Accept one result per planned case/sample, even if the queue delivers it twice. Keep attempt history. This prevents double counting; it does not guarantee the provider was called or billed exactly once.

**Verify and prevent recurrence.** Reconcile expected IDs against accepted results, inspect affected slices, and inject rate limits, malformed judge outputs and worker crashes into runner checks. Require a documented completeness rule before publishing a quality score.

### Answer shape you can adapt to your experience

> “The symptom was … I first checked whether it was model quality or incomplete execution. The evidence was … The root cause was … I fixed … I verified recovery by … To prevent recurrence, I added …”

Be precise about what you actually did and measured. A hypothetical exercise should remain hypothetical.

## 3. Your evaluation suite takes six hours. How do you speed it up?

### Answer you can say aloud

> “I would first profile where the wall-clock time goes, including queueing and retries. Then I would eliminate repeated work, parallelize independent tasks within provider limits, and address slow tail cases. I would also offer a small development suite for fast feedback while retaining the full release suite. After each optimization I would check that coverage, scoring and release decisions remain trustworthy.”

### Work through the bottlenecks

Suppose a serial run takes 30 minutes loading data, 180 generating answers, 90 judging, 45 retrying/waiting and 15 reporting: **360 minutes**. Making generation four times faster gives:

$$
T_{\text{new}}=30+180/4+90+45+15=225\text{ minutes}.
$$

That is only a **1.6× overall speedup**. Improving one stage cannot remove time spent elsewhere. For overlapping stages, measure the actual critical path instead of adding overlapping durations.

| Action | Why it helps | What must remain correct |
|---|---|---|
| Save candidate outputs separately from grades | Changing the judge need not regenerate every answer | Regrade the exact saved outputs with the new rubric/judge version. |
| Cache unchanged computations | Avoid repeating valid work | Keys include content, model/prompt versions, settings and relevant retrieval/tool/environment snapshots. |
| Run independent cases concurrently | Overlap time spent waiting for remote calls | Use bounded queues, concurrency and shared request/token limiters. |
| Batch compatible requests | Improve throughput where supported | Measure latency and quality; do not silently truncate inputs. |
| Checkpoint each result | Resume after a crash | Preserve case/sample IDs and prevent duplicate accepted results. |
| Investigate the slowest cases | Reduce end-of-run delays | Do not discard hard cases just because they are slow. |
| Use smoke, development and full suites | Get useful early feedback | A small suite passing does not replace full-release evidence. |

**Concurrency is not capacity.** If the provider allows two requests per second, launching 100 workers may just produce retries. Token quotas can be tighter than request quotas. Increase concurrency gradually and plot completed valid cases per second, latency and errors. Stop increasing it when useful throughput flattens.

**Caching must respect the experiment.** If you request ten independent samples, ten cache hits of the same answer are not ten observations. Keep sample IDs distinct. Reusing old live-tool responses may also change what you are measuring. A fixed seed alone does not guarantee identical remote-model outputs.

**Prove the optimization preserved measurement.** Compare old and new runners on the same planned tasks and frozen inputs. Check missing/duplicate results, scores, critical slices, cost and latency. For stochastic outputs, compare behavior with suitable repeated observations and uncertainty; byte-identical text is not the requirement.

## 4. How do you assess benchmark dataset quality?

### Answer you can say aloud

> “I start with what capability and decision the benchmark is supposed to measure. Then I check coverage of real tasks, correctness and clarity of labels, duplication and leakage, freshness, and how confidently results generalize. I combine automated checks with independent manual review. I report important slices and uncertainty, and version the data and rubric so score changes remain interpretable.”

### Six checks, with a reason for each

| Check | What to inspect | Example of a misleading benchmark |
|---|---|---|
| **Does it measure the intended capability?** | Task requirements and shortcuts | A retrieval benchmark that can be passed without retrieving anything. |
| **Does it cover intended use?** | Intent, language, difficulty, ambiguity and risk | Almost all tasks are easy English lookups; production needs multilingual reasoning. |
| **Are expected answers defensible?** | Evidence, rubric clarity, valid alternatives and independent review | A correct answer fails because its wording differs from one reference. |
| **Are examples independent and cleanly split?** | Exact/near duplicates and related-source groups | Paraphrases of the same conversation appear in development and test. |
| **Is the information current?** | Policy dates, tool versions and source snapshots | An answer is scored against an expired return policy. |
| **Is there enough evidence?** | Sample counts, uncertainty and missing slices | Five security examples are used to claim extremely low security risk. |

**Work a simple example.** Suppose traffic is 80% simple lookup, 15% multi-document reasoning and 5% unanswerable questions. The respective pass rates are 95%, 70% and 40%. The traffic-weighted score is:

$$
0.80(0.95)+0.15(0.70)+0.05(0.40)=88.5\%.
$$

The average looks good, yet the system handles unanswerable questions correctly only 40% of the time. Keep a separate gate for consequential failures. An equally weighted mixture of those categories gives 68.3%; changing the mixture changed the score, not the model.

Keep a representative set for population estimates and a separately reported challenge set for difficult failures. For overlapping slices, do not simply add weighted rates: define disjoint weighting groups and use other slices diagnostically.

Automate schema checks, unique IDs, missing evidence and duplicate detection. Then independently inspect a sample for wrong references, ambiguity and shortcuts. Split by the appropriate independent unit—conversation, document, customer, repository or time period—rather than blindly splitting rows.

You can inspect your own development leakage. You usually cannot prove a closed model never saw a public benchmark in pretraining. State that uncertainty and add fresh suitable tasks. Rewording an old question does not establish that it is uncontaminated.

## 5. Likely follow-ups: short answers to understand

These are the remaining 36 questions. Practice explaining the reason behind each answer rather than memorizing the sentence.

### Judges and scoring

**5. Is 95% agreement with the strong judge enough?** No. Both can share mistakes. Compare against independent labels and inspect false passes on known-bad answers. A judge that approves everything gets 90% accuracy on a dataset with 90% good answers while catching no bad ones.

**6. How do you write a good rubric?** Define observable requirements, acceptable alternatives and disqualifying errors. Keep factual correctness separate from style. Ask independent reviewers to apply it and improve unclear rules on development examples before freezing it.

**7. How do you detect position bias?** Judge the same answer pair in both orders and map the decisions back to answer identity. A changed winner indicates order sensitivity. Define whether conflicts trigger review or abstention; they are not automatically genuine ties.

**8. How do you detect verbosity or style bias?** Use reviewed variants that preserve facts while changing repetition or presentation. Check whether scores change for irrelevant reasons. Blind model identity, but recognize that style can still reveal it.

**9. What is confidence calibration?** Among comparable predictions assigned 80% correctness probability, about 80% should be correct. Check this on held-out labels, including important slices. A verbal confidence claim needs validation before it controls routing.

**10. What if no reference answer exists?** Use evidence or executable outcomes when possible. For subjective tasks, define the intended audience and criteria, allow valid alternatives and preserve real preference disagreement. A judge cannot verify private facts it was never given.

**11. Can the answer manipulate the judge?** Yes: candidate text can contain instructions to ignore the rubric. Treat it as untrusted content, separate trusted instructions, validate output format and run adversarial tests. Delimiters alone do not guarantee protection.

**12. What if two judges rank models differently?** Inspect paired model comparisons, human preferences and uncertainty, especially by task and style. Similar overall judge accuracy does not ensure the same release decision. Report an inconclusive comparison when evidence cannot separate candidates.

**13. Can you train a small judge using strong-judge labels?** Yes, but it can inherit the teacher's mistakes. Audit training labels and validate on independent human-reviewed tasks from distinct sources. Teacher agreement is a training diagnostic, not final proof of quality.

**14. How do you detect judge drift?** Keep fixed anchor examples and a fresh labeled audit sample. The first detects changes on known inputs; the second detects new task distributions. Monitor schema errors, false passes, escalation, cost and latency, with a rollback rule.

### Infrastructure and reliability

**15. What is a reliable benchmark architecture?** A versioned task manifest feeds a durable queue, bounded workers, saved raw outputs, a separate grading stage, and a reconciler before reporting. Every artifact has case/sample/version IDs. Separate generation from grading so one outage does not waste both.

**16. How do checkpointing and caching differ?** A checkpoint records accepted progress in this run. A cache reuses a previous computation when the experiment permits it. Both require clear identities, but a completed task is not permission to reuse it as a new independent sample.

**17. Why can more workers make a suite slower?** They can saturate quotas, connection pools, memory or storage. Retries then add load. Measure useful throughput versus concurrency, add backpressure and stop increasing workers beyond the efficient region.

**18. How do you separate model flakiness from judge flakiness?** Rejudge the same frozen answer to measure judge variation. Regenerate against a fixed environment to inspect generation variation. Replay deterministic scorers separately. A passing rerun alone does not explain the original failure.

**19. What if 5% of cases never finish?** Report missing coverage and inspect whether the missing cases form a difficult slice. With 760 passes out of 950 completed and 1,000 planned cases, overall success lies between 76% and 81% before resolving missing cases. Do not silently report 80% as complete.

**20. Can a timeout count as a model failure?** It depends on the predefined contract. Failing the product's response deadline can be a valid availability failure; a broken benchmark exporter is an infrastructure defect. Keep the categories explicit rather than choosing a convenient denominator afterward.

### Data and benchmark design

**21. Can an LLM generate the whole dataset?** It can help create controlled cases and fill gaps, but generator, reference and judge can share the same bias. Verify solvability and evidence independently, and retain realistic independently collected tasks. More synthetic rows do not guarantee more coverage.

**22. What if expert annotators disagree?** Separate factual disputes, unclear instructions and legitimate preference differences. Use evidence or adjudication for facts; revise unclear rubrics; preserve valid alternatives or distributions for genuine subjectivity. Majority voting cannot repair a shared misunderstanding.

**23. How many cases test a rare failure?** For independent representative trials with failure probability $p$, the chance of observing at least one in $n$ trials is $1-(1-p)^n$. A 1% failure needs about 299 trials for a 95% chance of seeing at least one. Estimating its rate precisely requires more evidence.

**24. Do zero observed failures prove safety?** No. With zero in 300 independent representative trials, a one-sided 95% upper bound is about 1%. Correlated paraphrases provide less independent evidence. Targeted attacks measure risk under that challenge distribution, not ordinary traffic prevalence.

**25. What if the benchmark reaches 98%?** Check simple baselines, contamination, grader leniency and production relevance. Preserve it as a regression set and introduce a justified new version for real capability gaps. Evaluate old and new systems on both versions to separate progress from changed difficulty.

**26. How do you evaluate multilingual quality?** Combine reviewed translations with native tasks and qualified reviewers. Validate the judge in each language and report counts and uncertainty. A large English majority must not conceal a badly performing minority language.

**27. What is special about agent benchmark data?** The initial environment, tool behavior, permissions and final state are part of the task. Reset runs to isolated snapshots and allow different valid action paths. Check actual actions and state changes, not only the final message.

**28. How do you prevent benchmark gaming?** Separate visible development tasks from protected final evaluation, inspect shortcut baselines, and audit the grader. Repeatedly tuning against hidden scores can still overfit. Version and refresh evidence deliberately.

### Statistical and product decisions

**29. A model improves from 80% to 81%. Ship it?** Compare the same tasks with pairing and uncertainty, then inspect critical regressions, cost and latency. On 1,000 tasks, 55 fixes and 45 regressions give a one-point gain but an approximate 95% interval of −0.96 to +2.96 points. The evidence is inconclusive about improvement.

**30. We tried twenty prompts and one won. Trust it?** The winner may have benefited from noise. Explore on development data and confirm the chosen candidate on untouched examples. If several confirmatory claims are needed, plan multiple-testing control rather than selecting the nicest result afterward.

**31. Can we stop when results first look significant?** Ordinary fixed-sample tests do not support arbitrary repeated peeking. Use a fixed sample budget or a sequential method designed for the stopping rule. Emergency operational stops are separate from evidence of effectiveness.

**32. How do you evaluate stochastic agents?** Repeat tasks, retain their grouping, and record the attempt budget and selection mechanism. At independent per-attempt success 60%, at least one success in three attempts is 93.6%, while all three succeeding is 21.6%. Neither number alone describes reliable single-attempt service.

**33. Offline scores improved but users are unhappy. Why?** Check configuration mismatch, different traffic, a metric that rewards the wrong behavior, real tool failures and latency. Reproduce failed user journeys and revise the measurement on development data, then validate against fresh evidence. User satisfaction itself can also be noisy or confounded.

**34. How do you locate a failure inside an agent?** Inspect evidence retrieval, tool calls, intermediate state and final synthesis. Replay controlled changes, such as supplying verified evidence, to test a bottleneck hypothesis. Then evaluate the actual fix end to end; an artificial intervention is diagnostic evidence, not a deployment result.

**35. What belongs in a release gate?** Predeclared quality margins, critical-error limits, cost/latency targets and completeness requirements, using versioned data and graders. Follow a passing offline gate with staged rollout and rollback. A cheap aggregate score must not hide consequential failures.

**36. What should you monitor after adopting the cheap judge?** Randomly audit accepted cases as well as escalations. Track error by category, traffic changes, invalid outputs, escalation and cost. Strong/weak disagreement is an investigation signal, not proof of which judge is right.

**37. How do you evaluate open-ended answers?** Define useful observable dimensions for the intended user, validate them with reviewers and allow ties or multiple valid answers. Keep criteria separate so fluent but incorrect text cannot win through presentation. Represent real preference diversity instead of manufacturing certainty.

**38. What if annotation budget is very small?** Spend first on the highest-consequence uncertainty. Use a pilot, representative coverage and targeted critical cases, while reserving independent confirmation data. If the evidence cannot bound a critical risk, narrow the rollout or retain stronger review.

**39. How do you evaluate RAG?** Separate whether retrieval supplied the required evidence from whether the answer used it correctly. Check support, completeness, citations and abstention, then evaluate the whole system. A true statement can still be unsupported by the supplied company documents.

**40. Who tests the grader itself?** Use known-correct and subtly wrong fixtures, valid alternatives, boundary cases and deliberate mutations. Check that a wrong unit or missing required fact changes the grade, while harmless formatting does not. For safety graders, test harmful compliance and unnecessary refusal separately so refusing everything cannot look successful.

## 6. The last five minutes before the interview

Say these four conclusions aloud, then explain one example for each:

1. **Judge replacement:** “I can replace a measured fraction at an acceptable error bound, not just at high agreement.”
2. **Debugging:** “I check completion and denominators before concluding the model regressed.”
3. **Speed:** “I optimize the bottleneck while preserving what the experiment measures.”
4. **Data:** “A valid benchmark needs realistic coverage, defensible labels, independent splits and enough evidence.”

If an interviewer changes a constraint, return to **the decision, the important error, the evidence, the uncertainty and the action**. Explain your next step and why it resolves the uncertainty.

For optional deeper reading: [LLM judge biases](https://arxiv.org/abs/2306.05685), [dataset documentation](https://arxiv.org/abs/1803.09010), and [timeouts, retries and backoff](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/). You can study this guide without opening them.
