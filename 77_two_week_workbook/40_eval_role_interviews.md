# Evaluation-engineering interviews: from a score to a decision

This part prepares you for practical evaluation roles: how to choose a judge, build a trustworthy benchmark, debug the system running it, and decide what the results justify. It starts with four interview scenarios and expands into **40 answered questions** across four study pages. The emphasis is on explaining the problem, why the obvious shortcut fails, and how to reach a defensible solution.

You do not need to memorize the wording. Learn the chain of reasoning well enough to explain it with a small example. All invented counts and costs are labeled as teaching examples. The infrastructure incident is an illustrative debugging exercise; use your own real experience when an interviewer asks what *you* did.

## Start with the four questions

| Interview question | Start here | What you should be able to explain |
|---|---|---|
| We have a strong LLM judge and a cheaper weak judge. How much can we replace? | [Judge replacement, Q1](eval_role/01_judges.md#q1-you-have-a-strong-llm-judge-and-a-weaker-cheaper-one-how-much-can-you-replace-the-stronger-judge) | Human reference labels, paired errors, risk versus coverage, noninferiority, cost and escalation. |
| What was your last benchmark infrastructure failure? | [Debugging an incident, Q1](eval_role/02_infrastructure.md#q1-what-was-the-last-infrastructure-failure-in-your-benchmark-and-how-did-you-debug-it) | Symptoms, hypotheses, traces, root cause, safe recovery and prevention. |
| Your evaluation suite takes six hours. How do you speed it up? | [Making a six-hour suite faster, Q2](eval_role/02_infrastructure.md#q2-your-evaluation-suite-takes-six-hours-how-would-you-speed-it-up) | Critical-path profiling, valid caching, bounded concurrency, quotas, stragglers and equivalence checks. |
| How do you assess benchmark data quality? | [Data quality, Q1](eval_role/03_data_quality.md#q1-how-do-you-assess-the-quality-of-the-data-in-a-benchmark) | Capability coverage, reliable labels, leakage, independence, realistic weighting and maintenance. |

## The question families

| Page | Importance | Questions and focus |
|---|---|---|
| [1. LLM judges and cheaper replacement](eval_role/01_judges.md) | Very important | **10 questions:** replacement limits, misleading agreement, rubric design, position/length bias, calibration, missing references, judge injection, ranking reversals, distillation and drift. |
| [2. Benchmark infrastructure and speed](eval_role/02_infrastructure.md) | Very important | **8 questions:** incident debugging, six-hour runtime, architecture, caching/checkpointing, overload, flaky behavior, incomplete runs and validating optimizations. |
| [3. Benchmark data quality](eval_role/03_data_quality.md) | Very important | **9 questions:** data audits, synthetic tasks, reviewer disagreement, rare failures, saturated benchmarks, offline/online mismatch, multilingual coverage, agent environments and gaming. |
| [4. Statistics, release decisions and production](eval_role/04_release_decisions.md) | Very important for senior eval roles | **13 questions:** small gains, multiple testing, early stopping, stochastic agents, product mismatch, failure localization, release gates, monitoring, open-ended tasks, annotation budget, RAG, refusal quality and testing graders. |

The pages include worked arithmetic, LaTeX equations, three architecture/workflow diagrams, and small executable Python examples where seeing the calculation helps. Supporting foundations are in [Evaluation metrics and A/B testing](03_evaluation.md), [Evaluating LLM and agent systems](11_agent_evaluation.md), and [ML system design](12_system_design.md).

## A reusable way to answer these questions

Start with the **decision**: what would change because of the evaluation? Replacing a judge, selecting a model, and approving a release require different evidence. Next define the **error that matters** and its denominator: for example, false passes among known-bad answers, rather than an unqualified “accuracy.” Then explain the comparison, the independent data, the uncertainty, and the action you would take under a good or bad result.

For an engineering question, connect those measurement requirements to implementation. “Add workers” needs a quota and backpressure plan. “Cache the results” needs a versioned identity and a rule for repeated stochastic samples. “Use a stronger judge” needs validation against a trustworthy reference. Name the mechanism and explain why it fixes the stated failure.

A good short answer often takes this form:

> “I would first define what decision this supports and what loss is unacceptable. I would measure a frozen baseline and candidate on the same appropriate tasks, keep failures in execution separate from failures of the model, and inspect critical slices. I would quantify uncertainty, then use a predefined rule for rollout, more evidence, or rollback. The main risk I would watch is …”

Fill in that final sentence for the actual question. A memorized framework without a concrete failure mode will sound vague.

## Three practice passes

**First pass: understand the four anchors.** Read the four starting answers and work their numbers yourself. Explain why 95% judge agreement may be misleading, why retry exhaustion can change a denominator, why four times faster generation does not mean a four times faster suite, and why the benchmark mixture can change a score without changing the model.

**Second pass: answer follow-ups without notes.** Give yourself 90 seconds per question. If you use a term such as calibration, noninferiority, idempotence or representativeness, explain it in ordinary language before using its technical name. Then compare your answer with the page and identify the missing mechanism or tradeoff.

**Third pass: do a 45-minute mock interview.** Spend ten minutes on judge replacement, ten on a real debugging story, ten on suite speed, ten on data quality, and five on the release decision. Ask your partner to change one constraint: one-tenth the budget, a new language, a rare critical failure, or a provider version change. Adjust the solution rather than repeating the same checklist.

## Common weak answers and how to repair them

| Weak answer | Explain this instead |
|---|---|
| “The small judge agrees 95%, so replace 95%.” | Agreement is not correctness. Validate a selected routing policy, estimate accepted-case and whole-policy risk, and show replacement coverage at a justified error bound. |
| “Just run the suite in parallel.” | Profile the critical path, estimate provider/token capacity, control concurrency and retries, and verify unchanged measurement semantics. |
| “Clean the data and remove duplicates.” | Check what capability it measures, whether labels are defensible, how tasks were sampled, and whether related examples leak across splits. |
| “The failing rerun passed, so it was flaky.” | Isolate candidate generation, judging, environment and runner behavior; preserve the evidence and estimate variation at the appropriate level. |
| “The new model is one point better, so ship.” | Use paired evidence and uncertainty, compare with a meaningful threshold, and check critical regressions, cost and latency. |

Continue with [LLM judges and replacement policies](eval_role/01_judges.md).
