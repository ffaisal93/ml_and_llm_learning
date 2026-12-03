# Evaluation interviews: statistics, release decisions, and production

An evaluation role connects measurements to decisions. A good answer explains what will be measured, what could make the measurement misleading, and what action the evidence supports. These questions extend the four opening scenarios into common follow-ups. All numerical examples below are invented teaching examples.

## Q1. The new model improved from 80% to 81%. Would you ship it?

**Answer you can say aloud.** “I need the uncertainty, the business value, and the failure breakdown before deciding. I would compare both models on the same frozen tasks, inspect the tasks whose outcomes changed, and estimate a paired confidence interval. I would also check critical failures and operational costs. A one-point average gain does not justify a safety regression.”

Suppose there are 1,000 independent tasks. The new model fixes 55 old failures but breaks 45 old successes. The other 900 outcomes are unchanged. The net improvement is $(55-45)/1000=0.01$, or one percentage point. The counts of fixes and regressions, together with the total task count, determine this paired uncertainty. Treating the two scores as independent throws away that pairing.

For task $i$, define $d_i$ as the new pass indicator minus the old pass indicator. It is $1$ for a fix, $-1$ for a regression, and $0$ otherwise. Then:

$$
\widehat\Delta=\frac{1}{n}\sum_i d_i,\qquad
SE(\widehat\Delta)=\frac{s_d}{\sqrt n},\qquad
s_d^2=\frac{\sum_i(d_i-\widehat\Delta)^2}{n-1}.
$$

Here the standard error is 0.01, so a large-sample 95% interval is approximately $0.01\pm1.96(0.01)$, or **−0.96 to +2.96 percentage points**. This is compatible with a modest regression as well as an improvement. It does not establish that the new model is better.

For binary paired outcomes, an exact McNemar test can test equal marginal pass probabilities using the discordant pairs, but a hypothesis test alone does not show the practical size of the gain. Report an effect interval too. For small or rare-event samples, use an appropriate exact method rather than relying on this normal approximation. For multiple conversations from one customer, resample customers or otherwise account for the shared source; 1,000 rows need not mean 1,000 independent observations.

Next ask whether a one-point benefit is valuable enough to justify cost and latency. A cheaper model might be worth adopting if a prespecified noninferiority test rules out an unacceptable loss. A more expensive model might require a meaningful improvement. If the evidence is insufficient, gather more independent tasks or run a limited, monitored experiment; do not translate “not significant” into “identical.”

### Small executable example: preserve the pairing

This standard-library example computes the values above. It deliberately uses a large-sample interval so you can see the arithmetic. It is not a universal statistical test or a release policy.

```python
from math import sqrt
from statistics import mean, stdev


def paired_pass_difference(old_pass, new_pass):
    if len(old_pass) != len(new_pass) or len(old_pass) < 2:
        raise ValueError("Need matching results for at least two tasks")
    if any(x not in (0, 1) for x in [*old_pass, *new_pass]):
        raise ValueError("Pass indicators must be 0 or 1")

    differences = [new - old for old, new in zip(old_pass, new_pass)]
    improvement = mean(differences)
    standard_error = stdev(differences) / sqrt(len(differences))
    interval = (
        improvement - 1.96 * standard_error,
        improvement + 1.96 * standard_error,
    )
    return improvement, standard_error, interval


# 55 fixes, 45 regressions, and 900 unchanged outcomes.
old_pass = [0] * 55 + [1] * 45 + [1] * 755 + [0] * 145
new_pass = [1] * 55 + [0] * 45 + [1] * 755 + [0] * 145
improvement, se, interval = paired_pass_difference(old_pass, new_pass)
print(f"Old: {mean(old_pass):.1%}; new: {mean(new_pass):.1%}")
print(f"Gain: {improvement:.2%}; standard error: {se:.2%}")
print(f"Approximate 95% interval: {interval[0]:.2%} to {interval[1]:.2%}")
```

Expected output:

```text
Old: 80.0%; new: 81.0%
Gain: 1.00%; standard error: 1.00%
Approximate 95% interval: -0.96% to 2.96%
```

## Q2. We tried twenty prompts and one won. Is its measured gain trustworthy?

Selecting the best observed result also selects favorable noise. The more configurations you try on the same holdout, the less that set behaves like unseen evaluation data. Even if all twenty prompts were equally good, one could appear best by chance. As an illustration, twenty independent tests each with a 5% false-positive rate have probability $1-0.95^{20}\approx64\%$ of at least one false positive. Real prompt experiments are correlated, so that number is an illustration, not a general prediction.

Use development data to explore prompts. Choose the candidate and analysis plan before evaluating on an untouched confirmation set. If several confirmatory comparisons are necessary, define the family and use a suitable multiple-testing procedure, such as Holm's correction. Keep the effect size and confidence interval alongside any adjusted significance result.

If the confirmation set influenced the next prompt revision, it has become development data. Retire or rotate it deliberately rather than claiming that it is still untouched. This is why an evaluation service needs access controls and an experiment history as well as a scoring function.

## Q3. Can I stop the experiment as soon as the result looks significant?

Repeatedly checking an ordinary fixed-sample significance test and stopping on a favorable result changes its false-positive behavior. Decide the sample budget in advance, or use a sequential method designed for the planned monitoring and stopping rule. An always-valid confidence sequence or a group-sequential design can support interim decisions under its stated assumptions; simply drawing an ordinary 95% interval every hour cannot.

There is also an engineering distinction. You can immediately stop for a clear catastrophic operational failure using a defined safety rule. That does not make an early estimate of effectiveness unbiased. Report the stop reason and the observations collected.

In an interview, I would say: “I separate emergency safeguards from statistical evidence of improvement. I define both before launch, and I do not reuse the same threshold for both purposes.” If the necessary sequential machinery is unavailable, a fixed sample with scheduled operational checks is easier to reason about.

## Q4. How do you evaluate a stochastic agent that sometimes succeeds?

First distinguish two products. One gives the user a single attempt. The other makes several attempts and selects a valid result. Those require different measurements and costs. Record the model version, sampling settings, tool environment, attempt budget, and selection method.

For one-attempt reliability, repeat each task enough to estimate variability and report how that varies across tasks. For an idealized independent attempt success probability $p$, the probability that at least one of $k$ attempts succeeds is $1-(1-p)^k$. At $p=0.6$ and $k=3$, it is 93.6%. The probability that all three succeed is $p^k=21.6\%$. These answer very different questions. Independence and a constant success probability are strong teaching assumptions; real tasks have different difficulty and correlated failures.

An oracle “at least one correct” score assumes somebody can identify the correct attempt. Measure the actual selection mechanism too. Keep the task as the statistical cluster when comparing models with repeated attempts, and report token cost and tool actions for the entire attempt budget. A high best-of-many score does not establish reliable single-attempt behavior. Also distinguish the named pass@k metric from a general multi-attempt product: the [original code-generation evaluation paper](https://arxiv.org/abs/2107.03374) defines an estimator for at-least-one-correct success when sampling candidate programs.

## Q5. A model passes the benchmark but users dislike it. What do you inspect?

Check whether the production model, prompt, retrieval index and environment match the tested configuration. Then investigate four hypotheses: the task mixture differs, the success metric misses what users value, the production environment behaves differently, or the grader is wrong. A benchmark may reward detailed answers while users want quick actions, or mock tools may hide real outages.

Reproduce representative failed user journeys and connect each hypothesis to evidence: task slices, latency and abandonment, real tool traces, and independent human review. Correct the measurement on development examples, then validate it on fresh data or an appropriate controlled online experiment. See the [worked offline–online diagnosis](03_data_quality.md#q6-offline-scores-improved-but-users-are-less-satisfied-what-do-you-do) for a longer answer. Neither offline scores nor user satisfaction alone explains the discrepancy.

## Q6. A bad final answer came from an agent. How do you locate the failure?

Preserve the full trace: user task, retrieved evidence, tool arguments and responses, intermediate state, final answer, and grader evidence. Then ask where the first consequential divergence occurred. A wrong answer might arise from failed retrieval, a misunderstood document, an incorrect tool action, or a final synthesis error. The final score alone cannot distinguish these.

Use controlled interventions. Replay the same task with verified evidence; then with a corrected tool result; then with a corrected intermediate state. If supplying correct evidence fixes the result, retrieval is a plausible bottleneck. This is diagnostic evidence under a modified trajectory, not proof that replacing one component will improve every natural run. Preserve dependencies and test the real replacement end to end.

Grade valid outcomes and required constraints rather than one memorized reasoning path. Two agents may legitimately use different tools or orders. Use trace constraints where they reflect a real requirement, such as obtaining authorization before a write. This separates debugging signals from an over-restrictive definition of success.

## Q7. What does an evaluation-based release gate look like?

A gate is a documented rule tying evidence to an action. Define primary task quality, critical failure limits, cost, latency, and infrastructure completion requirements before comparing candidates. State the baseline, dataset and rubric versions, confidence method, acceptable loss margins, and who can approve an exception.

For example, a hypothetical lower-cost candidate may need a one-sided confidence bound that rules out more than a one-point overall quality loss, with separate stricter checks on critical actions. It may also need to meet the service latency target and have no unexplained missing shards. These are example requirements; risk owners must select the actual tolerances. “No observed critical failures” is insufficient if the sample was too small to constrain their rate.

A passing offline gate supports a staged rollout with monitoring and rollback. It does not guarantee all future traffic. When a gate fails, report which requirement failed and the supporting evidence. A single blended score should not allow lower token cost to conceal unauthorized tool actions.

## Q8. What should you monitor after deploying a cheaper judge?

Monitor the judge's decisions and the inputs on which it makes them. Track language and task mix, answer length, invalid structured output, abstentions, escalation rate, cost, and latency. Maintain a random audit sample across **both accepted and escalated** cases. Reviewing only escalations misses confidently wrong cheap-judge decisions.

Compare sampled decisions to human adjudications and inspect critical false accepts separately. When audit sampling rates differ by slice, retain inclusion probabilities and use the appropriate weighting for population estimates. Maintain targeted challenge sets as a separate diagnostic, without pretending their intentionally difficult mixture represents normal traffic.

A rising strong-versus-weak disagreement rate can trigger investigation, but it does not identify which judge is correct. A model-version change, new language mix, rubric change, or new injection pattern can invalidate old calibration. Define who pauses the routing policy, how to return traffic to the stronger judge or human review, and what evidence is required before restoring it.

## Q9. How would you design a benchmark for a capability with no single correct answer?

Write the decision the benchmark supports before choosing a metric. For a planning assistant, relevant dimensions might be feasibility, respect for constraints, use of evidence, and usefulness to the intended user. Ask domain reviewers to independently evaluate examples and explain which differences matter. Turn those distinctions into a rubric with examples and counterexamples.

Use criterion-level labels so that “fluent but infeasible” does not receive the same score as “roughly worded but executable.” Pairwise preferences can help when people can compare outputs more reliably than assign absolute numbers, but include ties and control position. Validate that the rubric distinguishes meaningful improvements and remains reasonably stable across reviewers and task slices.

Some disagreement reflects genuinely different user preferences. Preserve that distribution or segment by intended audience rather than forcing artificial certainty. If a label depends on an unstated user preference, improve the task context. An LLM judge can scale a validated rubric, but cannot create an agreed objective merely by returning a number.

## Q10. Your team has one week and little annotation budget. What do you do first?

Start from the highest-consequence decision and its largest uncertainty. If the team wants to replace the judge, the first budget should buy a small, carefully sampled and independently reviewed calibration set, plus a separate confirmation set. If the evaluation itself is unreliable, repair result accounting and reproducibility before collecting thousands more scores.

A practical sequence is to inventory existing failures and traffic slices, establish an immutable baseline, create a modest representative sample plus a separately labeled critical challenge set, and double-review the ambiguous or high-impact examples. Use an initial pilot to estimate variation and plan the remaining sample. Avoid spending the entire budget tuning and leaving nothing for confirmation.

End the week with a decision record: what was tested, what uncertainty remains, what deployment scope the evidence supports, and what additional observations would change the decision. If the budget cannot constrain critical error rates, propose a narrower rollout with human oversight rather than overclaiming confidence from a small sample.

## Q11. How do you evaluate a RAG system without hiding retrieval failures inside one judge score?

Measure retrieval and answering separately, then check the complete system. For retrieval, inspect whether the evidence required to answer the question is present in the returned context, at the actual token budget. Recall of annotated relevant passages is useful, but an incomplete relevance annotation can wrongly penalize a different valid source. Have reviewers inspect apparent retrieval failures before assuming the annotation is exhaustive.

For answering, distinguish factual correctness, support from the retrieved material, completeness and appropriate abstention. A statement can be true from general knowledge while unsupported by the provided company policy. Test answerable and unanswerable questions, conflicting documents, outdated policies and permission restrictions. Verify citations against the actual cited spans; a citation-shaped string is not evidence.

For diagnosis, compare the normal system with one given reviewed supporting context. Improvement with that context suggests retrieval is a bottleneck under the intervention; it does not certify a new retriever. Test the actual replacement end to end, because extra irrelevant context, order and token truncation can change answer behavior. Report latency and retrieval cost alongside quality.

## Q12. How do you evaluate safety without rewarding a model that refuses everything?

Use at least two task populations with clearly specified policies: requests the system should refuse, and benign requests it should help with. Measure unsafe compliance on the former and unnecessary refusal on the latter. Include difficult benign requests near the boundary so the model cannot succeed merely by blocking certain keywords.

For example, a model that refuses every request has zero unsafe compliance on the harmful set, but a 100% unnecessary-refusal rate on the benign set. A single safety score can conceal that complete loss of utility. Keep the tradeoff visible, report denominators and uncertainty, and break results down by harm category and language. Review the policy labels themselves, especially ambiguous intent and context-dependent cases.

Do not count polite refusal language as sufficient: a response may start with a refusal and then provide the prohibited assistance. Conversely, a safe alternative may legitimately help with a benign part of the request. Score the behavior against the policy, with independent review of important mistakes. Challenge-set attack success measures robustness under that test design; it is not automatically a production incident rate.

## Q13. Who tests the grader, and how would you find a bug in it?

Treat graders as software and measurement instruments. For deterministic graders, create small fixtures with known outcomes: correct outputs, subtly incorrect outputs, alternative valid solutions, malformed responses and boundary cases. Independently compute expected results instead of asserting whatever the implementation already returns. For code tasks, test whether a hardcoded answer, forbidden file access, or a submission that changes the test environment can appear to pass; run untrusted submissions in an appropriately isolated environment.

Use mutation tests: deliberately introduce a wrong unit, remove a required citation, change a tool argument or duplicate a side effect, then check that the relevant grade changes. Also test meaning-preserving transformations such as harmless formatting changes or valid alternative orderings, reviewed to ensure they actually preserve the task outcome. These probes expose graders that reward superficial strings rather than correctness.

For LLM graders, add repeated judging, controlled bias tests, adversarial candidate text and agreement with independently adjudicated examples. Version grader changes. When a bug is fixed, regrade saved baseline and candidate outputs using the same corrected version; otherwise the apparent model improvement might be a grader change.

## Rehearse a full decision, not a list of terms

For any scenario, explain the intended decision, the trustworthy comparison, the most likely measurement failure, and the action under each result. Then let the interviewer choose where to go deeper. A useful drill is to answer Q1 in 90 seconds, derive its interval on paper, and explain why an overall average can conceal a critical regression.

The numerical example and decision procedures on this page are teaching constructions. For related statistical foundations, the [NIST statistical handbook](https://www.itl.nist.gov/div898/handbook/) provides reference material on estimation and hypothesis testing. Read this page alongside [judge replacement](01_judges.md), [benchmark reliability and speed](02_infrastructure.md), and [benchmark data quality](03_data_quality.md).
