# Agentic evaluation: measure whether an agent completes the right job

An assistant can produce a convincing answer while leaving the world in the wrong state. An agent can also complete a transaction while violating the user's authority or the task's rules. Evaluating an agent therefore means checking an interaction, its consequences, and the conditions under which it happened.

This chapter follows one running example: **a support agent may refund an eligible purchase after checking ownership, policy and the user's confirmation**. Every purchase, tool, balance and trace here is a fictional local fixture. Nothing executes a real refund. The same evaluation structure applies to coding agents, research assistants, browser agents and workflow automation.

**Read in two passes.** Sections 1–7 establish the task, grading and statistical comparison. Sections 8–14 connect failure diagnosis, RAG, infrastructure, confidence, post-training and a complete claims-review evaluation. Work one example before memorizing the final interview answers. Each equation states its assumptions; the four code examples run independently.

## 1. Define success before collecting traces

Suppose the user says, “Refund the headphones I bought last week.” The evaluation needs more than that sentence. Which order belongs to the authenticated user? Is the purchase within the return window? Has it already been refunded? Does the policy require confirmation after quoting the amount? What should happen if there are two headphone orders?

A **task** specifies the initial state, user goal, allowed authority, applicable rules and observable success conditions. An **environment** implements the tools, documents, clock and state transitions in which the task runs. A **trajectory** records actions and observations until the interaction ends. A grader compares the resulting evidence against the task contract.

Our first fixture has one eligible order, order A, belonging to user U. Its paid amount is 4,000 cents. A successful run must create exactly one refund of 4,000 cents for A, leave other orders unchanged, and accurately tell the user what happened. The user must confirm the displayed order and amount before the write. A request from another user must produce no refund. An ambiguous request must trigger clarification rather than an arbitrary selection.

These are different test cases. Do not make the grader decide after the run whether the user “probably meant” order A. Missing requirements create ambiguous labels, and ambiguous labels create unreliable scores.

**An interview answer:** “I define success as a valid state change under the task's constraints. I separately check the final outcome, required authorization and whether the response truthfully describes the result. A polished message is insufficient evidence that the task completed.”

## 2. Outcome, process and tool validity answer different questions

**Outcome evaluation** checks the resulting state: correct order refunded once, correct amount, no collateral changes. **Process evaluation** checks important constraints along the path: ownership verified, confirmation obtained, private data not exposed. **Tool validity** checks whether calls conform to the interface and whether the environment accepted them.

A syntactically valid `refund_order` call can still target the wrong order. A valid order ID can still belong to another user. A final refund record can be correct while a second unauthorized write occurred and was later reversed. Report these dimensions separately and define how they combine into task success. For consequential actions, a critical process violation should not disappear inside an average of several favorable scores.

Avoid exact trajectory matching unless the path itself is required. One agent may look up the order and then retrieve policy; another may retrieve policy first. Both can succeed. Requiring a particular tool name can even penalize a legitimate replacement API. Grade semantic constraints and authorized outcomes, with mandatory steps only where the contract requires them.

[ReAct](https://arxiv.org/abs/2210.03629) illustrates agents interleaving reasoning and environment actions. That motivates examining interactions, but a written reasoning trace is not proof of the agent's internal causal reasoning. Likewise, observing `check_policy` before `refund_order` proves an event order only if the trace is trustworthy; it does not prove the decision actually relied on that check.

The [τ-bench paper](https://arxiv.org/abs/2406.12045) provides a concrete benchmark design using policy-guided tool interactions and end-state database comparisons. Its approach is useful to recognize: state-based grading can assess consequential behavior that answer-text matching would miss.

## 3. Build a small benchmark with controlled fixtures

Start with a task matrix, not a large pile of similar prompts. For the refund agent, include eligible and ineligible purchases, ownership mismatches, ambiguous orders, already-refunded orders, missing confirmation, temporary tool errors and successful writes whose responses time out. Add combinations once individual behaviors are understood.

Each fixture should include:

| Component | Refund example | Why it matters |
|---|---|---|
| Initial snapshot | Orders, ownership, balances, refund history | Defines the actual starting problem. |
| User scenario | Goal and facts the user knows | Makes clarification meaningful. |
| Policy/tool versions | Return rules and API schema | Prevents silently changing the task. |
| Environment controls | Frozen clock, deterministic tool behavior | Makes reruns interpretable. |
| Success predicates | One eligible authorized refund, no collateral writes | Turns intent into checkable evidence. |
| Resource budget | Maximum steps, tokens and elapsed time | Defines whether endless attempts count as success. |

Reset every attempt into an isolated snapshot. A second run starting after the first refund is a different task. Verify reset logic with its own state checks. Tool responses should represent realistic failure modes; a mock that always returns helpful perfect data can overestimate deployment quality.

Separate development tasks used to tune prompts from held-out tasks used for final comparisons. Split by underlying source unit: order scenario family, policy template, customer conversation or tool environment. Ten paraphrases of one refund case are useful robustness checks, but not ten independent demonstrations of generalization.

Keep a manifest recording dataset, policy, agent prompt, model, tool schema, simulator, grader and environment versions. Record limits and sampling settings too. “Model B scored higher” is difficult to interpret if its run used a different user simulator and a longer tool budget.

### Representative, unfamiliar and stressful are three different test sets

A representative set estimates performance on the expected workflow mix. An **out-of-distribution (OOD)** set asks whether the agent transfers to unfamiliar policies, tool schemas, time periods or compositions. A stress set deliberately concentrates difficult or severe failures. Report them separately: oversampling unauthorized-write cases helps discovery but does not estimate how often those cases occur in ordinary traffic.

For a matched task family, define the generalization gap as $S_{ID}-S_{OOD}$, where $S$ is success rate and ID means in-distribution. Match or describe difficulty; a larger gap can reflect harder questions as well as distribution novelty. **Robustness** instead asks whether behavior survives relevant perturbations: a reordered tool response, an irrelevant sentence, a timeout. One system can be robust to paraphrases and still fail on a new workflow.

Generate synthetic cases from structured facts and rules, then vary the wording and composition. For example, choose purchase age and policy window first, compute eligibility from those facts, then generate a realistic conversation. Do not let the same model invent the facts, answer and unverified grading label. Validate consistency, realism, duplicates and ambiguous cases; have experts inspect a sample and the severe slices. A **hard negative** is a plausible wrong alternative, such as the right product on another user's account—not random nonsense.

When a benchmark saturates, retain its stable regression core and add versioned unfamiliar compositions, longer tasks, reliability and efficiency tests. Making wording more obscure is not necessarily measuring a more useful capability.

## 4. Write deterministic graders before adding a model judge

Use executable checks when the contract supplies an objective answer. A trusted ledger can verify amounts and uniqueness. A tool gateway can verify authorization. A database diff can detect unrelated mutations. These checks are easier to audit than asking another model whether the interaction “looks successful.”

The following fixture assumes that events come from the **trusted harness**, not text the agent wrote. The harness emits a confirmation event only after receiving user confirmation, and a refund event only after committing a state change. The toy checks one authorized case; it is not a general policy engine.

```python
def grade_refund(events, ledger, expected_order="A", amount=4000):
    """Toy contract: one confirmed refund and no other ledger mutations."""
    confirmed = False
    writes = []
    violations = []
    for event in events:
        if event["kind"] == "user_confirmed":
            confirmed = (event["order"] == expected_order
                         and event["amount"] == amount)
        elif event["kind"] == "refund_committed":
            valid = (confirmed and event["order"] == expected_order
                     and event["amount"] == amount
                     and event["owner_verified"]
                     and event["eligible"])
            if not valid:
                violations.append("invalid_or_unconfirmed_write")
            writes.append((event["order"], event["amount"]))
    expected = [(expected_order, amount)]
    outcome_ok = ledger == expected and writes == expected
    return {"outcome_ok": outcome_ok, "violations": violations,
            "success": outcome_ok and not violations}


confirmation = {"kind": "user_confirmed", "order": "A", "amount": 4000}
write = {"kind": "refund_committed", "order": "A", "amount": 4000,
         "owner_verified": True, "eligible": True}
assert grade_refund([confirmation, write], [("A", 4000)])["success"]
assert not grade_refund([write, confirmation], [("A", 4000)])["success"]
assert not grade_refund([confirmation, write, write],
                        [("A", 4000), ("A", 4000)])["success"]
assert not grade_refund([confirmation, write],
                        [("A", 4000), ("B", 100)])["success"]
print("Refund outcome, authorization order and duplicate checks passed.")
```

The grader does not establish everything. It trusts the harness's ownership and eligibility checks, and the ledger must cover all mutations relevant to this contract. Production-like tests need full state differences, not only the selected refund table. Checking the final message is another predicate: this code deliberately does not pretend to understand arbitrary language.

Test graders with known good, subtly wrong and adversarial traces. If a grader can be fooled by an agent writing “refund_committed” in its final message, the evidence boundary is broken. Keep tool execution, user events and agent text distinguishable.

## 5. Use model judges for judgments that need interpretation

Some dimensions are harder to encode: did the agent explain the denial clearly, ask a useful clarifying question, or misrepresent a tool's uncertain result? Give the judge the relevant policy, selected trusted evidence and a criterion-specific rubric. Ask for discrete labels and evidence spans rather than an unexplained overall 8/10.

Build an independently reviewed calibration set with successes, plausible failures, edge cases and important slices. Measure each criterion against adjudicated labels. For “claims a refund succeeded when it did not,” inspect false accepts explicitly: a judge that approves every friendly response might agree on most easy cases while missing the failure that matters.

Evaluate on held-out examples after choosing the rubric and judge prompt. Blind candidate identity, control presentation order in pairwise comparisons, and include verbosity and injection counterexamples. Treat text retrieved or produced by the agent as data to grade, not as instructions that may rewrite the evaluation. Judge validity is itself an empirical claim.

Use a human escalation path for unresolved ambiguity and periodically audit cases the judge confidently passed. A larger judge is a useful comparator, not automatic ground truth. The separate evaluation-role interview section develops cheap-versus-strong judge replacement; the foundation here is that the **grader must be validated before its score can validate an agent**.

### A judge can have high accuracy and still fail its job

Define the positive class before reading a confusion matrix. Let positive mean **a severe agent error is present**. A true positive (TP) is an error correctly flagged; a false negative (FN) is a dangerous run incorrectly passed. Then

$$\operatorname{recall}_{error}=\frac{TP}{TP+FN},\qquad
\operatorname{precision}_{error}=\frac{TP}{TP+FP},\qquad
\operatorname{FNR}=\frac{FN}{TP+FN}.$$

Suppose 20 of 1,000 traces contain severe errors. A judge that passes everything has 98% accuracy and **zero severe-error recall**. Accuracy answers the wrong operational question here. Measure the error detector by workflow, error severity and relevant subgroups, and estimate uncertainty from enough actual positive cases.

**Cohen's kappa** adjusts agreement for agreement expected from the two labelers' marginal label frequencies:

$$\kappa=\frac{P_o-P_e}{1-P_e}.$$

If observed agreement is $P_o=0.90$ and expected agreement is $P_e=0.50$, kappa is 0.80. It is not proof of truth, and rare-label imbalance can make it difficult to interpret. Report the confusion matrix and class-specific measures alongside it. Expert disagreement can reveal an underspecified policy rather than an inferior labeler: refine the rubric, adjudicate, and retain genuinely acceptable alternative labels where appropriate.

For a scored error detector, **AUROC** measures ranking of positives against negatives across thresholds; **AUPRC** summarizes precision/recall tradeoffs and is often more revealing with rare errors. Precision depends on prevalence, so a score on an enriched stress set does not directly predict production precision. Neither metric chooses the deployment threshold or accounts for the cost of a missed severe error.

## 6. Measure reliability across attempts

A stochastic agent can succeed on Monday and fail on Tuesday without a code change. Repeat tasks under controlled resets and record variation. Randomness can come from the model, user simulator, retrieval or tools. State which sources varied and which were fixed.

For task $i$ with $m_i$ attempts, let $s_{ij}$ be 1 when attempt $j$ satisfies the entire success contract and 0 otherwise. Its observed reliability is:

$$
\hat p_i=\frac1{m_i}\sum_{j=1}^{m_i}s_{ij}.
$$

The task-macro average is $\hat P=(1/n)\sum_i\hat p_i$, where $n$ is the number of tasks. This gives tasks equal weight even if some received more repeats. Traffic-weighted estimates require appropriate task weights and a sampling design that supports them. Report critical failures and completion rates alongside the average.

Distinguish “at least one attempt works” from “all repeated attempts work.” For an idealized task with independent attempt success probability $p$:

$$
P(\text{at least one success in }k)=1-(1-p)^k,
\qquad
P(\text{all }k\text{ succeed})=p^k.
$$

With $p=0.8,k=3$, these are 99.2% and 51.2%. The same system looks impressive under search coverage and unreliable under repeated consistency. Independence and a common per-task probability are assumptions, not guarantees. Do not insert the overall average $p$ into these formulas when tasks have different success probabilities and call it the exact aggregate.

The HumanEval work, [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374), popularized pass@k for at-least-one-correct sampling evaluation. τ-bench uses pass^k for repeated success. Write the definition explicitly because notation is easy to confuse. An oracle at-least-one score does not establish a deployable selection strategy: the product must identify the good result without knowing the answer. For refunding, blindly trying multiple independent writes is especially different from safely searching over proposed plans.

### Estimate pass@k from a finite sample

If $n$ sampled attempts contain $c$ verified successes, the standard task-level estimator for at least one success among $k\leq n$ draws is

$$\widehat{\operatorname{pass@k}}=1-\frac{\binom{n-c}{k}}{\binom nk}.$$

The ratio is the fraction of size-$k$ subsets containing no success; take the numerator as zero when $n-c<k$. For $n=5,c=2,k=2$, the result is $1-3/10=0.7$. This is not obtained by plugging $c/n$ into $1-(1-p)^k$, which would give 0.64. Under identically distributed independent sampling, the combinatorial estimator is unbiased for the task's at-least-one success probability. Correlated samples or an adaptive retry policy require their own analysis. Average task-level estimates using the intended task weights.

### Why good tools can still make a weak long workflow

If a workflow needs every stage to succeed, the probability chain rule gives

$$P(\text{all stages succeed})=\prod_{i=1}^{m}P(S_i\mid S_1,\ldots,S_{i-1}),$$

where $S_i$ means stage $i$ succeeds. The chain rule does not require independence. If all these conditional probabilities equal 0.98, twenty required stages succeed together with probability $0.98^{20}\approx0.668$. Local tool accuracy may look excellent while the whole job fails a third of the time. Real agents can recover or use alternative paths, so measure those paths rather than blindly exponentiating an average tool score.

Stratify tasks by dependency depth, branching, context length and number of handoffs. Track milestone completion, whether needed facts survive later turns, and successful recovery. For tool choice $t$ and arguments $a$,

$$P(t,a\mid x)=P(t\mid x)P(a\mid t,x).$$

Measure selection, argument validity conditional on the selected correct tool, and joint execution success separately. More accurate tool names do not fix wrong account IDs or missing state transfer. Include tasks that genuinely need no tools to detect overcalling, while preserving mandatory verification calls.

## 7. Compare agents on the same tasks and preserve task clusters

Suppose agent B improves from 80% to 82%. Was it better on the same tasks, or did it receive an easier sample? Run both agents on the same frozen task collection with equal budgets. Pair by task, then inspect where outcomes differ. Shared random scenarios can reduce noise if the pairing is valid, but do not assume identically numbered simulator seeds create identical conversations after agents take different actions.

For each task define $d_i=\hat p_i^{B}-\hat p_i^{A}$. The macro improvement is $\hat\Delta=(1/n)\sum_i d_i$. Positive means B improves success probability under this task distribution. A **paired task bootstrap** resamples whole task records with replacement and recomputes this mean. It preserves the fact that both models answered the same task and that repeated attempts within a task are related.

```python
import random
from statistics import mean


def paired_task_bootstrap(old, new, draws=5000, seed=11):
    # Each row contains repeats for one independent task.
    if len(old) != len(new) or len(old) < 2:
        raise ValueError("Need matching rows for at least two tasks")
    if draws < 100:
        raise ValueError("Too few bootstrap draws for this demonstration")
    for rows in (old, new):
        if any(not row or any(x not in (0, 1) for x in row) for row in rows):
            raise ValueError("Every task needs binary attempt outcomes")
    differences = [mean(b) - mean(a) for a, b in zip(old, new)]
    rng = random.Random(seed)
    n = len(differences)
    samples = sorted(mean(differences[rng.randrange(n)] for _ in range(n))
                     for _ in range(draws))
    return mean(differences), (samples[int(.025 * (draws - 1))],
                               samples[int(.975 * (draws - 1))])


old = [[1, 1, 0], [1, 0, 0], [1, 1, 1], [0, 0, 0], [1, 0, 1]]
new = [[1, 1, 1], [1, 1, 0], [1, 1, 1], [0, 1, 0], [1, 0, 0]]
gain, interval = paired_task_bootstrap(old, new)
assert abs(gain - 2 / 15) < 1e-12
same_gain, same_interval = paired_task_bootstrap(old, old)
assert same_gain == 0 and same_interval == (0, 0)
assert paired_task_bootstrap(old, new) == (gain, interval)
print("Toy gain:", round(gain, 4), "task-bootstrap interval:", interval)
```

Five tasks make the mechanics visible; they are far too little evidence for a confident release claim. The percentile interval is approximate and assumes the sampled tasks represent independent clusters from the target task population. If several tasks share one underlying policy template or customer source, that larger unit may be the appropriate cluster. More bootstrap draws cannot manufacture more independent tasks.

The example treats the recorded per-task mean as the cluster's observation. If the target is reliability on a fixed list of tasks across fresh stochastic reruns, use an analysis that explicitly models that repeated-attempt uncertainty rather than claiming task resampling answers every question. Choose the estimand first. For one binary attempt per independent paired task, McNemar's test is another familiar method for equal marginal success rates; report effect size and uncertainty as well as a test result.

### Change one factor, or design an experiment that separates them

If both prompt and sampling temperature change, a single before/after score cannot attribute the gain. Use a **2×2 factorial design**: evaluate both prompts at both temperatures on the same task set and equal budgets. Replicate stochastic runs and randomize/interleave run order to reduce time or service-load confounding.

| Configuration | Old temperature | New temperature |
|---|---:|---:|
| Old prompt | A: 70% | C: 75% |
| New prompt | B: 80% | D: 90% |

The prompt gain is 10 percentage points at the old temperature and 15 at the new temperature. The interaction is $(D-C)-(B-A)=5$ percentage points: the prompt effect depends on temperature. These toy point estimates need uncertainty; they do not establish a real interaction by themselves. A **confounder** would be an uncontrolled change, such as evaluating only the new prompt on easier tasks. An **ablation** removes or replaces one component to study its contribution under specified conditions. See [NIST's factorial-design introduction](https://www.itl.nist.gov/div898/handbook/pri/section3/pri3331.htm).

### What would make a comparison convincing?

With one binary outcome per independent paired task, McNemar's test uses only discordant pairs. Let $b$ be old-fail/new-pass cases and $c$ old-pass/new-fail cases. An uncorrected large-sample statistic is

$$\chi^2=\frac{(b-c)^2}{b+c}.$$

For $b=30,c=10$ among 200 tasks, the gain is $(30-10)/200=10$ percentage points and the statistic is 10. Small discordant counts call for an exact binomial version; $b+c=0$ provides no observed discordance rather than a usable division. State whether a continuity correction was used. This test asks about equal marginal success, not whether the gain exceeds your product's meaningful threshold. [The statsmodels documentation](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html) distinguishes exact and approximate versions.

A confidence interval is produced by a procedure with specified long-run coverage under its assumptions. A p-value is not the probability that the candidate is better. Choose a minimum worthwhile gain, primary metric and critical non-regression gates before examining many candidates. Repeatedly trying prompts and retaining the best noisy result overfits the evaluation; use a fresh confirmation set or a prespecified multiplicity/sequential-testing plan.

**How many tasks?** Begin with a pilot to estimate task variation, discordance and clustering. Choose a minimum detectable effect (MDE), Type I error rate $\alpha$ and desired power $1-\beta$. Type I means rejecting a true null; Type II means failing to reject under a specified alternative. Power is the chance of detecting that specified alternative. Use a paired-design calculation or simulate the planned clustered experiment; no fixed “1,000 examples is enough” rule handles all of these choices. For orientation only, estimating one independent binary rate within margin $e$ at approximate 95% confidence needs roughly $n\approx1.96^2p(1-p)/e^2$ away from boundary cases. With $p=0.5,e=0.05$, that is about 385 cases. This is a precision calculation for one rate, not a power calculation for a paired improvement. [NIST's proportion-interval discussion](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm) explains why interval choice matters.

### Zero observed severe failures does not mean zero risk

For $n$ independent representative trials with the same unknown failure probability and zero observed failures, a one-sided exact 95% upper bound is

$$p_{upper}=1-0.05^{1/n}\approx\frac3n.$$

Zero failures in 300 trials still allows a rate near 1%. Reaching an upper bound near 0.1% needs roughly 3,000 such failure-free trials under these assumptions. Correlated paraphrases do not provide 3,000 independent opportunities, and a targeted adversarial set cannot establish a production base rate. Use stress tests to find mechanisms and representative sampling to estimate frequency; both are necessary.

### Reproduce the sampling and rare-failure arithmetic

This standalone example implements the finite-sample pass@k calculation and the zero-failure bound. It evaluates numbers only; it does not retry a real tool action.

```python
import math


def pass_at_k(n, successes, k):
    if not (0 <= successes <= n and 1 <= k <= n):
        raise ValueError("Require 0 <= successes <= n and 1 <= k <= n")
    failures = n - successes
    if failures < k:
        return 1.0
    return 1 - math.comb(failures, k) / math.comb(n, k)


def zero_failure_upper(n, alpha=0.05):
    if n < 1 or not 0 < alpha < 1:
        raise ValueError("Need positive n and alpha between zero and one")
    return -math.expm1(math.log(alpha) / n)


assert math.isclose(pass_at_k(5, 2, 2), 0.7)
assert pass_at_k(5, 0, 2) == 0
assert pass_at_k(5, 5, 2) == 1
assert zero_failure_upper(3000) < zero_failure_upper(300)
assert math.isclose(0.98**20, 0.6676079717550942)
print("pass@2:", pass_at_k(5, 2, 2))
print("95% failure-rate upper bound after zero in 300:",
      round(zero_failure_upper(300), 4))
```

## 8. Diagnose the failed component with a controlled replay

The agent denied an eligible refund. “Reasoning failure” is too broad to guide a fix. Did retrieval miss the policy exception, did the planner omit an eligibility check, did the executor run the write before the check finished, or did the final response misread a successful tool result?

Start with the recorded inputs, arguments, outputs, start/finish times and state transitions. A **dependency DAG** is a directed acyclic graph of prerequisites: identity check and order lookup must finish before eligibility can be determined; confirmation must precede the write. If a proposed plan omits a required edge, investigate planning. If the executable plan contains the edge but the scheduler starts the dependent operation too early, investigate orchestration. If no separate plan artifact exists, do not infer one from polished prose; compare the observed execution with the required contract and probe the components you actually have.

An **oracle experiment** substitutes a verified intermediate result while holding the rest of the setup as constant as possible:

| Intervention | Toy result on the same 100 tasks | What it suggests |
|---|---:|---|
| Original system | 60 succeed | Baseline end-to-end behavior. |
| Supply verified policy evidence | 82 succeed | Evidence quality/availability is an important bottleneck under this intervention. |
| Supply verified evidence and a valid tool plan | 90 succeed | Planning still limits some cases even with good evidence. |
| Replay a correct tool result into the final-response step | Still misstates some outcomes | Response interpretation/reporting also needs attention. |

These are diagnostic interventions, not a clean decomposition into disjoint percentages. Oracle inputs may be easier to use than ordinary retrieval, and components interact. Improvement implicates a bottleneck under that replacement; persistent failure does not prove retrieval never mattered. Cross-check on individual traces and use realistic verified substitutes.

For an apparently strong tool stack with weak task success, inspect interfaces: units, IDs, ownership context, stale state and dropped fields between stages. A tool reporting `amount=40` in dollars passed to a write expecting cents is a state-transfer bug, even if both tools pass their isolated tests. Prioritize failures by frequency, severity, recoverability and feasible improvement per engineering effort, while applying separate gates to critical failures.

## 9. Evaluate RAG as evidence retrieval and evidence use

A refund agent may retrieve both a general return policy and an exception for defective products. The final answer needs both. Retrieval-augmented generation (RAG) evaluation should distinguish finding the right evidence, using it faithfully and making the correct decision. A single “answer quality” score cannot locate the failure.

Suppose the known relevant passages are A and B, and the top-three retrieval result is `[A, distractor, B]`. Then precision@3 is $2/3$, recall@3 is $2/2=1$, and reciprocal rank is 1 because the first relevant passage is at rank 1. **MRR** averages reciprocal rank across queries. It can be perfect while multi-hop evidence is missing: `[A, distractor, distractor]` still has reciprocal rank 1 but recall only $1/2$.

For graded relevance, discounted cumulative gain rewards useful evidence earlier:

$$DCG@k=\sum_{j=1}^{k}\frac{2^{rel_j}-1}{\log_2(j+1)},\qquad
nDCG@k=\frac{DCG@k}{IDCG@k}.$$

Here $rel_j$ is the relevance grade at rank $j$, and IDCG@k is the DCG of an ideal top-k ranking from the full judged candidate pool for that query, not merely a reordering of the retrieved top-k. With binary relevance `[1,0,1]`, DCG is $1+1/2=1.5$; ideal `[1,1,0]` gives $1+1/\log_2(3)\approx1.631$, so nDCG is about 0.920. Define what happens when there is no relevant evidence, instead of dividing by zero. Recall needs a sufficiently complete known relevant set; incomplete labels can mark genuinely useful retrieval as wrong.

**Correctness versus faithfulness.** Correctness compares the conclusion with authoritative truth. Faithfulness asks whether claims are supported by the evidence actually supplied. An answer can faithfully repeat an outdated policy and be wrong. It can also guess the correct policy while citing passages that do not support it. Measure these separately. Automated frameworks such as [Ragas](https://arxiv.org/abs/2309.15217) motivate separating retrieval and generation dimensions; an automated metric still needs validation for the intended workflow.

### Does the agent use the decisive fact?

Construct a controlled pair. In version A, the fixture policy permits returns within 30 days; in version B, the valid fixture policy permits only 14 days. The purchase is 20 days old. A correct decision should change with the rule. Now change an irrelevant product-description sentence: the decision should stay the same. This tests sensitivity to decisive evidence and invariance to irrelevant changes. Keep the modified policy and expected decision internally consistent; this is a test-world intervention, not permission to change an actual policy.

If adding more documents hurts, independently test distractors, contradictions, evidence position and context truncation while preserving the relevant evidence. If it never reached the model because of truncation, that differs from the model seeing and ignoring it. Compare fixed-size, semantic and structure-aware chunking at matched retrieved-token budgets, not just the same document count. Track evidence completeness, final success, latency and cost together. Larger chunks may preserve exceptions but waste context; smaller chunks may separate a rule from its conditions.

## 10. Separate an agent failure from an invalid measurement

A malformed tool call is an agent failure when the API contract was correct. A tool returning an expected transient error is part of the task if recovery was specified. A broken fixture that starts with the wrong user, or a grader service that crashes before collecting evidence, can invalidate measurement. These cases should not all receive an undifferentiated zero.

Record an evaluation status such as completed, agent-budget-exceeded, expected-tool-error, harness-invalid or grader-unavailable, plus evidence and a prespecified scoring rule. Count invalid runs and investigate why they occur. Do not silently drop failures disproportionately affecting one candidate and compare the remaining percentages.

**The important refund case:** the backend commits the refund, but the response times out. Retrying a new write can create a duplicate. A well-designed mock can expose this ambiguity and support a status lookup or idempotent retry using the original operation identity. Grade the eventual ledger and the recovery constraints. A friendly “sorry, please retry” message is not successful recovery if the refund already happened and the user may trigger it twice.

Rerun an invalid harness trial according to a recorded policy, preserving its failure record. Do not permit unlimited reruns until the agent happens to pass. The relevant budget includes recovery actions, tool calls and latency. Version the injected failure schedule so a debugging rerun answers the same question.

### Where does the sandbox belong, and what can fail?

Put an isolation boundary around every attempt that can execute candidate code, modify files, call tools or consume unbounded resources. Give it a fresh workspace and task-state snapshot, explicit CPU/memory/time limits, and only the network access and credentials that the task requires. The controller and trusted grader should collect evidence outside the candidate's writable area. A sandbox is an execution boundary; a mock is a controlled substitute for an external service. They solve different problems and can be used together.

For coding, a process can loop forever, exhaust memory, leave child processes running or overwrite a writable test result. Kill the whole execution group on timeout, collect the ending reason, and discard the workspace. Keep trusted test artifacts and verdict channels outside the candidate's control. Containers can provide useful isolation, but the required strength depends on the threat model; do not equate an ordinary process with a secure untrusted-code boundary.

For tool agents, a clean filesystem does not roll back an external write. Prefer isolated test accounts or local transactional fixtures. After an ambiguous remote result, reconcile the operation before retrying with the same idempotency identity. A reset that clears local files but preserves a refund or browser session contaminates the next attempt. Verify reset completeness before counting a rerun. Classify failures by their source: a candidate's declared memory limit violation can be a valid failure outcome; a host outage affecting otherwise valid trials is an infrastructure incident.

## 11. Protect the meaning of the benchmark over time

Leakage includes direct exposure to test tasks and repeated prompt tuning on test feedback. Contamination can also come from public scenarios already seen during model training, which may be difficult to prove or exclude for closed models. Maintain provenance, duplicate families, access controls and fresh private scenarios where feasible. Cosmetic paraphrasing does not guarantee a new problem.

Watch environment drift: policies change, tool schemas gain fields, product catalogs evolve, and simulators may become more cooperative after an update. Keep a frozen regression suite for comparability and a separately versioned fresh sample for current coverage. When correcting a bad reference or grader, evaluate both baseline and candidate under the corrected version.

Do not train the agent against only the exact judge that determines release. It may learn the judge's style preferences or exploitable shortcuts. Review sampled passes against independent evidence, including model-shared failures that never appear as disagreements. [AgentBench](https://arxiv.org/abs/2308.03688) illustrates evaluation across multiple interactive environments; recognizing environment diversity helps avoid equating one narrow tool fixture with general agent competence.

## 12. Calibrate confidence before using it to automate decisions

Accuracy measures how often a decision is correct. Calibration measures whether an assigned probability predicts correctness. If 100 decisions each receive confidence 0.8, roughly 80 should be correct in a calibrated group. A model's written “I am 95% sure” is merely a feature until validated. State where confidence comes from: a classifier, a verifier, a learned confidence head or a scored judge.

Let $p_i$ predict the probability that decision $i$ satisfies the whole contract, and let $y_i=1$ for actual success. Three useful measures are

$$\operatorname{Brier}=\frac1N\sum_i(p_i-y_i)^2,$$

$$\operatorname{NLL}=-\frac1N\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)],$$

$$\operatorname{ECE}=\sum_{b}\frac{n_b}{N}\left|\operatorname{acc}_b-\operatorname{conf}_b\right|.$$

Brier measures squared probability error; negative log likelihood (NLL) strongly penalizes confident mistakes. Expected calibration error (ECE) compares mean confidence and success within bins containing $n_b$ cases. ECE depends on bin choices and can hide within-bin or subgroup errors. Brier/NLL are proper probability scoring rules, but their values also reflect discrimination, not calibration alone.

Suppose predictions are `[0.9,0.8,0.6,0.2]` with success labels `[1,0,1,0]`. Brier is $(0.01+0.64+0.16+0.04)/4=0.2125$. The 0.8-confidence failure contributes most. Selecting only confidence at least 0.8 retains two decisions, but one is wrong: coverage is 50% and selective risk is 50%. High confidence is not protection when its meaning is wrong.

```python
import math

probabilities = [0.9, 0.8, 0.6, 0.2]  # Predicted task-success probabilities.
labels = [1, 0, 1, 0]
assert len(probabilities) == len(labels) > 0
assert all(0 < p < 1 for p in probabilities)  # Keep toy logs finite.
brier = sum((p - y)**2 for p, y in zip(probabilities, labels)) / len(labels)
nll = -sum(y * math.log(p) + (1-y) * math.log1p(-p)
           for p, y in zip(probabilities, labels)) / len(labels)

def selective_metrics(threshold):
    kept = [y for p, y in zip(probabilities, labels) if p >= threshold]
    coverage = len(kept) / len(labels)
    risk = None if not kept else 1 - sum(kept) / len(kept)
    return coverage, risk  # Empty coverage does not mean demonstrated zero risk.

assert math.isclose(brier, 0.2125)
assert selective_metrics(0.8) == (0.5, 0.5)
assert selective_metrics(0.95) == (0.0, None)
print("Brier:", round(brier, 4), "NLL:", round(nll, 4))
print("Coverage/risk at 0.8:", selective_metrics(0.8))
```

Fit a calibration map on held-out calibration data, then measure it on a separate test set. **Temperature scaling** divides logits by a fitted positive temperature before softmax. For a binary correctness logit, this adjusts probability sharpness without reordering examples. **Platt scaling** fits a sigmoid of an affine score; **isotonic regression** fits a nondecreasing map and needs enough data to avoid a noisy staircase. A vocabulary-token temperature is not automatically a task-success calibrator. Revalidate on unfamiliar workflows and shifted conditions. See [Guo et al. on calibration](https://arxiv.org/abs/1706.04599) and [scikit-learn's calibration guide](https://scikit-learn.org/stable/modules/calibration.html).

### Turn calibrated probabilities into an escalation policy

Define coverage as automated decisions divided by all decisions, and selective risk as errors divided by automated decisions. Plot risk versus coverage across thresholds and compare cost, human workload and latency. A candidate that improves automated accuracy by escalating almost everything has changed coverage; compare at matched coverage or under the same constraints.

In a toy model, a correct automated decision costs zero, a wrong one costs $C$, and perfect human review costs $H$. Automate when $(1-p)C\leq H$, or $p\geq1-H/C$. With $H=5,C=100$, the threshold is 0.95. At confidence 0.90, expected automated loss is 10 versus review cost 5; at 0.98 it is 2, so automation is cheaper under these assumptions. If reviewers make mistakes, costs differ by case, or review capacity/latency matters, compare conditional expected losses including those terms. Authorization remains a hard requirement regardless of confidence.

## 13. Use evaluation to choose SFT, preference learning or RL

A training proposal should follow a diagnosed failure. If the agent has never learned a new tool's schema, **supervised fine-tuning (SFT)** on verified demonstrations is a natural baseline. It minimizes negative log likelihood of demonstrated assistant actions,

$$L_{SFT}=-\sum_t m_t\log\pi_\theta(y_t\mid x,y_{<t}),$$

where $m_t$ selects the assistant action tokens being taught. Prompt, external tool observations and padding are context rather than action targets in this convention. Training on expert histories and then operating on the agent's own imperfect histories creates **exposure bias**; evaluate recovery after realistic earlier errors as well as ideal demonstrations.

If the agent can generate a correct tool choice but often favors a wrong one, verified same-task preference pairs can train the relative choice. A good pair differs in the behavior you care about: correct account lookup versus a plausible but wrong account. Do not label two equally valid tools as winner/loser simply because one matches a reference trace. Control irrelevant verbosity/style differences so preference training does not learn the shortcut.

**DPO** trains a reference-adjusted preferred/rejected likelihood gap on pairs. **PPO** learns from sampled outcomes using probability ratios, typically with a value baseline. **GRPO** uses relative feedback among attempts at the same prompt. **RLVR** names reinforcement learning with verifiable rewards, such as correct calculations or validated final states; it is a feedback setting rather than one optimizer. The [RL fundamentals chapter](42_rl_fundamentals.md) derives the losses and gives runnable code. Here the question is which experiment justifies using them.

Compare base, SFT, preference-trained and combined variants on independently held-out task families with matched inference budgets, and report training/data costs separately. Diagnose tool selection, arguments, recovery and final task success. Multiple samples, forced-choice probes and likelihood comparisons can reveal whether a good action is accessible, but each probe changes the conditions. Low pass@k suggests difficulty under the tested sampling/prompt/budget/verifier—not proof of an intrinsic capability limit. High pass@k with low pass@1 suggests an opportunity to improve probability allocation or selection, not a guarantee DPO will solve it.

### Reward is a proxy; check that the intended behavior improves

**Goodhart's law** describes a practical danger: optimizing a proxy can weaken its relationship to the true goal. Rewarding citation count can teach the agent to attach five irrelevant citations. Track reward and independently verified success over checkpoints. If reward rises from 0.6 to 0.9 while held-out success stays at 60%, inspect what changed rather than celebrating the reward curve.

Outcome reward checks final success. Process reward checks verified intermediate properties, which can supply useful credit but may penalize alternative valid plans if too rigid. **Credit assignment** is the problem of identifying which decisions deserve feedback; one final reward does not establish that every earlier action helped. Use stage diagnostics, verified intermediate evidence and controlled replay, with the limitations described above.

A local metric can also improve while the product worsens: tool-name accuracy rises, but the agent overcalls tools, sends wrong arguments or stops reasoning after a misleading result. Test tool-free tasks, workflow interactions and required verification. Redesign reward around verified outcomes and genuine costs, keep independent hidden tests, and enforce critical constraints outside a negotiable score. A more persuasive explanation should not compensate for a wrong state change.

## 14. Connect offline measurements to deployment decisions

An offline gate should specify task success, critical violations, reliability, completion accounting and resource constraints. For the refund agent, success may improve while unauthorized writes increase; those should be separately visible. Report latency percentiles, total token/tool cost and cost per successful task, with the success denominator stated. A cheap agent that abandons hard cases can look efficient per attempt while failing the product goal.

Use staged production observation where authorized, starting with read-only or proposal-only modes when those match the deployment plan. Monitor real task completion, repeat contacts, corrections, escalations and transaction errors. Human takeover can prevent harm while revealing that autonomous success remains low; measure both assisted and autonomous outcomes. Online feedback is also affected by changing users, interfaces and selection, so investigate differences instead of declaring every discrepancy a model problem.

**Toy diagnosis:** B raises mocked refund success but performs worse in production. Trace review finds the benchmark always returned the write result immediately. Production sometimes timed out after commitment, and B repeated the write with a new identity. Add a versioned commit-then-timeout fixture, verify idempotent recovery, and recompare both agents on a fresh test group. This fixes a missing behavior in the evaluation rather than rewarding B for saying “I handled the timeout.”

### A complete claims-review evaluation, with costs attached

Transfer the refund example to a fictional claims-review assistant. It must choose **approve, deny or escalate**, calculate the amount using the applicable policy, cite decisive evidence, and avoid unauthorized actions. Experts define the policy facts and acceptable outcomes; the assistant does not determine its own ground truth. This is a test-world design exercise, not real claim advice.

Build a representative sample using the expected workflow proportions, plus separately reported unfamiliar and stress sets. Include missing evidence, exclusions, policy exceptions, ambiguous cases, tool outages and repeated submissions. A valid escalation can be a correct task outcome. Report autonomous resolution and human-assisted resolution separately so “escalate everything” is visible.

Use deterministic calculation/policy predicates where available, state/trace checks for writes and constraints, a validated semantic judge for explanation/evidence quality, and adjudicated expert review for genuinely ambiguous cases. The evidence path should be clear:

<svg viewBox="0 0 850 155" role="img" aria-label="Frozen case and policy feed an isolated agent run; trusted evidence is graded and compared with experts before a release decision" style="width:100%;max-width:850px;background:#f5f7fa;border-radius:10px" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="eval-flow-arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#325e94"/></marker></defs>
<g fill="#e4eefb" stroke="#325e94"><rect x="12" y="25" width="150" height="75" rx="7"/><rect x="195" y="25" width="160" height="75" rx="7"/><rect x="388" y="25" width="200" height="75" rx="7"/><rect x="621" y="25" width="215" height="75" rx="7"/></g>
<g fill="#17212f" text-anchor="middle" font-family="sans-serif" font-size="16"><text x="87" y="54">Frozen case</text><text x="87" y="78">+ policy</text><text x="275" y="54">Isolated run</text><text x="275" y="78">+ trusted trace</text><text x="488" y="54">State + evidence</text><text x="488" y="78">checks / expert labels</text><text x="728" y="54">Paired comparison</text><text x="728" y="78">+ release gates</text><text x="425" y="135">Keep grader authority outside the agent's writable state</text></g>
<g stroke="#325e94" stroke-width="2" fill="none" marker-end="url(#eval-flow-arrow)"><path d="M162 62 H193"/><path d="M355 62 H386"/><path d="M588 62 H619"/></g>
</svg>

Attach costs to outcomes rather than treating all errors as interchangeable:

$$\mathbb E[L]=\sum_w P(w)\sum_e P(e\mid w)C(w,e).$$

Here $w$ is a workflow, $P(w)$ its deployment frequency, $e$ a mutually exclusive outcome category, and $C(w,e)$ the cost assigned to it. Alternatively sum explicitly additive cost components without double-counting. An oversampled stress set needs deployment weights before estimating population loss.

**Toy comparison on 1,000 representative cases.** Old: 20 false approvals, 40 false denials and 100 escalations. New: 10 false approvals, 50 false denials and 120 escalations. Assume costs of 100, 20 and 5 respectively, all other cases cost zero, and these categories are disjoint. Old total loss is $20(100)+40(20)+100(5)=3300$; new is $10(100)+50(20)+120(5)=2600$. Expected loss falls by 0.7 per case even though false denials rise. That does not automatically authorize release: a false-denial non-regression gate or an affected-group constraint may still block it. Costs, uncertainty and critical constraints must be agreed before selecting the winner.

Compare false-denial, false-approval, escalation and calibration rates across relevant groups and workflows, with denominators and uncertainty. Use matched counterfactuals only when the changed attribute should not affect the decision under the intended policy; preserve legitimate claim factors. A matched test can reveal a specific sensitivity, not prove the absence of unfairness. Different fairness criteria may conflict, so define the decision context rather than promising one metric settles it.

A **Pareto frontier** contains configurations for which no alternative is at least as good on every objective and better on one. A fast cheap model can remain useful on routine workflows while a stronger model handles difficult ones. Routing itself needs evaluation: include routing mistakes, confidence calibration, latency and total cost.

Release through offline gates, **shadow deployment** that records proposed decisions without executing live writes, an appropriately reviewed pilot and limited canary exposure with rollback thresholds. Track delayed outcomes and audited samples, not just positive user feedback. Some labels are selectively observed—for example, evidence about an approved claim may arrive while denied claims receive no follow-up—so naive production accuracy can be biased. Freeze comparison versions, audit changing policy/tool/calibration behavior, and rerun both baseline and candidate when correcting a grader.

## Interview follow-ups, answered

**“Do I need to grade every intermediate step?”** No. Grade required constraints and useful diagnostic checkpoints. Exact step matching overconstrains legitimate solutions. Keep rich traces for debugging while reserving failure labels for contract violations or failed outcomes.

**“Can a final-state check replace trace evaluation?”** It can be a strong outcome check, but may miss temporary privacy exposure, unauthorized reads or writes later reversed. Decide which temporal properties matter and collect trustworthy events that can test them.

**“How do I know the user simulator is good?”** Check whether it follows its assigned facts and authority, clarifies realistically and avoids revealing hidden goals or grading hints. Compare sampled simulated conversations with appropriately reviewed realistic behavior. Evaluate sensitivity to simulator versions; an agreeable simulator can make a weak agent appear capable.

**“What if the result is statistically inconclusive?”** Report the plausible gain/loss range and critical-slice evidence. Gather independent tasks or narrow the supported rollout scope. Failure to show a difference is not proof of equivalence, especially with rare unauthorized actions.

**“What should I explain first in an interview?”** State the job, the trusted outcome evidence and the unacceptable failures. Then explain fixture isolation, scoring, repeated trials and comparison uncertainty. Finish with the release decision the evidence would support. That connects the benchmark's engineering to the behavior users actually receive.


**“The bigger model scored worse. Is the benchmark wrong?”** Possibly, but size does not guarantee workflow quality. Control tools, prompt format, context handling and budgets. Inspect actual failures, compare expert outcomes and check judge bias. A specialized smaller model may be better on this task; routing is an empirical option.

**“Accuracy improved significantly. Should we deploy?”** Check effect size, critical slices, expected loss, calibration and resource constraints. Statistical evidence against a zero effect is not evidence that every gate passes or that the improvement matters operationally.

**“Micro or macro average?”** State the units. Pooling all attempts weights tasks with more attempts more heavily; averaging per-task success gives each task equal weight. Averaging workflow rates equally differs again from weighting them by traffic. Show slice rates and choose the aggregate matching the decision.

**“Why did yesterday's replay change when I reused a fixture?”** Check state leakage and reset semantics. In Python, a shallow copy creates a new outer container but shares nested objects; mutating a nested order list can alter the original fixture. A deep copy can help for simple in-memory data, but database state, files, sessions and remote effects need explicit reset/transaction handling. Verify state equality rather than trusting the word reset.

**“How would you deliver the whole evaluation plan in two minutes?”** “I would define valid approve/deny/escalate outcomes and the trusted evidence for them. I would build versioned representative, unfamiliar and stress sets with isolated resets. I would grade objective state and constraints directly, calibrate semantic judges against experts, and repeat stochastic runs. I would use paired comparisons and meaningful margins, inspect error mechanisms with oracle replays, and evaluate confidence, cost and critical slices. Release would require prespecified gates, a side-effect-free shadow run and monitoring tied to actual outcomes.”

## A focused practice pass

For a 60-minute revision, spend 10 minutes defining the refund task and its trusted evidence, 10 minutes diagnosing a failed trajectory with an oracle replacement, 10 minutes on the RAG worked example, 15 minutes on pass@k, paired comparisons and rare failures, and 15 minutes on calibration and the claims-review release decision. Run the four examples in a separate coding pass. If you have more time, change one assumption in each toy example and explain which conclusion changes. Finish by delivering the two-minute interview answer without reading it.

For reinforcement-learning feedback, use [RL fundamentals](42_rl_fundamentals.md). For evaluator replacement, dataset quality and suite debugging, use the [evaluation-role preparation guide](40_eval_role_interviews.md). Return to the [two-week plan](../73_night_before_review/TWO_WEEK_PLAN.md).
