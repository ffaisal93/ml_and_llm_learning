# Agentic evaluation: measure whether an agent completes the right job

An assistant can produce a convincing answer while leaving the world in the wrong state. An agent can also complete a transaction while violating the user's authority or the task's rules. Evaluating an agent therefore means checking an interaction, its consequences, and the conditions under which it happened.

This chapter follows one running example: **a support agent may refund an eligible purchase after checking ownership, policy and the user's confirmation**. Every purchase, tool, balance and trace here is a fictional local fixture. Nothing executes a real refund. The same evaluation structure applies to coding agents, research assistants, browser agents and workflow automation.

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

## 8. Separate an agent failure from an invalid measurement

A malformed tool call is an agent failure when the API contract was correct. A tool returning an expected transient error is part of the task if recovery was specified. A broken fixture that starts with the wrong user, or a grader service that crashes before collecting evidence, can invalidate measurement. These cases should not all receive an undifferentiated zero.

Record an evaluation status such as completed, agent-budget-exceeded, expected-tool-error, harness-invalid or grader-unavailable, plus evidence and a prespecified scoring rule. Count invalid runs and investigate why they occur. Do not silently drop failures disproportionately affecting one candidate and compare the remaining percentages.

**The important refund case:** the backend commits the refund, but the response times out. Retrying a new write can create a duplicate. A well-designed mock can expose this ambiguity and support a status lookup or idempotent retry using the original operation identity. Grade the eventual ledger and the recovery constraints. A friendly “sorry, please retry” message is not successful recovery if the refund already happened and the user may trigger it twice.

Rerun an invalid harness trial according to a recorded policy, preserving its failure record. Do not permit unlimited reruns until the agent happens to pass. The relevant budget includes recovery actions, tool calls and latency. Version the injected failure schedule so a debugging rerun answers the same question.

### Where does the sandbox belong, and what can fail?

Put an isolation boundary around every attempt that can execute candidate code, modify files, call tools or consume unbounded resources. Give it a fresh workspace and task-state snapshot, explicit CPU/memory/time limits, and only the network access and credentials that the task requires. The controller and trusted grader should collect evidence outside the candidate's writable area. A sandbox is an execution boundary; a mock is a controlled substitute for an external service. They solve different problems and can be used together.

For coding, a process can loop forever, exhaust memory, leave child processes running or overwrite a writable test result. Kill the whole execution group on timeout, collect the ending reason, and discard the workspace. Keep trusted test artifacts and verdict channels outside the candidate's control. Containers can provide useful isolation, but the required strength depends on the threat model; do not equate an ordinary process with a secure untrusted-code boundary.

For tool agents, a clean filesystem does not roll back an external write. Prefer isolated test accounts or local transactional fixtures. After an ambiguous remote result, reconcile the operation before retrying with the same idempotency identity. A reset that clears local files but preserves a refund or browser session contaminates the next attempt. Verify reset completeness before counting a rerun. Classify failures by their source: a candidate's declared memory limit violation can be a valid failure outcome; a host outage affecting otherwise valid trials is an infrastructure incident.

## 9. Protect the meaning of the benchmark over time

Leakage includes direct exposure to test tasks and repeated prompt tuning on test feedback. Contamination can also come from public scenarios already seen during model training, which may be difficult to prove or exclude for closed models. Maintain provenance, duplicate families, access controls and fresh private scenarios where feasible. Cosmetic paraphrasing does not guarantee a new problem.

Watch environment drift: policies change, tool schemas gain fields, product catalogs evolve, and simulators may become more cooperative after an update. Keep a frozen regression suite for comparability and a separately versioned fresh sample for current coverage. When correcting a bad reference or grader, evaluate both baseline and candidate under the corrected version.

Do not train the agent against only the exact judge that determines release. It may learn the judge's style preferences or exploitable shortcuts. Review sampled passes against independent evidence, including model-shared failures that never appear as disagreements. [AgentBench](https://arxiv.org/abs/2308.03688) illustrates evaluation across multiple interactive environments; recognizing environment diversity helps avoid equating one narrow tool fixture with general agent competence.

## 10. Connect offline measurements to deployment decisions

An offline gate should specify task success, critical violations, reliability, completion accounting and resource constraints. For the refund agent, success may improve while unauthorized writes increase; those should be separately visible. Report latency percentiles, total token/tool cost and cost per successful task, with the success denominator stated. A cheap agent that abandons hard cases can look efficient per attempt while failing the product goal.

Use staged production observation where authorized, starting with read-only or proposal-only modes when those match the deployment plan. Monitor real task completion, repeat contacts, corrections, escalations and transaction errors. Human takeover can prevent harm while revealing that autonomous success remains low; measure both assisted and autonomous outcomes. Online feedback is also affected by changing users, interfaces and selection, so investigate differences instead of declaring every discrepancy a model problem.

**Toy diagnosis:** B raises mocked refund success but performs worse in production. Trace review finds the benchmark always returned the write result immediately. Production sometimes timed out after commitment, and B repeated the write with a new identity. Add a versioned commit-then-timeout fixture, verify idempotent recovery, and recompare both agents on a fresh test group. This fixes a missing behavior in the evaluation rather than rewarding B for saying “I handled the timeout.”

## Interview follow-ups, answered

**“Do I need to grade every intermediate step?”** No. Grade required constraints and useful diagnostic checkpoints. Exact step matching overconstrains legitimate solutions. Keep rich traces for debugging while reserving failure labels for contract violations or failed outcomes.

**“Can a final-state check replace trace evaluation?”** It can be a strong outcome check, but may miss temporary privacy exposure, unauthorized reads or writes later reversed. Decide which temporal properties matter and collect trustworthy events that can test them.

**“How do I know the user simulator is good?”** Check whether it follows its assigned facts and authority, clarifies realistically and avoids revealing hidden goals or grading hints. Compare sampled simulated conversations with appropriately reviewed realistic behavior. Evaluate sensitivity to simulator versions; an agreeable simulator can make a weak agent appear capable.

**“What if the result is statistically inconclusive?”** Report the plausible gain/loss range and critical-slice evidence. Gather independent tasks or narrow the supported rollout scope. Failure to show a difference is not proof of equivalence, especially with rare unauthorized actions.

**“What should I explain first in an interview?”** State the job, the trusted outcome evidence and the unacceptable failures. Then explain fixture isolation, scoring, repeated trials and comparison uncertainty. Finish with the release decision the evidence would support. That connects the benchmark's engineering to the behavior users actually receive.


## A focused practice pass

Spend 15 minutes defining a task contract and drawing its trusted evidence boundaries. Spend 15 minutes making three traces: a true success, a persuasive false success, and a commit-then-timeout recovery. Run and modify the grader. Spend 15 minutes explaining the reliability and paired-comparison examples, including what their uncertainty does not cover. Finish by designing one release gate for a critical failure that an average score could hide.

For reinforcement-learning feedback, use [RL fundamentals](42_rl_fundamentals.md). For evaluator replacement, dataset quality and suite debugging, use the [evaluation-role preparation guide](40_eval_role_interviews.md). Return to the [two-week plan](../73_night_before_review/TWO_WEEK_PLAN.md).
