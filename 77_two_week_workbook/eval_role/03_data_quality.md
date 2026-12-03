# Benchmark data quality and trustworthy conclusions

A benchmark is a measuring instrument. Its score is useful only if the tasks represent the intended capability, the answers can be judged reliably, and the result supports the decision you want to make. A dataset with clean JSON can still measure the wrong thing.

All numbers in the worked examples below are illustrative. They are not measurements of a particular product or model.

## Q1. How do you assess the quality of the data in a benchmark?

### An answer you can say aloud

“I start with what decision the benchmark must support: for example, whether a support assistant can answer policy questions correctly using the current documents. Then I check task coverage, the reliability of the expected answers, leakage and duplication, and whether the data is current. I audit a stratified sample manually and measure quality by slice, rather than relying on a single cleanliness score. I also version the dataset, rubric and collection process. If an important slice has too few examples, or reviewers cannot consistently apply the rubric, I treat the benchmark as incomplete even if every row passes validation.”

### First define what success means

Suppose a support assistant answers, “You can return this product within 30 days.” The answer sounds good, but whether it is correct depends on the product, purchase date, region, and policy version. A benchmark item should contain enough context to make that judgment possible.

Write the intended capability in one sentence: **answer a customer's policy question correctly from the supplied policy snapshot, cite the supporting passage, and ask for clarification when required facts are absent.** Now correctness, evidence, and appropriate abstention are separate dimensions. Fluent wording alone cannot earn a pass.

This is **construct validity**: does the measurement capture the capability you claim to measure? If the assistant can pass by memorizing generic return policies, a retrieval benchmark may actually be measuring prior knowledge. Include cases where the supplied policy differs from common assumptions, and verify that removing the relevant document changes what a valid answer can say.

![Benchmark data workflow: define capability, collect by slice, verify references, split related groups, freeze and monitor.](assets/data_quality.svg)

### Check coverage against the real use case

Create a coverage table before collecting thousands of examples. Useful dimensions include intent, language, document length, ambiguity, tool requirement, answerability, and severity of a wrong answer. Obtain realistic frequency estimates from an appropriate sample of permitted product traffic when available. When traffic is unavailable, document that the initial mixture is a design assumption.

Keep two reporting views. A **traffic-weighted score** estimates performance on the chosen traffic distribution. A **stress-test score** measures deliberately oversampled difficult or dangerous cases. Both matter, but they answer different questions.

For disjoint strata $s$, a traffic estimate is:

$$
\widehat{Q}_{\mathrm{traffic}} = \sum_s w_s\widehat{Q}_s,
\qquad \sum_s w_s = 1.
$$

Here $w_s$ is the estimated share of traffic in stratum $s$, and $\widehat{Q}_s$ is the measured pass rate there. These weights are not automatically the fraction of examples you collected. If slices overlap, do not simply sum them: define disjoint weighting strata and report overlapping diagnostic slices separately.

**Worked example.** Imagine traffic is 80% simple lookup, 15% multi-document reasoning, and 5% unanswerable questions. The respective pass rates are 95%, 70%, and 40%. The weighted result is:

$$
0.80(0.95)+0.15(0.70)+0.05(0.40)=0.885.
$$

The overall score is 88.5%, but the assistant handles only 40% of unanswerable questions correctly. If unsupported answers cause costly mistakes, the release should have a separate gate for that slice. Rebalancing the benchmark to one-third of each task changes the unweighted score to 68.3%; it does not mean the model changed. The measurement mixture changed.

### Audit the expected answers and the rubric

A reference answer is evidence to inspect, not an unquestionable fact. Check that it is supported by the actual context, valid for the recorded date, and complete enough for the rubric. For open-ended tasks, store acceptable alternatives and disqualifying mistakes rather than demanding one exact wording.

Have independent reviewers label a stratified sample without seeing model names or each other's labels. Inspect disagreement by dimension. Reviewers may agree about factual correctness but disagree about whether a missing citation is fatal. That pattern suggests an unclear scoring rule. A domain expert may be needed when the dispute concerns the underlying facts.

Report the number reviewed, disagreement rate, adjudication process, and unresolved cases. Do not silently delete ambiguous examples to improve agreement: some ambiguity is realistic and should test whether the system asks a clarifying question. Remove an example when it cannot support a defensible judgment under the intended task, and record why.

### Check independence, duplication and leakage

Start with schema validation: required fields, unique IDs, valid labels, readable source documents, and references that point to existing evidence. Then search for exact and near duplicates. Different strings may express the same task; twenty paraphrases from one document are not twenty independent tests of generalization.

Split related records together. Depending on the deployment goal, the unit may be a customer, conversation, source document, repository, task template or time window. A random row split can place the same underlying problem in both prompt-development and final-test sets. Group-based splitting makes that dependence visible.

Keep model-training leakage distinct from local development leakage. You can audit your own tuning data and access logs. You usually cannot prove that a closed model never saw a public benchmark during pretraining. State that uncertainty, check accessible overlap signals, and include fresh private tasks or temporal holdouts where appropriate. Rewording a familiar problem does not prove decontamination.

### Make the benchmark maintainable

Each release should identify the dataset version, collection window, source snapshot, rubric version, known limitations, and intended uses. Record who may see hidden examples and what happens when a wrong reference is discovered. Dataset documentation is a practical handoff mechanism; the [Datasheets for Datasets paper](https://arxiv.org/abs/1803.09010) proposes documenting motivation, composition, collection and intended use.

Freeze the evaluation manifest for a comparison. If a reference changes, re-score both candidate and baseline on the corrected version. Keep a stable regression set and a fresh sample for new behavior. Otherwise, a rising score may reflect an easier or more familiar dataset rather than a better system.

### A small executable audit

This standard-library example catches structural defects and two simple forms of split leakage. It deliberately does not claim to detect semantic duplicates or pretraining contamination. `source_group` represents the independence unit chosen for this particular evaluation.

```python
from collections import defaultdict
import hashlib
import json


def fingerprint(text):
    # Conservative normalization: ignore case and repeated whitespace.
    normalized = " ".join(text.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def audit(rows):
    required = {"id", "split", "source_group", "prompt", "label"}
    allowed_splits = {"development", "test"}
    allowed_labels = {"answerable", "unanswerable"}
    seen_ids = set()
    prompt_splits = defaultdict(set)
    group_splits = defaultdict(set)
    problems = []

    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            problems.append(f"Row {position}: expected an object")
            continue

        missing = required - row.keys()
        if missing:
            problems.append(f"Row {position}: missing {sorted(missing)}")
            continue

        # These fields are strings in this small demonstration schema.
        if any(not isinstance(row[key], str) or not row[key].strip()
               for key in required):
            problems.append(f"Row {position}: empty or non-string field")
            continue

        if row["id"] in seen_ids:
            problems.append(f"Duplicate ID: {row['id']}")
        seen_ids.add(row["id"])

        if row["split"] not in allowed_splits:
            problems.append(f"Invalid split: {row['id']}")
            continue
        if row["label"] not in allowed_labels:
            problems.append(f"Invalid label: {row['id']}")

        prompt_splits[fingerprint(row["prompt"])].add(row["split"])
        group_splits[row["source_group"]].add(row["split"])

    for digest, splits in prompt_splits.items():
        if len(splits) > 1:
            problems.append(f"Prompt crosses splits: {digest[:12]}")
    for group, splits in group_splits.items():
        if len(splits) > 1:
            problems.append(f"Source group crosses splits: {group}")

    return sorted(problems)


rows = [
    {"id": "a", "split": "development", "source_group": "policy-1",
     "prompt": "What is the return window?", "label": "answerable"},
    {"id": "b", "split": "test", "source_group": "policy-1",
     "prompt": "WHAT is the return window?", "label": "answerable"},
]

print(json.dumps(audit(rows), indent=2))
```

The example reports both a prompt and a source group crossing splits. Fix the split at the group level, then repeat the audit. Passing this script is the beginning of review; it says nothing about whether the reference is correct or the task mixture is realistic.

## Q2. Can we generate the entire benchmark with an LLM?

Synthetic data is useful for filling known gaps: unusual tool errors, controlled changes in a policy, or examples with an intentionally missing fact. I would start with a specification of the behavior to test and vary meaningful factors systematically. I would then verify that the task is solvable, the reference is correct, and the generated variants actually differ in the intended way.

The danger is circularity. A generator can produce tasks that match its own habits, supply its own flawed answers, and then serve as the judge that approves them. Generating ten thousand examples does not remove that shared bias. I would use independent checks such as executable outcomes, source evidence and expert review, and retain a separate set of realistic human-origin tasks.

For example, generate policy questions from a fixed policy snapshot, but require every reference to cite the supporting clause. Include intentionally unanswerable cases and inspect whether the generator accidentally invents supporting facts. Report synthetic and natural-task results separately before deciding whether a combined number has a useful interpretation.

## Q3. Two expert annotators disagree. Which label becomes ground truth?

I would first identify the kind of disagreement. A factual dispute needs evidence or an appropriately qualified adjudicator. Different interpretations of “helpful” need a clearer rubric or a representation of legitimate preferences. A missing fact may mean the item has no single defensible label.

For a coding task, passing the relevant tests may resolve a dispute about correctness. For a summary, both annotations may reflect valid tradeoffs between completeness and brevity. Forcing those into a hard label can hide useful uncertainty. Depending on the task, store multiple acceptable answers, label distributions, or an “ambiguous” status with an explanation.

I would revise the instructions using a development sample, train reviewers on the revised examples, and then measure agreement on a fresh sample. I would report agreement by dimension and class. A high aggregate agreement can coexist with poor agreement on rare harmful errors. Majority voting is a procedure for combining opinions; it does not establish truth when reviewers share the same misunderstanding.

## Q4. How many examples do you need to test a rare failure?

First define the failure probability and the sampling population. If independent representative trials each have failure probability $p$, the probability of observing at least one failure in $n$ trials is:

$$
P(\text{at least one failure})=1-(1-p)^n.
$$

For a 1% failure rate, reaching a 95% chance of seeing at least one requires:

$$
n\geq\frac{\log(0.05)}{\log(0.99)}\approx 299.
$$

Seeing one failure is much easier than estimating its rate precisely. With zero failures in 300 independent trials, the one-sided 95% upper bound is approximately $3/300=1\%$. You have not shown zero risk. For stronger claims, calculate an interval or a powered test for the actual decision threshold.

Correlated paraphrases from one template do not provide the same evidence as independent scenarios. Also distinguish the population rate from a targeted adversarial test: finding five failures in fifty deliberately difficult attacks is valuable, but 10% is not automatically the rate in ordinary traffic.

## Q5. Our benchmark score is 98%. Is the benchmark finished?

A high score could mean a capable system, an easy benchmark, a narrow task mixture, leaked answers, or a lenient judge. I would inspect remaining failures, compare against simple baselines, and check whether the score predicts product outcomes. A retrieval-free baseline doing equally well is a warning if the benchmark is supposed to measure retrieval.

I would preserve the existing set as a regression test, then add a separately versioned challenge set based on documented capability gaps. Examples might require longer dependencies, conflicting evidence, tool recovery, or calibrated abstention. The new tasks should remain realistic and have reliable scoring; difficulty alone is not a useful objective.

When introducing the new version, run old and new systems on both versions. This bridge distinguishes progress from a change in measurement. I would keep the fresh hidden set protected from iterative tuning. Repeatedly optimizing the same “test” turns it into development data even when nobody explicitly trains on its labels.

## Q6. Offline scores improved, but users are less satisfied. What do you do?

I would check the comparison before explaining the model. Were the deployed model, prompt, retrieval index and tool configurations the ones tested? Did traffic, outages or logging definitions change? Next I would examine slices and user journeys rather than immediately collecting more of the same benchmark data.

A system may be more factually correct but much slower. It may improve common questions while failing an important customer segment. A benchmark may reward detailed answers while users want concise actions. Those are different failure hypotheses, each requiring different evidence.

I would sample unsuccessful production sessions, label the failure types with appropriate privacy controls, and add representative cases to a development set. Then I would validate the revised metric against a fresh set or a controlled online experiment. Online satisfaction is also noisy and can reflect interface changes or selection bias. The goal is to explain the discrepancy and improve the measurement, not automatically declare either offline or online evidence authoritative.

## Q7. How do you evaluate multilingual quality fairly?

I would define the intended languages, locales and tasks first. Translating an English benchmark is a useful starting point, but it can preserve English-specific assumptions and unnatural wording. Some tasks require local knowledge, dialect understanding, code-switching, or documents originally written in the target language.

I would combine reviewed translations with native tasks, use qualified reviewers, and apply a shared conceptual rubric with language-specific examples. Review both reference answers and the judge: a judge that handles English well may mis-score a correct answer in another language. When possible, include objective checks for dates, numbers and executable results to reduce dependence on style judgments.

Report sample counts and uncertainty per language and important slice. An aggregate dominated by English can hide severe problems elsewhere. Equal language weighting and traffic weighting answer different questions, so label them explicitly. If one language has only twenty examples, I would avoid a precise ranking and prioritize additional evidence before making a deployment claim.

## Q8. What makes data quality different for an agent benchmark?

An agent task includes an environment, not just a prompt and an answer. The initial database, available tools, permissions and simulated time determine whether the task is feasible. A reference trajectory can be misleading because several different action sequences may reach the same valid outcome.

For a booking task, I would specify initial inventory and user authorization, then check final state: exactly one valid booking, the correct price, and no unauthorized charge. I would also score constraints along the path, such as whether the agent exposed private data or exceeded its budget. A plausible final message cannot compensate for a wrong database update.

Reset each run to an isolated snapshot, record tool and environment versions, and validate reset behavior itself. Include controlled failures such as a timeout after a successful write. Distinguish an infrastructure failure that invalidates a trial from a tool failure the agent was expected to handle. Repeated trials can measure stochastic reliability, but they should not silently change the task's starting conditions.

## Q9. How do you prevent benchmark gaming and overfitting?

I would separate feedback that helps developers improve from evidence reserved for final decisions. Developers need a visible development set with useful diagnostics. A hidden holdout should have restricted access, an evaluation schedule, and enough freshness that repeated submissions do not reveal every weakness indirectly.

I would inspect shortcut baselines. Can a model predict the label from answer length, a particular phrase, document source or formatting? Does changing only the order of options change the result? Does the judge reward polished language despite an incorrect fact? Counterexamples should alter the suspected shortcut while preserving the intended answer, with human review to confirm that preservation.

Hidden tests alone do not solve the problem: a flawed metric can be gamed without anyone seeing its examples. Combine reliable outcome checks, slice analysis and occasional independent audits. When the benchmark changes, preserve versioned results. The objective is reliable measurement of useful behavior, not a permanently secret collection of increasingly obscure puzzles.
