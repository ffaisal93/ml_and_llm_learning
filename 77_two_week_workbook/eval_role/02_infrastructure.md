# Evaluation infrastructure: debugging failures and shortening a six-hour suite

A benchmark is a measurement system. Its workers, queues, caches, parsers, and aggregation rules can change the reported score even when the model stays the same. In an infrastructure interview, explain both how you make the run finish and how you establish that its result is trustworthy.

## Q1. “What was the last infrastructure failure in your benchmark, and how did you debug it?”

### What the interviewer wants to learn

They are testing whether you can move from an unexpected number to evidence about its cause. A good answer distinguishes an actual model regression from a failure in data loading, execution, judging, or reporting. It also shows that you can contain an incident, recover safely, and prevent recurrence.

Use a real incident from your own work when answering. The following incident is an **illustrative example**, with invented numbers. It is a pattern to study, not a claim about your experience. If you have not operated a large benchmark, say so and explain how you would investigate this scenario.

### A clear spoken answer

> “I would start by separating model quality from measurement reliability. In this example, a pass rate suddenly fell after we increased worker concurrency. The run also had more rate-limit errors and missing judgments. I would freeze the run configuration, inspect coverage and per-stage traces, and replay a small set of affected cases. The underlying bug was that exhausted infrastructure retries became ordinary failed answers. I would invalidate the aggregate, repair the status model and retry policy, and rerun the missing work with the original case IDs. I would verify that every expected case has one accepted terminal result before publishing a replacement report. Finally, I would add coverage gates and fault-injection checks so the same issue cannot silently lower future scores.”

### Walk through the example

**First, identify the symptom and contain it.** Suppose a 10,000-case benchmark normally reports about 80% success. A new run reports 72%. Do not immediately roll back the candidate model or tune its prompt. Mark this run as untrusted and stop using it for release decisions. Preserve its manifest, logs, and artifacts before rerunning anything.

A run manifest is the small, immutable description of what was measured: dataset version, ordered case IDs, candidate version, prompt version, judge version, rubric version, decoding parameters, tool/environment version, and runner commit. Without that record, a “rerun” can accidentally test a different experiment.

**Next, check denominators before reading model outputs.** Imagine that 9,000 cases completed, and 7,200 of those passed. The other 1,000 encountered exhausted rate-limit retries. The broken reporter counted all 1,000 as model failures:

$$
\text{broken reported success} = \frac{7{,}200}{10{,}000}=72\%.
$$

The completed-case pass rate is instead:

$$
\text{success among completed cases}=\frac{7{,}200}{9{,}000}=80\%,
\qquad
\text{execution coverage}=\frac{9{,}000}{10{,}000}=90\%.
$$

That arithmetic explains the apparent drop, but it does **not** establish that the full benchmark score is 80%. The missing 1,000 cases might be systematically longer or harder. Publish coverage and mark the quality estimate incomplete until those cases are recovered or an explicit missing-data policy is applied.

**Then localize the failure.** Compare the healthy and broken runs by stage: input loading, model generation, tool execution, judgment, result persistence, and aggregation. Look at request rate, tokens per minute, response codes, queue age, latency percentiles, attempts per case, and affected slices. Did failures begin exactly when concurrency increased? Do long-context cases fail more often? Did the model output exist while its judgment was missing?

Trace a single failed case end to end using `run_id`, `case_id`, `sample_id`, and `attempt_id`. A useful trace has separate spans for queue waiting, provider call, parsing, and storage. Otherwise a 60-second “model call” could actually contain 55 seconds waiting for a connection. OpenTelemetry explains how spans connect operations within a request in its [tracing documentation](https://opentelemetry.io/docs/concepts/signals/traces/).

**Form and test a concrete hypothesis.** Here the hypothesis is: “The new concurrency exceeds a shared provider quota; synchronized retries amplify the overload; the reporter converts retry exhaustion to a model failure.” Replay a small affected sample at the previous concurrency, inspect the actual error classes, and compare persisted result records. Also inspect whether both the SDK and the worker retry: three attempts at each layer can become nine provider calls for one logical task.

**Fix the cause and the measurement semantics.** Use a shared request/token limiter, bounded concurrency, timeouts, bounded retries, and backoff with jitter. Honor the provider's retry guidance when present. Retry transient failures; surface authentication, schema, and configuration failures for intervention. Retry budgets prevent a damaged service from receiving unlimited duplicate work. AWS discusses why retries can worsen overload and why a timeout does not prove a remote side effect failed in its [timeouts and backoff guidance](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/).

Persist distinct statuses such as `completed`, `infra_error`, `invalid_judgment`, and `cancelled`. Within `completed`, store the actual pass/fail judgment. A valid generated answer that fails the task is a model failure. A missing answer caused by a benchmark worker crash is an infrastructure failure. If service availability or a response-time deadline is itself part of the benchmark's product contract, report that outcome under the predefined availability metric as well; do not silently change the contract after seeing the result.

**Recover and prove that the recovery worked.** Reschedule incomplete logical tasks, preserving case and sample IDs. Deduplicate accepted results using a uniqueness constraint on the logical task identity. Keep all attempts for diagnosis, but count one accepted result per expected task. A worker can crash after the remote service completed a request and before the result was stored. This design gives idempotent result acceptance; it does not promise that the provider was called exactly once or billed only once.

Finally, reconcile expected versus accepted task IDs, confirm no duplicates, compare a healthy replay with the previous runner, and inspect difficult slices. Test rate limits, provider timeouts, malformed judge responses, worker termination, and a crash immediately after persistence. The lasting improvement is that a partially broken benchmark can no longer present itself as a complete measurement.

### Adapt this to your own experience

Tell the story in this order: intended measurement, visible symptom, affected decisions, evidence, root cause, repair, verification, prevention. State only outcomes you actually measured. “We added retries” is weak because it says nothing about the cause or correctness. “We found that missing judgments were entering the failure denominator, repaired the status model, and reconciled all case IDs before reissuing the report” explains the engineering judgment.

## Q2. “Your evaluation suite takes six hours. How would you speed it up?”

### A clear spoken answer

> “I would first ask whether we need faster feedback during development or a faster final certification run. Then I would profile the critical path, including queue time and retries. I would remove repeated work through correctly versioned artifacts and caches, parallelize independent cases within provider and token limits, batch where supported, and fix stragglers. I would introduce a small regression suite for quick feedback while keeping the full suite for release decisions. After each optimization, I would compare coverage, case-level scores, critical slices, and release decisions against the original runner. A faster run is useful only if it still measures the intended behavior.”

### Step 1: Measure where the six hours go

Record both wall-clock time and total work. Wall-clock time is how long the engineer waits. Total worker-seconds and tokens measure resources consumed. Twenty workers can reduce elapsed time while increasing cost. In a pipelined system, add the durations along the critical path; do not add overlapping stage totals and call the sum the runtime.

For a simple **invented serial baseline**, suppose the measured stages do not overlap:

| Stage | Elapsed minutes | First question to investigate |
|---|---:|---|
| Dataset loading and preprocessing | 30 | Can unchanged inputs be prepared once? |
| Candidate generation | 180 | Is execution sequential or provider-limited? |
| Judgment | 90 | Are we rejudging unchanged artifacts? |
| Retries and avoidable waiting | 45 | Are limits or retry policies causing wasted time? |
| Aggregation and report creation | 15 | Are we repeatedly scanning large artifacts? |
| **Total** | **360** | **Six hours** |

Do not promise to divide all 360 minutes by the worker count. Suppose the generation stage becomes four times faster, while everything else is unchanged. The new runtime is:

$$
T_{\mathrm{new}}=30+\frac{180}{4}+90+45+15=225\text{ minutes}.
$$

The speedup is $360/225=1.6$, even though generation itself improved fourfold. In Amdahl's law, if fraction $f$ of the original time can improve by factor $s$:

$$
\text{speedup}=\frac{1}{(1-f)+f/s}.
$$

Here $f=0.5$ and $s=4$. This is a planning model, not a guaranteed production runtime. Once generation stops dominating, judging or quotas may become the bottleneck.

### Step 2: Eliminate repeated work without reusing the wrong result

Store candidate outputs separately from judge outputs. A judge-prompt change should normally require rejudgment, not regeneration. A candidate-model change requires new candidate outputs. A change to formatting in the report should require neither.

A generation cache key must cover every input that can affect generation: case content, prompt, model snapshot, decoding parameters, requested random sample/seed, tools, retrieval snapshot, and environment version where relevant. A judgment key must also cover the exact candidate output, reference content, rubric, judge snapshot, and judge decoding settings. Hash a canonical representation instead of joining strings ambiguously.

A fixed seed is not a universal guarantee of deterministic provider output. The cache records a particular observation. If the experiment needs independent repeated samples, include `sample_id` in the logical identity so caching does not collapse ten requested observations into one. If the objective is to measure live tool behavior or freshness, replaying an old environment response changes the experiment; separate replay-mode and live-mode results.

### Step 3: Increase useful concurrency within real limits

Independent cases can run concurrently. Steps inside one stateful agent trajectory often cannot: the next action depends on the previous tool result. Parallelize across cases first. Use a bounded queue so producers cannot fill memory faster than workers consume tasks.

Concurrency limits and rate limits solve different problems. A semaphore caps in-flight work. A rate limiter caps starts or tokens over time. Many fast requests can exceed requests-per-minute limits even with low concurrency. A few huge requests can exceed tokens-per-minute limits. Use both controls when needed.

A rough throughput bound is:

$$
q \leq \min\left(R,\frac{B}{\bar t},\frac{c}{\bar L}\right),
$$

where $q$ is requests/second, $R$ is the request-rate quota, $B$ is tokens/second quota, $\bar t$ is charged tokens/request, $c$ is concurrency, and $\bar L$ is seconds/request. These are planning averages; burst windows, variable lengths, separate input/output quotas, and shared account usage require headroom and measurements.

For example, with $R=2$, $B=4{,}000$, $\bar t=2{,}000$, $c=12$, and $\bar L=8$, the bound is $\min(2,2,1.5)=1.5$ requests/second. Raising concurrency beyond 16 cannot exceed the other two bounds in this simplified example. Unbounded concurrency creates a larger queue of rate-limited requests.

For self-hosted inference, inspect GPU utilization, memory, batching, padding, and length distribution. Grouping similar lengths may reduce wasted padding. Dynamic batching can improve throughput, but measure latency and numerical or decoding differences. Do not truncate long examples merely to make the timer look better unless the benchmark contract is deliberately changed and the new result is labeled accordingly.

### Step 4: Control stragglers, retries, and repeated failures

Checkpoint each accepted result. After a crash, resume missing logical tasks rather than restarting all completed work. Use a separate queue for expensive cases so one long agent episode does not hold up every short task. Set explicit per-call and per-episode time budgets appropriate to the benchmark. Preserve timeouts as explicit outcomes under the agreed metric.

Investigate p95 and p99 stage latency as well as the mean. A single stuck worker can dominate the end of an otherwise fast run. Bounded retries and jitter reduce synchronized retry bursts. Backpressure means slowing the upstream producer when downstream capacity is exhausted, rather than accumulating unlimited work.

### Step 5: Offer fast feedback and maintain full coverage

Create a small deterministic smoke suite to catch broken parsing, missing credentials, and obvious regressions. Add a development suite that covers common cases, known historical failures, and important risk slices. Run the full versioned suite before a release and on a scheduled cadence as appropriate.

A ten-minute subset can tell an engineer that a change is obviously bad. Passing it does not establish the full suite's quality level. Report the suite identity, coverage, and uncertainty. If cases are sampled for an estimate of production performance, use a documented sampling design and appropriate weights. A hand-picked adversarial set answers a different question from a representative production sample.

### Step 6: Validate that “faster” still means “correct”

Compare the old and new runner on identical case IDs and frozen inputs. Check task completion, labels, score differences, critical slices, retries, resource cost, and release-gate decisions. For stochastic generation, repeat observations or use a suitable paired experimental design; do not require byte-identical text as proof of equivalence. Compare uncertainty against a predefined tolerance. Recheck the full suite after changes that affect scheduling, caching, timeouts, or numerical execution.

## Q3. “What does a reliable benchmark architecture look like?”

![Benchmark architecture: manifest and queue, generation, stored outputs, judging, reconciliation, and reporting.](assets/benchmark_pipeline.svg)

Start with an immutable dataset and run manifest. A planner expands the manifest into logical tasks. A durable queue feeds bounded generation workers. Workers save raw candidate outputs before a separate judging stage. Judges save structured scores and rationales. A reconciler compares accepted result IDs with the planned IDs; only then does the report builder calculate aggregates and uncertainty.

Draw telemetry beside every stage and artifact storage beneath generation and judgment. An annotation/adjudication path handles invalid judgments or disputed labels. Every artifact points back to its case, sample, configuration, and code version.

The separation makes recovery cheaper: a judging outage does not discard candidate generations. It also makes changes attributable: a new rubric reuses candidate outputs but produces a new judgment version. The report must expose infrastructure completion and model-quality outcomes separately. Otherwise a queue outage can look like a model regression, or a silently skipped hard slice can make the score look better.

## Q4. “How would you design checkpointing and caching?”

Treat checkpointing as progress recovery and caching as reuse of a semantically equivalent computation. A checkpoint says, “This planned task already has an accepted result.” A cache says, “This particular computation was observed before and this experiment permits reuse.” The distinction matters when running repeated stochastic samples or live-environment evaluations.

Use a stable logical task ID and a separate attempt ID. Persist each attempt's error or response, then atomically accept one valid terminal result for the logical task. Make duplicate deliveries safe using a uniqueness constraint or conditional write. Record which accepted result was reused and why.

Do not cache an infrastructure error as if it were a durable answer. Do not reuse generations after an untracked prompt or retrieval change. For side-effecting tools, isolate the environment or use explicit idempotency support; deduplicating a report cannot undo a duplicate purchase or message.

## Q5. “Why did more workers make the benchmark slower?”

More workers help only while there is unused downstream capacity. Once they saturate provider quotas, a database connection pool, network bandwidth, or GPU memory, they add contention. Retries can then amplify load. A burst of workers may all receive rate-limit responses, sleep for the same period, and retry together.

I would plot throughput, latency, error rate, and tokens against concurrency using a fixed workload. If throughput flattens while latency and retries rise, I have passed the useful operating region. I would cap concurrency near the efficient region, add rate limiting and backpressure, and spread retries with jitter. I would inspect account-wide usage because two individually reasonable jobs can overload their shared quota.

For self-hosted models, also inspect out-of-memory recovery and batching behavior. The goal is completed valid cases per second at acceptable cost, not the largest worker count.

## Q6. “How do you distinguish flaky model behavior from flaky infrastructure?”

Keep raw outputs and stage-specific outcomes, then repeat the right part of the experiment. Rejudging the same frozen answer measures judge variation. Regenerating an answer against a fixed environment measures generation variation plus residual execution effects. Replaying a frozen trajectory through deterministic checks tests the scorer. Repeating a live tool workflow includes environment variation and should be labeled that way.

Compare which layer changes. If the candidate output is unchanged but the label changes, investigate the judge or scorer. If provider calls never complete, investigate execution reliability. If completed outputs differ in task success, estimate the model's success distribution rather than deleting inconvenient failures as “flaky.”

For inherently stochastic tasks, report the number of trials and uncertainty at the case or task-group level. A single rerun that passes is insufficient evidence that the original failure was infrastructure noise.

## Q7. “What should happen if 5% of the cases fail to execute?”

First report 95% coverage, identify the missing cases, and determine whether failure is concentrated in a slice. Never quietly drop them and present the remaining score as a complete result. Retry recoverable infrastructure failures under the original configuration and bounded policy. If the run remains incomplete, apply the benchmark's predefined release rule; for a critical release gate, incomplete evidence may block the release.

Show bounds when useful. If 760 of 950 completed cases pass out of 1,000 expected cases, completed-case accuracy is 80%. Across all expected cases, the possible pass rate ranges from 76% if all 50 missing cases fail to 81% if all pass. These bounds make no assumption about why the cases are missing.

Keep availability metrics separate when the product contract includes them. A deliberately defined end-to-end deadline failure can be a valid benchmark outcome; a broken internal exporter is a different event.

## Q8. “How do you know a performance optimization did not corrupt the benchmark?”

Define invariants before optimizing: identical planned case IDs, unchanged task inputs and scoring contracts, one accepted result per planned sample, valid output schemas, and complete traceable artifacts. Use a small frozen dataset with known expected results to test the runner itself. Include injected timeouts, duplicate deliveries, malformed judgments, and worker crashes.

Then compare the old and optimized execution on a representative workload, including long cases and rare critical slices. Use paired case-level comparisons so easier inputs cannot explain an apparent improvement. Check both quality and execution metrics. An aggregate score can remain unchanged while two important slices move in opposite directions.

Finally, distinguish optimizations that preserve the experiment from deliberate approximations. Reusing a valid unchanged artifact can preserve it. Reducing samples, shortening contexts, using a cheaper judge, or dropping slow cases changes the evidence and requires separate validation and labeling.
