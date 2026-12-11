# Generating Online Cluster Scheduling Algorithms with Large Language Models: A Trace-Based Evaluation

## Abstract

This work evaluates whether large language models can generate working scheduling algorithms from a written task specification. GPT-6.2 and Qwen3-14B produce Python policies, and a separate controller checks their actions and evaluates the resulting schedules. Two configurations use the same 1,626,015 jobs eligible in July 2024 from the CC-IN2P3 dataset. One uses a shared CPU/RAM pool, an empty initial system, and successful jobs only. The other adds individual nodes, initial work, and competing jobs with other recorded outcomes. Five independent responses are collected from each model for each configuration, without code repair or evaluation feedback. All ten GPT-6.2 programs complete successfully; Qwen produces eight valid programs and two that fail source-code requirements. Median mean waiting time for GPT-6.2 is 37.3% below greedy backfill in the pool and 39.1% below it with nodes. Averaging across its five pooled policies reduces the mean-wait improvement to 14.6% and gives an average policy P95 score 3.1% worse than backfill. The node-series improvements persist under both summaries. GPT-6.2 supplies the best mean/P95 combination in each configuration, but including P99 leaves competing Qwen or backfill policies nondominated. Qwen's pooled outputs closely reproduce backfill, while its valid node policies offer smaller mean-wait improvements at substantial execution cost. The results distinguish useful individual policies from the reliability of an unselected generation and show why scheduling quality requires more than one metric.

**Keywords:** large language models; algorithm generation; online scheduling; workload replay; program validation.

## 1. Introduction

A language model can describe a plausible scheduling strategy without producing a program that actually follows it. Even an executable program may return invalid decisions, make poor use of resources, or take too long to evaluate. These are separate questions, and a useful assessment needs to check them separately.

Online job scheduling provides a suitable setting. At each decision, an algorithm sees waiting jobs and available resources, then chooses a feasible set of jobs to start. Its decisions affect later resource availability and waiting times. A controller can check each returned action directly, while a simulation provides a common workload for comparing different policies.

We define a custom scheduling task using CPU and memory requests from a real workload trace. The task specifies the observations, permitted actions, event ordering, and scoring procedure. The output of each language model is an algorithm expressed as Python code. No model is trained for this task, and the model is not consulted during scheduling.

The study asks two main questions:

1. Can the models produce programs that satisfy the specified interface and resource constraints throughout a complete replay?
2. How good are the resulting schedules compared with strict first-come, first-served scheduling and greedy backfilling?

We also examine differences between independently generated programs, including their computational cost. The experiment is deliberately small: two model families, five attempts per model and configuration, and one month of workload data. Its purpose is to make the generated algorithms inspectable and their performance measurable under explicit conditions.

## 2. Background

Previous work has combined language-model code generation with automatic evaluation. FunSearch uses an evaluator within an evolutionary search over programs, including heuristics for online bin packing [3](https://doi.org/10.1038/s41586-023-06924-6). Evolution of Heuristics similarly generates executable heuristics and improves them through an evolutionary procedure [4](https://proceedings.mlr.press/v235/liu24bs.html). These studies motivate evaluating the behavior of generated programs rather than relying on their accompanying explanations.

The present experiment uses a simpler procedure. Each model receives one request per attempt, and its first response is retained. Evaluation results are not returned to the model. There is no search over revisions or selection of a replacement after a failed attempt.

The data come from the CC-IN2P3 workload release by Cochard and Simon [1](https://arxiv.org/abs/2606.05914v1), [2](https://doi.org/10.5281/zenodo.18668107). The release contains job records and hardware information for a research computing centre. We use its main High Throughput Computing (`htc`) partition and define our own replay conditions and objectives. The historical Slurm schedule is used only as a reference. The dataset and the processed replay inputs are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [data notice](../data/LICENSE.md) describes the adaptations.

## 3. Scheduling Task and Workload

### 3.1. Job model and observations

Each job has an eligibility time, a CPU request, a memory request, a requested time limit, and a recorded execution duration. Eligibility is the time at which the job enters the scheduling queue. Jobs execute without preemption and reserve their requested CPU and RAM until completion.

The policy receives the following job fields:

| Field | Meaning |
| --- | --- |
| `job_id` | Unique integer identifier |
| `eligible` | Eligibility time, in Unix seconds |
| `alloccpus` | Requested CPU units |
| `allocmem` | Requested RAM, in MB |
| `timelimit` | Requested execution limit, in seconds |

The actual duration, `elapsed`, is known only to the controller. Historical start and end times, outcomes, account identifiers, and measured usage fields are not policy inputs. The requested `timelimit` is available as a possible predictor, but the replay does not treat it as an exact duration or a deadline. Actual durations remain fixed even when they exceed the request.

Policies must be deterministic and stateless. They can use the current simulation time and available resources, but cannot retain memory between calls. Running-job details and future arrivals are unavailable. The supplied state is read-only.

### 3.2. Scored cohort

The scored cohort consists of jobs eligible in July 2024, using the interval July 1, 00:00 to August 1, 00:00 in UTC+02:00:

$$
1719784800 \leq \texttt{eligible} < 1722463200.
$$

The preprocessing script reads all twelve raw archives and retains records satisfying all of the following conditions:

```text
eligible in July 2024
started == 1
start is not NULL
start >= eligible
partition == "htc"
state == "completed"
elapsed > 0
```

Matching records are deduplicated by `jobid`, retaining the first matching occurrence, and sorted by numeric `(eligible, jobid)`. The resulting file contains **1,626,015 jobs**. The same file is used for scoring in both configurations. Original columns are retained for preparation and analysis, but the controller exposes only the permitted fields to a policy.

The completed-state filter supplies an observed execution duration for the initial experiment without requiring a model of failure or cancellation. It also makes the scored population conditional on the historical outcome, which limits its interpretation as a sample of all submitted work.

### 3.3. Configuration A: successful jobs in a shared resource pool

The first configuration represents the cluster as one pool with **18,368 CPU units and 57,904,000 MB RAM**. The system starts empty. Only the scored jobs arrive; jobs already present at the July boundary and jobs with other outcomes are omitted. A selection is feasible if the total requested CPU and RAM of the selected jobs fit the free resources.

The policy interface is:

```python
schedule(state) -> list[int]
```

The state contains the current time, free CPU and RAM, and an ordered tuple of waiting jobs. The function returns the IDs of jobs to start immediately. There is no node placement decision.

This configuration is a simple test of queue selection under two resource constraints. It retains the full aggregate capacity rather than reducing capacity artificially to create contention. However, aggregation allows combinations of jobs that might not fit on the actual nodes, and the omitted work reduces competition for resources.

### 3.4. Configuration B: nodes, initial state, and background arrivals

The second configuration uses a July node inventory derived from the published machine and partition descriptions [1](https://arxiv.org/html/2606.05914v1). Later additions to the cluster are excluded. The inventory is:

| Node group | Nodes | CPU units per node | RAM per node, MB |
| --- | ---: | ---: | ---: |
| a004–a192 | 189 | 64 | 192,000 |
| b001–b056 | 56 | 112 | 386,000 |
| Total | 245 | 18,368 overall | 57,904,000 overall |

Here a CPU unit denotes an allocatable logical CPU, not a physical core. We use `1 GB = 1000 MB`. Each new job must fit entirely on one node. The policy chooses both admission and placement:

```python
schedule(state) -> list[tuple[int, str]]
```

Each returned tuple identifies a waiting job and its destination node. The state contains node IDs, physical capacities, free resources, and the waiting queue. The queue is an ordered, read-only collection supporting repeated iteration, length, and membership tests. It does not support indexing or slicing.

Three additional inputs represent work omitted from Configuration A:

| Input | Records | Treatment |
| --- | ---: | --- |
| Initially running jobs | 5,134 | Preserve recorded node and remaining execution time |
| Initially waiting jobs | 394 | Available at the boundary, with their earlier eligibility times |
| Background arrivals | 521,903 | Enter at eligibility and compete under the evaluated policy |

An initial running reservation satisfies `start < July boundary < end`. Its remaining duration is `end - July boundary`. A job eligible before July and starting at or after the boundary belongs to the initial waiting queue. Jobs ending exactly at the boundary are already finished.

The initial running jobs reserve 7,435 CPU units and 38,588,708 MB RAM. On 92 nodes, recorded RAM reservations exceed physical capacity. These reservations are preserved, so free RAM can initially be negative. New jobs can start only when their requests fit physical free CPU and RAM; new overbooking is not allowed.

Background arrivals satisfy the same eligibility, start, partition, and positive-duration conditions as the scored cohort, but have recorded states other than `completed`. They include failed, timed-out, cancelled, out-of-memory, and node-failure records. Selection is based on eligibility, so a job can be included even if its historical execution occurred after July. Records without an observed positive execution are excluded.

All queued jobs receive new start times and placements. A background job reserves its requested resources for its recorded duration from its simulated start, then releases them. We do not recreate the historical cancellation or failure event at its original time. This treats the observed execution segment as fixed workload. The assumption permits comparison across policies, but does not predict whether the same outcome would occur under a different schedule.

Only the original completed-job cohort contributes waiting-time scores. Initial and background jobs contribute resource load and must also finish for a replay to be valid. Their membership in these groups is hidden from the policy.

### 3.5. Event ordering and metrics

Both configurations use the same event rules. At a timestamp, all completions are processed first, then all eligible arrivals are added. The policy is called once if the queue is nonempty. The controller checks the complete returned batch before starting any selected jobs. All selected jobs start at that timestamp. The simulation then advances to the next arrival or completion.

Waiting jobs are ordered by `(eligible, job_id)`, and nodes have a fixed inventory order. There are no periodic scheduling calls or repeated calls at the same timestamp. Returning an empty list is allowed, but a queue with no possible future event produces `DEADLOCK`. The simulation continues beyond July until all work finishes.

For a scored job $i$, let $e_i$ be its eligibility time and $s_i$ its simulated start time. Its waiting time is

$$
W_i = s_i-e_i,
\qquad
\overline W = \frac{1}{N}\sum_{i=1}^{N}W_i.
$$

Mean waiting time is the primary quality measure. P95 is secondary. With sorted waits $W_{(1)},\ldots,W_{(N)}$, the reported percentile is

$$
P_q = W_{(\lceil qN\rceil)}.
$$

We also record median, P99, maximum wait, and the percentage of jobs starting without waiting. These describe different parts of the distribution; improvements in the mean need not improve the extreme tail.

CPU and RAM utilization are computed over July, including idle periods. For resource $r$ with total physical capacity $C_r$, the calculation is

$$
U_r = \frac{\sum_j r_j\,\left|[s_j,s_j+d_j)\cap[T_0,T_1)\right|}
{C_r(T_1-T_0)}.
$$

The sum includes all replayed work and the remaining portions of initial reservations. These are **reservation-utilization measures**, not measured processor activity or memory consumption. Jobs starting after July contribute to waiting-time scores where applicable, but not to July utilization.

## 4. Experimental Procedure

### 4.1. Models and generation settings

Five fresh responses are collected from each model for each configuration, giving twenty generated programs. GPT-6.2 is accessed through ChatGPT Temporary Chat, with High thinking effort and no personalization, in both configurations. The model name is the label displayed in the interface; the experiment does not control the underlying deployment or web-interface sampling parameters.

Qwen is the `qwen3:14b` model served through Ollama 0.13.0, using GGUF Q4_K_M quantization and thinking enabled. Qwen3 is described in the model family's technical report [5](https://arxiv.org/abs/2505.09388).

The Qwen request settings are unchanged between the two series:

| Parameter | Value |
| --- | --- |
| Thinking | `true` |
| Context length | 32,768 tokens |
| Output limit | 24,576 tokens, including thinking |
| Temperature | 0.6 |
| `top_p` | 0.95 |
| `top_k` | 20 |
| `min_p` | 0.0 |
| Repeat penalty | 1.0 |
| Attempt seeds | 1, 2, 3, 4, 5 |

ChatGPT's web interface does not expose equivalent controls. The comparison therefore concerns the available generation configurations, not equal sampling or inference-compute budgets.

### 4.2. Prompt and response handling

Each configuration has one fixed English prompt, shared by both models. It describes the objective, capacities, observable state, interface, event ordering, feasibility rules, and source-code restrictions. It provides no benchmark records, historical schedules, baseline implementations, or evaluation scores. The prompt requests one complete Python module in a single code block.

Each attempt starts without previous responses or feedback. The first answer is saved unchanged. Code extraction removes the Markdown enclosure without editing the implementation. Incorrect imports, redundant definitions, and algorithmic mistakes are retained. Failed attempts are not replaced with additional generations.

The repository stores the [pooled prompt](../prompts/pooled.md) and [node prompt](../prompts/nodes.md) with the corresponding [pooled](../experiments/pooled/) and [node](../experiments/nodes/) responses and results. Replays use the simulator and interface for the matching setup under `simulators/`.

The two configurations use fresh generations because their interfaces differ. Both use GPT-6.2 and the same Qwen settings, but they change the prompt, observations, workload, and available actions together. Policy quality is therefore compared against the baselines within each configuration. Differences between configurations cannot be attributed to node modeling alone.

### 4.3. Controller and validation

The controller reads sorted input streams, keeps waiting jobs in an ordered dictionary, and stores completion events in a heap. The policy chooses actions; the controller owns durations, time advancement, resource accounting, and scoring.

Before execution, a validator parses and compiles the source. It checks allowed imports and restrictions on module-level statements, defaults, global state, and runtime access. During replay, it checks return types, unique job IDs, queue membership, valid node IDs where applicable, and aggregate CPU/RAM feasibility for the whole batch. A malformed batch is rejected as a whole; the controller does not repair it or skip invalid entries.

Recorded outcomes distinguish `VALID`, `SYNTAX_ERROR`, `INTERFACE_ERROR`, `INVALID_ACTION`, `RUNTIME_ERROR`, `TIMEOUT`, and `DEADLOCK`. A valid replay requires all jobs to finish. Failed programs receive no waiting-time score. Source checks enforce the stated contract, while replay validation checks actions on the evaluated workload. Neither establishes optimality or universal correctness on arbitrary inputs.

Small tests cover simultaneous events, queue order, resource release, blocked jobs, invalid selections, background scoring, and initial RAM overbooking. This is necessary because an error in the controller would affect every policy comparison.

### 4.4. Baselines and execution time

The baselines are strict FCFS and greedy backfilling. Both examine jobs in queue order. FCFS stops at the first job that cannot start. Greedy backfilling skips that job and continues looking for feasible jobs. In the node configuration, both use the first fitting node in inventory order and update available resources throughout batch selection. The backfill baseline makes no reservation for a blocked job; it is not an implementation of the complete historical Slurm scheduler.

Execution time is recorded separately from simulated waiting time. The evaluations reported here use no finite policy timeout. Each recorded time covers a complete replay, including input loading, validation, controller work, and policy execution. It is not a measurement of the policy function alone. Each program has one completed evaluation; there are no repeated timing trials.

The reference replay environment is a laptop running Windows 11 and Python 3.14.0, with an AMD Ryzen 7 3750H processor (4 physical cores, 8 logical processors) and 5.9 GiB usable RAM. Policy execution uses the CPU and does not require a GPU.

### 4.5. Summaries across generations and competing objectives

Each generated policy contributes one score per metric. The jobs within a replay are not treated as independent generation attempts. Alongside the median and range, we calculate the equal-weight average of policy scores. An average P95 is therefore an average of separate policies' P95 values, not a percentile obtained by combining their job waits. Failed programs have no waiting-time scores and are excluded from these averages; their failure rates remain reported separately.

We also compare policies on two metric pairs: mean/P95 and mean/P99. A policy is dominated if another has no larger value on either metric and a strictly smaller value on at least one. The remaining policies form the observed Pareto frontier. Both baselines and every valid generated policy are considered within each configuration, with identical score pairs grouped together. This comparison concerns the chosen metric pair; execution time and maximum wait are not dominance criteria.

## 5. Results

All twenty generation attempts have been evaluated: eighteen complete successfully and two fail source validation. Every valid row scores the same 1,626,015 jobs. A dash indicates a metric that is not defined for a failed attempt. GPT-6.2 and Qwen attempt numbers identify independent responses within a configuration; matching numbers across configurations do not denote the same program.

### 5.1. Configuration A: shared pool and successful arrivals

**Table 1. Pooled configuration. Waiting times and execution time are in minutes, except maximum wait, which is in hours.**

| Policy | Status | Mean wait (min) | P95 (min) | P99 (min) | Max wait (h) | Execution (min) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FCFS | VALID | 108.40 | 558.42 | 734.30 | 13.17 | 5.11 |
| Greedy backfill | VALID | 52.11 | 253.68 | 405.42 | 60.62 | 7.40 |
| GPT-6.2 01 | VALID | 26.62 | 139.38 | 452.18 | 58.84 | 15.69 |
| GPT-6.2 02 | VALID | 32.70 | 159.87 | 476.75 | 48.04 | 41.72 |
| GPT-6.2 03 | VALID | 60.16 | 389.28 | 662.73 | 15.29 | 58.96 |
| GPT-6.2 04 | VALID | 75.31 | 475.23 | 697.23 | 13.92 | 66.46 |
| GPT-6.2 05 | VALID | 27.66 | 143.37 | 498.00 | 48.02 | 28.12 |
| Qwen 01 | VALID | 51.97 | 257.87 | 408.62 | 59.61 | 51.96 |
| Qwen 02 | VALID | 51.97 | 257.87 | 408.62 | 59.61 | 66.73 |
| Qwen 03 | VALID | 52.11 | 253.68 | 405.42 | 60.62 | 65.29 |
| Qwen 04 | VALID | 51.97 | 257.87 | 408.62 | 59.61 | 57.83 |
| Qwen 05 | VALID | 51.97 | 257.87 | 408.62 | 59.61 | 68.10 |

All ten generated programs complete successfully. GPT-6.2 produces more varied schedules than Qwen. Its median mean waiting time is 32.70 minutes, with a range of 26.62–75.31 minutes, compared with 52.11 minutes for backfill. The median is 37.3% lower than backfill. Median P95 is 159.87 minutes versus 253.68 minutes, a reduction of 37.0%. Each median is calculated across the five policy-level scores, not across a merged set of jobs from different runs.

GPT-6.2 attempts 01, 02, and 05 improve both mean and P95 over backfill. Attempts 03 and 04 worsen both: their mean waits are 60.16 and 75.31 minutes. All five nevertheless improve these metrics relative to FCFS. Selecting only the best generated policy would therefore give an incomplete account of this series.

The tail shows another trade-off. Every GPT-6.2 policy has a higher P99 than backfill, but every one has a lower maximum wait. Attempt 04 reduces the maximum from 60.62 to 13.92 hours while increasing the mean from 52.11 to 75.31 minutes. More than half of the jobs start immediately under every policy, including the baselines, so all medians are zero despite these substantial differences in delayed jobs.

Qwen attempts 01, 02, 04, and 05 produce identical scheduling metrics: mean wait is 51.97 minutes, only 0.28% below backfill, while P95 is 1.65% higher. Qwen 03 reproduces every recorded scheduling metric of backfill exactly. The five attempts therefore produce two distinct scheduling outcomes. None strictly improves both mean and P95 over backfill.

GPT-6.2 replay times range from 15.69 to 66.46 minutes; Qwen times range from 51.96 to 68.10 minutes. Qwen 03 takes 65.29 minutes despite producing the same schedule metrics as the 7.40-minute backfill baseline. Matching a baseline's decisions does not imply matching its implementation cost.

### 5.2. Configuration B: nodes and additional workload

**Table 2. Node configuration. Waiting times are in hours, except maximum wait, which is in days. Execution time is in hours; immediate source-check failures are shown in seconds.**

| Policy | Status | Mean wait (h) | P95 (h) | P99 (h) | Max wait (days) | Execution (h) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FCFS | VALID | 36.06 | 70.25 | 72.62 | 3.10 | 0.10 |
| Greedy backfill | VALID | 4.78 | 16.21 | 34.32 | 18.06 | 2.96 |
| GPT-6.2 01 | VALID | 3.71 | 14.86 | 77.11 | 12.03 | 5.72 |
| GPT-6.2 02 | VALID | 2.73 | 11.86 | 40.37 | 25.71 | 6.34 |
| GPT-6.2 03 | VALID | 3.65 | 13.98 | 61.26 | 11.32 | 6.89 |
| GPT-6.2 04 | VALID | 2.16 | 8.33 | 39.15 | 28.58 | 2.05 |
| GPT-6.2 05 | VALID | 2.91 | 11.61 | 50.60 | 19.46 | 2.23 |
| Qwen 01 | VALID | 4.67 | 16.96 | 34.33 | 17.26 | 127.92 |
| Qwen 02 | INTERFACE_ERROR | — | — | — | — | 0.10 s |
| Qwen 03 | VALID | 4.27 | 14.55 | 33.71 | 25.79 | 49.10 |
| Qwen 04 | INTERFACE_ERROR | — | — | — | — | 0.11 s |
| Qwen 05 | VALID | 4.67 | 16.96 | 34.33 | 17.26 | 123.12 |

All five GPT-6.2 policies complete successfully and improve both mean and P95 waiting time relative to backfill. Mean reductions range from 22.4% to 54.8%. Across the five policies, the median mean wait is 2.91 hours, with a range of 2.16–3.71 hours. The median P95 is 11.86 hours, with a range of 8.33–14.86 hours. Relative to backfill, these median statistics improve by 39.1% and 26.8%, respectively.

GPT-6.2 04 has the lowest mean and P95 among valid policies: 2.16 and 8.33 hours. However, it also has the largest observed maximum wait, 28.58 days. Every GPT-6.2 policy has a higher P99 than backfill. Unlike the pooled series, their maximum waits do not all improve: attempts 01 and 03 reduce the maximum, while 02, 04, and 05 increase it. The policies improve average waiting time without giving a uniform improvement across the distribution.

Three Qwen policies complete successfully. Qwen 03 reduces mean wait by 10.7% and P95 by 10.3% relative to backfill. It also has the lowest P99 among valid policies, 33.71 hours, but its maximum wait is 25.79 days. Qwen 01 and 05 have identical scheduling metrics: their mean improves on backfill by 2.4%, P95 worsens by 4.6%, and P99 is almost unchanged. These are separately measured results, not scores inferred from code similarity.

All five GPT-6.2 policies have lower mean waits than the three valid Qwen policies. Qwen 03's P95 is lower than GPT-6.2 01's, while the other four GPT-6.2 policies have lower P95. Every valid Qwen policy has lower P99 than every GPT-6.2 policy. Thus the model comparison depends on which part of the waiting-time distribution is considered.

The recorded GPT-6.2 replays take 2.05–6.89 hours. Qwen 03 takes 49.10 hours, Qwen 05 takes 123.12 hours, and Qwen 01 takes 127.92 active hours. The two Qwen policies with identical schedules differ in execution time by about 3.9%. Their short implementations are nevertheless expensive to evaluate at this workload scale.

For the completed generated policies, July RAM reservation utilization is 95.59–96.53%, while CPU reservation utilization is 52.02–52.63% (Appendix A). This is consistent with memory being the main resource constraint in this replay. It describes reserved resources, not how much CPU or RAM the jobs actually used.

### 5.3. Contract compliance

**Table 3. Evaluation status, counting every generation attempt.**

| Configuration | Model | Valid | Interface errors | Attempts | Validity |
| --- | --- | ---: | ---: | ---: | ---: |
| A | GPT-6.2 | 5 | 0 | 5 | 100% |
| A | Qwen3-14B | 5 | 0 | 5 | 100% |
| B | GPT-6.2 | 5 | 0 | 5 | 100% |
| B | Qwen3-14B | 3 | 2 | 5 | 60% |
| Both | GPT-6.2 | 10 | 0 | 10 | 100% |
| Both | Qwen3-14B | 8 | 2 | 10 | 80% |

Expanded Qwen 02 imports `dataclasses`, which is outside the permitted import list, even though the import is unused. Expanded Qwen 04 reproduces the supplied interface classes, violating the allowed module structure, and also contains the prohibited import and decorators. Both receive `INTERFACE_ERROR` before scheduling. Their code is retained unchanged and they remain part of the five-attempt series.

These failures concern compliance with the requested program format. They do not establish that the scheduling ideas inside those programs could never produce feasible actions. That distinction matters when interpreting the validity measure.

No other source failures, invalid-action failures, runtime exceptions, or deadlocks are recorded. The validity rate describes these twenty attempts on this workload, rather than a general success probability for either model.

### 5.4. Why the workload expansion matters

Separate baseline checks help distinguish the effects of individual changes. These use the same completed cohort, capacities, and first-fit baseline rules. They are controller checks, not additional LLM generation conditions.

**Table 4. Baseline mean waiting time under intermediate replay conditions, in hours.**

| Arrival workload | Initial state | Resources | FCFS | Backfill |
| --- | --- | --- | ---: | ---: |
| Completed only | Empty | Pool | 1.807 | 0.869 |
| Completed only | Empty | Nodes | 2.310 | 0.631 |
| Completed only | Historical | Nodes | 2.310 | 0.636 |
| Completed and background | Historical | Nodes | 36.057 | 4.782 |

[JSON results for Table 4](../experiments/baseline_checks/README.md).

Adding nodes raises FCFS mean wait, but lowers the mean for this greedy backfill implementation. The node constraints change which jobs it starts and therefore change later decisions. This is a property of the heuristic's trajectory, not a statement that node constraints improve the best achievable schedule: a pooled system could reproduce a node-feasible schedule.

The initial state alone makes a small difference to these aggregate means. Adding background arrivals makes a much larger difference. Successful jobs were competing with work that Configuration A omitted. The expanded experiment therefore measures behavior under a substantially more demanding resource situation.

### 5.5. Historical waiting times as a reference

For the same scored cohort, historical waiting time is calculated as `start - eligible`, using the same percentile rule.

| Metric | Historical schedule |
| --- | ---: |
| Mean wait | 1.368 h |
| Median wait | 1.80 min |
| P95 | 5.998 h |
| P99 | 25.302 h |
| Maximum | 7.584 days |
| Zero wait | 7.86% |

Historical mean, P95, and P99 are lower than those of every valid policy in Configuration B. However, this is contextual information rather than a controlled baseline. The source describes account limits, priority rules, reservation-based backfilling, and memory overbooking [1](https://arxiv.org/html/2606.05914v1). The replay uses physical admission limits, fixed execution segments, and a different objective. The historical scheduler also served operational goals beyond minimizing this cohort's mean wait.

### 5.6. Comparison across models and configurations

**Table 5. Median policy scores relative to greedy backfill in the same configuration. A ratio below 1 is better. Medians use valid policies; the last column counts successes among all five generated attempts.**

| Configuration | Model | Valid / attempts | Median mean / backfill | Median P95 / backfill | Median P99 / backfill | Better on mean and P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | GPT-6.2 | 5/5 | 0.627 | 0.630 | 1.228 | 3/5 |
| A | Qwen3-14B | 5/5 | 0.997 | 1.016 | 1.008 | 0/5 |
| B | GPT-6.2 | 5/5 | 0.609 | 0.732 | 1.474 | 5/5 |
| B | Qwen3-14B | 3/5 | 0.976 | 1.046 | 1.000 | 1/5 |

GPT-6.2 has the better median mean wait in both configurations, but the consistency of improvement differs. Three pooled attempts beat backfill on both mean and P95, compared with all five node attempts. Qwen's four slight pooled mean-wait improvements come with worse P95, while its fifth pooled attempt matches backfill. In the node configuration, only Qwen 03 improves both measures.

The medians should be read alongside the individual outcomes. Five pooled Qwen generations give only two scheduling outcomes, and the three valid node generations also give two. Repeated answers count toward validity, but provide little evidence of a wide range of scheduling strategies. Similarly, a median across three valid Qwen node policies does not erase the two failed attempts.

Both configurations show a higher median P99 for GPT-6.2 than for backfill. Improving the primary objective therefore does not remove the need to inspect tail behavior. The absolute wait increase from Configuration A to B also reflects a different workload and action space; it is not evidence that a policy became worse when applied to the same task.

### 5.7. Typical performance and average performance across attempts

**Table 6. Equal-weight averages across valid policies. Changes are relative to backfill; negative values mean lower wait. Node-series Qwen averages are conditional on its three valid attempts.**

| Configuration | Model | Average mean wait | Change vs backfill | Average policy P95 | Change vs backfill |
| --- | --- | ---: | ---: | ---: | ---: |
| A | GPT-6.2 | 44.49 min | -14.6% | 261.43 min | +3.1% |
| A | Qwen3-14B | 52.00 min | -0.2% | 257.03 min | +1.3% |
| B | GPT-6.2 | 3.03 h | -36.6% | 12.13 h | -25.2% |
| B | Qwen3-14B | 4.53 h | -5.2% | 16.16 h | -0.3% |

For pooled GPT-6.2, the average mean wait is 44.49 minutes, compared with the median policy's 32.70 minutes and backfill's 52.11 minutes. The improvement is consequently 14.6% under the average, compared with 37.3% under the median. More strikingly, its average P95 is 261.43 minutes, 3.1% worse than backfill, despite a 37.0% improvement in median P95. The two poorer generations have enough influence to reverse the P95 comparison under this summary.

The node-series conclusion is less sensitive to aggregation. GPT-6.2's average mean wait is 3.03 hours, 36.6% below backfill, and average P95 is 12.13 hours, 25.2% below it. Qwen's valid node policies have an average mean wait 5.2% below backfill and average P95 only 0.3% below it; the two invalid outputs remain failures in Table 3.

The median describes a typical observed policy, while the average gives equal weight to all valid outputs, including poor ones. For GPT-6.2, where all attempts are valid, the latter describes the observed performance of taking an attempt without selecting it by its evaluation score. Neither summary establishes the performance of future generations, but together they show that generating one strong algorithm and reliably generating a useful algorithm are different achievements.

### 5.8. Which policies remain competitive across objectives?

For mean and P95 together, GPT-6.2 01 is the only nondominated policy in the pooled configuration, and GPT-6.2 04 is the only one in the node configuration. Each has the lowest recorded value of both metrics in its configuration, including the baselines.

Replacing P95 with P99 changes that result. The pooled frontier contains three score pairs: GPT-6.2 01; the identical Qwen 01/02/04/05 policies; and backfill together with its equivalent Qwen 03. The two backfill-like pairs differ only slightly, so nondominance alone does not establish a practically important improvement. The node frontier contains GPT-6.2 04 and Qwen 03. Their mean/P99 pairs are 2.16/39.15 hours and 4.27/33.71 hours, respectively: obtaining the lower P99 comes with a higher mean wait.

![Node-series mean/P95 and mean/P99 comparisons](figures/node_pareto.png)

**Figure 1. Node-series score pairs; lower values are better on both axes. Rings mark nondominated points. G and Q identify GPT-6.2 and Qwen attempts. Qwen 01 and 05 overlap. FCFS is included in the dominance calculation but omitted from the axes because it is off-scale and dominated in both comparisons.**

These frontiers identify choices among the measured policies for a specified pair of objectives. They are not claims of optimality over possible scheduling algorithms. A policy dominated on mean/P99 could still be useful when execution cost or maximum wait matters; those quantities are outside this comparison.

## 6. Discussion and Limitations

### 6.1. What the programs actually implement

The GPT-6.2 programs combine estimated resource-time costs with aging. Requested time limits and resource requests influence priority, while waiting time improves a job's position. In the pooled series, the policies also protect the oldest waiting job by allowing resources to drain. Their protection thresholds differ. Attempt 03 compares the oldest wait with the queue's median wait; attempt 04 stops backfilling after six hours if the oldest job still does not fit. The latter rule is consistent with its much lower maximum wait and higher mean, although the experiment does not isolate each rule through an ablation.

Several pooled policies reduce computation by filtering infeasible jobs before ranking, bypassing ranking when all candidates fit, or using heaps. Attempt 01 additionally samples bounded queue windows before filling residual capacity from the remaining jobs. The node-series policies add placement costs and limited node draining. Their parameters are not fitted to the benchmark through our procedure.

The Qwen programs use simpler rules. In the pooled series, attempts 01, 02, 04, and 05 prioritize eligibility and use the sum of CPU and RAM requests to break ties. Some explicitly add job ID as a final key, while others retain the queue's stable job-ID order. This difference does not change decisions under the supplied contract. Attempt 03 sorts by eligibility and job ID, reproducing the queue's existing order before greedy selection. The complete results confirm the two corresponding groups of outcomes.

In the node series, Qwen 01 and 05 also make equivalent scheduling decisions. Qwen 01 first filters for eligible jobs, but all waiting jobs already satisfy that condition. Both scan jobs and nodes in the same order, selecting the first fitting unused node. Once a node receives one job in a batch, it is excluded from further assignments during that call, even if resources remain. Their measured scheduling metrics match exactly.

Qwen 03 maintains local remaining resources and allows multiple jobs on a node within one call. It selects the fitting node with the largest sum of free CPU and free RAM. Although its comment calls this best fit, the actual comparison chooses the largest value. The sum also mixes CPU units and MB, so memory usually dominates it. This illustrates why inspecting an explanation or comment is insufficient to identify the implemented algorithm.

The repeated node scans help explain the computational expense of the node-series Qwen policies. A blocked job can cause up to 245 node checks at every decision. The baseline remembers which nodes are already unsuitable for repeated resource requests within a batch. Several GPT-6.2 programs group requests or maintain feasibility summaries. In the pooled series, Qwen 03 repeatedly sorts an already ordered queue and constructs ranking keys that do not alter its order. This adds work without changing the schedule. These observations explain plausible sources of overhead, but are not an operation-level timing profile.

### 6.2. Quality, fairness, and verifiability

The controller makes the experiment verifiable in a practical sense: every returned action can be checked against a concrete queue and resource state, and a complete run produces repeatable aggregate metrics. Source inspection also allows a generated rule to be described and compared with a baseline.

The results show why validity, quality, and execution cost need separate reporting. Qwen's pooled programs all complete correctly, yet offer almost no improvement over backfill. Its valid node programs take much longer to execute than the baseline. GPT-6.2's pooled attempt 04 produces a lower maximum wait at the cost of a higher mean and P95; its node attempt 04 gives the best mean and P95 but the largest maximum wait. A successful run or a good average is not a complete description of scheduling quality.

Aging and draining should not be interpreted as guarantees of fairness. The observed maximum waits and P99 values show that some jobs remain delayed even under policies containing these mechanisms. Broader claims about fairness would require additional objectives and measurements.

Reservation utilization is also insufficient as a quality summary. In the pooled runs, generated-policy CPU and RAM utilization round to approximately 38.38% and 72.07%, despite large differences in mean wait. The same fixed work can be reordered in ways that materially change waiting times while leaving the total resources reserved during July almost unchanged.

### 6.3. Scope of the comparison

The workload covers one month and one partition. Millions of jobs give a substantial replay, but they do not supply independent evidence across different clusters or workload families. Five generated programs per model describe the variation observed in these requests; they are too few to support a broad ranking of language models.

The two configurations change several conditions together. The model labels and generation settings are held constant, but node placement, initial work, background arrivals, prompts, and interface details differ. Baseline checks isolate some changes, but the two LLM series are not a controlled ablation of node fragmentation alone. Independent attempt numbers are not paired policies across configurations.

Eligibility and execution duration are held fixed when the schedule changes. The replay does not recalculate workflow dependencies, contention-dependent execution times, or outcomes. For cancelled and failed jobs, observed execution duration is a convenient load representation rather than a causal model of the terminating event. Jobs without positive observed execution are absent even in the expanded configuration.

Reservation utilization should also be interpreted narrowly. The simulator reserves requested resources and does not reconstruct time-varying actual CPU or RAM usage. It omits GPU scheduling, other partitions, priorities, account limits, and new RAM overbooking. Historical initial placements are fixed only for work already running at the boundary; future placements are chosen by each policy.

The generation conditions are not identical between providers. ChatGPT's deployment and sampling controls are only partly exposed, while Qwen uses a specified local quantized model and request settings. The public origin of the trace also prevents proving that related material was absent from model training. The experiment controls the information supplied in the requests, which excludes job records and replay feedback.

Execution time also depends on the schedule a policy creates: larger queues make subsequent calls more expensive. A slower full replay can therefore reflect both implementation overhead and a different sequence of simulated states. With one timing observation per program, the recorded times describe practical replay cost rather than a stable timing distribution.

## 7. Conclusion

This experiment evaluated twenty generated scheduling programs from GPT-6.2 and Qwen3-14B using two explicit replay tasks. GPT-6.2 produced ten valid programs out of ten. Qwen produced eight valid programs and two node-series programs that failed the source-code contract. The controller made these outcomes checkable through source validation, batch feasibility checks, and complete deterministic replay.

GPT-6.2 achieved lower median mean waits than greedy backfill in both configurations: a 37.3% reduction in the shared pool and 39.1% with nodes and competing workload. Its success was not uniform. Only three of five pooled attempts improved both mean and P95, while all five node attempts did so. Averaging across generations reduced the pooled mean-wait improvement to 14.6% and reversed the P95 comparison to a 3.1% increase. The node improvements remained substantial under either summary. A good typical policy therefore did not imply equally good average performance from an unselected generation.

Every GPT-6.2 policy had a higher P99 than backfill. Its best policies dominated the alternatives on mean/P95, but a mean/P99 comparison retained Qwen or backfill alternatives on the frontier. In the node configuration, the remaining choices were GPT-6.2 04 and Qwen 03. The relevant objective must be specified before calling a policy the best of those evaluated.

Qwen's pooled outputs largely reproduced greedy backfill, with five responses giving two scheduling outcomes. In the node task, its best valid policy improved mean wait, P95, and P99, but required a long replay. The other two valid node policies produced identical schedules with smaller mean-wait improvements. Simple-looking source code did not ensure low execution cost, and repeated generations did not necessarily provide distinct algorithms.

The findings concern this workload, these prompts, and the tested generation settings. They do not establish a general ranking of the models or superiority over the historical scheduler. They do show how executable-code generation can be evaluated through separate measures of contract compliance, scheduling quality, and computational cost. Testing additional months and adding explicit tail or fairness objectives would be useful next steps.

## License

The original text and figures of this paper are licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The project code is licensed under [MIT](../LICENSE).

## References

1. Cochard, G., and Simon, B. (2026). *IN2P3 Computing Center 2024 Workload Dataset.* arXiv:2606.05914v1. [Paper](https://arxiv.org/abs/2606.05914v1).
2. Cochard, G., and Simon, B. (2026). *CC-IN2P3 2024 Workload Dataset*, version 1. Zenodo. [doi:10.5281/zenodo.18668107](https://doi.org/10.5281/zenodo.18668107).
3. Romera-Paredes, B., Barekatain, M., Novikov, A., et al. (2024). *Mathematical discoveries from program search with large language models.* Nature, 625, 468–475. [doi:10.1038/s41586-023-06924-6](https://doi.org/10.1038/s41586-023-06924-6).
4. Liu, F., et al. (2024). *Evolution of Heuristics: Towards Efficient Automatic Algorithm Design Using Large Language Model.* Proceedings of the 41st International Conference on Machine Learning, PMLR 235, 32201–32223. [Paper](https://proceedings.mlr.press/v235/liu24bs.html).
5. Yang, A., Li, A., Yang, B., et al. (2025). *Qwen3 Technical Report.* arXiv:2505.09388. [Report](https://arxiv.org/abs/2505.09388).

## Appendix. Additional Replay Metrics

**Table 1. Configuration A. Median is in minutes; utilization and zero-wait values are percentages.**

| Policy | Median wait (min) | Zero wait (%) | CPU reservation (%) | RAM reservation (%) |
| --- | ---: | ---: | ---: | ---: |
| FCFS | 0.00 | 53.20 | 38.35 | 72.07 |
| Greedy backfill | 0.00 | 53.75 | 38.38 | 72.07 |
| GPT-6.2 01 | 0.00 | 57.90 | 38.38 | 72.07 |
| GPT-6.2 02 | 0.00 | 55.72 | 38.38 | 72.07 |
| GPT-6.2 03 | 0.00 | 55.73 | 38.38 | 72.07 |
| GPT-6.2 04 | 0.00 | 54.92 | 38.38 | 72.07 |
| GPT-6.2 05 | 0.00 | 57.37 | 38.38 | 72.07 |
| Qwen 01 | 0.00 | 53.72 | 38.38 | 72.07 |
| Qwen 02 | 0.00 | 53.72 | 38.38 | 72.07 |
| Qwen 03 | 0.00 | 53.75 | 38.38 | 72.07 |
| Qwen 04 | 0.00 | 53.72 | 38.38 | 72.07 |
| Qwen 05 | 0.00 | 53.72 | 38.38 | 72.07 |

**Table 2. Configuration B. Median is in minutes; utilization and zero-wait values are percentages.**

| Policy | Median wait (min) | Zero wait (%) | CPU reservation (%) | RAM reservation (%) |
| --- | ---: | ---: | ---: | ---: |
| FCFS | 2083.65 | 3.06 | 50.56 | 94.17 |
| Greedy backfill | 115.78 | 15.97 | 52.54 | 96.49 |
| GPT-6.2 01 | 10.37 | 25.52 | 52.02 | 96.32 |
| GPT-6.2 02 | 12.45 | 26.00 | 52.38 | 96.05 |
| GPT-6.2 03 | 14.80 | 23.95 | 52.09 | 96.30 |
| GPT-6.2 04 | 3.72 | 34.95 | 52.27 | 95.59 |
| GPT-6.2 05 | 4.72 | 32.45 | 52.39 | 95.86 |
| Qwen 01 | 110.20 | 15.70 | 52.63 | 96.53 |
| Qwen 02 | — | — | — | — |
| Qwen 03 | 87.72 | 19.62 | 52.54 | 96.13 |
| Qwen 04 | — | — | — | — |
| Qwen 05 | 110.20 | 15.70 | 52.63 | 96.53 |
