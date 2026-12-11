# LLM-generated cluster schedulers

GPT-6.2 and Qwen3-14B each generated five Python scheduling policies for two replays of the CC-IN2P3 July 2024 workload. Both replays score the same completed jobs.

[Paper](report/paper.md) · [Presentation slides (PDF)](report/LLM_Cluster_Scheduling.pdf)

18 of the 20 generated policies were valid. GPT-6.2 beat greedy backfill on both mean and 95th-percentile waiting time in 3 of 5 pooled attempts and all 5 node attempts.

| Setup | Task and prompt | Replay code | Responses, policies and results |
| --- | --- | --- | --- |
| A · Shared pool | [Task](task_specs/pooled.md) · [Prompt](prompts/pooled.md) | [simulators/pooled](simulators/pooled/) | [experiments/pooled](experiments/pooled/) |
| B · Nodes and competing work | [Task](task_specs/nodes.md) · [Prompt](prompts/nodes.md) | [simulators/nodes](simulators/nodes/) | [experiments/nodes](experiments/nodes/) |

Each replay directory contains its simulator, interface, validator, FCFS and greedy backfill policies, and tests. The matching simulator supplies `scheduler_interface` to the generated policy.

## Input data

Download all 12 monthly archives, `01.tsv.tar.gz` through `12.tsv.tar.gz`, from the Files section of [CC-IN2P3 2024 Workload Dataset v1 on Zenodo](https://zenodo.org/records/18668107) (about 885 MB total). Put the archives in `data/raw/` with their original filenames and keep them compressed. Both builders scan the full year because the archives group jobs by submission month, while the benchmark selects jobs by eligibility.

From the repository root, run these commands with an empty `data/processed/` directory.

```sh
python data_preprocessing/build_benchmark_subset.py
python data_preprocessing/build_load.py
```

The first builder creates `data/processed/2024-07_htc_completed.tsv`, the shared scored cohort of 1,626,015 jobs. The second creates the background arrivals, initial waiting queue and initial running jobs for the node replay. For the pooled replay, the first builder is sufficient.

## Running a replay

Run from the repository root with Python 3.14. These examples print JSON and leave the recorded results in place.

```sh
python simulators/pooled/simulator.py experiments/pooled/generated/chatgpt_6_2/01/policy.py --timeout inf
python simulators/nodes/simulator.py experiments/nodes/generated/chatgpt_6_2/01/policy.py --timeout inf
```

Use `fcfs` or `backfill` in place of the policy path to run a baseline. To save a new result, pass `--output` with a new JSON path.

To collect Qwen responses through a local Ollama instance, run `python generate_qwen.py pooled` or `python generate_qwen.py nodes`. The generator skips existing responses.

## Tests and analysis

```sh
python -m unittest discover -s simulators/pooled
python -m unittest discover -s simulators/nodes
python -m unittest discover -s tests
```

With Matplotlib installed, `python report/analyze_results.py` reproduces the summary calculations and the figure.

## Licenses

- The project code, including the saved scheduling policies, is released under the [MIT License](LICENSE).
- The workload by Guillaume Cochard and Bertrand Simon and the processed inputs derived from it are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [data notice](data/LICENSE.md) records the source and how the files were prepared.
- The original paper text and project figures in `report/figures/` are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- The presentation slides include the *Workflow Optimization* template by Slidesgo, icons by Flaticon and illustrations by Freepik. The template and assets retain their respective terms and are excluded from the project's MIT and CC BY grants. [Template](https://slidesgo.com/theme/workflow-optimization) · [Slidesgo terms](https://slidesgo.com/terms-conditions)
