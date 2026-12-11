# Baseline checks for Table 4

These exploratory replays all score the same 1,626,015 completed July jobs. Table 4 divides `mean_wait_seconds` by 3,600 and rounds to three decimal places. `wall_seconds` is the elapsed time of the exploratory replay.

| Arrival workload | Initial state | Resources | FCFS | Greedy backfill |
| --- | --- | --- | --- | --- |
| Completed only | Empty | Pool | [JSON](fcfs_pooled.json) | [JSON](backfill_pooled.json) |
| Completed only | Empty | Nodes | [JSON](fcfs_nodes.json) | [JSON](backfill_nodes.json) |
| Completed only | Historical | Nodes | [JSON](fcfs_nodes_initial.json) | [JSON](backfill_nodes_initial.json) |
| Completed and background | Historical | Nodes | [JSON](fcfs_nodes_initial_background.json) | [JSON](backfill_nodes_initial_background.json) |
