# Day 5 actual inference results

Original Qwen Instruct; no project SFT/DPO. Synthetic frozen tasks. These are sequential client measurements, not vLLM throughput.

| Arm | Successful episodes | Model calls | Prompt tokens | Generated tokens | Median episode seconds |
| --- | --- | --- | --- | --- | --- |
| react_full | 0/12 | 12 | 16378 | 339 | 0.780 |
| plan_full | 0/12 | 26 | 36283 | 913 | 2.211 |
| plan_window | 0/12 | 26 | 36283 | 913 | 2.304 |
| plan_summary | 0/12 | 26 | 36283 | 913 | 2.167 |
| plan_summary_bge | 0/12 | 26 | 35552 | 927 | 2.230 |

Split: test. Selection: all_tasks_in_split_once_per_arm.
The first episode in the first arm includes cold Qwen loading. Failed/short trajectories can consume fewer tokens without being more efficient.
BGE Recall@6: 1.0 on 12 synthetic single-tool queries; 54 documents, 6 executable tools.
See per-arm evaluation.json and per-task records for raw model responses, guards, tool observations, usage and replay issues.
