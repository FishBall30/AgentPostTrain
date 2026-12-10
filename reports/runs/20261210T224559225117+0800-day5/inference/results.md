# Day 5 actual inference results

Original Qwen Instruct; no project SFT/DPO. Synthetic frozen tasks. These are sequential client measurements, not vLLM throughput.

| Arm | Successful episodes | Model calls | Prompt tokens | Generated tokens | Median episode seconds |
| --- | --- | --- | --- | --- | --- |
| react_full | 0/3 | 4 | 5091 | 106 | 2.036 |
| plan_full | 0/3 | 3 | 3754 | 60 | 0.621 |
| plan_window | 0/3 | 3 | 3754 | 60 | 0.634 |
| plan_summary | 0/3 | 3 | 3754 | 60 | 0.615 |
| plan_summary_bge | 0/3 | 3 | 3665 | 60 | 0.583 |

Split: train. Selection: first_task_per_family_then_source_order.
The first episode in the first arm includes cold Qwen loading. Failed/short trajectories can consume fewer tokens without being more efficient.
BGE Recall@6: 1.0 on 12 synthetic single-tool queries; 54 documents, 6 executable tools.
See per-arm evaluation.json and per-task records for raw model responses, guards, tool observations, usage and replay issues.
