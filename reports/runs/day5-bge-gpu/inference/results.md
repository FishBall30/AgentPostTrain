# Day 5 actual inference results

Original Qwen Instruct; no project SFT/DPO. Synthetic frozen tasks. These are sequential client measurements, not vLLM throughput.

| Arm | Successful episodes | Model calls | Prompt tokens | Generated tokens | Median episode seconds |
| --- | --- | --- | --- | --- | --- |

Split: test. Selection: all_tasks_in_split_once_per_arm.
The first episode in the first arm includes cold Qwen loading. Failed/short trajectories can consume fewer tokens without being more efficient.
BGE Recall@6: 1.0 on 12 synthetic single-tool queries; 54 documents, 6 executable tools.
See per-arm evaluation.json and per-task records for raw model responses, guards, tool observations, usage and replay issues.
