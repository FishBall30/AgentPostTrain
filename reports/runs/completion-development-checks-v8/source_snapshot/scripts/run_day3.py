"""Build and clean a small original scripted corpus, with explicit negative controls."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentposttrain.tasks import generate_tasks, public_view, digest
from agentposttrain.scripted import generate_trajectory
from agentposttrain.pipeline import clean_candidates, evaluate_candidates, make_controls, write_json, write_jsonl


def run(output: Path, seed: int = 20261206, variants_per_family: int = 4):
    output = output.resolve()
    if output.exists():
        raise ValueError("output exists; choose a new directory to preserve evidence")
    tasks = generate_tasks(seed, variants_per_family)
    references = [generate_trajectory(t) for t in tasks]
    no_retry = [generate_trajectory(t, "no_retry") for t in tasks]
    controls, control_manifest = make_controls(tasks, references)
    candidates = references + controls
    cleaned = clean_candidates(tasks, candidates)
    evaluations = {"reference": evaluate_candidates(tasks, references), "no_retry": evaluate_candidates(tasks, no_retry)}
    expectations = [{"trajectory_id": c["trajectory_id"], "should_accept": True, "kind": "reference", "expected_stage": None}
                    for c in references] + control_manifest
    decisions = {d["trajectory_id"]: d for d in cleaned["decisions"]}
    confusion = Counter()
    mismatches = []
    for label in expectations:
        actual = decisions[label["trajectory_id"]]
        confusion["tp" if label["should_accept"] and actual["accepted"] else
                  "fn" if label["should_accept"] else "fp" if actual["accepted"] else "tn"] += 1
        if actual["rejection_stage"] != label["expected_stage"]:
            mismatches.append({"trajectory_id": label["trajectory_id"], "expected_stage": label["expected_stage"],
                               "actual_stage": actual["rejection_stage"]})
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / "tasks.private.jsonl", tasks)
    write_jsonl(output / "tasks.public.jsonl", [{"task_id": t["task_id"], "input": public_view(t)} for t in tasks])
    write_json(output / "split_manifest.json", {"protocol": "day3-v1", "seed": seed,
               "split_unit": "whole scenario_family/template/group; not independent generalization evaluation",
               "tasks": [{key: task[key] for key in ("task_id", "group_id", "template_id", "scenario_family", "difficulty", "split")}
                         for task in tasks]})
    write_jsonl(output / "raw_candidates.jsonl", candidates)
    write_jsonl(output / "control_manifest.jsonl", expectations)
    write_jsonl(output / "decisions.jsonl", cleaned["decisions"])
    for split in ("train", "validation", "test"):
        ids = {t["task_id"] for t in tasks if t["split"] == split}
        write_jsonl(output / f"accepted_{split}.jsonl", [c for c in cleaned["accepted"] if c["task_id"] in ids])
    for strategy, trajectories in (("reference", references), ("no_retry", no_retry)):
        write_jsonl(output / f"{strategy}.trajectories.jsonl", trajectories)
        write_jsonl(output / f"{strategy}.evaluation.jsonl", evaluations[strategy]["results"])
    source_paths = [p for folder in (ROOT / "src", ROOT / "scripts") for p in folder.rglob("*.py")]
    summary = {"schema_version": 1, "protocol": "day3-v1", "data_origin": "original_synthetic_scripted",
               "seed": seed, "random_draws": False, "variants_per_family": variants_per_family,
               "tasks": len(tasks), "families": len({t["scenario_family"] for t in tasks}),
               "tasks_by_split": dict(sorted(Counter(t["split"] for t in tasks).items())),
               "tasks_by_difficulty": dict(sorted(Counter(str(t["difficulty"]) for t in tasks).items())),
               "tasks_canonical_sha256": digest(tasks), "source_sha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source_paths)},
               "cleaning": cleaned["summary"], "control_check": {"positive_means": "candidate should be retained (including duplicate rejection protocol)",
                   **{k: confusion[k] for k in ("tp", "fp", "fn", "tn")}, "stage_mismatches": mismatches,
                   "label_scope": "controlled corruptions; not human-reviewed cleaning precision"},
               "evaluations": {k: {field: value for field, value in report.items() if field != "results"} for k, report in evaluations.items()},
               "limitations": ["No LLM/API generation, Qwen baseline, BGE, semantic deduplication, judge, SFT or DPO was run.",
                   "Structured visible intent/slots are supplied; scripted results do not measure natural-language understanding.",
                   "Only nine hand-authored families with related variants; these are development checks, not independent model performance.",
                   "Natural-language final prose is not semantically judged; only the declared structured facts are grounded.",
                   "Private means evaluator-only, not personal data; all entities and transactions are original synthetic data."]}
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--variants-per-family", type=int, default=4)
    args = parser.parse_args()
    try:
        report = run(args.output, args.seed, args.variants_per_family)
        import json
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        # A violated predeclared control is a pipeline validation failure, not a
        # reason to relabel or silently discard the candidate.
        return 1 if report["control_check"]["stage_mismatches"] else 0
    except Exception as exc:
        print(f"day3 pipeline failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
