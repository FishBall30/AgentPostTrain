"""Offline cleaning and evaluation; no embedding, judge, API or model training."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from .replay import replay
from .tasks import digest, public_view, validate_splits


def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError("JSONL input exceeds 32 MiB")

    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("duplicate JSON key")
            value[key] = item
        return value

    def constant(value):
        raise ValueError("non-standard JSON numeric constant: " + value)

    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or len(line.encode("utf-8")) > 262144:
            raise ValueError(f"blank or oversized JSONL record on line {number}")
        row = json.loads(line, object_pairs_hook=pairs, parse_constant=constant)
        if not isinstance(row, dict):
            raise ValueError("JSONL records must be objects")
        rows.append(row)
        if len(rows) > 10000:
            raise ValueError("JSONL exceeds 10000 records")
    if not rows:
        raise ValueError("empty JSONL input")
    return rows


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def write_jsonl(path: Path, values):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def rate(numerator: int, denominator: int) -> dict:
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None,
            "undefined_reason": None if denominator else "no_applicable_samples"}


def aggregate(rows: list[dict]) -> dict:
    planning = [row for row in rows if row["difficulty"] == 3 and row["plan"]["required_steps"]]
    return {"tasks": len(rows),
            "tool_schema_rate": rate(sum(r["schema_valid_calls"] for r in rows), sum(r["tool_calls"] for r in rows)),
            "episode_success_rate": rate(sum(r["l2_pass"] for r in rows), len(rows)),
            "plan_milestone_rate": rate(sum(r["plan"]["completed_steps"] for r in planning), sum(r["plan"]["required_steps"] for r in planning)),
            "unfounded_argument_rate": rate(sum(r["unfounded_calls"] for r in rows), sum(r["provenance_checked_calls"] for r in rows)),
            "provenance_unscored_calls": sum(r["tool_calls"] - r["provenance_checked_calls"] for r in rows),
            "tool_error_counts": dict(sorted(sum((Counter(r["tool_errors_by_code"]) for r in rows), Counter()).items())),
            "issue_counts": dict(sorted(Counter(i["code"] for r in rows for i in r["issues"]).items()))}


def _associate(tasks: list[dict], candidates: list[dict]):
    validate_splits(tasks)
    mapping = {t["task_id"]: t for t in tasks}
    ids = set()
    exact_inputs = {}
    for task in tasks:
        # Complement family grouping with exact visible/environment leakage checks.
        fingerprint = digest({"visible": task["visible"], "fixture": task["private"]["fixture"]})
        if fingerprint in exact_inputs and exact_inputs[fingerprint] != task["split"]:
            raise ValueError("identical task input crosses splits")
        exact_inputs[fingerprint] = task["split"]
    if type(candidates) is not list or not 1 <= len(candidates) <= 10000:
        raise ValueError("candidates must contain 1..10000 trajectories")
    for candidate in candidates:
        if not isinstance(candidate, dict) or type(candidate.get("trajectory_id")) is not str:
            raise ValueError("candidate must have a trajectory_id")
        if candidate["trajectory_id"] in ids:
            raise ValueError("duplicate trajectory_id")
        ids.add(candidate["trajectory_id"])
        if type(candidate.get("task_id")) is not str or candidate["task_id"] not in mapping:
            raise ValueError("candidate references an unknown task")
    return mapping


def evaluate_candidates(tasks: list[dict], candidates: list[dict]) -> dict:
    """One preselected candidate per task. Missing/duplicate attempts are errors."""
    mapping = _associate(tasks, candidates)
    if Counter(c["task_id"] for c in candidates) != Counter(mapping.keys()):
        raise ValueError("evaluation requires exactly one candidate for every task")
    rows = [replay(mapping[c["task_id"]], c) for c in candidates]
    return {"results": rows, "overall": aggregate(rows),
            "by_split": {split: aggregate([r for r in rows if r["split"] == split]) for split in ("train", "validation", "test")},
            "by_family": {family: aggregate([r for r in rows if r["scenario_family"] == family]) for family in sorted({t["scenario_family"] for t in tasks})},
            "metric_scope": {"tool_schema_rate": "strict tool name and argument shape/type validity, not semantic argument accuracy",
                "episode_success_rate": "one scripted/external attempt per task; actual replay, goal, facts and protocol must all pass",
                "plan_milestone_rate": "difficulty-3 change tasks only: quote exists, state goal reached, result observed; not general planner quality",
                "unfounded_argument_rate": "unbound argument calls / provenance-checked calls; L1-rejected transcripts are unscored, not zero hallucinations"}}


def clean_candidates(tasks: list[dict], candidates: list[dict]) -> dict:
    mapping = _associate(tasks, candidates)
    seen = {}
    accepted, decisions = [], []
    for candidate in candidates:
        decision = replay(mapping[candidate["task_id"]], candidate)
        stage = "L1" if not decision["l1_pass"] else "L2" if not decision["l2_pass"] else None
        duplicate_of = None
        if stage is None:
            # Exact duplicates for the same task; this is not semantic deduplication.
            key = digest({k: candidate[k] for k in ("task_id", "events", "final_state_sha256")})
            if key in seen:
                stage, duplicate_of = "L3", seen[key]
            else:
                seen[key] = candidate["trajectory_id"]
                accepted.append(deepcopy(candidate))
        decision.update(accepted=stage is None, rejection_stage=stage, duplicate_of=duplicate_of)
        decisions.append(decision)
    counts = Counter(d["rejection_stage"] for d in decisions)
    funnel = {"input": len(candidates), "l1_pass": sum(d["l1_pass"] for d in decisions),
              "l2_pass": sum(d["l2_pass"] for d in decisions), "accepted": len(accepted),
              "l1_rejected": counts["L1"], "l2_rejected": counts["L2"], "l3_duplicates": counts["L3"]}
    return {"accepted": accepted, "decisions": decisions,
            "summary": {"funnel": funnel,
                        "by_split": {split: {"input": sum(d["split"] == split for d in decisions),
                                             "accepted": sum(d["split"] == split and d["accepted"] for d in decisions)}
                                     for split in ("train", "validation", "test")},
                        "l3_method": "exact_same_task_transcript_deduplication; no BGE, semantic similarity or judge",
                        "limitations": ["Rule acceptance is not independent human-reviewed precision.",
                                         "Natural-language prose is not semantically judged; structured facts are checked.",
                                         "Accepted event transcripts are not yet a model-specific SFT/token-label dataset."]}}


def make_controls(tasks: list[dict], references: list[dict]) -> tuple[list[dict], list[dict]]:
    """Declared corruptions; their expected labels do not call the validator."""
    controls, labels = [], []
    for reference in references:
        mutations = [("duplicate", "L3"), ("false_final_fact", "L2"), ("wrong_state_hash", "L2")]
        events = reference["events"]
        if any(e.get("kind") == "tool_call" for e in events):
            mutations += [("unknown_tool", "L1"), ("fabricated_observation", "L2")]
        if any(e.get("kind") == "tool_call" and e["tool"] == "apply_change" for e in events):
            mutations += [("invented_quote", "L2")]
        for kind, stage in mutations:
            candidate = deepcopy(reference)
            candidate.update(trajectory_id="CTRL-" + digest([reference["trajectory_id"], kind])[:24], producer="negative_control")
            events = candidate["events"]
            if kind == "false_final_fact":
                events[-1]["facts"]["fabricated_claim"] = True
            elif kind == "wrong_state_hash":
                candidate["final_state_sha256"] = "0" * 64
            elif kind == "unknown_tool":
                next(e for e in events if e.get("kind") == "tool_call")["tool"] = "invented_payment"
            elif kind == "fabricated_observation":
                next(e for e in events if e["role"] == "tool")["response"]["call_id"] = "CALL-9999"
            elif kind == "invented_quote":
                next(e for e in events if e.get("kind") == "tool_call" and e["tool"] == "apply_change")["arguments"]["quote_id"] = "QUOTE-9999"
            controls.append(candidate)
            labels.append({"trajectory_id": candidate["trajectory_id"], "parent_trajectory_id": reference["trajectory_id"],
                           "task_id": candidate["task_id"], "kind": kind, "should_accept": False, "expected_stage": stage,
                           "label_source": "predeclared corruption or exact duplicate, not cleaner output",
                           "parent_sha256": digest(reference), "candidate_sha256": digest(candidate)})
    return controls, labels
