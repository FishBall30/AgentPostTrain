"""Small shared evidence utilities; metadata never substitutes for execution."""
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess

from .completion_tasks import canonical
from .model_assets import sha256


def now():
    return datetime.now(timezone.utc).isoformat()


def source_identity(root):
    root = Path(root)
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    names = {p for p in tracked if p and (root / p).is_file() and not p.startswith(("reports/", "docs/"))}
    for directory in ("src", "scripts", "tests", "configs", "requirements", "data/manifests", "practice"):
        names.update(p.relative_to(root).as_posix() for p in (root / directory).rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts and p.suffix not in {".pyc", ".pyo"}
                     and not p.relative_to(root).as_posix().startswith((
                         "practice/vllm_local/runtime/", "practice/vllm_local/downloads/", "practice/vllm_local/artifacts/")))
    files = {p: sha256(root / p) for p in sorted(names)}
    return {"code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "working_tree_clean": not bool(subprocess.check_output(["git", "status", "--porcelain=v1"], cwd=root)),
            "source_manifest": files,
            "packages": dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions()))}


def verify_source(root, before):
    return all((Path(root) / name).is_file() and sha256(Path(root) / name) == value
               for name, value in before.items())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_jsonl(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    if path.exists():
        raise ValueError("refuse to overwrite JSONL evidence")
    if path.suffix == ".gz":
        with path.open("xb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as packed:
            for row in rows:
                packed.write((canonical(row) + "\n").encode("utf-8"))
    else:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(canonical(row) + "\n")


def metric(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None,
            "undefined_reason": None if denominator else "no_applicable_samples"}


def aggregate(records):
    evaluations = [r["evaluation"] for r in records]
    events=[event for r in records for event in r['events']]
    return {"episodes": len(evaluations),
            "strict_pass_at_1": metric(sum(e["success"] for e in evaluations), len(evaluations)),
            "action_schema_rate":metric(sum(action_structure_valid(event,r['tools']) for r in records for event in r['events']),len(events)),
            "tool_schema_rate": metric(sum(e["schema_valid_calls"] for e in evaluations), sum(e["tool_candidates"] for e in evaluations)),
            "tool_schema_denominator_scope":"only outputs whose parsed kind is tool; action_schema_rate also counts invalid kinds and malformed JSON",
            "unfounded_argument_rate": metric(sum(e["unfounded_calls"] for e in evaluations), sum(e["schema_valid_calls"] for e in evaluations)),
            "plan_milestone_rate": metric(sum(e["completed_milestones"] for e in evaluations), sum(e["required_milestones"] for e in evaluations)),
            "actual_tool_calls": sum(e["actual_tool_calls"] for e in evaluations),
            "actual_model_turns": sum(e["model_turns"] for e in evaluations),
            "episodes_with_memory_eviction": sum(e["dropped_pairs"] > 0 for e in evaluations),
            "episodes_with_summary_injection": sum(e["summary_injections"] > 0 for e in evaluations),
            "ast_note": "strict JSON action structure and typed tool arguments; not arbitrary program AST semantics"}


def action_structure_valid(event,tools):
    """Pure structural score, deliberately independent of provenance/success."""
    from .dialogue import parse_action
    from .schema import validate_arguments
    from .commerce import COMMERCE_SPECS
    from .errors import ToolError
    if event.get('model_metadata',{}).get('finish_reason')=='length':return False
    try:
        action=parse_action(event['raw_response']);kind=action.get('kind')
        if kind=='tool':
            allowed={s['function']['name'] for s in tools}
            if set(action)!={'kind','tool','arguments'} or action.get('tool') not in allowed:return False
            validate_arguments(action['tool'],action['arguments'],specs=COMMERCE_SPECS)
            return True
        if kind=='ask':
            slots=action.get('slots')
            return (set(action)=={'kind','slots'} and type(slots) is list and bool(slots)
                    and all(type(x) is str for x in slots) and len(set(slots))==len(slots))
        if kind=='final':
            return (set(action)=={'kind','status','facts'} and action.get('status') in {'success','rejected'}
                    and type(action.get('facts')) is dict and bool(action['facts']))
        return False
    except (ValueError,TypeError,KeyError,ToolError,RecursionError):return False
