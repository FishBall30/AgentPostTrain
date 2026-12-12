"""Actual fixed one-output no-tool teacher samples or post-selection diagnostic."""
import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentposttrain.completion_evidence import now, source_identity, verify_source, write_json, write_jsonl
from agentposttrain.completion_tasks import digest
from agentposttrain.model_assets import sha256
from agentposttrain.local_vllm import LocalVLLMModel
from agentposttrain.recorded_generation import recorded_batch
from agentposttrain.no_tool import CONTRACT, COUNTS, NoToolSession, generate_no_tool_tasks, aggregate_no_tool
from agentposttrain.no_tool_selection import verify_diagnostic_selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["teacher", "diagnostic"], required=True)
    parser.add_argument("--split", choices=["train", "validation", "test"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter-run", type=Path)
    parser.add_argument("--selection-record", type=Path)
    parser.add_argument("--backend", choices=["vllm"], default="vllm")
    parser.add_argument("--endpoint", default="http://127.0.0.1:18732")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if args.mode == "teacher" and (args.split == "test" or args.adapter_run or args.selection_record):
        parser.error("teacher uses complete train/validation only, base model, no heldout/selection input")
    if args.mode == "diagnostic" and (args.split != "test" or args.selection_record is None):
        parser.error("diagnostic uses all 12 test cases only after completed DPO selection")
    identity = source_identity(ROOT)
    if not identity["working_tree_clean"] and not args.allow_dirty:
        parser.error("commit source before actual no-tool sampling")
    folder = args.output.resolve(); folder.mkdir(parents=True, exist_ok=False)
    temperature = .7 if args.mode == "teacher" else 0.
    record = {"status": "running", "started_at": now(), **identity, "mode": args.mode, "split": args.split,
        "evaluation_contract": CONTRACT, "task_count": COUNTS[args.split], "temperature": temperature,
        "max_new_tokens": 256, "model_training_performed": False, "actual_tool_calls": 0,
        "scope": "separate fixed synthetic no-tool protocol supplement, never pooled into main 1500/100/200 benchmark",
        "selection_allowed": False, "human_review": "pending", "actual_user_replies": 0}
    write_json(folder / "run.json", record)
    rows = []
    try:
        if args.mode == "diagnostic":
            adapter, selection = verify_diagnostic_selection(args.selection_record, args.adapter_run)
            record["selection_binding"] = selection
        else:
            adapter = None
        # The post-selection gate runs before any held-out prompt is loaded.
        tasks = [t for t in generate_no_tool_tasks() if t["split"] == args.split]
        protocol = json.loads((ROOT / "data/manifests/completion_no_tool_protocol.json").read_text(encoding="utf-8"))
        if protocol.get("evaluation_contract") != CONTRACT or protocol["tasks"][args.split] != {"count": len(tasks), "sha256": digest(tasks)}:
            raise ValueError("fixed no-tool protocol/task hash changed")
        record["protocol_manifest_sha256"] = sha256(ROOT / "data/manifests/completion_no_tool_protocol.json")
        write_jsonl(folder / "tasks.private.jsonl", tasks)
        record["task_manifest_sha256"] = digest(tasks)
        engine = LocalVLLMModel(ROOT / "artifacts/models/qwen7b", ROOT / "data/manifests/completion_qwen7b.json",
            endpoint=args.endpoint, adapter_path=adapter, seed=20261212, max_context=4096)
        record["model"] = engine.metadata(); write_json(folder / "run.json", record)
        episodes = folder / "episodes"; episodes.mkdir()
        for start in range(0, len(tasks), 4):
            selected = tasks[start:start + 4]
            sessions = [NoToolSession(task) for task in selected]
            messages = [session.messages() for session in sessions]
            outputs = recorded_batch(engine, messages, folder / "raw_model", f"no-tool-{start:05d}",
                temperature=temperature, max_new_tokens=256)
            for offset, (session, output) in enumerate(zip(sessions, outputs), start):
                session.advance(output["text"], model_metadata=output)
                row = session.record(); rows.append(row)
                write_json(episodes / f"{offset:03d}.json", row)
            record["completed_episodes"] = len(rows)
            record["successful_episodes_so_far"] = sum(r["evaluation"]["success"] for r in rows)
            write_json(folder / "run.json", record)
            print({"completed": len(rows), "total": len(tasks), "success": record["successful_episodes_so_far"]}, flush=True)
        summary = aggregate_no_tool(tasks, rows)
        write_json(folder / "summary.json", summary)
        record.update(summary=summary, status="completed", exit_code=0)
    except Exception as exc:
        record.update(status="failed", exit_code=1, error_type=type(exc).__name__, error=str(exc))
        traceback.print_exc()
    record["source_unchanged"] = verify_source(ROOT, identity["source_manifest"])
    if not record["source_unchanged"]:
        record.update(status="failed", exit_code=1, source_error="source changed")
    record["finished_at"] = now()
    record["artifacts_sha256"] = {p.relative_to(folder).as_posix(): sha256(p) for p in folder.rglob("*") if p.is_file() and p != folder / "run.json"}
    write_json(folder / "run.json", record)
    print({"status": record["status"], "path": str(folder / "run.json")})
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
