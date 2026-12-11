"""Run actual batched multi-turn Qwen 7B model/tool interactions, retaining failures."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentposttrain.completion_tasks import generate_tasks, digest
from agentposttrain.completion_evidence import (now, source_identity, verify_source, write_json, write_jsonl,
                                               read_jsonl, aggregate)
from agentposttrain.dialogue import DialogueSession, replay_dialogue
from agentposttrain.local_model import LocalQuantizedModel
from agentposttrain.local_vllm import LocalVLLMModel
from agentposttrain.model_assets import sha256


def sample_tasks(engine, tasks, output, *, temperature=0.0, batch_size=4, max_new_tokens=256,
                 memory_mode="full", max_turns=12):
    records, batch_logs = [], []
    # Stable contiguous batches. Each conversation remains separate; no packing
    # or cross-example attention. Short episodes finish and leave their batch.
    for start in range(0, len(tasks), batch_size):
        sessions = [DialogueSession(t, memory_mode=memory_mode, max_turns=max_turns)
                    for t in tasks[start:start + batch_size]]
        while any(not s.done for s in sessions):
            active = []
            for session in sessions:
                if session.done:
                    continue
                rendered = engine.tokenizer.apply_chat_template(session.messages(), tokenize=False, add_generation_prompt=True)
                length = len(engine.tokenizer(rendered, add_special_tokens=False)["input_ids"])
                if length + max_new_tokens > engine.max_context:
                    session.abort("CONTEXT_LIMIT", attempted=False)
                else:
                    active.append(session)
            if not active:
                break
            messages = [s.messages() for s in active]
            backend_call_start = len(getattr(engine,'calls',[]))
            try:
                outputs = engine.generate(messages, temperature=temperature, max_new_tokens=max_new_tokens)
            except Exception as exc:
                # A failed GPU attempt remains an explicit experiment failure;
                # no smaller-model or CPU fallback and no fabricated raw text.
                for session in active:
                    session.abort(type(exc).__name__, attempted=True)
                batch_logs.append({"status": "failed", "error_type": type(exc).__name__, "task_count": len(active),
                                   "actual_backend_records":getattr(engine,'calls',[])[backend_call_start:]})
                write_jsonl(output / f"failed-batch-{start:05d}.jsonl.gz", [s.record() for s in sessions])
                write_json(output / f"failed-batch-{start:05d}.json", batch_logs)
                raise
            batch_logs.append({"status": "completed", "task_count": len(active),
                               "seconds": outputs[0]["batch_seconds"],
                               "input_tokens": sum(o["input_tokens"] for o in outputs),
                               "output_tokens": sum(o["output_tokens"] for o in outputs)})
            for session, result in zip(active, outputs):
                session.advance(result["text"], model_metadata=result)
        batch_records = [s.record() for s in sessions]
        for task, record in zip(tasks[start:start + batch_size], batch_records):
            check = replay_dialogue(task, record)
            if not check["consistent"]:
                raise ValueError("actual dialogue does not reproduce from raw model output")
        # Atomic new file per completed batch preserves progress on interruption.
        write_jsonl(output / f"batch-{start:05d}.jsonl.gz", batch_records)
        records.extend(batch_records)
        print(f"episodes={len(records)}/{len(tasks)} success={sum(r['evaluation']['success'] for r in records)}", flush=True)
    return records, batch_logs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "validation", "test"], required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--memory-mode", choices=["full", "window", "summary"], default="full")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--backend", choices=['hf','vllm'], default='hf')
    parser.add_argument("--endpoint", default='http://127.0.0.1:18732')
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.limit <= 1500 or not 1 <= args.batch_size <= 16 or not 0 <= args.temperature <= 2:
        parser.error("invalid sampling bounds")
    identity = source_identity(ROOT)
    if not identity["working_tree_clean"] and not args.allow_dirty:
        parser.error("commit code first or explicitly mark development --allow-dirty")
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    episodes = folder / "episodes"
    episodes.mkdir()
    if not identity["working_tree_clean"]:
        for name in identity["source_manifest"]:
            snapshot = folder / "source_snapshot" / name
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes((ROOT / name).read_bytes())
    tasks = [t for t in generate_tasks() if t["split"] == args.split]
    if args.limit:
        tasks = tasks[:args.limit]
    write_jsonl(folder / "tasks.private.jsonl", tasks)
    record = {"status": "running", "started_at": now(), **identity,
              "scope": "actual turn-by-turn local Qwen7B model; synthetic business/user environment",
              "config": vars(args) | {"output": str(folder), "adapter": str(args.adapter) if args.adapter else None},
              "task_count": len(tasks), "task_manifest_sha256": digest(tasks),
              "task_split_counts": dict(Counter(t["split"] for t in tasks)), "training_performed": False}
    write_json(folder / "run.json", record)
    try:
        engine_class=LocalQuantizedModel if args.backend=='hf' else LocalVLLMModel
        extra={} if args.backend=='hf' else {'endpoint':args.endpoint}
        engine = engine_class(ROOT / "artifacts/models/qwen7b", ROOT / "data/manifests/completion_qwen7b.json",
                              adapter_path=args.adapter, seed=args.seed, max_context=args.max_context,**extra)
        record["model"] = engine.metadata()
        write_json(folder / "run.json", record)
        rows, batch_logs = sample_tasks(engine, tasks, episodes, temperature=args.temperature,
                    batch_size=args.batch_size, max_new_tokens=args.max_new_tokens, memory_mode=args.memory_mode)
        write_json(folder / "batches.json", batch_logs)
        write_json(folder / "summary.json", {"overall": aggregate(rows),
                   "by_family": {family: aggregate([r for r,t in zip(rows,tasks) if t["family"] == family])
                                 for family in sorted({t["family"] for t in tasks})},
                   "stop_reasons": dict(Counter(r["evaluation"]["stop_reason"] for r in rows)),
                   "cleaning_not_applied_to_evaluation_denominator": True})
        record["model"] = engine.metadata()
        record["artifacts_sha256"] = {p.relative_to(folder).as_posix(): sha256(p)
                                      for p in sorted(folder.rglob("*")) if p.is_file() and p.name != "run.json"}
        record.update(status="completed", exit_code=0)
    except Exception as exc:
        record.update(status="failed", exit_code=1, error_type=type(exc).__name__, error=str(exc))
        traceback.print_exc()
    record["source_unchanged"] = verify_source(ROOT, identity["source_manifest"])
    if not record["source_unchanged"]:
        record.update(status="failed", exit_code=1, source_error="source changed during actual execution")
    record["finished_at"] = now()
    record["artifacts_sha256"] = {p.relative_to(folder).as_posix(): sha256(p)
                                  for p in sorted(folder.rglob("*")) if p.is_file() and p.name != "run.json"}
    write_json(folder / "run.json", record)
    print({"status": record["status"], "run": str(folder / "run.json")})
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
