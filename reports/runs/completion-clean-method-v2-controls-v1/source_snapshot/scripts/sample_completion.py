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
    if type(batch_size) is not int or not 1 <= batch_size <= 16:
        raise ValueError("bounded integer episode concurrency required")
    records, batch_logs, active, written = [None] * len(tasks), [], {}, set()
    next_index, step, reported = 0, 0, 0

    def persist_finished():
        nonlocal reported
        for index, session in list(active.items()):
            if not session.done:
                continue
            record = session.record()
            if not replay_dialogue(tasks[index], record)["consistent"]:
                raise ValueError("actual dialogue does not reproduce from raw model output")
            # Persist each actual terminal result immediately, even if an
            # earlier longer episode prevents the ordered cohort from closing.
            # The existing cohort files remain the primary complete-run format.
            write_jsonl(output / f"terminal-{index:05d}.jsonl.gz", [record])
            records[index] = record
            del active[index]
        # Original input order and cohort filenames stay stable even when a
        # shorter later episode completes before an earlier longer episode.
        for start in range(0, len(tasks), batch_size):
            part = records[start:start + batch_size]
            if start not in written and part and all(row is not None for row in part):
                write_jsonl(output / f"batch-{start:05d}.jsonl.gz", part)
                written.add(start)
        count = sum(row is not None for row in records)
        if count != reported:
            print(f"episodes={count}/{len(tasks)} success={sum(bool(r and r['evaluation']['success']) for r in records)}", flush=True)
            reported = count

    while next_index < len(tasks) or active:
        while len(active) < batch_size and next_index < len(tasks):
            active[next_index] = DialogueSession(tasks[next_index], memory_mode=memory_mode, max_turns=max_turns)
            next_index += 1
        for session in active.values():
            rendered = engine.tokenizer.apply_chat_template(session.messages(), tokenize=False, add_generation_prompt=True)
            length = len(engine.tokenizer(rendered, add_special_tokens=False)["input_ids"])
            if length + max_new_tokens > engine.max_context:
                session.abort("CONTEXT_LIMIT", attempted=False)
        persist_finished()
        if not active:
            continue
        # Refill freed slots before calling the model, while each conversation
        # remains a separate causal sequence with its own actual sandbox.
        if len(active) < batch_size and next_index < len(tasks):
            continue
        indices = list(active)
        messages = [active[i].messages() for i in indices]
        backend_call_start = len(getattr(engine, 'calls', []))
        try:
            outputs = engine.generate(messages, temperature=temperature, max_new_tokens=max_new_tokens)
            # Preserve returned raw input/output BEFORE any tool is executed.
            # Interrupted current cohorts therefore retain real model evidence.
            write_jsonl(output / f"raw-model-batch-{step:05d}.jsonl.gz", [
                {"input_index": index, "task_id": tasks[index]["task_id"], "messages": message, "output": result}
                for index, message, result in zip(indices, messages, outputs)])
            if len(outputs) != len(indices):
                raise ValueError("backend response count mismatch")
        except Exception as exc:
            for session in active.values():
                session.abort(type(exc).__name__, attempted=True)
            batch_logs.append({"status": "failed", "error_type": type(exc).__name__, "task_count": len(active),
                               "actual_backend_records": getattr(engine, 'calls', [])[backend_call_start:]})
            write_jsonl(output / f"failed-batch-{step:05d}.jsonl.gz", [s.record() for s in active.values()])
            write_json(output / f"failed-batch-{step:05d}.json", batch_logs)
            raise
        batch_logs.append({"status": "completed", "task_count": len(indices), "input_indices": indices,
                           "seconds": outputs[0]["batch_seconds"],
                           "input_tokens": sum(o["input_tokens"] for o in outputs),
                           "output_tokens": sum(o["output_tokens"] for o in outputs)})
        for index, result in zip(indices, outputs):
            active[index].advance(result["text"], model_metadata=result)
        persist_finished()
        step += 1
    return records, batch_logs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "validation", "test"], required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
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
    if not 0 <= args.limit <= 1500 or not 0 <= args.offset < 1500 or not 1 <= args.batch_size <= 16 or not 0 <= args.temperature <= 2:
        parser.error("invalid sampling bounds")
    identity = source_identity(ROOT)
    if not identity["working_tree_clean"] and not args.allow_dirty:
        parser.error("commit code first or explicitly mark development --allow-dirty")
    tasks = [t for t in generate_tasks() if t["split"] == args.split]
    if args.offset >= len(tasks) or (args.limit and args.limit > len(tasks)-args.offset):
        parser.error("exact task window outside selected split; refuse silent clamping")
    tasks = tasks[args.offset:args.offset+args.limit] if args.limit else tasks[args.offset:]
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    episodes = folder / "episodes"
    episodes.mkdir()
    if not identity["working_tree_clean"]:
        for name in identity["source_manifest"]:
            snapshot = folder / "source_snapshot" / name
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes((ROOT / name).read_bytes())
    write_jsonl(folder / "tasks.private.jsonl", tasks)
    record = {"status": "running", "started_at": now(), **identity,
              "scope": "actual turn-by-turn local Qwen7B model; synthetic business/user environment",
              "config": vars(args) | {"output": str(folder), "adapter": str(args.adapter) if args.adapter else None},
              "task_count": len(tasks), "task_manifest_sha256": digest(tasks),
              "task_split_counts": dict(Counter(t["split"] for t in tasks)), "training_performed": False,
              "scheduler": "continuous independent episodes; stable input order; raw model batches persisted before execution"}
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
