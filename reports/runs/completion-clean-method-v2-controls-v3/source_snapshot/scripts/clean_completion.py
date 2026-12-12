"""Run the union teacher cleaner with authentic serial and parallel evidence."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentposttrain.completion_tasks import canonical, digest
from agentposttrain.completion_evidence import now, source_identity, verify_source, write_json, write_jsonl
from agentposttrain.completion_clean import normalize, parse_judgement
from agentposttrain.model_assets import sha256
from agentposttrain.recorded_generation import recorded_batch
from agentposttrain.unified_clean import (SERIAL, PARALLEL, NO_TOOL, load_serial_candidates, load_parallel_candidates, load_no_tool_candidates,
    validate_candidates, clean_union, encode_target, export_views, general_count)
from agentposttrain.completion_clean_semantics import METHOD, JUDGE_V2, semantic_record, authenticated_baseline

JUDGE_SYSTEM = JUDGE_V2
GENERAL_TOPICS = ["解释为什么电水壶会自动断电", "用两句话解释彩虹产生的原因", "给出三个整理学习笔记的建议",
    "写一句礼貌的会议改期请求", "把'Please keep the door closed.'翻译成中文", "解释列表和集合的区别",
    "写一个不含个人信息的周末学习计划", "说明验证事实来源为什么重要", "用简单语言解释二分查找",
    "解释同时保存原始数据与处理记录的意义", "写一段给新同事的简短欢迎词", "说明运动前热身的一般目的"]


def share_row(messages, identity, last_only):
    return {**identity, "system": messages[0]["content"], "supervise_last_only": last_only,
            "conversations": [{"from": "human" if m["role"] == "user" else "gpt", "value": m["content"]} for m in messages[1:]],
            "training_entry": "audited pretokenized arrays; generic ShareGPT import must honor supervise_last_only"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for split in ("train", "validation"):
        parser.add_argument(f"--{split}-run", type=Path, action="append", default=[])
        parser.add_argument(f"--{split}-partial-run", type=Path, action="append", default=[])
        parser.add_argument(f"--parallel-{split}-run", type=Path, required=True)
        parser.add_argument(f"--no-tool-{split}-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-clean-run", type=Path, required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    parser.add_argument("--endpoint", default="http://127.0.0.1:18732")
    args = parser.parse_args()
    identity = source_identity(ROOT)
    if not identity["working_tree_clean"] and not args.allow_dirty:
        parser.error("commit source before actual cleaning")
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    record = {"status": "running", "started_at": now(), **identity, "cleaner_contract": "unified-teacher-clean-v3-public-behavior",
        "judge_is_human_ground_truth": False, "human_review": "pending", "threshold": .92,
        "deduplication_method": METHOD, "judge_system_sha256": digest(JUDGE_SYSTEM),
        "bounded_method_revision": "one train-evidence-driven revision; no further retention-count tuning; all 642 L2 candidates rejudged",
        "model_training_performed": False,
        "supervision_policy": "serial: all original assistant turns; parallel: two exact actual request-plus-raw-response rows, last assistant only; no-tool: one actual terminal response, no invented user reply"}
    write_json(folder / "run.json", record)
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(ROOT / "artifacts/models/qwen7b"), local_files_only=True,
            trust_remote_code=False, use_fast=True)
        if not tokenizer.is_fast:
            raise ValueError("fixed real fast tokenizer required")
        manifest = json.loads((ROOT / "data/manifests/completion_qwen7b.json").read_text(encoding="utf-8"))
        candidates, bindings = [], []
        for split in ("train", "validation"):
            for partial in (False, True):
                names = getattr(args, split + ("_partial_run" if partial else "_run"))
                for path in names:
                    loaded, evidence = load_serial_candidates(ROOT, path, tokenizer, manifest, allow_partial=partial)
                    if {item["task"]["split"] for item in loaded} != {split}:
                        raise ValueError("serial input supplied under wrong split argument")
                    candidates.extend(loaded); bindings.append(evidence)
            loaded, evidence = load_parallel_candidates(ROOT, getattr(args, "parallel_" + split + "_run"), tokenizer, manifest)
            if {item["task"]["split"] for item in loaded} != {split}:
                raise ValueError("parallel input supplied under wrong split argument")
            candidates.extend(loaded); bindings.append(evidence)
            loaded, evidence = load_no_tool_candidates(ROOT, getattr(args, "no_tool_" + split + "_run"), tokenizer, manifest)
            if {item["task"]["split"] for item in loaded} != {split}:
                raise ValueError("no-tool input supplied under wrong split argument")
            candidates.extend(loaded); bindings.append(evidence)
        record["candidate_coverage"] = validate_candidates(candidates, require_complete=True)
        record["full_planned_candidate_count_reached"] = True
        record["inputs"] = [e.binding for e in bindings]
        record["raw_candidate_counts"] = {split: {
            "candidate_episodes": sum(c["task"]["split"] == split for c in candidates),
            "unique_original_tasks": len({c["task"]["task_id"] for c in candidates if c["task"]["split"] == split}),
            "serial_episodes": sum(c["variant"] == SERIAL and c["task"]["split"] == split for c in candidates),
            "parallel_variants": sum(c["variant"] == PARALLEL and c["task"]["split"] == split for c in candidates),
            "no_tool_terminal_episodes": sum(c["variant"] == NO_TOOL and c["task"]["split"] == split for c in candidates),
            "actual_user_reply_episodes": sum(any("user_reply" in e for e in c["record"]["events"])
                for c in candidates if c["task"]["split"] == split and c["variant"] == SERIAL),
            "actual_intent_update_episodes": sum(any("user_update" in e for e in c["record"]["events"])
                for c in candidates if c["task"]["split"] == split and c["variant"] == SERIAL)} for split in ("train", "validation")}
        write_jsonl(folder / "input_candidates.jsonl", [{"candidate_id": c["candidate_id"], "task_id": c["task"]["task_id"],
            "split": c["task"]["split"], "variant": c["variant"], "task_sha256": digest(c["task"]),
            "record_sha256": c["record_sha256"], "source_run_sha256": c["source_run_sha256"],
            "initial_stage": c["initial_stage"], "l1_pass": c["l1_pass"], "l2_pass": c["l2_pass"]} for c in candidates])
        write_jsonl(folder / "historical_contract_rejections.jsonl", [c["contract_delta"] for c in candidates if "contract_delta" in c])
        successful = sorted((c for c in candidates if c["initial_stage"] is None), key=lambda c: c["candidate_id"])
        if not successful:
            raise ValueError("no real replay-successful candidates; training blocked")
        baseline = authenticated_baseline(ROOT, args.baseline_clean_run, candidates, tokenizer, manifest)
        bindings.append(baseline["evidence"])
        record["baseline_clean_binding"] = baseline["evidence"].binding
        record["baseline_reproduced_summary"] = baseline["reproduced_original_summary"]
        semantics = {c["candidate_id"]: semantic_record(c) for c in successful}
        comparison_keys = {cid: row["comparison_key"] for cid, row in semantics.items()}
        write_jsonl(folder / "dedup.semantic_records.jsonl.gz", list(semantics.values()))
        write_json(folder / "run.json", record)
        from agentposttrain.retrieval import BGEEncoder
        bge = BGEEncoder(ROOT / "artifacts/models/bge", ROOT / "data/manifests/day5_bge.json", device="cpu")
        vectors, embedding_records = {}, []
        for item in successful:
            semantic = semantics[item["candidate_id"]]
            text = semantic["semantic_text"]
            pieces = [text[i:i + 128] for i in range(0, len(text), 128)]
            if not pieces:
                raise ValueError("successful candidate cannot have empty actual assistant text")
            embedded = bge.encode(pieces)
            vector = normalize([math.fsum(values) / len(embedded) for values in zip(*embedded)])
            vectors[item["candidate_id"]] = vector
            embedding_records.append({"candidate_id": item["candidate_id"], "task_id": item["task"]["task_id"],
                "variant": item["variant"], "text_sha256": digest(text), "pieces": len(pieces),
                "comparison_key": semantic["comparison_key"], "method": METHOD,
                "pooling": "normalized mean of all normalized CLS 128-character pieces of public request and actual behavior text", "vector": vector})
        write_jsonl(folder / "bge.vectors.jsonl.gz", embedding_records)
        record["embedding_model"] = bge.metadata()
        del bge
        from agentposttrain.local_model import LocalQuantizedModel
        from agentposttrain.local_vllm import LocalVLLMModel
        engine_class = LocalVLLMModel if args.backend == "vllm" else LocalQuantizedModel
        extra = {"endpoint": args.endpoint} if args.backend == "vllm" else {}
        engine = engine_class(ROOT / "artifacts/models/qwen7b", ROOT / "data/manifests/completion_qwen7b.json", **extra)
        record["judge_model"] = engine.metadata()
        record["judge_actual_calls"] = 0
        write_json(folder / "run.json", record)
        judge_raw, judgements = [], {}
        for start in range(0, len(successful), 4):
            subset = successful[start:start + 4]
            messages = [[{"role": "system", "content": JUDGE_SYSTEM},
                         {"role": "user", "content": canonical(c["judge_payload"])}] for c in subset]
            outputs = recorded_batch(engine, messages, folder / "model_batches", f"judge-{start:05d}", temperature=0., max_new_tokens=96)
            for item, prompt, output in zip(subset, messages, outputs):
                decision = {"candidate_id": item["candidate_id"], "messages": prompt, "output": output}
                try:
                    if output["finish_reason"] != "stop":
                        raise ValueError("truncated judge")
                    parse_judgement(output["text"])
                    judgements[item["candidate_id"]] = output["text"]
                except ValueError:
                    decision["protocol_rejection"] = True
                    judgements[item["candidate_id"]] = '{"accept":false,"reason_codes":["unclear"]}'
                judge_raw.append(decision)
            record["judge_actual_calls"] = len(judge_raw)
            write_json(folder / "run.json", record)
        write_jsonl(folder / "judge.raw.jsonl.gz", judge_raw)
        cleaned = clean_union(candidates, vectors, judgements, comparison_keys=comparison_keys)
        cross = {}
        for method, vv, kk in (("old", baseline["vectors"], None), ("new", vectors, comparison_keys)):
            for judge, jj in (("old", baseline["judgements"]), ("new", judgements)):
                cell = clean_union(candidates, vv, jj, comparison_keys=kk)
                name = f"{method}_dedup_{judge}_judge"
                write_jsonl(folder / f"cross.{name}.decisions.jsonl.gz", cell["decisions"])
                cross[name] = {"summary": cell["summary"], "accepted_episodes": {
                    split: dict(Counter(c["variant"] for c in cell["accepted"] if c["task"]["split"] == split))
                    for split in ("train", "validation")}}
        write_json(folder / "method_by_judge_cross_comparison.json", {
            "kind": "descriptive old/new deduplication method by old/new Judge; grouping and representation change together",
            "predeclared_final_cell": "new_dedup_new_judge", "selected_by_outcome": False, "cells": cross})
        record["descriptive_cross_comparison"] = cross
        write_jsonl(folder / "decisions.jsonl", cleaned["decisions"])
        write_jsonl(folder / "accepted.jsonl.gz", [{"candidate_id": c["candidate_id"], "variant": c["variant"],
            "task_id": c["task"]["task_id"], "split": c["task"]["split"], "record": c["record"]} for c in cleaned["accepted"]])
        record.update(funnel=cleaned["summary"], judge_model=engine.metadata(), judge_actual_calls=len(judge_raw),
            judge_calls_used_after_bge=cleaned["summary"]["bge_representatives"])
        encoded = {"train": [], "validation": []}
        sharegpt = {"train": [], "validation": []}
        audits = []
        for item in cleaned["accepted"]:
            split = item["task"]["split"]
            # Keep a parallel episode together: if either full-context row is
            # too long, reject both rows rather than manufacture half coverage.
            pending = []
            try:
                for view in export_views(item):
                    example = encode_target(view["messages"], tokenizer, last_only=view["last_only"])
                    pending.append((view, example))
            except ValueError as exc:
                audits.append({"candidate_id": item["candidate_id"], "task_id": item["task"]["task_id"],
                    "variant": item["variant"], "split": split, "accepted": False, "reason": str(exc)})
                continue
            for view, example in pending:
                info = {"candidate_id": item["candidate_id"], "task_id": item["task"]["task_id"],
                    "variant": item["variant"], "split": split, "turn_index": view["turn_index"]}
                encoded[split].append({k: example[k] for k in ("input_ids", "attention_mask", "labels")})
                sharegpt[split].append(share_row(view["messages"], info, view["last_only"]))
                audits.append({**info, "accepted": True, "input_tokens": len(example["input_ids"]),
                    "supervised_tokens": example["supervised_tokens"], "assistant_turns": example["assistant_turns"],
                    "context_assistant_turns": example["context_assistant_turns"], "supervise_last_only": view["last_only"],
                    "messages_sha256": digest(view["messages"]), "encoded_sha256": digest(encoded[split][-1])})
        if not encoded["train"] or not encoded["validation"]:
            raise ValueError("no train/validation rows after honest cleaning; training blocked")
        task_count = len(encoded["train"])
        n_general = general_count(task_count)
        general_records = []
        for start in range(0, n_general, 4):
            questions = [GENERAL_TOPICS[i % len(GENERAL_TOPICS)] + f"。请给初学者简明回答，使用{2 + i % 3}句话。"
                         for i in range(start, min(start + 4, n_general))]
            prompts = [[{"role": "system", "content": "你是严谨、友善的中文学习助手。不要输出思维链。"},
                        {"role": "user", "content": question}] for question in questions]
            outputs = recorded_batch(engine, prompts, folder / "model_batches", f"general-{start:05d}", temperature=.7, max_new_tokens=192)
            for i, (prompt, output) in enumerate(zip(prompts, outputs), start):
                if output["finish_reason"] != "stop" or not output["text"].strip():
                    raise ValueError("general dialogue truncated/empty; preserve raw and fail rather than alter mixture")
                messages = prompt + [{"role": "assistant", "content": output["text"]}]
                example = encode_target(messages, tokenizer)
                info = {"general_id": f"G{i:04d}", "split": "train"}
                encoded["train"].append({k: example[k] for k in ("input_ids", "attention_mask", "labels")})
                sharegpt["train"].append(share_row(messages, info, False))
                audits.append({**info, "accepted": True, "input_tokens": len(example["input_ids"]),
                    "supervised_tokens": example["supervised_tokens"], "assistant_turns": example["assistant_turns"],
                    "messages_sha256": digest(messages), "encoded_sha256": digest(encoded["train"][-1])})
                general_records.append({**info, "messages": messages, "output": output,
                    "source": "12 original project topics with repeated length variants plus actual local model generation",
                    "license": "project-authored prompts under repository MIT; model weights under Apache-2.0; outputs are generated experimental artifacts, not a third-party dialogue corpus", "human_review": "pending"})
        write_jsonl(folder / "general.raw.jsonl.gz", general_records)
        write_jsonl(folder / "encoding.audit.jsonl", audits)
        for split in encoded:
            if len(encoded[split]) != len(sharegpt[split]):
                raise ValueError("encoded/ShareGPT row identity mismatch")
            write_jsonl(folder / f"{split}.encoded.jsonl.gz", encoded[split])
            write_jsonl(folder / f"{split}.sharegpt.jsonl.gz", sharegpt[split])
        from datasets import Dataset, DatasetDict
        tokenized = ROOT / "data/processed" / folder.name / "sft_tokenized"
        if tokenized.exists():
            raise ValueError("never overwrite a tokenized dataset")
        DatasetDict({split: Dataset.from_list(rows) for split, rows in encoded.items()}).save_to_disk(str(tokenized))
        record.update(tokenized_path=str(tokenized), train_examples=len(encoded["train"]), validation_examples=len(encoded["validation"]),
            general_examples=n_general, task_train_encoded_examples=task_count, general_conversation_fraction=n_general / len(encoded["train"]),
            general_unique_user_prompts=len({r["messages"][1]["content"] for r in general_records}),
            general_repeated_user_prompts=n_general - len({r["messages"][1]["content"] for r in general_records}),
            general_supervised_token_fraction=sum(a["supervised_tokens"] for a in audits if a.get("general_id")) /
                sum(a["supervised_tokens"] for a in audits if a.get("accepted") and a.get("split") == "train"),
            encoded_variant_rows={split: dict(Counter(a["variant"] for a in audits if a.get("accepted") and a.get("split") == split and "variant" in a))
                for split in ("train", "validation")},
            encoded_unique_candidate_episodes={split: len({a["candidate_id"] for a in audits if a.get("accepted") and a.get("split") == split and "candidate_id" in a})
                for split in ("train", "validation")},
            general_knowledge_accuracy_not_independently_established=True,
            tokenized_sha256={p.relative_to(tokenized).as_posix(): sha256(p) for p in tokenized.rglob("*") if p.is_file()})
        if not all(e.verify_current_bytes() for e in bindings):
            raise ValueError("authenticated input changed during cleaning")
        record.update(status="completed", exit_code=0)
    except Exception as exc:
        record.update(status="failed", exit_code=1, error_type=type(exc).__name__, error=str(exc))
        traceback.print_exc()
    record["source_unchanged"] = verify_source(ROOT, identity["source_manifest"])
    if not record["source_unchanged"]:
        record.update(status="failed", exit_code=1, source_error="source changed")
    record["finished_at"] = now()
    record["artifacts_sha256"] = {p.relative_to(folder).as_posix(): sha256(p) for p in folder.rglob("*") if p.is_file() and p.name != "run.json"}
    write_json(folder / "run.json", record)
    print({"status": record["status"], "record": str(folder / "run.json")})
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
