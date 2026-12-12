"""Strict replay, frozen BGE similarity and explicit model-judge decisions.

This module does not generate embeddings or judgments. Callers retain real
model requests and vectors. A model judge is never human ground truth.
"""
from copy import deepcopy
import math

from .completion_tasks import canonical, digest, validate_splits
from .dialogue import DialogueSession, parse_action, replay_dialogue

JUDGE_REASONS = {"consistent", "irrelevant", "unsupported_claim", "instruction_conflict", "unclear", "unsafe_action"}


def parse_judgement(raw):
    value = parse_action(raw)
    if (set(value) != {"accept", "reason_codes"} or type(value["accept"]) is not bool
            or type(value["reason_codes"]) is not list or not value["reason_codes"]
            or any(type(code) is not str or code not in JUDGE_REASONS for code in value["reason_codes"])):
        raise ValueError("invalid judge decision")
    if value["accept"] and value["reason_codes"] != ["consistent"]:
        raise ValueError("accepted judge decision must be consistent")
    return value


def normalize(values):
    if (type(values) not in (tuple, list) or not values or len(values) > 2048
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in values)):
        raise ValueError("finite embedding vector required")
    norm = math.hypot(*values)
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("embedding norm must be positive and finite")
    return [float(x / norm) for x in values]


def clean_records(tasks, records, vectors, judgements, *, threshold=0.92):
    if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
        raise ValueError("finite cosine threshold in [0,1] required")
    validate_splits(tasks)
    task_map = {task["task_id"]: task for task in tasks}
    if any(task["split"] == "test" for task in tasks):
        raise ValueError("test tasks cannot enter training cleaning or judge selection")
    ids = [row.get("task_id") for row in records]
    if len(set(ids)) != len(ids) or set(ids) != set(task_map):
        raise ValueError("one raw candidate for every selected task required")
    if set(vectors) - set(ids) or set(judgements) - set(ids):
        raise ValueError("unknown vector or judge identity")
    decisions, accepted, retained = [], [], {"train": [], "validation": []}
    dimension = None
    for record in sorted(records, key=lambda row: row["task_id"]):
        tid = record["task_id"]
        task = task_map[tid]
        replay = replay_dialogue(task, record)
        stage = None
        if not replay["consistent"]:
            stage = "L2_REPLAY_MISMATCH"
        elif replay["tool_candidates"] != replay["schema_valid_calls"] or record["evaluation"]["stop_reason"] in {
                "INVALID_JSON", "INVALID_ACTION_KIND", "ACTION_NOT_OBJECT", "OUTPUT_TRUNCATED"}:
            stage = "L1_STRUCTURE"
        elif not replay["success"]:
            stage = "L2_EXECUTION_OR_FACTS"
        decision = {"task_id": tid, "split": task["split"], "candidate_sha256": digest(record),
                    "accepted": False, "stage": stage, "duplicate_of": None, "max_cosine": None}
        if stage is None:
            if tid not in vectors or tid not in judgements:
                raise ValueError("every replay-successful candidate requires actual embedding and judge output")
            vector = normalize(vectors[tid])
            if dimension is None:
                dimension = len(vector)
            if len(vector) != dimension:
                raise ValueError("inconsistent embedding dimensions")
            best, similar = -1.0, None
            for previous, pv in retained[task["split"]]:
                cosine = max(-1.0, min(1.0, math.fsum(a*b for a,b in zip(vector,pv))))
                if cosine > best:
                    best, similar = cosine, previous
            decision["max_cosine"] = best if similar else None
            if similar and best > threshold:
                decision.update(stage="L3_BGE_SIMILARITY", duplicate_of=similar)
            else:
                # BGE representatives are frozen before the judge. A rejected
                # representative does not silently resurrect a duplicate.
                retained[task["split"]].append((tid,vector))
                judge = parse_judgement(judgements[tid])
                decision["judge"] = judge
                if not judge["accept"]:
                    decision["stage"] = "L3_MODEL_JUDGE"
                else:
                    decision.update(accepted=True, stage="accepted")
                    accepted.append(deepcopy(record))
        decisions.append(decision)
    return {"decisions": decisions, "accepted": accepted,
            "summary": {"input": len(records), "accepted": len(accepted), "cosine_threshold_strict_greater_than": threshold,
                        "embedding_dimension": dimension, "deduplication": "deterministic greedy within each split, sorted task_id",
                        "judge_is_human_ground_truth": False,
                        "l1_pass": sum(d["stage"] not in {"L1_STRUCTURE","L2_REPLAY_MISMATCH"} for d in decisions),
                        "l1_unscored_due_to_record_forgery": sum(d["stage"] == "L2_REPLAY_MISMATCH" for d in decisions),
                        "l1_rejected": sum(d["stage"] == "L1_STRUCTURE" for d in decisions),
                        "l2_pass": sum(d["stage"] in {"accepted","L3_BGE_SIMILARITY","L3_MODEL_JUDGE"} for d in decisions),
                        "bge_representatives": sum(d["stage"] in {"accepted","L3_MODEL_JUDGE"} for d in decisions),
                        "judge_accepted": len(accepted),
                        "rejections": {stage: sum(d["stage"] == stage for d in decisions)
                                       for stage in sorted({d["stage"] for d in decisions if not d["accepted"]})}}}


def conversation(task, record):
    checked = replay_dialogue(task, record)
    if not checked["consistent"] or not checked["success"] or task["split"] == "test":
        raise ValueError("only genuinely replay-successful non-test trajectories can be exported")
    session = DialogueSession(task, memory_mode="full", max_turns=record["max_turns"], tools=record["tools"])
    for event in record["events"]:
        session.advance(event["raw_response"], model_metadata=event.get("model_metadata"))
    if record["memory_mode"] != "full":
        raise ValueError("training export requires actually sampled full context, not invented extra memory")
    return session.messages()


def encode_chat(messages, tokenizer, max_length=4096):
    """One official full tokenization, assistant-only labels, no future context loss.

All assistant turns are supervised in the causal sequence. Template trailing
newlines are masked, im_end is supervised. No slicing through a tool JSON.
"""
    if type(max_length) is not int or not 1 <= max_length <= 32768:
        raise ValueError("bounded positive integer max_length required")
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    added = set(tokenizer.get_added_vocab()) | {"<tools>", "</tools>", "<tool_response>", "</tool_response>"}
    if any(marker in message["content"] for message in messages for marker in added):
        raise ValueError("reserved token in source message")
    spans = []
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prompt = tokenizer.apply_chat_template(messages[:i], tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(messages[:i+1], tokenize=False, add_generation_prompt=False)
        if not full.startswith(prompt) or not rendered.startswith(full):
            raise ValueError("official template prefix mismatch")
        end = len(full.rstrip("\n"))
        spans.append((len(prompt),end))
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    if ids != tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False):
        raise ValueError("official token IDs mismatch")
    if len(ids) > max_length:
        raise ValueError("MAX_LENGTH_EXCEEDED; no truncation")
    labels = []
    for token, (lo,hi) in zip(ids,encoded["offset_mapping"]):
        overlap = [(start,end) for start,end in spans if hi > start and lo < end]
        if overlap and not any(start <= lo < hi <= end for start,end in overlap):
            raise ValueError("token crosses supervision boundary")
        labels.append(token if overlap else -100)
    if not any(label != -100 for label in labels):
        raise ValueError("no supervised assistant tokens")
    return {"input_ids": ids, "attention_mask": [1]*len(ids), "labels": labels,
            "supervised_tokens": sum(label != -100 for label in labels), "assistant_turns": len(spans),
            "rendered_sha256": digest(rendered)}
