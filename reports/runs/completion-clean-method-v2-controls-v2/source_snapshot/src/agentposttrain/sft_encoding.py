"""Auditable assistant-turn SFT encoding; no model loading or optimization.

The tokenizer is supplied by the caller. Each example contains the preceding
conversation and one assistant turn, with no packing and no future messages.
Only current assistant content and its EOS marker are supervised. Template
newlines after EOS remain in input_ids but have label -100.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
import json
import math

from .tasks import digest
from .replay import _strict_json

SPLITS = ("train", "validation", "test")
IGNORE_INDEX = -100
MASK_POLICY = "current_assistant_content_and_eos; prompt_and_trailing_template_newlines_ignored; no_truncation_or_packing"
TOOL_MARKERS = ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<tools>", "</tools>")
CONVERSATION_FIELDS = {"schema_version", "task_id", "trajectory_id", "split", "group_id", "scenario_family", "source_hashes", "tools", "messages"}


class _Rejected(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(name + " must be a positive integer")


def _contains_marker(value, markers):
    if type(value) is str:
        return any(marker in value for marker in markers)
    if isinstance(value, dict):
        return any(_contains_marker(k, markers) or _contains_marker(v, markers) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(_contains_marker(item, markers) for item in value)
    return False


def _validate_conversation(conversation, markers):
    if not _strict_json(conversation):
        raise _Rejected("NON_JSON_CONVERSATION")
    if set(conversation) != CONVERSATION_FIELDS or type(conversation["schema_version"]) is not int or conversation["schema_version"] != 1:
        raise _Rejected("INVALID_CONVERSATION")
    for key in ("task_id", "trajectory_id", "group_id", "scenario_family"):
        if type(conversation[key]) is not str or not conversation[key]:
            raise _Rejected("INVALID_CONVERSATION")
    if not isinstance(conversation["source_hashes"], dict) or not isinstance(conversation["tools"], list):
        raise _Rejected("INVALID_CONVERSATION")
    messages = conversation["messages"]
    if type(messages) is not list or len(messages) < 3:
        raise _Rejected("INVALID_MESSAGES")
    if any(type(message) is not dict for message in messages):
        raise _Rejected("INVALID_MESSAGES")
    if messages[0].get("role") != "system" or messages[1].get("role") != "user":
        raise _Rejected("INVALID_MESSAGES")
    for index, message in enumerate(messages):
        role = message.get("role")
        if role not in ("system", "user", "assistant", "tool") or (role == "system" and index != 0):
            raise _Rejected("INVALID_MESSAGES")
        if type(message.get("content")) is not str:
            raise _Rejected("INVALID_MESSAGES")
        if role in ("system", "user") and set(message) != {"role", "content"}:
            raise _Rejected("INVALID_MESSAGES")
        if role == "tool" and (set(message) != {"role", "name", "content"} or type(message["name"]) is not str):
            raise _Rejected("INVALID_MESSAGES")
        if role == "assistant":
            if "tool_calls" in message:
                if set(message) != {"role", "content", "tool_calls"} or message["content"] != "":
                    raise _Rejected("INVALID_MESSAGES")
                calls = message["tool_calls"]
                if type(calls) is not list or len(calls) != 1:
                    raise _Rejected("INVALID_MESSAGES")
                call = calls[0]
                if (type(call) is not dict or set(call) != {"type", "function"} or call["type"] != "function"
                        or type(call["function"]) is not dict or set(call["function"]) != {"name", "arguments"}
                        or type(call["function"]["name"]) is not str or type(call["function"]["arguments"]) is not dict):
                    raise _Rejected("INVALID_MESSAGES")
            elif set(message) != {"role", "content"}:
                raise _Rejected("INVALID_MESSAGES")
        # Scan data recursively, including tool arguments and JSON-text payloads.
        # Deliberately do not scan the trusted tool schema or rendered template.
        if _contains_marker(message, markers):
            raise _Rejected("RESERVED_MARKER_IN_MESSAGE")
    if not any(message["role"] == "assistant" for message in messages):
        raise _Rejected("NO_ASSISTANT_TURN")
    try:
        digest(conversation)
    except (TypeError, ValueError, RecursionError):
        raise _Rejected("NON_JSON_CONVERSATION") from None


def _target_kind(message):
    if "tool_calls" in message:
        return "tool_call"
    try:
        value = json.loads(message["content"])
    except (TypeError, ValueError):
        raise _Rejected("INVALID_ASSISTANT_CONTENT") from None
    if type(value) is not dict or value.get("kind") not in ("clarify", "final"):
        raise _Rejected("INVALID_ASSISTANT_CONTENT")
    return value["kind"]


def _encode_turn(conversation, index, tokenizer, max_length):
    messages, tools = conversation["messages"], conversation["tools"]
    target_kind = _target_kind(messages[index])
    try:
        prompt = tokenizer.apply_chat_template(deepcopy(messages[:index]), tools=deepcopy(tools), tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(deepcopy(messages[:index + 1]), tools=deepcopy(tools), tokenize=False, add_generation_prompt=False)
        if type(prompt) is not str or type(full) is not str or not full.startswith(prompt):
            raise _Rejected("TEMPLATE_PREFIX_MISMATCH")
        encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
        official_ids = tokenizer.apply_chat_template(deepcopy(messages[:index + 1]), tools=deepcopy(tools), tokenize=True, add_generation_prompt=False)
    except _Rejected:
        raise
    except Exception:
        raise _Rejected("TOKENIZER_OR_TEMPLATE_ERROR") from None
    if not isinstance(encoded, Mapping):
        raise _Rejected("INVALID_TOKENIZER_OUTPUT")
    ids, offsets = encoded.get("input_ids"), encoded.get("offset_mapping")
    if (type(ids) is not list or not ids or any(type(token) is not int or token < 0 for token in ids)
            or type(official_ids) is not list or any(type(token) is not int for token in official_ids)):
        raise _Rejected("INVALID_TOKENIZER_OUTPUT")
    if ids != official_ids:
        raise _Rejected("OFFICIAL_TOKEN_IDS_MISMATCH")
    if len(ids) > max_length:
        raise _Rejected("MAX_LENGTH_EXCEEDED")
    if type(offsets) not in (list, tuple) or len(offsets) != len(ids):
        raise _Rejected("INVALID_OFFSETS")
    eos, eos_id = tokenizer.eos_token, tokenizer.eos_token_id
    end_start = full.rfind(eos)
    end = end_start + len(eos)
    boundary = len(prompt)
    if end_start < boundary or any(char not in "\r\n" for char in full[end:]):
        raise _Rejected("INVALID_ASSISTANT_TERMINATOR")
    labels = []
    covered = 0
    previous_start = 0
    previous_end = 0
    for token, offset in zip(ids, offsets):
        if (type(offset) not in (list, tuple) or len(offset) != 2
                or any(type(position) is not int for position in offset)):
            raise _Rejected("INVALID_OFFSETS")
        start, stop = offset
        if not 0 <= start < stop <= len(full) or start < previous_start or stop < previous_end or start > covered:
            raise _Rejected("INVALID_OFFSETS")
        # UTF-8 byte fallback can produce several tokens for one Chinese code
        # point. Repeated/overlapping non-ASCII character offsets are legitimate.
        if start < covered and any(ord(char) < 128 for char in full[start:min(stop, covered)]):
            raise _Rejected("INVALID_OFFSETS")
        if start < boundary < stop or start < end < stop:
            raise _Rejected("TOKEN_CROSSES_MASK_BOUNDARY")
        labels.append(token if boundary <= start and stop <= end else IGNORE_INDEX)
        covered, previous_start, previous_end = max(covered, stop), start, stop
    if covered != len(full):
        raise _Rejected("INVALID_OFFSETS")
    target_indices = [i for i, label in enumerate(labels) if label != IGNORE_INDEX]
    if not target_indices or ids[target_indices[-1]] != eos_id or offsets[target_indices[-1]][1] != end:
        raise _Rejected("EOS_NOT_SUPERVISED")
    return {"sample_id": "SFT-" + digest([conversation["trajectory_id"], index, ids])[:24],
            "task_id": conversation["task_id"], "trajectory_id": conversation["trajectory_id"],
            "split": conversation["split"], "assistant_message_index": index,
            "input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels,
            "target_kind": target_kind, "target_tokens": len(target_indices),
            "prompt_tokens": sum(offset[1] <= boundary for offset in offsets),
            "trailing_template_tokens": sum(offset[0] >= end for offset in offsets),
            "rendered_prompt": prompt, "rendered_target": full[boundary:end],
            "rendered_suffix": full[end:], "rendered_text": full,
            "source_hashes": deepcopy(conversation["source_hashes"]), "mask_policy": MASK_POLICY}


def encode_conversations(conversations, tokenizer, max_length=4096, split="train"):
    """Encode only one explicit split, recording each rejection without truncation.

    Invalid invocation/duplicate trajectory identity raises ValueError. Malformed
    selected conversations and rejected turns instead produce rejection records.
    The tokenizer must be a fast tokenizer with character offsets and an EOS.
    """
    _positive_int(max_length, "max_length")
    if split not in SPLITS or type(split) is not str or type(conversations) is not list:
        raise ValueError("a conversation list and an explicit valid split are required")
    eos, eos_id = getattr(tokenizer, "eos_token", None), getattr(tokenizer, "eos_token_id", None)
    if getattr(tokenizer, "is_fast", False) is not True or type(eos) is not str or not eos or type(eos_id) is not int or eos_id < 0:
        raise ValueError("a fast tokenizer with an explicit EOS token/id is required")
    special = getattr(tokenizer, "all_special_tokens", ())
    if not isinstance(special, (list, tuple)) or any(type(token) is not str or not token for token in special):
        raise ValueError("tokenizer special tokens must be nonempty strings")
    # Qwen marks some reserved added tokens (FIM/repo/tool markers) as
    # special=False. all_special_tokens alone is therefore insufficient.
    added = tokenizer.get_added_vocab() if hasattr(tokenizer, "get_added_vocab") else {}
    if (not isinstance(added, Mapping) or any(type(token) is not str or not token for token in added)
            or any(type(token_id) is not int or token_id < 0 for token_id in added.values())):
        raise ValueError("tokenizer added vocabulary must map strings to token IDs")
    markers = tuple(set(special) | set(added) | set(TOOL_MARKERS) | {eos, "<|im_start|>", "<|im_end|>"})
    identities = set()
    for conversation in conversations:
        if type(conversation) is not dict or type(conversation.get("trajectory_id")) is not str or not conversation["trajectory_id"]:
            raise ValueError("each conversation needs a trajectory_id")
        if type(conversation.get("split")) is not str or conversation["split"] not in SPLITS:
            raise ValueError("each conversation needs a valid split")
        if conversation["trajectory_id"] in identities:
            raise ValueError("duplicate conversation trajectory_id")
        identities.add(conversation["trajectory_id"])
    examples, decisions = [], []
    selected = [conversation for conversation in conversations if conversation["split"] == split]
    for conversation in selected:
        base = {key: conversation.get(key) for key in ("task_id", "trajectory_id", "split")}
        try:
            _validate_conversation(conversation, markers)
        except _Rejected as error:
            decisions.append({**base, "assistant_message_index": None, "accepted": False, "reason": error.code})
            continue
        for index, message in enumerate(conversation["messages"]):
            if message["role"] != "assistant":
                continue
            decision = {**base, "assistant_message_index": index, "accepted": False, "reason": None}
            try:
                sample = _encode_turn(conversation, index, tokenizer, max_length)
            except _Rejected as error:
                decision["reason"] = error.code
            else:
                examples.append(sample)
                decision.update(accepted=True, sample_id=sample["sample_id"], target_tokens=sample["target_tokens"], input_tokens=len(sample["input_ids"]))
            decisions.append(decision)
    return {"examples": examples, "decisions": decisions,
            "summary": {"split": split, "input_conversations": len(conversations), "selected_conversations": len(selected),
                        "skipped_other_split_conversations": len(conversations) - len(selected),
                        "accepted_examples": len(examples), "rejected_decisions": sum(not d["accepted"] for d in decisions),
                        "rejection_reasons": dict(sorted(Counter(d["reason"] for d in decisions if not d["accepted"]).items())),
                        "target_tokens": sum(e["target_tokens"] for e in examples),
                        "input_tokens": sum(len(e["input_ids"]) for e in examples),
                        "mask_policy": MASK_POLICY, "scope": "tokenizer encoding only; no model forward pass or training"}}


def collate_examples(examples, pad_token_id, pad_to_multiple_of=8):
    """Right-pad independent examples; never concatenate or mutate samples."""
    if type(examples) is not list or not examples:
        raise ValueError("examples must be a nonempty list")
    if type(pad_token_id) is not int or pad_token_id < 0:
        raise ValueError("pad_token_id must be a nonnegative integer")
    _positive_int(pad_to_multiple_of, "pad_to_multiple_of")
    for example in examples:
        if type(example) is not dict:
            raise ValueError("invalid example")
        ids, attention, labels = (example.get(key) for key in ("input_ids", "attention_mask", "labels"))
        if (type(ids) is not list or not ids or any(type(i) is not int or i < 0 for i in ids)
                or type(attention) is not list or len(attention) != len(ids) or any(type(i) is not int or i != 1 for i in attention)
                or type(labels) is not list or len(labels) != len(ids)
                or any(type(label) is not int or label not in (IGNORE_INDEX, token) for token, label in zip(ids, labels))
                or all(label == IGNORE_INDEX for label in labels)):
            raise ValueError("invalid unpadded example arrays")
    longest = max(len(example["input_ids"]) for example in examples)
    length = ((longest + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for example in examples:
        padding = length - len(example["input_ids"])
        batch["input_ids"].append(example["input_ids"][:] + [pad_token_id] * padding)
        batch["attention_mask"].append(example["attention_mask"][:] + [0] * padding)
        batch["labels"].append(example["labels"][:] + [IGNORE_INDEX] * padding)
    return batch


def masked_causal_cross_entropy(logits, labels):
    """Analytical single-sequence diagnostic, not a model loss/training claim.

    logits[t] predicts labels[t+1]. Return the mean over non--100 shifted
    labels. All logits, including ignored rows, must be finite real numbers.
    """
    if type(logits) is not list or type(labels) is not list or len(logits) != len(labels) or len(labels) < 2:
        raise ValueError("logits [sequence,vocabulary] and labels [sequence] must align")
    vocab = len(logits[0]) if type(logits[0]) is list else 0
    if vocab < 1:
        raise ValueError("nonempty vocabulary required")
    for row in logits:
        if type(row) is not list or len(row) != vocab:
            raise ValueError("rectangular logits required")
        for value in row:
            try:
                valid = type(value) in (int, float) and math.isfinite(value)
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError("finite real logits required")
    if any(type(label) is not int or (label != IGNORE_INDEX and not 0 <= label < vocab) for label in labels):
        raise ValueError("labels must be -100 or vocabulary indices")
    losses = []
    for row, label in zip(logits[:-1], labels[1:]):
        if label == IGNORE_INDEX:
            continue
        maximum = max(row)
        loss = math.log(math.fsum(math.exp(value - maximum) for value in row)) + (maximum - row[label])
        if not math.isfinite(loss):
            raise ValueError("cross entropy exceeds finite numerical range")
        losses.append(loss)
    if not losses:
        raise ValueError("no supervised token after causal shift")
    return math.fsum(loss / len(losses) for loss in losses)
