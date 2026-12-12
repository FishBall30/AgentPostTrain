"""On-policy preference decisions from independently replayed real rollouts.

Only the first differing assistant action in an identical observed context is
optimized. Later tool/environment messages are never labeled as model output.
The final episode result supplies a coarse preference, not a causal proof that
this one action alone caused the outcome.
"""
from copy import deepcopy
import math

from .completion_tasks import canonical, digest
from .dialogue import replay_dialogue


def reward_components(task, record):
    checked = replay_dialogue(task, record)
    if not checked["consistent"]:
        raise ValueError("reward requires an exact fresh replay")
    ev = record["evaluation"]
    structural = ev["schema_valid_calls"] == ev["tool_candidates"]
    structural = structural and ev["stop_reason"] not in {
        "INVALID_JSON", "INVALID_ACTION_KIND", "ACTION_NOT_OBJECT", "OUTPUT_TRUNCATED",
        "INVALID_FINAL", "INVALID_ASK", "INVALID_TOOL_ACTION", "INVALID_ARGUMENT", "UNKNOWN_TOOL"}
    # A malformed answer with no tool calls cannot win format reward merely by
    # having a zero/zero tool-schema rate.
    structural = structural and bool(record["events"]) and all(
        isinstance(event.get("action"), dict) for event in record["events"])
    success = bool(checked["success"])
    calls = ev["actual_tool_calls"]
    efficiency = 1.0 / (1.0 + calls) if success else 0.0
    return {"format": float(structural), "execution": float(success), "efficiency": efficiency,
            "total": .3 * float(structural) + .5 * float(success) + .2 * efficiency,
            "actual_tool_calls": calls, "scope": "whole replayed episode; efficiency rewards successful episodes only"}


def build_pairs(task, records, *, expected_samples=4):
    if task["split"] == "test":
        raise ValueError("heldout test is forbidden for preference construction")
    if type(expected_samples) is not int or expected_samples < 2 or len(records) != expected_samples:
        raise ValueError("the complete declared rollout group is required")
    if any(record["task_id"] != task["task_id"] for record in records):
        raise ValueError("on-policy group must have one identical task")
    rewards = [reward_components(task, record) for record in records]
    good = [i for i, r in enumerate(rewards) if r["execution"] == 1.0]
    bad = [i for i, r in enumerate(rewards) if r["execution"] == 0.0]
    decisions, pairs = [], []
    seen = set()
    for i in good:
        for j in bad:
            chosen, rejected = records[i], records[j]
            divergence = None
            for index, (ce, re) in enumerate(zip(chosen["events"], rejected["events"])):
                if digest(ce["messages"]) != digest(re["messages"]):
                    break
                if ce["raw_response"] != re["raw_response"]:
                    divergence = (index, ce, re)
                    break
            decision = {"task_id": task["task_id"], "chosen_rollout": i, "rejected_rollout": j,
                        "accepted": False, "reason": "no_differing_action_in_identical_context"}
            if divergence:
                index, ce, re = divergence
                identity = digest([ce["messages"], ce["raw_response"], re["raw_response"]])
                if identity in seen:
                    decision["reason"] = "exact_duplicate_pair"
                else:
                    seen.add(identity)
                    pairs.append({"pair_id": identity, "task_id": task["task_id"], "split": task["split"],
                                  "messages": deepcopy(ce["messages"]), "assistant_event_index": index,
                                  "chosen": ce["raw_response"], "rejected": re["raw_response"],
                                  "chosen_rollout": i, "rejected_rollout": j,
                                  "chosen_rollout_sha256": digest(chosen), "rejected_rollout_sha256": digest(rejected),
                                  "chosen_reward": rewards[i], "rejected_reward": rewards[j],
                                  "preference_basis": "final execution success versus failure; first divergent assistant action only"})
                    decision.update(accepted=True, reason="success_failure_same_context", pair_id=identity)
            decisions.append(decision)
    return {"pairs": pairs, "decisions": decisions, "rewards": rewards,
            "summary": {"samples": len(records), "successes": len(good), "failures": len(bad),
                        "pairs": len(pairs), "homogeneous_group": not good or not bad}}


def encode_pair(pair, tokenizer, *, max_length=4096):
    if type(max_length) is not int or not 1 <= max_length <= 32768:
        raise ValueError("bounded positive integer max_length required")
    messages = pair["messages"]
    reserved = set(tokenizer.get_added_vocab()) | {"<tools>", "</tools>", "<tool_response>", "</tool_response>"}
    if any(marker in message["content"] for message in messages for marker in reserved):
        raise ValueError("reserved token in preference context")
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    results = {}
    prompt_ids = None
    for side in ("chosen", "rejected"):
        raw = pair[side]
        if type(raw) is not str:
            raise ValueError("raw assistant action must be text")
        # Rejected raw output can contain malformed JSON but must not inject a
        # reserved chat boundary into the supervised serialization.
        if any(marker in raw for marker in reserved):
            raise ValueError("reserved token in preference completion")
        full_messages = messages + [{"role": "assistant", "content": raw}]
        full = tokenizer.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
        if not full.startswith(prompt):
            raise ValueError("template prefix mismatch")
        encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        if ids != tokenizer.apply_chat_template(full_messages, tokenize=True, add_generation_prompt=False):
            raise ValueError("official full tokenization differs")
        if len(ids) > max_length:
            raise ValueError("preference turn too long; never truncate")
        boundary, end = len(prompt), len(full.rstrip("\n"))
        before, target = [], []
        for token, (lo, hi) in zip(ids, encoded["offset_mapping"]):
            if hi <= boundary:
                before.append(token)
            elif boundary <= lo < hi <= end:
                target.append(token)
            elif lo >= end:
                continue
            else:
                raise ValueError("token crosses preference supervision boundary")
        if not before or not target or target[-1] != tokenizer.eos_token_id:
            raise ValueError("nonempty prompt and EOS-terminated target required")
        if prompt_ids is not None and before != prompt_ids:
            raise ValueError("chosen/rejected token prompts differ")
        prompt_ids = before
        results[side + "_input_ids"] = target
    return {"prompt_input_ids": prompt_ids, **results}


def dpo_scalar_loss(policy_chosen, policy_rejected, reference_chosen, reference_rejected, beta):
    """Stable scalar diagnostic, not a replacement for the actual TRL trainer."""
    values = (policy_chosen, policy_rejected, reference_chosen, reference_rejected, beta)
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in values) or beta <= 0:
        raise ValueError("finite log probabilities and positive beta required")
    margin = beta * ((policy_chosen-policy_rejected)-(reference_chosen-reference_rejected))
    if not math.isfinite(margin):
        raise ValueError("preference margin overflow")
    return max(-margin, 0.0) + math.log1p(math.exp(-abs(margin)))
