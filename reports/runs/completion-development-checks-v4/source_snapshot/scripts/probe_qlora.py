"""Bounded actual 7B NF4/LoRA forward-backward probe, not a finished SFT run."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentposttrain.completion_tasks import generate_tasks
from agentposttrain.dialogue import DialogueSession
from agentposttrain.local_model import LocalQuantizedModel
from agentposttrain.model_assets import sha256


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "artifacts/models/qwen7b")
    args = parser.parse_args()
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    record = {"status": "running", "started_at": now(), "purpose": "actual 7B feasibility probe; not trained model performance",
              "script_sha256": sha256(Path(__file__)), "events": []}
    def save():
        (folder / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save()
    try:
        start = time.perf_counter()
        engine = LocalQuantizedModel(args.model_dir, ROOT / "data/manifests/completion_qwen7b.json")
        record["load_seconds"] = time.perf_counter() - start
        record["model"] = engine.metadata()
        save()
        task = generate_tasks(counts={"train": 12, "validation": 1, "test": 1})[0]
        session = DialogueSession(task)
        output = engine.generate([session.messages()], max_new_tokens=160)[0]
        session.advance(output["text"], model_metadata=output)
        record["inference"] = {"output": output, "episode": session.record()}
        save()
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(engine.model, use_gradient_checkpointing=True)
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
                    task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        model.config.use_cache = False
        model.train()
        # Train one actual generated turn only to measure representative prompt
        # memory/backprop. This hardware probe is excluded from the SFT dataset.
        messages = session.events[0]["messages"] + [{"role": "assistant", "content": output["text"]}]
        tokenizer = engine.tokenizer
        prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        if not full.startswith(prompt):
            raise ValueError("official template prefix mismatch")
        encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
        labels = [token if lo >= len(prompt) and hi > lo else -100
                  for token, (lo, hi) in zip(encoded["input_ids"], encoded["offset_mapping"])]
        if not any(label != -100 for label in labels):
            raise ValueError("empty loss target")
        input_ids = torch.tensor([encoded["input_ids"]], dtype=torch.long, device="cuda")
        target = torch.tensor([labels], dtype=torch.long, device="cuda")
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5)
        trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
        before = hashlib.sha256(b"".join(p.detach().cpu().float().numpy().tobytes() for _, p in trainable)).hexdigest()
        start = time.perf_counter()
        output = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), labels=target)
        loss = output.loss
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite real causal loss")
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0))
        if not math.isfinite(grad_norm) or grad_norm <= 0:
            raise ValueError("missing/nonfinite actual adapter gradient")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        after = hashlib.sha256(b"".join(p.detach().cpu().float().numpy().tobytes() for _, p in trainable)).hexdigest()
        record["single_step"] = {"loss": float(loss.detach()), "gradient_norm_before_clip": grad_norm,
                                 "seconds": time.perf_counter() - start, "sequence_tokens": len(labels),
                                 "supervised_tokens": sum(label != -100 for label in labels),
                                 "trainable_parameters": sum(p.numel() for _, p in trainable),
                                 "parameter_sha256_before": before, "parameter_sha256_after": after,
                                 "parameters_changed": before != after, "optimizer_updates": 1,
                                 "data_scope": "one actual generated train turn; hardware probe excluded from training datasets"}
        if before == after:
            raise ValueError("optimizer made no parameter change")
        record["model"] = engine.metadata()
        record.update(status="completed", exit_code=0)
    except Exception as exc:
        record.update(status="failed", exit_code=1, error_type=type(exc).__name__, error=str(exc))
        import traceback
        traceback.print_exc()
    record["finished_at"] = now()
    save()
    print(json.dumps({"status": record["status"], "record": str(folder / "run.json")}))
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
