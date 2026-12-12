"""Narrow LF 0.9.5 sigmoid-DPO extension; official loss and Trainer are inherited.

Interface follows LLaMA-Factory CustomDPOTrainer (Apache-2.0):
https://github.com/hiyouga/LLaMA-Factory/blob/v0.9.5/src/llamafactory/train/dpo/trainer.py
Only token-position projection, an explicit reference adapter, and named best
adapter restoration are changed. This is not a general replacement DPO trainer.
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib.metadata
import math
from pathlib import Path

import torch
from peft import PeftModel
from llamafactory.train.dpo.trainer import CustomDPOTrainer

from agentposttrain.named_lora_checkpoint import restore_named_lora


class FrozenPairCollator:
    """Already-tokenized prompt/chosen/rejected IDs; chosen block then rejected.

    No tokenizer call, truncation or packing. Every response includes exactly one
    final EOS; prompt/response IDs exclude PAD. Right padding affects neither
    context attention nor supervised targets. EOS contributes one target token.
    """
    def __init__(self, *, pad_token_id: int, eos_token_id: int, vocab_size: int, max_length: int):
        if (any(type(x) is not int for x in (pad_token_id, eos_token_id, vocab_size, max_length))
                or vocab_size < 3 or max_length < 2 or not 0 <= pad_token_id < vocab_size
                or not 0 <= eos_token_id < vocab_size or pad_token_id == eos_token_id):
            raise ValueError("invalid vocabulary/length contract")
        self.pad, self.eos, self.vocab_size, self.max_length = pad_token_id, eos_token_id, vocab_size, max_length

    def __call__(self, rows):
        if type(rows) is not list or not rows:
            raise ValueError("nonempty list of tokenized pairs required")
        sequences, labels = [], []
        for which in ("chosen_ids", "rejected_ids"):
            for row in rows:
                if type(row) is not dict or set(row) != {"prompt_ids", "chosen_ids", "rejected_ids"}:
                    raise ValueError("exact frozen pair fields required")
                for key, values in row.items():
                    if (type(values) is not list or not values
                            or any(type(t) is not int or not 0 <= t < self.vocab_size or t == self.pad for t in values)):
                        raise ValueError("nonempty, bounded, non-PAD token lists required")
                    if key != "prompt_ids" and (values[-1] != self.eos or self.eos in values[:-1]):
                        raise ValueError("response must contain exactly one terminal EOS")
                prompt, response = row["prompt_ids"], row[which]
                if len(prompt) + len(response) > self.max_length:
                    raise ValueError("pair exceeds context; no truncation is permitted")
                sequences.append(prompt + response)
                labels.append([-100] * len(prompt) + response)
        width = max(map(len, sequences))
        return {"input_ids": torch.tensor([s + [self.pad] * (width-len(s)) for s in sequences], dtype=torch.long),
                "attention_mask": torch.tensor([[1]*len(s) + [0]*(width-len(s)) for s in sequences], dtype=torch.long),
                "labels": torch.tensor([s + [-100]*(width-len(s)) for s in labels], dtype=torch.long)}


def validate_batch(batch, vocab_size):
    if type(batch) is not dict or set(batch) != {"input_ids", "attention_mask", "labels"}:
        raise ValueError("only complete causal IDs, attention_mask and labels supported")
    ids, attention, labels = (batch[k] for k in ("input_ids", "attention_mask", "labels"))
    if (any(not isinstance(t, torch.Tensor) or t.ndim != 2 or t.dtype != torch.long for t in (ids, attention, labels))
            or labels.shape != ids.shape or attention.shape != ids.shape or ids.shape[0] < 2
            or ids.shape[0] % 2 or ids.shape[1] < 2 or len({t.device for t in (ids, attention, labels)}) != 1):
        raise ValueError("even concatenated batch of matching long tensors required")
    if not (((ids >= 0) & (ids < vocab_size)).all() and ((attention == 0) | (attention == 1)).all()):
        raise ValueError("token ID or attention mask out of range")
    if (attention[:, 0] != 1).any() or ((attention[:, 1:] - attention[:, :-1]) > 0).any():
        raise ValueError("nonempty context with contiguous right padding required")
    target = labels != -100
    if (labels[:, 0] != -100).any() or not target[:, 1:].any(dim=1).all():
        raise ValueError("each sequence must have a prompt and at least one predicted target")
    if ((labels[target] < 0) | (labels[target] >= vocab_size)).any() or not torch.equal(labels[target], ids[target]):
        raise ValueError("targets must equal their existing input token IDs")
    if (target & (attention == 0)).any():
        raise ValueError("padding cannot be supervised")
    # Supervision must be one response suffix up to the last attended token.
    for row in range(ids.shape[0]):
        start = int(target[row].nonzero()[0])
        stop = int(attention[row].sum())
        if not target[row, start:stop].all():
            raise ValueError("response label mask must be a contiguous suffix")
    half = ids.shape[0] // 2
    for row in range(half):
        start_c = int(target[row].nonzero()[0]); start_r = int(target[row+half].nonzero()[0])
        if start_c != start_r or not torch.equal(ids[row, :start_c], ids[row+half, :start_r]):
            raise ValueError("chosen and rejected must share the exact frozen prompt")


class SelectedPositionDPOTrainer(CustomDPOTrainer):
    """Qwen2 + two named PEFT LoRA adapters, sigmoid only, one process.

    All vocab entries are retained for each selected prediction position. The
    selection is a union across rows, so savings depend on batch prompt lengths.
    Official logits/* diagnostics now average selected positions, not full T.
    """
    def __init__(self, *args, policy_adapter="policy", reference_adapter="reference", **kwargs):
        if importlib.metadata.version("llamafactory") != "0.9.5":
            raise ValueError("this extension is verified only with LLaMA-Factory 0.9.5")
        model = kwargs.get("model")
        ft = kwargs.get("finetuning_args")
        if args or not isinstance(model, PeftModel) or kwargs.get("ref_model") is not None:
            raise ValueError("keyword model=PeftModel and ref_model=None required")
        if (ft is None or ft.stage != "dpo" or not ft.use_ref_model or ft.pref_loss != "sigmoid"
                or ft.pref_ftx != 0 or ft.pref_bco_weight != 0 or ft.dpo_label_smoothing != 0 or ft.ld_alpha is not None
                or type(ft.pref_beta) not in (int, float) or not math.isfinite(ft.pref_beta) or ft.pref_beta <= 0):
            raise ValueError("only unmodified finite-beta sigmoid DPO without auxiliary objectives is supported")
        if (policy_adapter == reference_adapter or set(model.peft_config) != {policy_adapter, reference_adapter}
                or model.config.model_type != "qwen2"):
            raise ValueError("exactly two distinct named adapters on Qwen2 required")
        for cfg in model.peft_config.values():
            if cfg.peft_type.value != "LORA" or cfg.bias != "none" or cfg.modules_to_save:
                raise ValueError("plain LoRA without trainable base bias/modules_to_save required")
        self.policy_adapter, self.reference_adapter = policy_adapter, reference_adapter
        self.best_adapter_restore = None
        model.set_adapter(policy_adapter)
        super().__init__(**kwargs)
        if self.accelerator.num_processes != 1 or self.is_deepspeed_enabled or self.is_fsdp_enabled:
            raise ValueError("distributed sharding is outside this verified extension")

    def concatenated_forward(self, model, batch, is_ref_model=False):
        validate_batch(batch, model.config.vocab_size)
        ids, labels = batch["input_ids"], batch["labels"]
        # Position t predicts labels[t+1]. Keep full context through the transformer.
        keep = (labels[:, 1:] != -100).any(dim=0).nonzero(as_tuple=False).flatten()
        selected_labels = labels[:, keep + 1]
        mask = selected_labels != -100
        output = model(input_ids=ids, attention_mask=batch["attention_mask"],
                       use_cache=False, return_dict=True, logits_to_keep=keep)
        logits = output.logits.float()
        if logits.shape != (ids.shape[0], len(keep), model.config.vocab_size) or not torch.isfinite(logits).all():
            raise ValueError("selected-position logits contract failed")
        safe = selected_labels.masked_fill(~mask, 0)
        token_logps = logits.gather(-1, safe.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(dim=-1)
        logps = token_logps.masked_fill(~mask, 0).sum(dim=1)
        lengths = mask.sum(dim=1)
        half = ids.shape[0] // 2
        return {"chosen_logps": logps[:half], "rejected_logps": logps[half:],
                "chosen_logits": logits[:half], "rejected_logits": logits[half:],
                "chosen_logps_avg": logps[:half] / lengths[:half]}

    @contextmanager
    def reference_context(self, model):
        raw = self.accelerator.unwrap_model(model)
        if raw.active_adapters != [self.policy_adapter]:
            raise ValueError("policy must be active before reference evaluation")
        try:
            raw.set_adapter(self.reference_adapter)
            with torch.no_grad():
                yield
        finally:
            raw.set_adapter(self.policy_adapter)

    def compute_reference_log_probs(self, model, batch):
        with self.reference_context(model):
            result = self.concatenated_forward(model, batch, is_ref_model=True)
        return result["chosen_logps"], result["rejected_logps"]

    def _load_best_model(self):
        if not self.state.best_model_checkpoint:
            raise ValueError("no selected checkpoint to restore")
        folder = Path(self.state.best_model_checkpoint) / self.policy_adapter
        self.best_adapter_restore = restore_named_lora(
            self.accelerator.unwrap_model(self.model), folder, adapter_name=self.policy_adapter)
