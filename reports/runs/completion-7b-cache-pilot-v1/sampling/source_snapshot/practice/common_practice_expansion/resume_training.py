"""Actual CPU AdamW training and controlled process restart, on original synthetic data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

CONFIG = {"schema_version": 1, "seed": 20261212, "examples": 37, "batch_size": 8,
          "hidden": 12, "dropout": 0.25, "lr": 0.01, "weight_decay": 0.001,
          "total_steps": 18, "dtype": "float64", "device": "cpu", "threads": 1}


def canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def dataset() -> tuple[torch.Tensor, torch.Tensor]:
    """Original analytic binary task; no downloaded or user data."""
    i = torch.arange(CONFIG["examples"], dtype=torch.float64)
    x = torch.stack((torch.sin(i * 0.37), torch.cos(i * 0.19), (i % 7 - 3) / 3), dim=1)
    y = ((x[:, 0] + 0.6 * x[:, 1] - 0.25 * x[:, 2]) > 0).double()
    return x, y


def dataset_sha256() -> str:
    x, y = dataset()
    return hashlib.sha256(canonical({"x": x.tolist(), "y": y.tolist()})).hexdigest()


def _model() -> nn.Module:
    return nn.Sequential(nn.Linear(3, CONFIG["hidden"]), nn.Tanh(),
                         nn.Dropout(CONFIG["dropout"]), nn.Linear(CONFIG["hidden"], 1)).double()


def finite_state(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return (not value.is_floating_point()) or bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite_state(x) for x in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_state(x) for x in value)
    if isinstance(value, float):
        import math
        return math.isfinite(value)
    return True


class Trainer:
    """Only single-process CPU; checkpoint is taken after a complete optimizer step."""
    def __init__(self) -> None:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(CONFIG["seed"])
        self.model = _model()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=CONFIG["lr"],
                                          weight_decay=CONFIG["weight_decay"], foreach=False)
        self.generator = torch.Generator(device="cpu").manual_seed(CONFIG["seed"] + 1)
        self.step, self.epoch, self.cursor = 0, 0, 0
        self.order = torch.randperm(CONFIG["examples"], generator=self.generator)
        self.losses: list[float] = []
        self.batches: list[list[int]] = []

    def advance(self, stop_step: int) -> None:
        if type(stop_step) is not int or not self.step <= stop_step <= CONFIG["total_steps"]:
            raise ValueError("stop_step must be between current step and fixed total_steps")
        x, y = dataset()
        self.model.train()
        while self.step < stop_step:
            if self.cursor == len(x):
                self.order = torch.randperm(len(x), generator=self.generator)
                self.cursor, self.epoch = 0, self.epoch + 1
            indices = self.order[self.cursor:self.cursor + CONFIG["batch_size"]]
            self.optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(self.model(x[indices]).squeeze(1), y[indices])
            if not torch.isfinite(loss).item():
                raise ValueError("non-finite training loss")
            loss.backward()
            if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in self.model.parameters()):
                raise ValueError("non-finite gradient")
            self.optimizer.step()
            self.cursor += len(indices)
            self.step += 1
            self.losses.append(loss.item())
            self.batches.append(indices.tolist())

    def state(self) -> dict:
        return {"schema_version": 1, "config": dict(CONFIG), "dataset_sha256": dataset_sha256(),
                "step": self.step, "epoch": self.epoch, "cursor": self.cursor,
                "order": self.order.clone(), "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
                "sampler_rng": self.generator.get_state(), "losses": list(self.losses),
                "batches": [list(x) for x in self.batches], "torch_version": str(torch.__version__)}

    def save(self, path: Path) -> None:
        # Exclusive creation prevents silently replacing a run's evidence.
        with path.open("xb") as stream:
            torch.save(self.state(), stream)

    @classmethod
    def load(cls, path: Path) -> "Trainer":
        state = torch.load(path, map_location="cpu", weights_only=True)
        required = {"schema_version", "config", "dataset_sha256", "step", "epoch", "cursor", "order",
                    "model", "optimizer", "torch_rng", "sampler_rng", "losses", "batches", "torch_version"}
        if not isinstance(state, dict) or set(state) != required or state["schema_version"] != 1:
            raise ValueError("unsupported checkpoint schema")
        if (state["config"] != CONFIG or state["dataset_sha256"] != dataset_sha256()
                or state["torch_version"] != str(torch.__version__) or not finite_state(state)):
            raise ValueError("checkpoint config, data, runtime or finite-state mismatch")
        if (any(type(state[k]) is not int for k in ("step", "epoch", "cursor"))
                or not 0 <= state["step"] <= CONFIG["total_steps"]
                or state["epoch"] < 0 or not 0 <= state["cursor"] <= CONFIG["examples"]):
            raise ValueError("invalid progress metadata")
        order = state["order"]
        if (not isinstance(order, torch.Tensor) or order.dtype != torch.int64
                or order.shape != (CONFIG["examples"],)
                or sorted(order.tolist()) != list(range(CONFIG["examples"]))):
            raise ValueError("sampler order must be a full permutation")
        if (not isinstance(state["losses"], list) or len(state["losses"]) != state["step"]
                or not isinstance(state["batches"], list) or len(state["batches"]) != state["step"]):
            raise ValueError("step and saved history disagree")
        # Verify progress and exact sampler history against the fixed seeded sampler.
        generator = torch.Generator().manual_seed(CONFIG["seed"] + 1)
        expected_order = torch.randperm(CONFIG["examples"], generator=generator)
        cursor = epoch = 0
        for batch in state["batches"]:
            if cursor == CONFIG["examples"]:
                expected_order = torch.randperm(CONFIG["examples"], generator=generator)
                cursor, epoch = 0, epoch + 1
            expected = expected_order[cursor:cursor + CONFIG["batch_size"]].tolist()
            if batch != expected or any(type(i) is not int for i in batch):
                raise ValueError("saved batch order is inconsistent")
            cursor += len(batch)
        if (cursor != state["cursor"] or epoch != state["epoch"]
                or not torch.equal(expected_order, order)
                or not isinstance(state["sampler_rng"], torch.Tensor)
                or not torch.equal(generator.get_state(), state["sampler_rng"])):
            raise ValueError("sampler cursor, epoch or RNG is inconsistent")
        rng = state["torch_rng"]
        if (not isinstance(rng, torch.Tensor) or rng.dtype != torch.uint8
                or rng.shape != torch.get_rng_state().shape):
            raise ValueError("invalid CPU RNG state")
        result = cls()
        result.model.load_state_dict(state["model"], strict=True)
        result.optimizer.load_state_dict(state["optimizer"])
        if len(result.optimizer.state) != (len(list(result.model.parameters())) if state["step"] else 0):
            raise ValueError("missing optimizer moment states")
        for parameter, opt_state in result.optimizer.state.items():
            if (set(opt_state) != {"step", "exp_avg", "exp_avg_sq"}
                    or opt_state["step"].item() != state["step"]
                    or opt_state["exp_avg"].shape != parameter.shape
                    or opt_state["exp_avg_sq"].shape != parameter.shape
                    or (opt_state["exp_avg_sq"] < 0).any().item()):
                raise ValueError("invalid AdamW moments or step")
        group = result.optimizer.param_groups[0]
        if (len(result.optimizer.param_groups) != 1 or group["lr"] != CONFIG["lr"]
                or group["weight_decay"] != CONFIG["weight_decay"] or group["betas"] != (0.9, 0.999)
                or group["eps"] != 1e-8 or group["amsgrad"] or group["maximize"]
                or group["foreach"] is not False or group["capturable"] or group["differentiable"]):
            raise ValueError("optimizer configuration mismatch")
        result.step, result.epoch, result.cursor = state["step"], state["epoch"], state["cursor"]
        result.order = order.clone()
        result.losses, result.batches = state["losses"], state["batches"]
        result.generator.set_state(state["sampler_rng"])
        # Model construction consumes RNG; restore dropout's stream only afterwards.
        torch.set_rng_state(rng)
        return result

    def summary(self) -> dict:
        self.model.eval()
        x, y = dataset()
        with torch.inference_mode():
            logits = self.model(x).squeeze(1)
            eval_loss = F.binary_cross_entropy_with_logits(logits, y).item()
        return {"schema_version": 1, "config": dict(CONFIG), "step": self.step,
                "epoch": self.epoch, "cursor": self.cursor, "dataset_sha256": dataset_sha256(),
                "train_losses": self.losses, "batches": self.batches,
                "evaluation_same_training_data": True, "evaluation_loss": eval_loss,
                "evaluation_logits": logits.tolist(),
                "limitation": "Original synthetic CPU numerical exercise; no held-out generalization claim."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stop-step", type=int, default=CONFIG["total_steps"])
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must not already exist")
    trainer = Trainer.load(args.resume) if args.resume else Trainer()
    trainer.advance(args.stop_step)
    args.output.mkdir(parents=True, exist_ok=False)
    trainer.save(args.output / "checkpoint.pt")
    summary = trainer.summary()
    with (args.output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({"step": trainer.step, "epoch": trainer.epoch,
                      "evaluation_loss": summary["evaluation_loss"], "resumed": bool(args.resume)}))


if __name__ == "__main__":
    main()
