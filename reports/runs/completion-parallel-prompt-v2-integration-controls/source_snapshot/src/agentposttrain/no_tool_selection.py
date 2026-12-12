"""Require completed DPO selection before the no-tool held-out diagnostic."""
import json
import re
from pathlib import Path
from .model_assets import sha256


def _trained(path):
    run = json.loads(Path(path).read_text(encoding="utf-8"))
    if (run.get("status") != "completed" or type(run.get("exit_code")) is not int or run["exit_code"] != 0 or run.get("source_unchanged") is not True
            or run.get("training_performed") is not True or run.get("profile_only")
            or type(run.get("optimizer_updates")) is not int or run["optimizer_updates"] < 1):
        raise ValueError("completed actual training run required for diagnostic identity")
    folder = Path(run["adapter_directory"]).resolve()
    manifest = run.get("checkpoint_files_sha256")
    if type(manifest) is not dict or not manifest:
        raise ValueError("adapter artifact manifest required")
    for name, expected in manifest.items():
        relative = Path(name)
        actual = (folder / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or not actual.is_relative_to(folder) or sha256(actual) != expected:
            raise ValueError("diagnostic adapter artifact changed or path escaped")
    weights = {name: sha256(folder / name) for name in ("adapter_config.json", "adapter_model.safetensors")}
    if any(manifest.get(name) != value for name, value in weights.items()):
        raise ValueError("selected adapter files must be present in training manifest")
    return run, folder, weights


def verify_diagnostic_selection(selection_path, adapter_run=None):
    path = Path(selection_path)
    selection = json.loads(path.read_text(encoding="utf-8"))
    if (selection.get("status") != "completed" or type(selection.get("exit_code")) is not int or selection["exit_code"] != 0
            or selection.get("source_unchanged") is not True or selection.get("stage") != "dpo"
            or selection.get("test_or_anchor_selection") is not False):
        raise ValueError("completed validation-only DPO selection required before no-tool holdout")
    selected_path = Path(selection["selected_training_run"])
    selected_sha = sha256(selected_path)
    if selected_sha != selection["selected_training_run_sha256"]:
        raise ValueError("selected DPO run identity changed")
    selected, selected_folder, selected_weights = _trained(selected_path)
    if (selected.get("framework") not in ("LLaMA-Factory DPO", "TRL DPOTrainer")
            or selected.get("selected_export_matches_best_tensors") is not True
            or selection.get("selected_adapter_files_sha256") != selected_weights
            or type(selected.get("sft_run_sha256")) is not str or re.fullmatch('[0-9a-f]{64}',selected['sft_run_sha256']) is None):
        raise ValueError("selected DPO adapter or SFT lineage is invalid")
    if adapter_run is None:
        folder, role, run_sha, weights = None, "base", None, {}
    else:
        run_path = Path(adapter_run); run_sha = sha256(run_path)
        run, folder, weights = _trained(run_path)
        if run_sha == selected_sha:
            role = "selected_dpo"
        elif run_sha == selected["sft_run_sha256"] and run.get("framework") == "LLaMA-Factory":
            role = "selected_sft"
        elif (run.get("framework") == "TRL GRPOTrainer" and run.get("sft_run_sha256") == selected["sft_run_sha256"]
                and run.get("selection") == "predeclared final small-run checkpoint; no validation/test selection"):
            role = "predeclared_final_grpo"
        else:
            raise ValueError("diagnostic adapter is not selected DPO/SFT or the corresponding final GRPO")
    return folder, {"selection_record_sha256": sha256(path), "selected_dpo_run_sha256": selected_sha,
        "selected_sft_run_sha256": selected["sft_run_sha256"], "diagnostic_model_role": role,
        "diagnostic_adapter_run_sha256": run_sha, "adapter_files_sha256": weights,
        "selection_scope": "post-selection diagnostic only; this score cannot choose checkpoints or tune prompts"}
