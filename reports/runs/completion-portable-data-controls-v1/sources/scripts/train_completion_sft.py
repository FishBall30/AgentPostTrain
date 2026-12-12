"""Train a genuine LLaMA-Factory Qwen7B QLoRA arm from audited token arrays."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentposttrain.completion_evidence import now, source_identity, verify_source, write_json
from agentposttrain.model_assets import sha256, verify_model
from agentposttrain.portable_sft_data import SFT_PROFILE_CONTRACT, resolve_tokenized_directory, verify_profile_dataset_binding


def build_config(data, output, *, rank, learning_rate, epochs=2, seed=20261211):
    if rank not in (16,32) or type(rank) is not int or learning_rate not in (1e-4,2e-5):
        raise ValueError("only the two predeclared LoRA ranks and learning rates are permitted")
    if type(epochs) is not int or not 1 <= epochs <= 5:
        raise ValueError("epochs must be in [1,5]")
    return {
        "model_name_or_path": str(ROOT / "artifacts/models/qwen7b"),
        "trust_remote_code": False, "stage": "sft", "do_train": True, "do_eval": True,
        "finetuning_type": "lora", "lora_rank": rank, "lora_alpha": 2*rank,
        "lora_dropout": 0.05, "lora_target": "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        "quantization_bit": 4, "quantization_type": "nf4", "double_quantization": True,
        "template": "qwen", "tokenized_path": str(data), "mask_history": False,
        "dataset": "completion_train", "eval_dataset": "completion_validation",
        "train_on_prompt": False, "cutoff_len": 4096, "packing": False, "neat_packing": False,
        "flash_attn": "sdpa", "bf16": True, "fp16": False,
        "use_reentrant_gc": False, "upcast_layernorm": True, "prediction_loss_only": True,
        "output_dir": str(output), "overwrite_output_dir": False,
        "per_device_train_batch_size": 1, "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 8, "learning_rate": learning_rate,
        "num_train_epochs": epochs, "lr_scheduler_type": "cosine", "warmup_ratio": 0.10,
        "weight_decay": 0.0, "max_grad_norm": 1.0, "optim": "adamw_torch",
        "logging_steps": 1, "logging_first_step": True, "save_strategy": "epoch", "eval_strategy": "epoch",
        "load_best_model_at_end": True, "metric_for_best_model": "eval_loss", "greater_is_better": False,
        "save_total_limit": None, "save_safetensors": True, "plot_loss": True,
        "seed": seed, "data_seed": seed, "dataloader_num_workers": 0, "dataloader_pin_memory": False,
        "report_to": ["tensorboard"], "logging_dir":str(Path(output)/"tensorboard"), "push_to_hub": False, "disable_tqdm": True,
    }


def build_lf_trainer(config, callbacks=None):
    """Official LF loading/trainer with the documented local loss-position collator."""
    from llamafactory.hparams import get_train_args
    from llamafactory.model import load_model,load_tokenizer
    from llamafactory.data import get_dataset,get_template_and_fix_tokenizer
    from llamafactory.data.collator import SFTDataCollatorWith4DAttentionMask
    from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer
    from llamafactory.train.callbacks import LogCallback
    from agentposttrain.loss_selection import SupervisedPositionCollator
    model_args,data_args,training_args,finetuning_args,generating_args=get_train_args(config)
    if training_args.per_device_train_batch_size != 1 or training_args.per_device_eval_batch_size != 1:
        raise ValueError('supervised-position extension explicitly supports microbatch one only')
    tokenizer_module=load_tokenizer(model_args)
    tokenizer=tokenizer_module['tokenizer']
    template=get_template_and_fix_tokenizer(tokenizer,data_args)
    dataset_module=get_dataset(template,model_args,data_args,training_args,stage='sft',**tokenizer_module)
    model=load_model(tokenizer,model_args,finetuning_args,training_args.do_train)
    base_collator=SFTDataCollatorWith4DAttentionMask(template=template,model=model,pad_to_multiple_of=8,
        label_pad_token_id=-100,block_diag_attn=False,neat_packing=False,
        attn_implementation=getattr(model.config,'_attn_implementation',None),
        compute_dtype=model_args.compute_dtype,**tokenizer_module)
    return CustomSeq2SeqTrainer(model=model,args=training_args,finetuning_args=finetuning_args,
        model_args=model_args,data_collator=SupervisedPositionCollator(base_collator),
        callbacks=[*(callbacks or []),LogCallback()],**dataset_module,**tokenizer_module)


def run_lf_exact(config, callbacks=None):
    from llamafactory.extras.ploting import plot_loss
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    import torch
    trainer=build_lf_trainer(config,callbacks)
    result=trainer.train()
    if not trainer.state.best_model_checkpoint:raise ValueError('no actual validation-selected checkpoint')
    best=load_file(str(Path(trainer.state.best_model_checkpoint)/'adapter_model.safetensors'),device='cpu')
    current=get_peft_model_state_dict(trainer.model,adapter_name='default')
    if set(best)!=set(current) or any(not torch.equal(best[k],current[k].detach().cpu()) for k in best):
        raise ValueError('actual SFT model did not restore the selected checkpoint exactly')
    trainer.save_model();trainer.log_metrics('train',result.metrics);trainer.save_metrics('train',result.metrics)
    exported=load_file(str(Path(config['output_dir'])/'adapter_model.safetensors'),device='cpu')
    if set(best)!=set(exported) or any(not torch.equal(best[k],exported[k]) for k in best):
        raise ValueError('SFT export differs from validation-selected checkpoint')
    trainer.save_state()
    metrics=trainer.evaluate(metric_key_prefix='eval')
    trainer.log_metrics('eval',metrics);trainer.save_metrics('eval',metrics)
    plot_loss(config['output_dir'],keys=['loss','eval_loss'])
    from agentposttrain.training_events import export_training_events
    events=export_training_events(trainer,config['logging_dir'],Path(config['output_dir'])/'tensorboard_archive')
    return {'best_checkpoint_restored':True,'selected_export_matches_best_tensors':True,'tensor_count':len(best),'tensorboard':events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-run",type=Path,required=True)
    parser.add_argument("--tokenized-directory",type=Path,help="Optional relocated DatasetDict; every original tokenized file SHA must match")
    parser.add_argument("--profile-run",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--rank",type=int,choices=[16,32],required=True)
    parser.add_argument("--learning-rate",type=float,choices=[1e-4,2e-5],required=True)
    parser.add_argument("--epochs",type=int,default=2)
    parser.add_argument("--allow-dirty",action="store_true")
    args = parser.parse_args()
    identity = source_identity(ROOT)
    if not identity["working_tree_clean"] and not args.allow_dirty:
        parser.error("commit source first")
    folder = args.output.resolve()
    folder.mkdir(parents=True,exist_ok=False)
    record = {"status":"running","started_at":now(),**identity,"framework":"LLaMA-Factory",
              "framework_version":"0.9.5","training_performed":False,
              "label_policy":"pretokenized official full chat: serial trajectories supervise all original assistant turns; parallel variants export each actual request plus its original final assistant as separate last-only rows, masking canonicalized assistant history; user/tool/context tokens=-100",
              "local_extension":"official LF trainer + exact supervised-position vocabulary projection; full causal context, batch one",
              "reference_data_human_review":"pending; isolated original synthetic research dataset, not a production deployment"}
    write_json(folder / "run.json",record)
    try:
        source = json.loads((args.data_run / "run.json").read_text(encoding="utf-8"))
        if source.get("status") != "completed" or source.get("exit_code") != 0 or not source.get("source_unchanged"):
            raise ValueError("data source must be an actually completed unchanged-source run")
        if not .15 <= source["general_conversation_fraction"] <= .20:
            raise ValueError("general mixture outside predeclared range")
        profile=json.loads(args.profile_run.read_text(encoding='utf-8'))
        if (profile.get('status')!='completed' or profile.get('exit_code')!=0 or not profile.get('source_unchanged')
                or not profile.get('parameters_changed') or profile.get('rank')!=32
                or profile.get('data_run_sha256')!=sha256(args.data_run/'run.json')):
            raise ValueError('actual successful rank32 resource profile on this exact data required before full training')
        if (profile.get('profile_contract')!=SFT_PROFILE_CONTRACT or profile.get('actual_gradient_accumulation_steps')!=8
                or profile.get('validation_used_for_optimization') is not False or not profile.get('cases')):
            raise ValueError('versioned Adam-resident accumulated resource profile required; old single-step probe is insufficient')
        for key in ('scripts/profile_completion_sft.py','scripts/train_completion_sft.py',
                    'src/agentposttrain/loss_selection.py','src/agentposttrain/resource_profiles.py',
                    'src/agentposttrain/portable_sft_data.py','src/agentposttrain/model_assets.py'):
            if profile['source_manifest'].get(key)!=identity['source_manifest'].get(key):
                raise ValueError('profile implementation differs from actual training source')
        for key in ('torch','llamafactory','transformers','peft','bitsandbytes','accelerate','datasets','pyarrow'):
            if profile['packages'].get(key)!=identity['packages'].get(key):raise ValueError('profile environment differs')
        tokenized, tokenized_binding = resolve_tokenized_directory(source, args.tokenized_directory)
        expected=build_config(tokenized,Path(profile['config']['output_dir']),rank=32,learning_rate=1e-4,epochs=1)
        verify_profile_dataset_binding(profile, expected, tokenized_binding)
        record['resource_profile_sha256']=sha256(args.profile_run)
        record['tokenized_binding'] = tokenized_binding
        from datasets import load_from_disk
        dataset = load_from_disk(str(tokenized))
        if set(dataset) != {"train","validation"} or not len(dataset["train"]) or not len(dataset["validation"]):
            raise ValueError("exact nonempty train/validation arrays required; no test")
        for split in dataset:
            for row in dataset[split]:
                if (len(row["input_ids"]) > 4096 or len(row["labels"]) != len(row["input_ids"])
                        or not any(x != -100 for x in row["labels"]) or any(x != 1 for x in row["attention_mask"])):
                    raise ValueError("invalid frozen token arrays")
        from agentposttrain.resource_profiles import validate_profile_coverage
        record['resource_profile_coverage']=validate_profile_coverage(profile,dataset,kind='sft',accumulation=8)
        output = ROOT / "checkpoints/completion" / folder.name
        if output.exists():
            raise ValueError("training output exists; never overwrite previous model")
        config = build_config(tokenized,output,rank=args.rank,learning_rate=args.learning_rate,epochs=args.epochs)
        write_json(folder / "llamafactory_config.json",config)
        record.update(data_run_sha256=sha256(args.data_run / "run.json"), config=config,
                      input_counts={split:len(dataset[split]) for split in dataset},
                      model=verify_model(ROOT / "artifacts/models/qwen7b",ROOT / "data/manifests/completion_qwen7b.json"))
        write_json(folder / "run.json",record)
        os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",WANDB_DISABLED="true",TOKENIZERS_PARALLELISM="false")
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("actual CUDA BF16 required")
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        import hashlib
        from transformers import TrainerCallback
        def parameter_identity(model):
            h = hashlib.sha256()
            count = 0
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    if "lora_" not in name or not bool(torch.isfinite(parameter).all()):
                        raise ValueError("unexpected or nonfinite trainable parameter")
                    h.update(name.encode())
                    h.update(parameter.detach().cpu().float().numpy().tobytes())
                    count += parameter.numel()
            return {"sha256":h.hexdigest(),"trainable_parameters":count}
        class ParameterAudit(TrainerCallback):
            def on_train_begin(self, args, state, control, model=None, **kwargs):
                record["training_attempted"]=True
                record["adapter_before"] = parameter_identity(model)
                write_json(folder / "run.json",record)
            def on_step_end(self,args,state,control,**kwargs):
                record.update(training_performed=state.global_step>0,optimizer_updates=state.global_step)
                write_json(folder/"run.json",record)
            def on_train_end(self, args, state, control, model=None, **kwargs):
                record["adapter_after"] = parameter_identity(model)
                write_json(folder / "run.json",record)
        record['selection_tensor_verification']=run_lf_exact(config,callbacks=[ParameterAudit()])
        state = json.loads((output / "trainer_state.json").read_text(encoding="utf-8"))
        if state["global_step"] <= 0 or not state.get("best_model_checkpoint"):
            raise ValueError("no real optimizer updates or validation-selected checkpoint")
        if record["adapter_before"]["sha256"] == record["adapter_after"]["sha256"]:
            raise ValueError("actual trainable adapter parameters did not change")
        record.update(training_performed=True,optimizer_updates=state["global_step"],
                      selected_checkpoint=state["best_model_checkpoint"],selection_metric="minimum validation causal loss",
                      selected_validation_loss=state["best_metric"],adapter_directory=str(output),
                      checkpoint_files_sha256={p.relative_to(output).as_posix():sha256(p) for p in output.rglob('*') if p.is_file()},
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      status="completed",exit_code=0)
        import shutil
        shutil.copytree(output/'tensorboard_archive',folder/'tensorboard')
        # Copy small original trainer logs for review; large adapter/optimizer
        # artifacts remain local with exact hashes and reproduction instructions.
        for name in ("trainer_state.json","trainer_log.jsonl","all_results.json","train_results.json","eval_results.json","adapter_config.json"):
            if (output / name).is_file():
                (folder / name).write_bytes((output / name).read_bytes())
    except Exception as exc:
        record.update(status="failed",exit_code=1,error_type=type(exc).__name__,error=str(exc))
        traceback.print_exc()
    record["source_unchanged"] = verify_source(ROOT,identity["source_manifest"])
    if not record["source_unchanged"]:
        record.update(status="failed",exit_code=1,source_error="source changed during training")
    record["finished_at"] = now()
    write_json(folder / "run.json",record)
    print({"status":record["status"],"record":str(folder / "run.json")})
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
