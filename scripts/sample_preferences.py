"""Actual SFT on-policy N=4 multi-turn rollouts at temperature 0.8."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentposttrain.completion_tasks import generate_tasks, digest
from agentposttrain.completion_evidence import now, source_identity, verify_source, write_json, write_jsonl
from agentposttrain.completion_preferences import build_pairs, encode_pair
from agentposttrain.local_model import LocalQuantizedModel
from agentposttrain.local_vllm import LocalVLLMModel
from agentposttrain.model_assets import sha256
from sample_completion import sample_tasks


def verified_adapter(run_path):
    run_path = Path(run_path)
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if (run.get("status") != "completed" or run.get("exit_code") != 0 or not run.get("training_performed")
            or not run.get("source_unchanged") or run.get("framework") != "LLaMA-Factory"):
        raise ValueError("completed source-stable actual SFT run required")
    folder = Path(run["adapter_directory"])
    for name, expected in run["checkpoint_files_sha256"].items():
        if sha256(folder / name) != expected:
            raise ValueError("SFT artifact changed")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-tasks", type=int, default=65)
    parser.add_argument("--validation-tasks", type=int, default=26)
    parser.add_argument('--backend',choices=['hf','vllm'],default='hf')
    parser.add_argument('--endpoint',default='http://127.0.0.1:18732')
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.train_tasks <= 1500 or not 1 <= args.validation_tasks <= 100:
        parser.error("bounded nonzero train and validation task counts required")
    identity = source_identity(ROOT)
    if not identity["working_tree_clean"] and not args.allow_dirty:
        parser.error("commit code first")
    folder = args.output.resolve(); folder.mkdir(parents=True, exist_ok=False)
    record = {"status":"running", "started_at":now(), **identity, "samples_per_task":4, "temperature":.8,
              "scope":"SFT actual multi-turn on-policy rollouts; first divergent assistant-action preference",
              "sft_run_sha256":sha256(args.sft_run)}
    write_json(folder / "run.json", record)
    try:
        adapter = verified_adapter(args.sft_run)
        cls=LocalQuantizedModel if args.backend=='hf' else LocalVLLMModel
        kwargs={} if args.backend=='hf' else {'endpoint':args.endpoint}
        engine = cls(ROOT / "artifacts/models/qwen7b",ROOT / "data/manifests/completion_qwen7b.json",adapter_path=adapter,**kwargs)
        record['model']=engine.metadata()
        write_json(folder/'run.json',record)
        tasks = generate_tasks()
        selected = ([t for t in tasks if t["split"]=="train"][:args.train_tasks] +
                    [t for t in tasks if t["split"]=="validation"][:args.validation_tasks])
        write_jsonl(folder / "tasks.private.jsonl", selected)
        record.update(planned_task_count=len(selected),task_manifest_sha256=digest(selected),completed_groups=0)
        write_json(folder/'run.json',record)
        pairs, decisions, groups, encoding = [], [], [], []
        arrays = {"train":[],"validation":[]}
        for i, task in enumerate(selected):
            out = folder / "rollouts" / f"group-{i:04d}"; out.mkdir(parents=True)
            rows, batches = sample_tasks(engine,[task]*4,out,temperature=.8,batch_size=4)
            write_json(out / "batches.json",batches)
            result = build_pairs(task,rows)
            pairs.extend(result["pairs"]); decisions.extend(result["decisions"])
            groups.append({"task_id":task["task_id"],"split":task["split"],**result["summary"]})
            group_encoding=[];group_arrays=[]
            for pair in result["pairs"]:
                try:
                    encoded = encode_pair(pair,engine.tokenizer)
                    arrays[task["split"]].append(encoded)
                    group_arrays.append(encoded)
                    group_encoding.append({"pair_id":pair["pair_id"],"split":task["split"],"accepted":True,
                                           "array_sha256":digest(encoded)})
                except ValueError as exc:
                    group_encoding.append({"pair_id":pair["pair_id"],"split":task["split"],"accepted":False,"reason":str(exc)})
            encoding.extend(group_encoding)
            write_json(out/'group_result.json',{'task_id':task['task_id'],'split':task['split'],
                'summary':result['summary'],'pairs':result['pairs'],'decisions':result['decisions'],
                'encoding_decisions':group_encoding,'encoded_pairs':group_arrays})
            record.update(completed_groups=len(groups),completed_rollouts=4*len(groups),
                completed_encoded_pairs={split:len(items) for split,items in arrays.items()})
            write_json(folder/'run.json',record)
            print(f"groups={i+1}/{len(selected)} eligible_pairs={len(pairs)}",flush=True)
        write_jsonl(folder / "pairs.jsonl.gz",pairs)
        write_jsonl(folder / "pair.decisions.jsonl",decisions)
        write_jsonl(folder / "groups.jsonl",groups)
        write_jsonl(folder / "encoding.decisions.jsonl",encoding)
        for split, rows in arrays.items():
            write_jsonl(folder / f"{split}.encoded.jsonl.gz",rows)
        record.update(model=engine.metadata(),task_count=len(selected),actual_rollouts=4*len(selected),
                      group_outcomes={split:{"groups":sum(g["split"]==split for g in groups),
                                            "successes":sum(g["successes"] for g in groups if g["split"]==split),
                                            "encoded_pairs":len(arrays[split])} for split in arrays},
                      eligible_pairs=len(pairs),training_ready=all(arrays.values()),status="completed",exit_code=0)
    except Exception as exc:
        record.update(status="failed",exit_code=1,error_type=type(exc).__name__,error=str(exc)); traceback.print_exc()
    record["source_unchanged"] = verify_source(ROOT,identity["source_manifest"])
    if not record["source_unchanged"]: record.update(status="failed",exit_code=1,source_error="source changed")
    record["finished_at"] = now()
    record["artifacts_sha256"] = {p.relative_to(folder).as_posix():sha256(p) for p in folder.rglob('*') if p.is_file() and p.name!='run.json'}
    write_json(folder / "run.json",record)
    print({"status":record["status"],"path":str(folder / "run.json")})
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
