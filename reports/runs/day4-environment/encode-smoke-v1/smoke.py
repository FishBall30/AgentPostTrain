"""Exercise verified local tokenizer/templates/offsets; no model or private data."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
FOLDER = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def worker():
    sys.path.insert(0, str(ROOT / "src"))
    from agentposttrain.tokenizer_assets import DEFAULT_DIR, load_tokenizer, verify_tokenizer_files
    tokenizer = load_tokenizer(DEFAULT_DIR)
    tools = [{"type": "function", "function": {"name": "get_order", "description": "Read a synthetic order.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                       "required": ["order_id"], "additionalProperties": False}}}]
    prefix = [{"role": "system", "content": "Use only supplied synthetic information."},
              {"role": "user", "content": "查询原创样例订单 ORD-001。"}]
    call = {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "get_order", "arguments": {"order_id": "ORD-001"}}}]}
    histories = [prefix + [call], prefix + [call, {"role": "tool", "content": '{"order_id":"ORD-001","status":"paid"}'},
        {"role": "assistant", "content": "原创样例订单状态为 paid。"}]]
    cases = []
    for messages in histories:
        rendered = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=False)
        prompted = tokenizer.apply_chat_template(messages[:-1], tools=tools, tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        official_ids = tokenizer.apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=False)
        assert encoded["input_ids"] == official_ids
        assert rendered.startswith(prompted)
        assert rendered.endswith("<|im_end|>\n")
        assert prompted.endswith("<|im_start|>assistant\n")
        assert len(encoded["input_ids"]) == len(encoded["offset_mapping"])
        assert all(0 <= start <= end <= len(rendered) for start, end in encoded["offset_mapping"])
        cases.append({"last_assistant_kind": "tool_call" if messages[-1].get("tool_calls") else "text",
            "tokens": len(official_ids), "characters": len(rendered), "prefix_characters": len(prompted),
            "render_sha256": digest(rendered.encode()), "ids_sha256": digest(json.dumps(official_ids).encode()),
            "offsets_available": True, "direct_vs_template_token_ids_identical": True,
            "generation_prefix_is_exact_text_prefix": True})
    sample = "原创编码检查：hello 123。"
    ids = tokenizer.encode(sample, add_special_tokens=False)
    assert tokenizer.decode(ids, skip_special_tokens=False) == sample
    verified = verify_tokenizer_files(DEFAULT_DIR)
    print(json.dumps({"status": "completed", "scope": "tokenizer encode/template checks only, no model weights/inference/training",
        "tokenizer_class": type(tokenizer).__name__, "is_fast": tokenizer.is_fast,
        "vocab_size": tokenizer.vocab_size, "length_with_added_tokens": len(tokenizer),
        "eos_token": tokenizer.eos_token, "eos_token_id": tokenizer.eos_token_id,
        "pad_token": tokenizer.pad_token, "pad_token_id": tokenizer.pad_token_id,
        "all_special_tokens": tokenizer.all_special_tokens, "all_special_ids": tokenizer.all_special_ids,
        "added_vocab": tokenizer.get_added_vocab(), "chat_template_sha256": digest(tokenizer.chat_template.encode()),
        "cases": cases, "roundtrip_passed": True, "verified_assets": verified}, ensure_ascii=True, indent=2))


def main():
    if "--worker" in sys.argv:
        worker()
        return 0
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker"]
    snapshots = {"tokenizer_assets.executed.py": (ROOT / "src/agentposttrain/tokenizer_assets.py").read_bytes(),
                 "qwen_tokenizer.executed.json": (ROOT / "data/manifests/qwen_tokenizer.json").read_bytes()}
    for name, data in snapshots.items():
        with (FOLDER / name).open("xb") as stream:
            stream.write(data)
    record = {"schema_version": 1, "status": "running", "started_at": now(), "command": command,
        "python": sys.version, "script_sha256": digest(Path(__file__).read_bytes()),
        "execution_snapshot_sha256": {name: digest(data) for name, data in snapshots.items()},
        "stdout": "stdout.txt", "stderr": "stderr.txt"}
    with (FOLDER / "stdout.txt").open("xb") as out, (FOLDER / "stderr.txt").open("xb") as err:
        try:
            code = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, timeout=120).returncode
        except subprocess.TimeoutExpired:
            code = 124
            err.write(b"tokenizer smoke timeout\n")
    record.update(status="completed" if code == 0 else "failed", exit_code=code, finished_at=now())
    with (FOLDER / "run.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"status": record["status"], "exit_code": code, "record": str(FOLDER / "run.json")}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
