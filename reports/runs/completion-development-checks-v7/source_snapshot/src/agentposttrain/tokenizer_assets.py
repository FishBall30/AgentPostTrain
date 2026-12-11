"""Verify pinned official tokenizer/profile bytes; never load model weights."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
DEFAULT_DIR = ROOT / "artifacts/tokenizers/qwen2.5-1.5b-instruct"
MANIFEST = ROOT / "data/manifests/qwen_tokenizer.json"
FILES = {"LICENSE", "README.md", "config.json", "generation_config.json", "merges.txt",
         "tokenizer.json", "tokenizer_config.json", "vocab.json"}


def manifest():
    value = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = value.get("files", [])
    if (value.get("model_id") != MODEL_ID or value.get("revision") != REVISION
            or len(entries) != len(FILES) or {e.get("path") for e in entries} != FILES):
        raise ValueError("expected the pinned eight tokenizer/profile files")
    for entry in entries:
        if type(entry.get("size_bytes")) is not int or not 0 < entry["size_bytes"] <= 16 * 1024 * 1024:
            raise ValueError("invalid tokenizer file size")
        if not re.fullmatch(r"[0-9a-f]{40}", entry.get("git_blob_sha1", "")):
            raise ValueError("missing official Git blob hash")
        if "sha256" in entry and not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
            raise ValueError("invalid SHA256")
    return value


def verify_file(path, entry):
    path = Path(path)
    size = entry["size_bytes"]
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError("tokenizer file size mismatch: " + entry["path"])
    sha = hashlib.sha256()
    blob = hashlib.sha1(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            sha.update(chunk)
            blob.update(chunk)
    if blob.hexdigest() != entry["git_blob_sha1"] or entry.get("sha256", sha.hexdigest()) != sha.hexdigest():
        raise ValueError("tokenizer file hash mismatch: " + entry["path"])
    return {"path": entry["path"], "size_bytes": size, "sha256": sha.hexdigest(), "git_blob_sha1": blob.hexdigest()}


def verify_tokenizer_files(path):
    directory = Path(path).resolve()
    if not directory.is_dir() or {p.name for p in directory.iterdir()} != FILES:
        raise ValueError("tokenizer directory must contain exactly the eight pinned files, without weights or overrides")
    return [verify_file(directory / entry["path"], entry) for entry in manifest()["files"]]


def load_tokenizer(path):
    """Return the locally verified HF fast tokenizer, with no remote code/network."""
    before = verify_tokenizer_files(path)
    import importlib.metadata
    for name, expected in (("transformers", "4.57.6"), ("tokenizers", "0.22.2"), ("Jinja2", "3.1.6")):
        if importlib.metadata.version(name) != expected:
            raise RuntimeError("tokenizer environment differs from Day 4 lock: " + name)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(Path(path).resolve()), local_files_only=True,
                                             trust_remote_code=False, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("a fast tokenizer is required for offset mapping")
    if verify_tokenizer_files(path) != before:
        raise RuntimeError("tokenizer files changed while loading")
    return tokenizer
