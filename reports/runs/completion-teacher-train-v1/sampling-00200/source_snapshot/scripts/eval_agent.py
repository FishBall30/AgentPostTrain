"""Evaluate saved candidate transcripts; this command does not invoke an LLM."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentposttrain.pipeline import read_jsonl, evaluate_candidates, write_json, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("output exists; use a new directory")
        hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in (("tasks", args.tasks), ("candidates", args.candidates))}
        report = evaluate_candidates(read_jsonl(args.tasks), read_jsonl(args.candidates))
        if hashes != {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in (("tasks", args.tasks), ("candidates", args.candidates))}:
            raise ValueError("input changed during evaluation")
        args.output.mkdir(parents=True, exist_ok=False)
        write_jsonl(args.output / "results.jsonl", report.pop("results"))
        report["input_sha256"] = hashes
        write_json(args.output / "summary.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0  # Valid evaluation may contain task failures; the metrics retain them.
    except Exception as exc:
        print(f"evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
