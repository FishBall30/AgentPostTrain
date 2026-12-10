"""Validate Day 1 files and evidence templates; no model or algorithm evaluation."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    "README.md", ".gitignore", ".gitattributes", ".env.example", "LICENSE",
    "THIRD_PARTY_NOTICES.md", "configs/README.md", "requirements/README.md",
    "scripts/README.md", "tests/README.md", "data/README.md",
    "data/samples/README.md", "data/manifests/dataset.template.json",
    "docs/decisions.md", "docs/bad_cases.md", "docs/templates/daily.md",
    "docs/templates/experiment.md", "docs/templates/run.json",
    "docs/experiments/README.md", "reports/runs/README.md",
)


def main() -> int:
    errors: list[str] = []
    for name in REQUIRED:
        path = ROOT / name
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"Missing or empty required file: {name}")

    for name in ("docs/templates/run.json", "data/manifests/dataset.template.json"):
        try:
            document = json.loads((ROOT / name).read_text(encoding="utf-8"))
            if not isinstance(document, dict):
                errors.append(f"Expected JSON object: {name}")
                continue
            if document.get("is_template") is not True:
                errors.append(f"Expected explicit template marker: {name}")
            if name.endswith("run.json"):
                if document.get("status") != "not_run" or document.get("metrics") != {}:
                    errors.append("Run template must not contain completed status or measured metrics")
                for key in ("code_commit", "command", "data", "model", "environment", "exit_code"):
                    if key not in document:
                        errors.append(f"Run template missing field: {key}")
        except (OSError, ValueError) as exc:
            errors.append(f"Invalid template {name}: {exc}")

    link_count = 0
    for folder in ("docs", "data", "configs", "requirements", "scripts", "tests"):
        for path in (ROOT / folder).rglob("*.md"):
            link_count += check_links(path, errors)
    link_count += check_links(ROOT / "README.md", errors)

    ignored = [".env", ".env.production", "data/raw/probe.jsonl", "checkpoints/probe.safetensors"]
    public = [".env.example", "docs/templates/run.json", "data/manifests/split.json",
              "reports/runs/probe/stdout.txt", "reports/runs/probe/run.log",
              "reports/runs/probe/metrics.json", "data/samples/probe.jsonl"]
    try:
        result = subprocess.run(
            ["git", "check-ignore", "--no-index", "-z", "--stdin"], cwd=ROOT,
            input=("\0".join(ignored + public) + "\0").encode("utf-8"),
            capture_output=True, check=False, timeout=15,
        )
        if result.returncode not in (0, 1):
            errors.append("Cannot check ignore rules; run this inside an initialized Git repository")
        else:
            actual = set(result.stdout.decode("utf-8").split("\0"))
            errors.extend(f"Sensitive/large path not ignored: {p}" for p in ignored if p not in actual)
            errors.extend(f"Evidence/example unexpectedly ignored: {p}" for p in public if p in actual)
    except (OSError, subprocess.TimeoutExpired) as exc:
        errors.append(f"Git ignore check failed: {exc}")

    print(json.dumps({
        "check": "day1_scaffold", "status": "passed" if not errors else "failed",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0], "required_files_checked": len(REQUIRED),
        "local_links_checked": link_count, "ignore_cases_checked": len(ignored + public),
        "errors": errors,
        "limitations": ["No model, data download, training or algorithm evaluation was performed."]
    }, ensure_ascii=False, indent=2))
    return 1 if errors else 0


def check_links(path: Path, errors: list[str]) -> int:
    if not path.is_file():
        return 0
    count = 0
    for target in re.findall(r"\[[^\]]*\]\(([^\s)]+)\)", path.read_text(encoding="utf-8")):
        parts = urlsplit(target.strip("<>"))
        if parts.scheme or parts.netloc or not parts.path:
            continue
        count += 1
        if not (path.parent / unquote(parts.path)).exists():
            errors.append(f"Broken local link in {path.relative_to(ROOT)}: {target}")
    return count


if __name__ == "__main__":
    raise SystemExit(main())
