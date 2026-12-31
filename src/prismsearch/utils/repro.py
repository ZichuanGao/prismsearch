"""Deterministic seeding, run manifests, path resolution, and resumable JSONL I/O."""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def get_project_root() -> Path:
    """Resolve repository root via PRISM_ROOT or package layout."""
    env_root = os.environ.get("PRISM_ROOT")
    if env_root:
        return Path(env_root).resolve()
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "pyproject.toml").exists() or (candidate / "configs").exists():
        return candidate
    return Path.cwd().resolve()


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch (when installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_git_commit(repo_dir: Path | None = None) -> str:
    """Return short HEAD hash or 'untracked' outside a git repository."""
    cwd = str(repo_dir or get_project_root())
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "untracked"


def write_run_manifest(output_dir: str | Path, config_dict: dict[str, Any], seed: int) -> Path:
    """Write run metadata (commit, hardware, seed, config) to output_dir/run_manifest.json."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    gpu_name = "none"
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "seed": seed,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "gpu": gpu_name,
        "config": config_dict,
    }
    manifest_file = out_path / "run_manifest.json"
    manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_file


def load_completed_qids(jsonl_path: str | Path) -> set[str]:
    """Collect already-finished question IDs from a resumable JSONL log."""
    path = Path(jsonl_path)
    completed: set[str] = set()
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                qid = rec.get("qid") or rec.get("id")
                if qid:
                    completed.add(str(qid))
            except json.JSONDecodeError:
                continue
    return completed


def append_jsonl_atomic(jsonl_path: str | Path, record: dict[str, Any]) -> None:
    """Append a single JSON record and flush immediately."""
    path = Path(jsonl_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()
