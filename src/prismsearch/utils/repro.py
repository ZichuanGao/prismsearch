"""Deterministic seeding, run manifests, path resolution, and resumable JSONL I/O."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import re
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


_CREDENTIAL_FIELDS = (
    "apikey",
    "accesskey",
    "privatekey",
    "secretkey",
    "secret",
    "password",
    "passwd",
    "token",
    "authorization",
    "bearer",
    "cookie",
    "credential",
    "credentials",
    "headers",
    "auth",
)


def _manifest_value(value: Any) -> Any:
    if isinstance(value, dict):
        return manifest_fields(value)
    if isinstance(value, (list, tuple)):
        return [_manifest_value(item) for item in value]
    # URLs can carry credentials in userinfo, path, query or fragment.
    if isinstance(value, str) and ("://" in value or value.startswith("//")):
        return _identity_digest(value)
    return value


def _identity_digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def manifest_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """Project configuration and resume identity through the same non-mutating filter."""
    safe: dict[str, Any] = {}
    for key, value in fields.items():
        normalized = re.sub("[^a-z0-9]", "", str(key).lower())
        if normalized.endswith(_CREDENTIAL_FIELDS):
            continue
        clean = _manifest_value(value)
        # Arbitrary policy state (including closures) has no public configuration schema.
        # Keep a single deterministic identity for comparisons, including legacy manifests.
        if key == "attrs" and isinstance(clean, dict):
            if not clean:
                continue
            clean = _identity_digest(clean)
        safe[key] = clean
    return safe


def write_run_manifest(
    output_dir: str | Path,
    config_dict: dict[str, Any],
    seed: int,
    *,
    fingerprint: dict[str, Any] | None = None,
) -> Path:
    """Write run metadata (commit, hardware, seed, config, fingerprint) to output_dir/run_manifest.json."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    gpu_name = "none"
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    manifest: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "seed": seed,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "gpu": gpu_name,
        "config": manifest_fields(config_dict),
    }
    if fingerprint is not None:
        manifest["fingerprint"] = manifest_fields(fingerprint)
    manifest_file = out_path / "run_manifest.json"
    manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_file


def verify_or_write_run_manifest(
    output_dir: str | Path,
    config_dict: dict[str, Any],
    seed: int,
    *,
    fingerprint: dict[str, Any] | None = None,
    checkpoint_files: tuple[str, ...] = (),
    overwrite: bool = False,
) -> Path:
    """Verify existing checkpoint compatibility against run_manifest.json before resuming."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest_file = out_path / "run_manifest.json"
    safe_fp = manifest_fields(fingerprint if fingerprint is not None else config_dict)
    eff_fp = json.loads(json.dumps(safe_fp))

    existing_ckpts = [out_path / name for name in checkpoint_files if (out_path / name).exists()]
    if overwrite:
        for p in existing_ckpts:
            p.unlink(missing_ok=True)
    elif existing_ckpts:
        if not manifest_file.exists():
            names = ", ".join(p.name for p in existing_ckpts)
            raise ValueError(
                f"Output directory '{out_path}' already contains checkpoint(s) ({names}) without "
                "run_manifest.json. Use a separate output directory or pass overwrite=True."
            )
        try:
            prev = json.loads(manifest_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupted run_manifest.json in '{out_path}'; refusing to resume.") from exc
        prev_fp = prev.get("fingerprint", prev.get("config"))
        if not isinstance(prev_fp, dict) or manifest_fields(prev_fp) != eff_fp:
            raise ValueError(
                f"Output directory '{out_path}' contains checkpoints from an incompatible run "
                "(mode, policy/model, dataset, or engine settings differ). "
                "Use a separate output directory or pass overwrite=True."
            )

    return write_run_manifest(out_path, config_dict, seed, fingerprint=eff_fp)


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
