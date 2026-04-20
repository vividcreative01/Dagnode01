"""
medium.py — File-system I/O layer for the decentralized agent protocol.

Concurrency: two-tier locking (threading.Lock + filelock.FileLock).
Writes use atomic temp-file + os.replace.
Bootstraps workspace/tasks/ on import.
"""
from __future__ import annotations

import os
import pathlib
import threading
import uuid as _uuid
from typing import Dict, List, Union

import yaml
from filelock import FileLock

from models import TaskArtifact, TaskStatus

__all__ = [
    "WORKSPACE_DIR", "LOCK_TIMEOUT",
    "read_artifact", "write_artifact", "claim_artifact",
]

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
WORKSPACE_DIR = _PROJECT_ROOT / "workspace" / "tasks"
LOCK_TIMEOUT: float = 5.0
_FRONTMATTER_FENCE = "---"

WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

_thread_locks: Dict[str, threading.Lock] = {}
_registry_mu = threading.Lock()


def _get_thread_lock(filepath: pathlib.Path) -> threading.Lock:
    key = str(filepath.resolve())
    with _registry_mu:
        if key not in _thread_locks:
            _thread_locks[key] = threading.Lock()
        return _thread_locks[key]


def _lock_path(filepath: pathlib.Path) -> pathlib.Path:
    return filepath.with_suffix(filepath.suffix + ".lock")


def _serialize_frontmatter(artifact: TaskArtifact) -> str:
    meta: dict = {
        "task_id": artifact.task_id,
        "status": artifact.status.value,
        "required_enzyme": artifact.required_enzyme,
        "agent_id": artifact.agent_id,
        "upstream_dependencies": artifact.upstream_dependencies or [],
    }
    front = yaml.dump(meta, default_flow_style=False, sort_keys=False).rstrip()
    body = artifact.body.strip()
    parts = [_FRONTMATTER_FENCE, front, _FRONTMATTER_FENCE]
    if body:
        parts.append("")
        parts.append(body)
    parts.append("")
    return "\n".join(parts)


def _parse_frontmatter(text: str) -> TaskArtifact:
    stripped = text.strip()
    if not stripped.startswith(_FRONTMATTER_FENCE):
        raise ValueError("File does not start with a YAML frontmatter fence ('---').")
    second_fence = stripped.index(_FRONTMATTER_FENCE, len(_FRONTMATTER_FENCE))
    yaml_block = stripped[len(_FRONTMATTER_FENCE):second_fence].strip()
    body = stripped[second_fence + len(_FRONTMATTER_FENCE):].strip()
    meta: dict = yaml.safe_load(yaml_block)
    if not isinstance(meta, dict):
        raise ValueError(f"Expected YAML mapping, got {type(meta).__name__}.")
    raw_deps = meta.get("upstream_dependencies") or []
    deps = [str(d) for d in raw_deps] if isinstance(raw_deps, list) else []
    return TaskArtifact(
        task_id=str(meta["task_id"]),
        status=TaskStatus(meta["status"]),
        required_enzyme=str(meta.get("required_enzyme", "")),
        agent_id=meta.get("agent_id"),
        upstream_dependencies=deps,
        body=body,
    )


def _atomic_write(filepath: pathlib.Path, content: str) -> None:
    """Write content via temp file + os.replace inside an already-held lock."""
    tmp = filepath.parent / f".{filepath.stem}.{_uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, filepath)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def read_artifact(filepath: Union[str, pathlib.Path]) -> TaskArtifact:
    filepath = pathlib.Path(filepath)
    tlock = _get_thread_lock(filepath)
    flock = FileLock(_lock_path(filepath), timeout=LOCK_TIMEOUT)
    with tlock, flock:
        text = filepath.read_text(encoding="utf-8")
    return _parse_frontmatter(text)


def write_artifact(filepath: Union[str, pathlib.Path], artifact: TaskArtifact) -> None:
    filepath = pathlib.Path(filepath)
    tlock = _get_thread_lock(filepath)
    flock = FileLock(_lock_path(filepath), timeout=LOCK_TIMEOUT)
    content = _serialize_frontmatter(artifact)
    with tlock, flock:
        _atomic_write(filepath, content)


def claim_artifact(
    filepath: Union[str, pathlib.Path],
    agent_id: str,
    expected_status: TaskStatus = TaskStatus.UNCLAIMED,
):
    filepath = pathlib.Path(filepath)
    tlock = _get_thread_lock(filepath)
    flock = FileLock(_lock_path(filepath), timeout=LOCK_TIMEOUT)
    with tlock, flock:
        text = filepath.read_text(encoding="utf-8")
        artifact = _parse_frontmatter(text)
        if artifact.status != expected_status:
            return None
        artifact.status = TaskStatus.ACTIVE
        artifact.agent_id = agent_id
        _atomic_write(filepath, _serialize_frontmatter(artifact))
    return artifact
