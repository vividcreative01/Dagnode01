"""
test_medium.py — Integration tests for the medium I/O layer.

Covers:
  1. Round-trip write → read fidelity
  2. Workspace directory auto-creation
  3. Concurrent lock contention (multi-threaded)
  4. Malformed file rejection
"""

from __future__ import annotations

import concurrent.futures
import pathlib
import threading

from models import TaskArtifact, TaskStatus
from medium import WORKSPACE_DIR, read_artifact, write_artifact


def test_round_trip(tmp_path: pathlib.Path | None = None):
    """Write an artifact, read it back, assert every field survives."""
    dest = (tmp_path or WORKSPACE_DIR) / "round_trip_test.md"

    original = TaskArtifact(
        task_id="deadbeef-1234-5678-abcd-000000000001",
        status=TaskStatus.ACTIVE,
        required_enzyme="summarizer",
        agent_id="agent-007",
        body="## Instructions\n\nSummarize the quarterly report.",
    )

    write_artifact(dest, original)
    loaded = read_artifact(dest)

    assert loaded.task_id == original.task_id, f"task_id mismatch: {loaded.task_id}"
    assert loaded.status == original.status, f"status mismatch: {loaded.status}"
    assert loaded.required_enzyme == original.required_enzyme
    assert loaded.agent_id == original.agent_id
    assert loaded.body == original.body.strip()
    print("[PASS] round-trip fidelity")


def test_null_agent_id():
    """Unclaimed tasks must survive a round-trip with agent_id=None."""
    dest = WORKSPACE_DIR / "null_agent_test.md"

    original = TaskArtifact(
        status=TaskStatus.UNCLAIMED,
        required_enzyme="code-reviewer",
        agent_id=None,
        body="",
    )

    write_artifact(dest, original)
    loaded = read_artifact(dest)

    assert loaded.agent_id is None, f"Expected None, got {loaded.agent_id!r}"
    assert loaded.status == TaskStatus.UNCLAIMED
    print("[PASS] null agent_id preserved")


def test_workspace_directory_exists():
    """Importing medium must create workspace/tasks/."""
    assert WORKSPACE_DIR.is_dir(), f"{WORKSPACE_DIR} was not created"
    print("[PASS] workspace/tasks/ exists")


def test_concurrent_writes():
    """Hammer a single file from 20 threads; the final state must be valid."""
    dest = WORKSPACE_DIR / "concurrent_test.md"
    errors: list[str] = []
    barrier = threading.Barrier(20)

    def worker(i: int):
        try:
            barrier.wait(timeout=5)
            art = TaskArtifact(
                task_id=f"concurrent-{i:04d}",
                status=TaskStatus.ACTIVE,
                required_enzyme="stress-test",
                agent_id=f"agent-{i}",
                body=f"Written by thread {i}",
            )
            write_artifact(dest, art)
        except Exception as exc:
            errors.append(f"Thread {i}: {exc}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
        futures = [pool.submit(worker, i) for i in range(20)]
        concurrent.futures.wait(futures)

    if errors:
        raise AssertionError("Concurrent write errors:\n" + "\n".join(errors))

    # Whatever the last writer was, the file must still be parseable.
    loaded = read_artifact(dest)
    assert loaded.status == TaskStatus.ACTIVE
    assert loaded.required_enzyme == "stress-test"
    print(f"[PASS] concurrent writes — final owner: {loaded.agent_id}")


def test_malformed_file_rejected(tmp_path: pathlib.Path | None = None):
    """A file without frontmatter fences must raise ValueError."""
    dest = (tmp_path or WORKSPACE_DIR) / "bad_file.md"
    dest.write_text("This file has no YAML frontmatter.\n", encoding="utf-8")

    try:
        read_artifact(dest)
        raise AssertionError("Expected ValueError for malformed file")
    except ValueError:
        print("[PASS] malformed file correctly rejected")


if __name__ == "__main__":
    test_workspace_directory_exists()
    test_round_trip()
    test_null_agent_id()
    test_concurrent_writes()
    test_malformed_file_rejected()
    print("\n=== ALL TESTS PASSED ===")
