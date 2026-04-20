#!/usr/bin/env python3
"""test_foundress.py — Tests for the Foundress (dependency-aware version)."""
from __future__ import annotations

import json
from unittest.mock import patch, MagicMock

from medium import WORKSPACE_DIR, read_artifact
from models import TaskStatus
from foundress import decompose_goal, spawn_tasks

MOCK_TASKS = [
    {"name": "research_hn_api", "required_enzyme": "researcher",
     "depends_on": [], "description": "Investigate the HN API."},
    {"name": "build_scraper", "required_enzyme": "coder",
     "depends_on": [0], "description": "Write a scraper using requests."},
    {"name": "format_output", "required_enzyme": "coder",
     "depends_on": [1], "description": "Add CLI output formatting."},
    {"name": "write_tests", "required_enzyme": "reviewer",
     "depends_on": [1, 2], "description": "Write unit tests."},
]


def _mock_completion(*a, **kw):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = json.dumps(MOCK_TASKS)
    return resp

def _mock_fenced(*a, **kw):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = "```json\n" + json.dumps(MOCK_TASKS, indent=2) + "\n```"
    return resp

def _mock_garbage(*a, **kw):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = "Sure! Here are some tasks..."
    return resp


@patch("foundress.completion", side_effect=_mock_completion)
def test_decompose(m):
    tasks = decompose_goal("Scrape HN")
    assert len(tasks) == 4
    assert tasks[1]["depends_on"] == [0]
    print("[PASS] decompose_goal parses JSON with depends_on")

@patch("foundress.completion", side_effect=_mock_fenced)
def test_strips_fences(m):
    tasks = decompose_goal("Scrape HN")
    assert len(tasks) == 4
    print("[PASS] strips markdown fences")

@patch("foundress.completion", side_effect=_mock_garbage)
def test_rejects_garbage(m):
    try:
        decompose_goal("Scrape HN")
        raise AssertionError("Expected RuntimeError")
    except RuntimeError as e:
        assert "non-JSON" in str(e)
        print("[PASS] rejects non-JSON")

@patch("foundress.completion", side_effect=_mock_completion)
def test_spawn_writes_with_deps(m):
    paths = spawn_tasks("Scrape HN", clean=True)
    assert len(paths) == 4

    a0 = read_artifact(paths[0])
    a1 = read_artifact(paths[1])
    a3 = read_artifact(paths[3])

    assert a0.upstream_dependencies == [], f"Task 1 should have no deps, got {a0.upstream_dependencies}"
    assert a0.task_id in a1.upstream_dependencies, "Task 2 should depend on Task 1"
    assert a1.task_id in a3.upstream_dependencies, "Task 4 should depend on Task 2"
    assert a0.status == TaskStatus.UNCLAIMED
    print("[PASS] spawn_tasks writes dependency chains correctly")

@patch("foundress.completion", side_effect=_mock_completion)
def test_clean_runs(m):
    paths = spawn_tasks("Scrape HN", clean=True)
    assert len(paths) == 4
    print("[PASS] clean=True runs OK")

@patch("foundress.completion", side_effect=_mock_completion)
def test_no_clean(m):
    from medium import write_artifact
    from models import TaskArtifact
    marker = WORKSPACE_DIR / "00_keep.md"
    write_artifact(marker, TaskArtifact(required_enzyme="marker"))
    spawn_tasks("Scrape HN", clean=False)
    assert marker.exists()
    print("[PASS] clean=False preserves files")


if __name__ == "__main__":
    test_decompose()
    test_strips_fences()
    test_rejects_garbage()
    test_spawn_writes_with_deps()
    test_clean_runs()
    test_no_clean()
    print("\n=== ALL FOUNDRESS TESTS PASSED ===")
