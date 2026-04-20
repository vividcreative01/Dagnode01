#!/usr/bin/env python3
"""test_worker.py — Tests for Worker (dependency-aware version)."""
from __future__ import annotations

import logging
import pathlib
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from unittest.mock import patch, MagicMock

from medium import WORKSPACE_DIR, read_artifact, write_artifact
from models import TaskArtifact, TaskStatus
from worker import Worker, _extract_output_section

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")

_seq = 0

def _make_task(enzyme, name=None, body="", deps=None):
    global _seq; _seq += 1
    fname = name or f"test_{_seq:03d}_{enzyme}.md"
    path = WORKSPACE_DIR / fname
    art = TaskArtifact(
        status=TaskStatus.UNCLAIMED, required_enzyme=enzyme,
        body=body or f"Task for {enzyme}",
        upstream_dependencies=deps or [],
    )
    write_artifact(path, art)
    return path, art.task_id

def _noop(art, fp): pass

def _mock_resp(content):
    r = MagicMock(); r.choices = [MagicMock()]
    r.choices[0].message.content = content
    return r


# -- Core tests -----------------------------------------------------------

def test_capability_filtering():
    p1, _ = _make_task("coder"); p2, _ = _make_task("writer")
    w = Worker(agent_id="f-test", capabilities=["coder"])
    names = {m.name for m in w._scan()}
    assert p1.name in names; assert p2.name not in names
    print("[PASS] capability filtering")

def test_atomic_claim():
    p, _ = _make_task("coder", name="claim2.md")
    w = Worker(agent_id="c-1", capabilities=["coder"])
    r = w._try_claim(p)
    assert r and r.status == TaskStatus.ACTIVE and r.agent_id == "c-1"
    print("[PASS] atomic claim")

def test_claim_race():
    p, _ = _make_task("coder", name="race2.md")
    results = {}
    def go(wid):
        return wid, Worker(agent_id=wid, capabilities=["coder"])._try_claim(p)
    with ThreadPoolExecutor(2) as pool:
        for f in as_completed([pool.submit(go, f"r-{i}") for i in range(2)]):
            wid, art = f.result(); results[wid] = art
    assert sum(1 for a in results.values() if a is not None) == 1
    print("[PASS] claim race")

def test_custom_fn_completes():
    p, _ = _make_task("coder", name="exec2.md")
    w = Worker(agent_id="e-1", capabilities=["coder"], execute_fn=_noop)
    art = w._try_claim(p); w._execute(art, p)
    assert read_artifact(p).status == TaskStatus.COMPLETED
    print("[PASS] custom fn completes")

def test_failing_fn_alarms():
    p, _ = _make_task("coder", name="alarm2.md")
    def boom(a, f): raise RuntimeError("fail")
    w = Worker(agent_id="a-1", capabilities=["coder"], execute_fn=boom)
    art = w._try_claim(p); w._execute(art, p)
    d = read_artifact(p)
    assert d.status == TaskStatus.ALARM and "## Error" in d.body
    print("[PASS] failing fn alarms + error in body")

def test_loop_max_claims():
    _make_task("loop2", name="la2.md"); _make_task("loop2", name="lb2.md")
    w = Worker(agent_id="lp", capabilities=["loop2"], poll_interval=0.1, max_claims=2, execute_fn=_noop)
    t = threading.Thread(target=w.run); t.start(); t.join(10)
    assert not t.is_alive() and w._claims == 2
    print("[PASS] loop max_claims")


# -- Dependency tests ------------------------------------------------------

def test_dep_blocks_uncompleted():
    """Task with unfinished upstream dep should NOT appear in scan."""
    p1, id1 = _make_task("dep_a", name="dep_parent.md")
    p2, id2 = _make_task("dep_a", name="dep_child.md", deps=[id1])
    w = Worker(agent_id="dep-w", capabilities=["dep_a"])
    scan = {m.name for m in w._scan()}
    assert "dep_parent.md" in scan, "Parent should be scannable"
    assert "dep_child.md" not in scan, "Child should be blocked"
    print("[PASS] unfinished dep blocks child")

def test_dep_unblocks_after_completion():
    """Once upstream is completed, child becomes scannable."""
    p1, id1 = _make_task("dep_b", name="dep_b_parent.md")
    p2, id2 = _make_task("dep_b", name="dep_b_child.md", deps=[id1])
    # Complete the parent
    art = read_artifact(p1)
    art.status = TaskStatus.COMPLETED; art.agent_id = "x"
    art.body += "\n\n## Output\n\nParent result."
    write_artifact(p1, art)
    w = Worker(agent_id="dep-w2", capabilities=["dep_b"])
    scan = {m.name for m in w._scan()}
    assert "dep_b_child.md" in scan, "Child should now be scannable"
    print("[PASS] completed dep unblocks child")


# -- Metabolism with dependencies ------------------------------------------

@patch("worker.completion")
def test_upstream_context_injected(mock_llm):
    """LLM prompt includes upstream ## Output when deps are present."""
    mock_llm.return_value = _mock_resp("Child output here.")
    p1, id1 = _make_task("ctx_enz", name="ctx_parent.md", body="Parent instructions.")
    # Complete parent with output
    art = read_artifact(p1)
    art.status = TaskStatus.COMPLETED; art.agent_id = "done"
    art.body += "\n\n## Output\n\nUpstream data: 42."
    write_artifact(p1, art)
    # Create child that depends on parent
    p2, id2 = _make_task("ctx_enz", name="ctx_child.md", body="Use upstream data.", deps=[id1])
    w = Worker(agent_id="ctx-w", capabilities=["ctx_enz"])
    child_art = w._try_claim(p2)
    assert child_art is not None
    w._execute(child_art, p2)
    # Verify LLM was called with upstream context
    call_args = mock_llm.call_args
    user_msg = call_args.kwargs["messages"][1]["content"]
    assert "Upstream data: 42" in user_msg, f"Expected upstream context in prompt, got: {user_msg[:200]}"
    assert "previous steps" in user_msg
    print("[PASS] upstream context injected into LLM prompt")

@patch("worker.completion")
def test_no_context_when_no_deps(mock_llm):
    """Tasks with no deps should NOT have upstream context in prompt."""
    mock_llm.return_value = _mock_resp("Solo output.")
    p, _ = _make_task("solo_enz", name="solo.md", body="Do it alone.")
    w = Worker(agent_id="solo-w", capabilities=["solo_enz"])
    art = w._try_claim(p); w._execute(art, p)
    user_msg = mock_llm.call_args.kwargs["messages"][1]["content"]
    assert "previous steps" not in user_msg
    print("[PASS] no upstream context when no deps")

def test_extract_output_section():
    body = "# Task\n\n## Instructions\n\nDo it.\n\n## Output\n\nThe result is 42.\nMore lines."
    assert _extract_output_section(body) == "The result is 42.\nMore lines."
    assert _extract_output_section("No output here.") == ""
    print("[PASS] _extract_output_section")

@patch("worker.completion")
def test_full_dep_chain_loop(mock_llm):
    """E2E: parent completes, child unblocks and runs with context."""
    mock_llm.return_value = _mock_resp("Chain result.")
    p1, id1 = _make_task("chain_enz", name="chain_a.md", body="Step 1.")
    p2, id2 = _make_task("chain_enz", name="chain_b.md", body="Step 2.", deps=[id1])
    # Worker runs parent first (no deps), then child unblocks
    w = Worker(agent_id="chain-w", capabilities=["chain_enz"], poll_interval=0.1, max_claims=2)
    t = threading.Thread(target=w.run); t.start(); t.join(15)
    assert not t.is_alive() and w._claims == 2
    a = read_artifact(p1); b = read_artifact(p2)
    assert a.status == TaskStatus.COMPLETED
    assert b.status == TaskStatus.COMPLETED
    assert "## Output" in b.body
    print("[PASS] full dependency chain via run loop")


if __name__ == "__main__":
    test_capability_filtering()
    test_atomic_claim()
    test_claim_race()
    test_custom_fn_completes()
    test_failing_fn_alarms()
    test_loop_max_claims()
    test_dep_blocks_uncompleted()
    test_dep_unblocks_after_completion()
    test_upstream_context_injected()
    test_no_context_when_no_deps()
    test_extract_output_section()
    test_full_dep_chain_loop()
    print("\n=== ALL WORKER TESTS PASSED ===")
