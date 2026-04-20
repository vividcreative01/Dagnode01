#!/usr/bin/env python3
"""
run_colony.py — Run Foundress + 3 Workers to test stigmergic flow.

Supports both multiprocessing (production) and threading (sandbox/test).
Use --mock for offline testing without API keys.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(threadName)-14s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("colony")


def _mock_completion(*a, **kw):
    msgs = kw.get("messages", [])
    sys_msg = msgs[0].get("content", "") if msgs else ""
    r = MagicMock()
    r.choices = [MagicMock()]
    if "Foundress" in sys_msg:
        tasks = [
            {"name": "research_topic", "required_enzyme": "researcher",
             "depends_on": [], "description": "Research the topic thoroughly."},
            {"name": "write_code", "required_enzyme": "coder",
             "depends_on": [0], "description": "Write implementation based on research."},
            {"name": "write_tests", "required_enzyme": "coder",
             "depends_on": [1], "description": "Write tests for the implementation."},
            {"name": "review_all", "required_enzyme": "reviewer",
             "depends_on": [1, 2], "description": "Review code and tests."},
        ]
        r.choices[0].message.content = json.dumps(tasks)
    else:
        user_msg = msgs[-1]["content"] if msgs else ""
        if "research" in user_msg.lower():
            r.choices[0].message.content = "Research: The HN API is at firebase. Top stories returns IDs."
        elif "test" in user_msg.lower():
            r.choices[0].message.content = "```python\ndef test_scraper():\n    assert True\n```"
        elif "review" in user_msg.lower():
            r.choices[0].message.content = "Review: LGTM. All tests pass."
        else:
            r.choices[0].message.content = "```python\ndef scrape(): return []\n```"
    return r


def run_colony(goal, model, use_mock):
    import foundress
    import worker
    from medium import WORKSPACE_DIR, read_artifact
    from models import TaskStatus

    if use_mock:
        foundress.completion = _mock_completion
        worker.completion = _mock_completion

    # Phase 1: Foundress
    log.info("Phase 1: Foundress decomposing goal")
    paths = foundress.spawn_tasks(goal, model=model, clean=True)
    log.info("Foundress wrote %d tasks", len(paths))

    # Phase 2: 3 worker threads
    log.info("Phase 2: Spawning 3 workers")
    configs = [
        ("worker-alpha", ["researcher", "coder", "writer"], 5),
        ("worker-beta", ["coder", "reviewer"], 5),
        ("worker-gamma", ["researcher", "reviewer", "coder", "writer"], 5),
    ]

    threads = []
    workers = []
    for wid, caps, mc in configs:
        w = worker.Worker(
            agent_id=wid, capabilities=caps,
            poll_interval=0.5, model=model, max_claims=mc,
        )
        workers.append(w)
        t = threading.Thread(target=w.run, name=wid)
        threads.append(t)
        t.start()

    # Wait with global timeout
    deadline = time.time() + 300
    while time.time() < deadline:
        if not any(t.is_alive() for t in threads):
            break
        # Check if all tasks done — early exit
        try:
            all_done = all(
                read_artifact(f).status == TaskStatus.COMPLETED
                for f in WORKSPACE_DIR.glob("*.md")
            )
            if all_done:
                for w in workers:
                    w.stop()
                break
        except Exception:
            pass
        time.sleep(0.5)

    for t in threads:
        t.join(timeout=2)

    # Phase 3: Report
    print("\n" + "=" * 60)
    print("COLONY FINAL STATE")
    print("=" * 60)
    all_ok = True
    for f in sorted(WORKSPACE_DIR.glob("*.md")):
        try:
            a = read_artifact(f)
            has_out = "## Output" in a.body
            print(f"  {f.name:<30s} status={a.status.value:<10s} "
                  f"agent={a.agent_id or 'none':<14s} "
                  f"deps={len(a.upstream_dependencies)} output={'yes' if has_out else 'no'}")
            if a.status != TaskStatus.COMPLETED:
                all_ok = False
        except Exception as e:
            print(f"  {f.name:<30s} ERROR: {e}")
            all_ok = False
    print("=" * 60)

    if all_ok:
        print("\nCOLONY SUCCESS — all tasks completed via stigmergic coordination!")
    else:
        print("\nCOLONY INCOMPLETE — some tasks did not finish.")
    return 0 if all_ok else 1


def main():
    p = argparse.ArgumentParser(description="Run a full agent colony.")
    p.add_argument("goal", nargs="?", default="Write a Python script to scrape Hacker News")
    p.add_argument("--model", default="gpt-4o")
    p.add_argument("--mock", action="store_true", help="Use mock LLM.")
    args = p.parse_args()
    print(f'Goal: "{args.goal}"')
    print(f"Mock: {args.mock}, Model: {args.model}\n")
    return run_colony(args.goal, args.model, args.mock)


if __name__ == "__main__":
    sys.exit(main())
