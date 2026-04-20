#!/usr/bin/env python3
"""
worker.py — Worker agent with dependency-aware sensing and LLM execution.

Lifecycle: Sensing -> Recruitment -> Metabolism -> Secretion.
Tasks are only claimable when all upstream_dependencies are completed.
Upstream ## Output sections are injected into the LLM context.
"""
from __future__ import annotations

import argparse
import logging
import os
import pathlib
import re
import textwrap
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from filelock import Timeout as LockTimeout
from litellm import completion

from medium import WORKSPACE_DIR, claim_artifact, read_artifact, write_artifact
from models import TaskArtifact, TaskStatus

log = logging.getLogger("worker")

DEFAULT_MODEL: str = os.environ.get("WORKER_MODEL", "gpt-4o")

WORKER_SYSTEM_PROMPT: str = textwrap.dedent("""\
    You are an autonomous worker agent inside a decentralized colony.
    You will receive a task with detailed instructions and possibly
    context from upstream tasks that have already been completed.
    Execute the task thoroughly and return ONLY the output.
""")

ExecuteFn = Callable[[TaskArtifact, pathlib.Path], None]


@dataclass
class Worker:
    agent_id: str = "worker-default"
    capabilities: List[str] = field(default_factory=lambda: ["generalist"])
    poll_interval: float = 2.0
    model: str = DEFAULT_MODEL
    execute_fn: Optional[ExecuteFn] = None
    max_claims: Optional[int] = None

    _claims: int = field(default=0, init=False, repr=False)
    _running: bool = field(default=False, init=False, repr=False)

    def run(self) -> None:
        self._running = True
        log.info("Worker %s online — capabilities: %s", self.agent_id, self.capabilities)
        while self._running:
            claimed = self._sense_and_claim()
            if claimed:
                filepath, artifact = claimed
                self._execute(artifact, filepath)
                self._claims += 1
                if self.max_claims is not None and self._claims >= self.max_claims:
                    log.info("Worker %s reached max_claims=%d", self.agent_id, self.max_claims)
                    break
            time.sleep(self.poll_interval)
        self._running = False
        log.info("Worker %s stopped after %d claim(s).", self.agent_id, self._claims)

    def stop(self) -> None:
        self._running = False

    # -- Sensing ----------------------------------------------------------

    def _sense_and_claim(self) -> Optional[tuple[pathlib.Path, TaskArtifact]]:
        candidates = self._scan()
        for filepath in candidates:
            artifact = self._try_claim(filepath)
            if artifact is not None:
                return filepath, artifact
        return None

    def _scan(self) -> List[pathlib.Path]:
        """Return paths of ready-to-claim tasks (unclaimed + deps met)."""
        # Build a task_id -> status index for dependency checks
        all_artifacts: Dict[str, TaskStatus] = {}
        unclaimed: List[tuple[pathlib.Path, TaskArtifact]] = []

        for md_file in sorted(WORKSPACE_DIR.glob("*.md")):
            try:
                art = read_artifact(md_file)
            except (ValueError, LockTimeout, OSError):
                continue
            all_artifacts[art.task_id] = art.status
            if art.status == TaskStatus.UNCLAIMED and art.required_enzyme in self.capabilities:
                unclaimed.append((md_file, art))

        # Filter: only tasks whose upstream deps are ALL completed
        ready: List[pathlib.Path] = []
        for md_file, art in unclaimed:
            if self._deps_satisfied(art, all_artifacts):
                ready.append(md_file)

        return ready

    @staticmethod
    def _deps_satisfied(art: TaskArtifact, index: Dict[str, TaskStatus]) -> bool:
        for dep_id in art.upstream_dependencies:
            if index.get(dep_id) != TaskStatus.COMPLETED:
                return False
        return True

    # -- Recruitment ------------------------------------------------------

    def _try_claim(self, filepath: pathlib.Path) -> Optional[TaskArtifact]:
        try:
            artifact = claim_artifact(filepath, self.agent_id)
        except LockTimeout:
            return None
        except (ValueError, OSError):
            return None
        if artifact is None:
            return None
        log.info("Worker %s CLAIMED %s", self.agent_id, filepath.name)
        return artifact

    # -- Execution (Metabolism + Secretion) --------------------------------

    def _execute(self, artifact: TaskArtifact, filepath: pathlib.Path) -> None:
        log.info("Worker %s executing %s", self.agent_id, filepath.name)
        try:
            handler = self.execute_fn or self._llm_execute
            handler(artifact, filepath)
            artifact.status = TaskStatus.COMPLETED
            write_artifact(filepath, artifact)
            log.info("Worker %s COMPLETED %s", self.agent_id, filepath.name)
        except Exception as exc:
            log.error("Worker %s FAILED %s: %s", self.agent_id, filepath.name, exc)
            tb = traceback.format_exc()
            artifact.body += f"\n\n## Error\n\n```\n{tb}```"
            artifact.status = TaskStatus.ALARM
            try:
                write_artifact(filepath, artifact)
            except OSError:
                pass

    def _llm_execute(self, artifact: TaskArtifact, filepath: pathlib.Path) -> None:
        upstream_context = self._gather_upstream_context(artifact)
        user_parts = []
        if upstream_context:
            user_parts.append("Here is the context from previous steps:\n\n" + upstream_context + "\n\n---\n\n")
        user_parts.append("Here is your task:\n\n" + artifact.body + "\n\nPlease execute this and provide the output.")
        messages = [
            {"role": "system", "content": WORKER_SYSTEM_PROMPT},
            {"role": "user", "content": "".join(user_parts)},
        ]
        for attempt in range(3):
            try:
                response = completion(
                    model=self.model,
                    messages=messages,
                    temperature=0.3,
                    max_tokens=4096,
                )
                break
            except RuntimeError as exc:
                if "cannot schedule new futures after shutdown" in str(exc) and attempt < 2:
                    log.warning("Worker %s retrying LLM call (attempt %d): %s", self.agent_id, attempt + 1, exc)
                    time.sleep(2 ** attempt)
                else:
                    raise
        result: str = response.choices[0].message.content.strip()
        artifact.body += f"\n\n## Output\n\n{result}"
        log.info("Worker %s got %d-char response for %s", self.agent_id, len(result), filepath.name)

    def _gather_upstream_context(self, artifact: TaskArtifact) -> str:
        """Read ## Output sections from all upstream dependency files."""
        if not artifact.upstream_dependencies:
            return ""
        sections: List[str] = []
        for md_file in sorted(WORKSPACE_DIR.glob("*.md")):
            try:
                upstream = read_artifact(md_file)
            except (ValueError, LockTimeout, OSError):
                continue
            if upstream.task_id in artifact.upstream_dependencies:
                output = _extract_output_section(upstream.body)
                if output:
                    sections.append(f"### Upstream ({md_file.stem})\n\n{output}")
        return "\n\n".join(sections)


def _extract_output_section(body: str) -> str:
    """Extract everything after '## Output' from a Markdown body."""
    match = re.search(r"## Output\s*\n(.*)", body, re.DOTALL)
    return match.group(1).strip() if match else ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Worker agent.")
    parser.add_argument("--id", default="worker-1")
    parser.add_argument("--capabilities", nargs="+", default=["generalist"])
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-claims", type=int, default=None)
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(name)-8s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S",
    )
    worker = Worker(
        agent_id=args.id, capabilities=args.capabilities,
        poll_interval=args.interval, model=args.model, max_claims=args.max_claims,
    )
    try:
        worker.run()
    except KeyboardInterrupt:
        worker.stop()


if __name__ == "__main__":
    main()
