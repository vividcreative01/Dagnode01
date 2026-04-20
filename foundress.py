#!/usr/bin/env python3
"""
foundress.py — Bootstrap agent for the decentralized multi-agent system.

Decomposes a macro-goal into 3-5 sequential sub-tasks with dependency
chains, writes them as TaskArtifacts to workspace/tasks/.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import textwrap
from typing import Any, Dict, List

from litellm import completion

from medium import WORKSPACE_DIR, write_artifact
from models import TaskArtifact, TaskStatus

DEFAULT_MODEL: str = os.environ.get("FOUNDRESS_MODEL", "gpt-4o")

SYSTEM_PROMPT: str = textwrap.dedent("""\
    You are the Foundress — a planning agent inside a decentralized
    multi-agent colony.  Decompose a macro-goal into 3-5 distinct,
    sequential sub-tasks that specialist agents can execute.

    Rules:
    - Each sub-task must be self-contained.
    - Order matters — later tasks may depend on earlier outputs.
    - Assign a short, filesystem-safe snake_case name.
    - Assign a "required_enzyme" capability tag.  Examples:
      "researcher", "coder", "writer", "reviewer", "data_analyst".
    - In "depends_on", list the 0-based indices of tasks that MUST
      complete before this task can start.  Task 0 has no dependencies.
      Use an empty list [] for independent tasks.
    - Write detailed instructions in "description".

    Respond with ONLY a JSON array.  No markdown fences, no commentary.

    Schema for each element:
    {
        "name": "<snake_case_name>",
        "required_enzyme": "<capability_tag>",
        "depends_on": [<int>, ...],
        "description": "<detailed instructions>"
    }
""")


def decompose_goal(macro_goal: str, *, model: str = DEFAULT_MODEL) -> List[Dict[str, Any]]:
    response = completion(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": macro_goal},
        ],
        temperature=0.4,
        max_tokens=2048,
    )
    raw: str = response.choices[0].message.content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        tasks: List[Dict[str, Any]] = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Foundress received non-JSON from the LLM.\n"
            f"--- raw response ---\n{raw}\n--- parse error ---\n{exc}"
        ) from exc
    if not isinstance(tasks, list) or not tasks:
        raise RuntimeError(f"Expected a non-empty JSON list, got: {type(tasks).__name__}")
    return tasks


def spawn_tasks(
    macro_goal: str,
    *,
    model: str = DEFAULT_MODEL,
    clean: bool = True,
) -> List[str]:
    """Decompose the goal and write task artifacts with dependency chains."""
    if clean:
        for old in WORKSPACE_DIR.glob("*.md"):
            try:
                old.unlink()
            except OSError:
                pass

    sub_tasks = decompose_goal(macro_goal, model=model)

    # First pass: create all artifacts to get their UUIDs
    artifacts: List[TaskArtifact] = []
    for seq, task_def in enumerate(sub_tasks, start=1):
        artifact = TaskArtifact(
            status=TaskStatus.UNCLAIMED,
            required_enzyme=task_def.get("required_enzyme", "generalist"),
            agent_id=None,
            body=_format_body(macro_goal, seq, len(sub_tasks), task_def.get("description", "")),
        )
        artifacts.append(artifact)

    # Second pass: wire up upstream_dependencies using the UUID map
    for i, task_def in enumerate(sub_tasks):
        dep_indices = task_def.get("depends_on") or []
        for idx in dep_indices:
            if 0 <= idx < len(artifacts) and idx != i:
                artifacts[i].upstream_dependencies.append(artifacts[idx].task_id)

    # Write all artifacts
    written_paths: List[str] = []
    for seq, (task_def, artifact) in enumerate(zip(sub_tasks, artifacts), start=1):
        name = task_def["name"]
        filename = f"{seq:02d}_{name}.md"
        filepath = WORKSPACE_DIR / filename
        write_artifact(filepath, artifact)
        written_paths.append(str(filepath))
        deps_str = ", ".join(artifact.upstream_dependencies[:3]) or "none"
        print(f"  [{seq}/{len(sub_tasks)}] {filename}  (enzyme: {artifact.required_enzyme}, deps: {deps_str})")

    return written_paths


def _format_body(macro_goal: str, seq: int, total: int, description: str) -> str:
    return textwrap.dedent(f"""\
        # Task {seq} of {total}

        **Macro-goal:** {macro_goal}

        ## Instructions

        {description}
    """).rstrip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Foundress — decompose a macro-goal into agent sub-tasks.")
    parser.add_argument("goal", nargs="?", help="The macro-goal string.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"litellm model (default: {DEFAULT_MODEL}).")
    parser.add_argument("--no-clean", action="store_true", help="Keep existing task files.")
    args = parser.parse_args()
    goal: str = args.goal or ""
    if not goal.strip():
        goal = input("Enter macro-goal: ").strip()
    if not goal:
        print("No goal provided. Exiting.", file=sys.stderr)
        sys.exit(1)
    print(f'\nFoundress decomposing: "{goal}"')
    print(f"Model: {args.model}\n")
    paths = spawn_tasks(goal, model=args.model, clean=not args.no_clean)
    print(f"\nDone — {len(paths)} task artifact(s) written to {WORKSPACE_DIR}/")


if __name__ == "__main__":
    main()
