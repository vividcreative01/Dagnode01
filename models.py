"""
models.py — Core data structures for the decentralized agent task system.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class TaskStatus(str, Enum):
    UNCLAIMED = "unclaimed"
    ACTIVE = "active"
    COMPLETED = "completed"
    ALARM = "alarm"


@dataclass
class TaskArtifact:
    task_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: TaskStatus = TaskStatus.UNCLAIMED
    required_enzyme: str = ""
    agent_id: Optional[str] = None
    upstream_dependencies: List[str] = field(default_factory=list)
    body: str = ""
