# Project Myrmidon — DAGnode

**Decentralized Stigmergic Multi-Agent System**

A multi-agent framework where autonomous AI agents coordinate exclusively by reading and writing Markdown files to a shared directory. No central orchestrator — coordination emerges from *stigmergy*, the same indirect communication used by ant colonies.

## How It Works

1. **Foundress** decomposes a macro-goal into 3–5 dependency-linked sub-tasks via LLM
2. Sub-tasks are written as Markdown files with YAML frontmatter to `workspace/tasks/`
3. **Workers** scan the directory, claim tasks matching their capabilities, and execute them
4. Upstream outputs are injected into downstream LLM prompts automatically
5. The DAG resolves itself — no scheduler needed

## Architecture

| Component | File | Role |
|-----------|------|------|
| Data Model | `models.py` | `TaskArtifact` dataclass + `TaskStatus` enum |
| I/O Layer | `medium.py` | Atomic file read/write/claim with two-tier locking |
| Foundress | `foundress.py` | Bootstrap agent — decomposes goals into task DAGs |
| Worker | `worker.py` | Autonomous agent: Sensing → Recruitment → Metabolism → Secretion |
| Colony Runner | `run_colony.py` | Integration harness with 3 threaded workers |

## Quick Start

```bash
pip install -r requirements.txt

# Offline demo (no API key needed)
python run_colony.py --mock

# Live execution
export OPENAI_API_KEY=sk-...
python run_colony.py "Build a REST API for user authentication"
```

## Key Concepts

- **Stigmergy**: Agents never communicate directly — the filesystem is the message channel
- **Enzyme matching**: Tasks declare a `required_enzyme`; workers declare `capabilities`
- **Two-tier locking**: `threading.Lock` (in-process) + `filelock.FileLock` (cross-process)
- **Atomic writes**: temp-file + `os.replace` prevents partial reads
- **TOCTOU-safe claims**: read-check-write inside a single lock hold

## Tests

```bash
python test_medium.py     # 5 tests — I/O layer
python test_foundress.py  # 6 tests — task decomposition
python test_worker.py     # 12 tests — full worker lifecycle
```

23/23 tests passing.

## License

MIT
