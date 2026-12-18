"""Bounded single-writer, episode-atomic resumable Genesis learning experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import stat
import sys
import tempfile

from .archive import BehaviorArchive
from .curriculum import Curriculum
from .program import Program
from .skills import SkillLibrary
from .synth import synthesize
from .tasks import make_task

MAX_EPISODES = 1000
MAX_BYTES = 2_000_000
MOTIFS = (("rotl", "xor1"), ("inc", "invert"))
FIELDS = {"episode", "depth", "solved_validation", "final_accuracy", "evaluations", "macro_uses", "program"}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate checkpoint key: {key}")
        result[key] = value
    return result


def _decode_envelope(data):
    envelope = json.loads(data, object_pairs_hook=_unique_object)
    if (not isinstance(envelope, dict)
            or set(envelope) != {"payload", "sha256"}
            or _digest(envelope["payload"]) != envelope["sha256"]):
        raise ValueError("Checkpoint checksum mismatch")
    return envelope


def _identity():
    root = Path(__file__).parent
    names = ("checkpoint.py", "archive.py", "curriculum.py", "program.py", "skills.py", "synth.py", "tasks.py")
    return {"python": list(sys.version_info[:3]), "implementation": sys.implementation.name,
            "sources": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}}


def _write(path, payload):
    data = _canonical({"payload": payload, "sha256": _digest(payload)}) + b"\n"
    if len(data) > MAX_BYTES:
        raise ValueError("Checkpoint exceeds size limit")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".genesis-", delete=False) as f:
            temporary = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a real checkpoint file")
    try:
        before = path.stat(follow_symlinks=False)
        with path.open("rb") as f:
            opened = os.fstat(f.fileno())
            if (not stat.S_ISREG(opened.st_mode)
                    or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino)):
                raise ValueError("Checkpoint file changed before read")
            data = f.read(MAX_BYTES + 1)
            after = path.stat(follow_symlinks=False)
            if (not stat.S_ISREG(after.st_mode)
                    or (after.st_dev, after.st_ino) != (opened.st_dev, opened.st_ino)):
                raise ValueError("Checkpoint file changed during read")
    except OSError as exc:
        raise ValueError("Expected a stable checkpoint file") from exc
    if len(data) > MAX_BYTES:
        raise ValueError("Checkpoint exceeds size limit")
    try:
        return _decode_envelope(data)["payload"]
    except (TypeError, KeyError, UnicodeError, RecursionError) as exc:
        raise ValueError("Malformed checkpoint") from exc


def _restore_event(event, i, budget, curriculum, library, archive, use_macros):
    if not isinstance(event, dict) or set(event) != FIELDS:
        raise ValueError("Invalid event fields")
    if type(event["episode"]) is not int or event["episode"] != i:
        raise ValueError("Invalid episode sequence")
    depth, success = event["depth"], event["solved_validation"]
    if type(depth) is not int or depth not in (1, 2, 3, 4) or type(success) is not bool:
        raise ValueError("Invalid event depth or validation flag")
    score, count, uses = event["final_accuracy"], event["evaluations"], event["macro_uses"]
    if type(score) not in (float, int) or not 0 <= score <= 1:
        raise ValueError("Invalid final accuracy")
    if type(count) is not int or not 1 <= count <= budget or type(uses) is not int or not 0 <= uses <= depth:
        raise ValueError("Invalid evaluation counts")
    ops = event["program"]
    if ops is None:
        if success or score != 0 or uses != 0:
            raise ValueError("Inconsistent empty program")
        program = None
    else:
        if not isinstance(ops, list) or not 1 <= len(ops) <= depth or any(type(op) is not str for op in ops):
            raise ValueError("Invalid program")
        program = Program(tuple(ops))
    curriculum.observe(depth, success)
    if success and program is not None:
        archive.insert(program, 1.0)
        if use_macros:
            library.add(program)


def run_checkpointed(checkpoint: Path, episodes: int, seed: int = 0, budget: int = 300,
                     *, resume: bool = False, use_macros: bool = True) -> dict:
    """Train to a TOTAL episode count; restore RNG and all learning state on resume.

    Only completed episodes are committed. Single local writer; checksum detects
    accidental corruption, not a malicious party who can rewrite the file.
    """
    if type(episodes) is not int or not 1 <= episodes <= MAX_EPISODES:
        raise ValueError("Episode target outside bounded range")
    if type(seed) is not int or not -(2**63) <= seed < 2**63 or type(budget) is not int or not 1 <= budget <= 10000:
        raise ValueError("Seed or budget outside bounded range")
    if type(use_macros) is not bool or type(resume) is not bool:
        raise ValueError("Expected boolean flags")
    path = Path(checkpoint)
    config = {"seed": seed, "budget": budget, "use_macros": use_macros}
    identity = _identity()
    rng = random.Random(seed)
    curriculum, library, archive = Curriculum(rng), SkillLibrary(), BehaviorArchive()
    events = []
    if resume:
        payload = _read(path)
        if not isinstance(payload, dict) or set(payload) != {"version", "identity", "config", "rng", "events"}:
            raise ValueError("Invalid checkpoint schema")
        if type(payload["version"]) is not int or payload["version"] != 1 or payload["identity"] != identity or payload["config"] != config:
            raise ValueError("Incompatible checkpoint identity or configuration")
        events = payload["events"]
        if not isinstance(events, list) or len(events) > episodes:
            raise ValueError("Invalid history or decreasing episode target")
        state = payload["rng"]
        if (not isinstance(state, list) or len(state) != 3 or state[0] != 3 or state[2] is not None
                or not isinstance(state[1], list) or len(state[1]) != 625
                or any(type(n) is not int or not 0 <= n < 2**32 for n in state[1][:-1])
                or type(state[1][-1]) is not int or not 0 <= state[1][-1] <= 624):
            raise ValueError("Invalid random state")
        rng.setstate((3, tuple(state[1]), None))
        for i, event in enumerate(events):
            _restore_event(event, i, budget, curriculum, library, archive, use_macros)
    elif path.exists() or path.is_symlink():
        raise FileExistsError("Checkpoint already exists; use explicit resume")

    def commit():
        _write(path, {"version": 1, "identity": identity, "config": config,
                      "rng": rng.getstate(), "events": events})

    if not resume:
        commit()
    for episode in range(len(events), episodes):
        depth = curriculum.pick()
        challenge, judge = make_task(rng, depth, episode, motifs=MOTIFS)
        result = synthesize(challenge, library.macros() if use_macros else (), budget)
        success = judge.validation_accuracy(result.program) == 1.0
        final = judge.final_accuracy(result.program)
        event = {"episode": episode, "depth": depth, "solved_validation": success,
                 "final_accuracy": final, "evaluations": result.evaluated, "macro_uses": result.macro_uses,
                 "program": list(result.program.ops) if result.program else None}
        _restore_event(event, episode, budget, curriculum, library, archive, use_macros)
        events.append(event)
        commit()
    validated = sum(e["solved_validation"] for e in events)
    final_pass = sum(e["final_accuracy"] == 1.0 for e in events)
    return {"episodes": episodes, "seed": seed, "budget_per_task": budget,
            "validation_pass": validated, "final_pass": final_pass,
            "validation_rate": round(validated / episodes, 4), "final_rate": round(final_pass / episodes, 4),
            "total_candidate_evaluations": sum(e["evaluations"] for e in events),
            "skills": len(library), "behavior_cells": len(archive), "curriculum": curriculum.stats()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--episodes", type=int, required=True, help="Total episodes, including completed history")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=int, default=300)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-macros", action="store_true")
    a = p.parse_args()
    print(json.dumps(run_checkpointed(a.checkpoint, a.episodes, a.seed, a.budget,
                                      resume=a.resume, use_macros=not a.no_macros), indent=2))


if __name__ == "__main__":
    main()
