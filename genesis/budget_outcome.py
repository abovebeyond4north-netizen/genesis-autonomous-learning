"""Development-only analysis and optional retention of budget pilot outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from . import checkpoint
from .autodev import _read_plan, _canonical, _digest


def _measure(path: Path, config: dict) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a completed checkpoint file")
    with path.open("rb") as f:
        raw = f.read(checkpoint.MAX_BYTES + 1)
    if len(raw) > checkpoint.MAX_BYTES:
        raise ValueError("Checkpoint exceeds byte limit")
    payload = checkpoint._decode_envelope(raw)["payload"]
    expected = {key: config[key] for key in ("seed", "budget", "use_macros")}
    if (not isinstance(payload, dict)
            or set(payload) != {"version", "identity", "config", "rng", "events"}
            or type(payload["version"]) is not int or payload["version"] != 1
            or payload["identity"] != checkpoint._identity()
            or _canonical(payload["config"]) != _canonical(expected)
            or not isinstance(payload["events"], list)
            or len(payload["events"]) != config["episodes"]):
        raise ValueError("Checkpoint configuration or completion mismatch")
    depths = [{"depth": d, "attempts": 0, "validation_passes": 0} for d in range(1, 5)]
    passes = evaluations = 0
    for i, event in enumerate(payload["events"]):
        if not isinstance(event, dict):
            raise ValueError("Invalid development event")
        index, depth = event.get("episode"), event.get("depth")
        success, used = event.get("solved_validation"), event.get("evaluations")
        if (type(index) is not int or index != i
                or type(depth) is not int or not 1 <= depth <= 4
                or type(success) is not bool
                or type(used) is not int or not 1 <= used <= config["budget"]):
            raise ValueError("Invalid development event")
        passes += int(success)
        evaluations += used
        depths[depth - 1]["attempts"] += 1
        depths[depth - 1]["validation_passes"] += int(success)
    return {"checkpoint_sha256": hashlib.sha256(raw).hexdigest(),
            "validation_passes": passes, "candidate_evaluations": evaluations,
            "depth_statistics": depths}


def analyze(plan: Path, workdir: Path) -> dict:
    tasks, plan_sha = _read_plan(Path(plan))
    by_id = {task["id"]: task for task in tasks}
    if set(by_id) != {"budget-control", "budget-increase"}:
        raise ValueError("Expected exactly the two budget pilot tasks")
    if any(t["depends_on"] or t["blocked_reason"] is not None or t["max_attempts"] != 1 for t in tasks):
        raise ValueError("Invalid pilot task contract")
    low, high = (by_id[name]["config"] for name in ("budget-control", "budget-increase"))
    if (any(low[k] != high[k] for k in ("episodes", "seed", "use_macros"))
            or low["budget"] >= high["budget"]):
        raise ValueError("Invalid same-seed budget comparison")
    workdir = Path(workdir)
    if workdir.is_symlink() or not workdir.is_dir():
        raise ValueError("Expected a real checkpoint directory")
    a, b = (_measure(workdir / (name + ".json"), by_id[name]["config"])
            for name in ("budget-control", "budget-increase"))
    dp = b["validation_passes"] - a["validation_passes"]
    de = b["candidate_evaluations"] - a["candidate_evaluations"]
    if dp >= 0 and de <= 0 and (dp or de):
        comparison = "higher_budget_observed_dominance"
    elif dp <= 0 and de >= 0 and (dp or de):
        comparison = "control_observed_dominance"
    elif not dp and not de:
        comparison = "observed_tie"
    else:
        comparison = "observed_tradeoff"
    report = {
        "schema": "genesis-budget-outcome-v1", "plan_sha256": plan_sha,
        "control_config": low, "higher_budget_config": high,
        "control": a, "higher_budget": b,
        "delta_validation_passes": dp, "delta_candidate_evaluations": de,
        "same_depth_counts": [x["attempts"] for x in a["depth_statistics"]] ==
                             [x["attempts"] for x in b["depth_statistics"]],
        "comparison": comparison,
        "scope": ("Development observations only; adaptive task sequences may diverge. "
                  "Checkpoint checksums and executor identity do not authenticate outcomes. "
                  "No independent evaluation, causal inference, or promotion."),
    }
    return {"report": report, "sha256": _digest(report)}


def retain(receipt: dict, directory: Path) -> Path:
    """Atomically create an immutable-by-convention, content-addressed local receipt."""
    if set(receipt) != {"report", "sha256"} or _digest(receipt["report"]) != receipt["sha256"]:
        raise ValueError("Receipt digest mismatch")
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Expected an existing receipt directory")
    target = directory / (receipt["sha256"] + ".json")
    data = (_canonical(receipt) + "\n").encode("utf-8")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".outcome-", delete=False) as f:
            temporary = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError:
            if target.is_symlink() or not target.is_file():
                raise ValueError("Invalid existing receipt")
            with target.open("rb") as f:
                if f.read(len(data) + 1) != data:
                    raise ValueError("Existing receipt content mismatch")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--workdir", type=Path, required=True)
    p.add_argument("--retain", type=Path)
    args = p.parse_args()
    receipt = analyze(args.plan, args.workdir)
    if args.retain is not None:
        retain(receipt, args.retain)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
