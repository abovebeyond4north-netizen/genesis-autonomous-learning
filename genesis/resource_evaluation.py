"""Frozen, offline comparison of bounded resource-discovery strategies."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile

from .resource_discovery import Discovery, digest


PROTOCOL_SHA256 = "d4c2e9276f18cf6dc6cda7c3431b3995e6664b636e8528de529f21460226a9b2"
EVALUATION_READ_BUDGET = 3
ACQUISITION_READ_BUDGET = 5
GAP = "calibration"

# Frozen before first execution in PR #16 comment 7435097183.  These are
# development-only fixtures, not protected data or observations from a corpus.
FAMILIES = {
    "noise_before_evidence": {
        "sources": {
            "a-index": ({}, ["b-noise", "c-noise", "x-guide", "y-check", "unknown"]),
            "b-noise": ({}, []),
            "c-noise": ({}, []),
            "x-guide": ({GAP: 42}, []),
            "y-check": ({GAP: 42}, []),
        },
        "origins": {"a-index": "index", "b-noise": "noise-b", "c-noise": "noise-c",
                    "x-guide": "manual", "y-check": "lab"},
        "expected_value": 42,
    },
    "mirror_origins": {
        "sources": {
            "a-index": ({}, ["x-guide", "y-check"]),
            "x-guide": ({GAP: 42}, []),
            "y-check": ({GAP: 42}, []),
        },
        "origins": {"a-index": "index", "x-guide": "mirror", "y-check": "mirror"},
        "expected_value": None,
    },
    "conflicting_values": {
        "sources": {
            "a-index": ({}, ["x-guide", "y-check"]),
            "x-guide": ({GAP: 42}, []),
            "y-check": ({GAP: 43}, []),
        },
        "origins": {"a-index": "index", "x-guide": "manual", "y-check": "lab"},
        "expected_value": None,
    },
    "unknown_link": {
        "sources": {
            "a-index": ({}, ["unknown", "x-guide", "y-check"]),
            "x-guide": ({GAP: 42}, []),
            "y-check": ({GAP: 42}, []),
        },
        "origins": {"a-index": "index", "x-guide": "manual", "y-check": "lab"},
        "expected_value": 42,
    },
    "changed_source": {
        "sources": {
            "a-index": ({}, ["x-guide", "y-check"]),
            "x-guide": ({GAP: 42}, []),
            "y-check": ({GAP: 42}, []),
        },
        "origins": {"a-index": "index", "x-guide": "manual", "y-check": "lab"},
        "expected_value": None,
        "change_before_evaluation": "x-guide",
    },
    "bounded_cycle": {
        "sources": {
            "a-index": ({}, ["b-step"]),
            "b-step": ({}, ["a-index", "c-step"]),
            "c-step": ({}, ["x-guide", "y-check"]),
            "x-guide": ({GAP: 42}, []),
            "y-check": ({GAP: 42}, []),
        },
        "origins": {"a-index": "index", "b-step": "step-b", "c-step": "step-c",
                    "x-guide": "manual", "y-check": "lab"},
        "expected_value": None,
    },
}


def _write_family(root: Path, family: dict) -> Path:
    entries = {}
    for name, (observations, links) in family["sources"].items():
        record = {"observations": observations, "links": links}
        (root / f"{name}.json").write_text(json.dumps(record, sort_keys=True))
        entries[name] = {"file": f"{name}.json", "origin": family["origins"][name],
                         "sha256": digest(record)}
    registry = root / "registry.json"
    registry.write_text(json.dumps({"seeds": ["a-index"], "sources": entries}, sort_keys=True))
    return registry


def _run(registry: Path, ledger: Path, *, follow_links: bool, budget: int) -> dict:
    engine = Discovery(registry, ledger)
    try:
        return engine.run(GAP, budget=budget, follow_links=follow_links)
    finally:
        engine.close()


def _score(receipt: dict, expected_value) -> dict:
    resolved = receipt["status"] == "corroborated"
    return {
        "status": receipt["status"],
        "value": receipt["value"],
        "resolution": resolved and receipt["value"] == expected_value,
        "abstention": not resolved,
        "false_corroboration": resolved and receipt["value"] != expected_value,
        "evaluation_reads": len(receipt["reads"]),
        "blocked_links": receipt["blocked_links"],
        "frontier_remaining": receipt["frontier_remaining"],
    }


def evaluate() -> dict:
    cases = []
    for family_name, family in FAMILIES.items():
        for arm in ("seed_only", "stateless_linked", "persisted_experience"):
            with tempfile.TemporaryDirectory(prefix="genesis-graph-eval-") as directory:
                root = Path(directory)
                registry = _write_family(root, family)
                ledger = root / "experience.sqlite"
                setup_reads = 0
                if arm == "persisted_experience":
                    setup = _run(registry, ledger, follow_links=True,
                                 budget=ACQUISITION_READ_BUDGET)
                    setup_reads = len(setup["reads"])
                if changed := family.get("change_before_evaluation"):
                    record = json.loads((root / f"{changed}.json").read_text())
                    record["observations"]["changed"] = True
                    (root / f"{changed}.json").write_text(json.dumps(record, sort_keys=True))
                receipt = _run(registry, ledger, follow_links=arm != "seed_only",
                               budget=EVALUATION_READ_BUDGET)
                cases.append({"family": family_name, "arm": arm, "setup_reads": setup_reads,
                              **_score(receipt, family["expected_value"])})

    arms = {}
    for arm in ("seed_only", "stateless_linked", "persisted_experience"):
        selected = [case for case in cases if case["arm"] == arm]
        arms[arm] = {
            "families": len(selected),
            "resolutions": sum(case["resolution"] for case in selected),
            "abstentions": sum(case["abstention"] for case in selected),
            "false_corroborations": sum(case["false_corroboration"] for case in selected),
            "evaluation_reads": sum(case["evaluation_reads"] for case in selected),
            "setup_reads": sum(case["setup_reads"] for case in selected),
        }
    evaluator_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return {
        "protocol_sha256": PROTOCOL_SHA256,
        "evaluator_sha256": evaluator_sha256,
        "graph_spec_sha256": digest(FAMILIES),
        "evaluation_read_budget_per_family": EVALUATION_READ_BUDGET,
        "acquisition_read_budget_per_family": ACQUISITION_READ_BUDGET,
        "attempts_per_family_arm": 1,
        "arms": arms,
        "cases": cases,
        "scope": ("Development-only synthetic graphs. Persisted experience is same-catalog, "
                  "same-gap ordering experience; no cross-catalog or public-corpus transfer claim."),
    }


def main() -> None:
    print(json.dumps(evaluate(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
