"""Bounded, data-only resource discovery and experience for Genesis."""
import argparse
import hashlib
import hmac
import json
from pathlib import Path
import sqlite3

MAX_DOCUMENT = 65536
MAX_SOURCES = 256
MAX_LINKS = 32
EVIDENCE_POLICY_VERSION = 3


class SourcePinMismatch(ValueError):
    """A registered source differs from its pinned content."""



def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def read_json(path):
    with path.open("rb") as source:
        raw = source.read(MAX_DOCUMENT + 1)
    if len(raw) > MAX_DOCUMENT:
        raise ValueError("input exceeds byte limit")
    return json.loads(raw)


class Discovery:
    def __init__(self, registry, ledger):
        self.registry = registry.resolve(strict=True)
        self.config = read_json(self.registry)
        self.entries = self.config["sources"]
        self.seeds = tuple(self.config["seeds"])
        if not isinstance(self.entries, dict) or not 0 < len(self.entries) <= MAX_SOURCES:
            raise ValueError("invalid source registry")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or not set(self.seeds) <= self.entries.keys():
            raise ValueError("invalid seeds")
        for entry in self.entries.values():
            if not all(isinstance(entry.get(field), str) and entry[field]
                       for field in ("file", "origin", "sha256")):
                raise ValueError("invalid source entry")
            if (len(entry["sha256"]) != 64 or
                    any(character not in "0123456789abcdef"
                        for character in entry["sha256"])):
                raise ValueError("invalid source digest")
        self.catalog_id = digest(self.config)
        self.db = sqlite3.connect(ledger)
        with self.db:
            self.db.execute("""CREATE TABLE IF NOT EXISTS discovery_runs
                (run INTEGER PRIMARY KEY, catalog TEXT NOT NULL, gap TEXT NOT NULL,
                 receipt TEXT NOT NULL)""")

    def close(self):
        self.db.close()

    def _previous(self, gap, follow_links):
        cursor = self.db.execute("""SELECT receipt FROM discovery_runs WHERE catalog=?
            ORDER BY run DESC LIMIT 100""", (self.catalog_id,))
        counts = {}
        for (raw,) in cursor:
            receipt = json.loads(raw)
            if (receipt.get("policy_version") != EVIDENCE_POLICY_VERSION or
                    receipt.get("follow_links") is not follow_links or
                    receipt.get("gap") != gap or receipt.get("status") != "corroborated"):
                continue
            for item in receipt["reads"]:
                if item.get("corroborated"):
                    key = (item["source"], item["digest"])
                    counts[key] = counts.get(key, 0) + 1
        # These scores choose which source to try, never what counts as evidence.
        return {key[0] for key in counts}

    def _read(self, source):
        relative = Path(self.entries[source]["file"])
        root = self.registry.parent
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("source outside registry directory")
        file = (root / relative).resolve(strict=True)
        if not file.is_relative_to(root) or not file.is_file():
            raise ValueError("source outside registry directory or not a file")
        data = read_json(file)
        links, observations = data.get("links", []), data.get("observations", {})
        if (not isinstance(links, list) or len(links) > MAX_LINKS or
                any(not isinstance(link, str) for link in links) or
                not isinstance(observations, dict) or
                any(type(value) not in (str, int, bool) for value in observations.values())):
            raise ValueError("invalid source record")
        revision = digest(data)
        if not hmac.compare_digest(revision, self.entries[source]["sha256"]):
            raise SourcePinMismatch("source digest mismatch")
        return links, observations, revision

    def run(self, gap, budget=8, follow_links=True):
        if not isinstance(gap, str) or not 1 <= len(gap) <= 256:
            raise ValueError("invalid gap")
        if type(budget) is not int or not 1 <= budget <= 64:
            raise ValueError("budget must be between 1 and 64")
        if type(follow_links) is not bool:
            raise ValueError("follow_links must be a boolean")
        historical = self._previous(gap, follow_links)
        frontier = set(self.seeds)
        seen, reads, blocked, edges = set(), [], set(), set()
        pin_failed, unreadable = set(), set()
        votes, document_sources = {}, {}
        while frontier and len(seen) < budget:
            source = min(frontier, key=lambda name: (name not in historical, name))
            frontier.remove(source)
            seen.add(source)
            origin = self.entries[source]["origin"]
            row = {"source": source, "origin": origin}
            reads.append(row)
            try:
                links, observations, revision = self._read(source)
            except SourcePinMismatch:
                row["outcome"] = "pin_mismatch"
                pin_failed.add(source)
                continue
            except (OSError, ValueError, TypeError, AttributeError):
                row["outcome"] = "unreadable"
                unreadable.add(source)
                continue
            row["digest"] = revision
            row["outcome"] = "observed" if gap in observations else "no_evidence"
            if gap in observations:
                value = observations[gap]
                # Canonical JSON distinguishes true from 1.
                encoded = json.dumps(value, sort_keys=True)
                votes.setdefault(encoded, {}).setdefault(revision, set()).add(origin)
                document_sources.setdefault(revision, []).append(source)
                row["value"] = value
            for link in links:
                if link not in self.entries:
                    blocked.add((source, link))
                    continue
                edges.add((source, link))
                if follow_links and link not in seen:
                    frontier.add(link)
        # Report skipped registered targets without reading beyond the seeds.
        if not follow_links:
            frontier.update(target for _, target in edges if target not in seen)
        # A bounded pass cannot resolve a claim while authorized reachable sources
        # remain unread, or when any attempted source failed its pin/read contract.
        coverage_complete = not frontier and not pin_failed and not unreadable
        status, value, agreement = "insufficient_evidence", None, None
        if len(votes) > 1:
            status = "conflicting_evidence"
        elif votes:
            encoded, documents = next(iter(votes.items()))
            origin_sets = list(documents.values())
            # Distinct labels on byte-identical documents count as one document.
            # For two independent *local* pieces of evidence we need different
            # pinned revisions AND distinct configured origins.
            independent_pair = any(
                first_origin != second_origin
                for index, first in enumerate(origin_sets)
                for second in origin_sets[index + 1:]
                for first_origin in first
                for second_origin in second
            )
            agreement = {
                "value": json.loads(encoded),
                "distinct_pinned_records": len(documents),
                "configured_origins": sorted({o for origins in origin_sets for o in origins}),
                "eligible_pair": independent_pair,
            }
            if independent_pair:
                if coverage_complete:
                    status, value = "corroborated", json.loads(encoded)
                    for row in reads:
                        if row["outcome"] == "observed":
                            row["corroborated"] = True
                else:
                    status = "provisional_evidence"

        receipt = {"gap": gap, "status": status, "value": value, "reads": reads,
                   "policy_version": EVIDENCE_POLICY_VERSION,
                   "follow_links": follow_links,
                   "visited_agreement": agreement,
                   "visited_evidence_values": [json.loads(v) for v in sorted(votes)],
                   "duplicate_content_groups": sorted(
                       sorted(names) for names in document_sources.values() if len(names) > 1),
                   "coverage_complete": coverage_complete,
                   "pin_failed_sources": sorted(pin_failed),
                   "unreadable_sources": sorted(unreadable),
                   "authorized_edges": sorted(edges), "blocked_links": sorted(blocked),
                   "read_budget": budget, "frontier_remaining": sorted(frontier),
                   "experience_prioritized": bool(historical & seen),
                   "scope": ("Locally distinct pinned records and configured origins only; "
                             "this does not authenticate independent external sources.")}
        with self.db:
            self.db.execute("INSERT INTO discovery_runs(catalog,gap,receipt) VALUES(?,?,?)",
                            (self.catalog_id, gap, json.dumps(receipt, sort_keys=True)))
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("gap")
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--seed-only", action="store_true")
    args = parser.parse_args()
    engine = Discovery(args.registry, args.ledger)
    try:
        print(json.dumps(engine.run(args.gap, args.budget, not args.seed_only), indent=2))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
