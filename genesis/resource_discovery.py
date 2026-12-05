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

    def _previous(self, gap):
        cursor = self.db.execute("""SELECT receipt FROM discovery_runs WHERE catalog=?
            ORDER BY run DESC LIMIT 100""", (self.catalog_id,))
        counts = {}
        for (raw,) in cursor:
            receipt = json.loads(raw)
            if receipt["gap"] != gap or receipt["status"] != "corroborated":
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
            raise ValueError("source digest mismatch")
        return links, observations, revision

    def run(self, gap, budget=8, follow_links=True):
        if not isinstance(gap, str) or not 1 <= len(gap) <= 256:
            raise ValueError("invalid gap")
        if type(budget) is not int or not 1 <= budget <= 64:
            raise ValueError("budget must be between 1 and 64")
        historical = self._previous(gap)
        frontier = set(self.seeds)
        seen, reads, blocked, edges = set(), [], set(), set()
        votes = {}
        while frontier and len(seen) < budget:
            source = min(frontier, key=lambda name: (name not in historical, name))
            frontier.remove(source)
            seen.add(source)
            origin = self.entries[source]["origin"]
            row = {"source": source, "origin": origin}
            reads.append(row)
            try:
                links, observations, revision = self._read(source)
            except (OSError, ValueError, TypeError, AttributeError):
                row["outcome"] = "unreadable"
                continue
            row["digest"] = revision
            row["outcome"] = "observed" if gap in observations else "no_evidence"
            if gap in observations:
                value = observations[gap]
                # Canonical JSON distinguishes true from 1.
                votes.setdefault(json.dumps(value, sort_keys=True), set()).add(origin)
                row["value"] = value
            if follow_links:
                for link in links:
                    if link not in self.entries:
                        blocked.add((source, link))
                        continue
                    edges.add((source, link))
                    if link not in seen:
                        frontier.add(link)
        status, value = "insufficient_evidence", None
        if len(votes) > 1:
            status = "conflicting_evidence"
        elif votes:
            encoded, origins = next(iter(votes.items()))
            if len(origins) >= 2:
                status, value = "corroborated", json.loads(encoded)
                for row in reads:
                    if row["outcome"] == "observed":
                        row["corroborated"] = True
        receipt = {"gap": gap, "status": status, "value": value, "reads": reads,
                   "authorized_edges": sorted(edges), "blocked_links": sorted(blocked),
                   "read_budget": budget, "frontier_remaining": sorted(frontier),
                   "experience_prioritized": bool(historical & seen),
                   "scope": "Observed evidence only; registry origins are configured, not independently verified."}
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
