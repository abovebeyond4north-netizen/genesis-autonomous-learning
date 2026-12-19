"""Create and verify a self-identifying GitHub Actions result manifest."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import stat


ENV_FIELDS = {
    "repository": "GITHUB_REPOSITORY",
    "commit_sha": "GITHUB_SHA",
    "candidate_sha": "GENESIS_CANDIDATE_SHA",
    "run_id": "GITHUB_RUN_ID",
    "run_attempt": "GITHUB_RUN_ATTEMPT",
    "workflow": "GITHUB_WORKFLOW",
    "event": "GITHUB_EVENT_NAME",
    "ref": "GITHUB_REF",
}
MAX_MANIFEST_BYTES = 16_384


def _expected(environ):
    missing = [name for name in ENV_FIELDS.values() if not environ.get(name)]
    if missing:
        raise ValueError("Missing required environment: " + ", ".join(missing))
    result = {field: environ[name] for field, name in ENV_FIELDS.items()}
    for field in ("commit_sha", "candidate_sha"):
        if re.fullmatch(r"[0-9a-f]{40}", result[field]) is None:
            raise ValueError(
                f"{ENV_FIELDS[field]} must be a lowercase 40-character commit SHA"
            )
    for field in ("run_id", "run_attempt"):
        if not result[field].isdigit() or int(result[field]) < 1:
            raise ValueError(f"{ENV_FIELDS[field]} must be a positive integer")
        result[field] = int(result[field])
    return {"schema": "genesis-run-manifest-v1", **result}


def write_manifest(path, environ):
    target = Path(path)
    if target.exists() or target.is_symlink():
        raise FileExistsError("Use a fresh manifest path")
    manifest = _expected(environ)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return manifest


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate manifest key: {key}")
        result[key] = value
    return result


def _read_manifest(path):
    target = Path(path)
    if target.is_symlink() or not target.is_file():
        raise ValueError("Expected a real manifest file")
    try:
        before = target.stat(follow_symlinks=False)
        with target.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            if (not stat.S_ISREG(opened.st_mode)
                    or (opened.st_dev, opened.st_ino)
                    != (before.st_dev, before.st_ino)):
                raise ValueError("Manifest file changed before read")
            data = handle.read(MAX_MANIFEST_BYTES + 1)
            after = target.stat(follow_symlinks=False)
            if (not stat.S_ISREG(after.st_mode)
                    or (after.st_dev, after.st_ino)
                    != (opened.st_dev, opened.st_ino)):
                raise ValueError("Manifest file changed during read")
    except OSError as exc:
        raise ValueError("Unreadable manifest") from exc
    if len(data) > MAX_MANIFEST_BYTES:
        raise ValueError("Manifest exceeds size limit")
    try:
        return data.decode("utf-8")
    except UnicodeError as exc:
        raise ValueError("Unreadable manifest") from exc


def verify_manifest(path, environ):
    expected = _expected(environ)
    try:
        actual = json.loads(_read_manifest(path),
                            object_pairs_hook=_unique_object)
    except json.JSONDecodeError as exc:
        raise ValueError("Unreadable manifest") from exc
    if not isinstance(actual, dict):
        raise ValueError("Manifest must be a JSON object")
    mismatches = sorted(key for key in set(actual) | set(expected)
                        if key not in actual or key not in expected
                        or type(actual[key]) is not type(expected[key])
                        or actual[key] != expected[key])
    if mismatches:
        raise ValueError("Manifest identity mismatch: " + ", ".join(mismatches))
    return actual


def main(argv=None, environ=None):
    parser = argparse.ArgumentParser(
        description="Write or verify a self-identifying run manifest."
    )
    parser.add_argument("action", choices=("write", "verify"))
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args(argv)
    environment = os.environ if environ is None else environ
    operation = write_manifest if args.action == "write" else verify_manifest
    operation(args.manifest, environment)


if __name__ == "__main__":
    main()
