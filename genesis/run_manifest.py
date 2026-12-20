"""Create and verify a self-identifying GitHub Actions result manifest."""
from __future__ import annotations

import argparse
import hashlib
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
MAX_PAYLOAD_FILES = 128
MAX_PAYLOAD_BYTES = 64 * 1024 * 1024
MANIFEST_SCHEMA = "genesis-run-manifest-v2"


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
    return result


def _hash_regular_file(path):
    try:
        before = path.stat(follow_symlinks=False)
        with path.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            if (not stat.S_ISREG(opened.st_mode)
                    or (opened.st_dev, opened.st_ino)
                    != (before.st_dev, before.st_ino)):
                raise ValueError("Payload file changed before read")
            digest = hashlib.sha256()
            size = 0
            while chunk := handle.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_PAYLOAD_BYTES:
                    raise ValueError("Payload bytes exceed limit")
                digest.update(chunk)
            closed = os.fstat(handle.fileno())
            after = path.stat(follow_symlinks=False)
            identity = lambda item: (
                item.st_dev,
                item.st_ino,
                item.st_size,
                item.st_mtime_ns,
                item.st_ctime_ns,
            )
            if (not stat.S_ISREG(after.st_mode)
                    or identity(before) != identity(opened)
                    or identity(opened) != identity(closed)
                    or identity(closed) != identity(after)):
                raise ValueError("Payload file changed during read")
    except OSError as exc:
        raise ValueError("Unreadable payload file") from exc
    return {"bytes": size, "sha256": digest.hexdigest()}


def _payload_inventory(root, manifest_path):
    payloads = []
    total_bytes = 0
    for entry in sorted(root.rglob("*"),
                        key=lambda item: item.relative_to(root).as_posix()):
        if entry == manifest_path:
            continue
        relative = entry.relative_to(root).as_posix()
        if entry.is_symlink():
            raise ValueError(f"Payload must not be a symlink: {relative}")
        try:
            mode = entry.stat(follow_symlinks=False).st_mode
        except OSError as exc:
            raise ValueError(f"Unreadable payload path: {relative}") from exc
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise ValueError(f"Payload must be a regular file: {relative}")
        if len(payloads) >= MAX_PAYLOAD_FILES:
            raise ValueError("Payload file count exceeds limit")
        identity = _hash_regular_file(entry)
        total_bytes += identity["bytes"]
        if total_bytes > MAX_PAYLOAD_BYTES:
            raise ValueError("Payload bytes exceed limit")
        payloads.append({"path": relative, **identity})
    return payloads


def write_manifest(path, environ):
    target = Path(path)
    if target.exists() or target.is_symlink():
        raise FileExistsError("Use a fresh manifest path")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.parent.is_symlink():
        raise ValueError("Manifest directory must not be a symlink")
    manifest = {
        "schema": MANIFEST_SCHEMA,
        **_expected(environ),
        "payloads": _payload_inventory(target.parent, target),
    }
    encoded = json.dumps(
        manifest, indent=2, sort_keys=True, allow_nan=False
    ) + "\n"
    if len(encoded.encode("utf-8")) > MAX_MANIFEST_BYTES:
        raise ValueError("Manifest exceeds size limit")
    with target.open("x", encoding="utf-8") as handle:
        handle.write(encoded)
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
    try:
        actual = json.loads(_read_manifest(path),
                            object_pairs_hook=_unique_object)
    except json.JSONDecodeError as exc:
        raise ValueError("Unreadable manifest") from exc
    if not isinstance(actual, dict):
        raise ValueError("Manifest must be a JSON object")
    if actual.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("Unsupported manifest schema")
    target = Path(path)
    expected = {
        "schema": MANIFEST_SCHEMA,
        **_expected(environ),
        "payloads": _payload_inventory(target.parent, target),
    }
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
