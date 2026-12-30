"""Offline conversion for a frozen desktop profile. Run before starting either app.

Use --key PATH for a Windows-generated local key or --sqlite ORIGINAL TARGET
for a task/checkpoint DB. Keep the source tree under the original account's
access controls. Never run while a writer is connected. A rollback keeps the
new database alongside its target under a .rolled-back suffix for inspection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ai_assistant.adapters.persistence.key_custody import DPAPI_PREFIX, protect_local_key, unprotect_local_key
from ai_assistant.adapters.persistence.storage_crypto import (
    KEY_BYTES,
    AesGcmFieldCipher,
    _decode_key,
    _fsync_directory,
    cipher_from_key_file,
    cipher_from_key_text,
)
from ai_assistant.domain.steps import validate_steps
from ai_assistant.domain.tools import RETIRED_TOOL_NAMES
from ai_assistant.ports import StorageCryptoError, StorageKeyError
from ai_assistant.settings import storage_key, storage_key_location
from ai_assistant.tools.action_manifest import validate_action_params


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _publish(source: Path, target: Path) -> None:
    """Install a staged file atomically without ever replacing an existing file."""
    os.link(source, target)
    _fsync_directory(target.parent)


def _write(path: Path, data: bytes) -> None:
    with path.open("xb") as output:
        output.write(data)
        output.flush()
        os.fsync(output.fileno())
    _require(path.read_bytes() == data, "staging verification failed")


def _key_payload(path: Path, data: bytes) -> bytes:
    value = data.decode("ascii").strip()
    if value.startswith(DPAPI_PREFIX):
        key = unprotect_local_key(value)
        _require(len(key) == KEY_BYTES, "invalid local key")
        return data
    key = _decode_key(value, source=str(path))
    envelope = protect_local_key(key)
    _require(unprotect_local_key(envelope) == key, "key verification failed")
    return (envelope + "\n").encode("ascii")


def upgrade_key(path: Path, mode: str) -> bool:
    """Seal an old default key and its recovery copy for this Windows user."""
    backup = path.with_name(path.name + ".dpapi-backup")
    _require(path.is_file() and not path.is_symlink() and not backup.is_symlink(), "unsafe key path")
    original = path.read_bytes()
    if mode == "rollback":
        converted = unprotect_local_key(backup.read_text("ascii"))
        if original == converted:
            return False
        before = _decode_key(converted.decode("ascii"), source=str(path))
        _require(unprotect_local_key(original.decode("ascii").strip()) == before, "key changed")
    else:
        converted = _key_payload(path, original)
        if converted == original:
            return False
        if backup.exists():
            _require(unprotect_local_key(backup.read_text("ascii")) == original, "conflicting backup")
    if mode == "check":
        return True
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        stage = Path(folder) / "new"
        _write(stage, converted)
        if mode == "apply" and not backup.exists():
            saved = Path(folder) / "recovery"
            _write(saved, protect_local_key(original).encode("ascii"))
            _require(unprotect_local_key(saved.read_text("ascii")) == original, "backup mismatch")
            _publish(saved, backup)
        _require(path.read_bytes() == original, "key changed during maintenance")
        os.replace(stage, path)
        _fsync_directory(path.parent)
    _require(path.read_bytes() == converted, "key readback failed")
    return True


def _signature(db: sqlite3.Connection) -> tuple[bytes, int, int]:
    """Include every row, schema, user version and application ID without logging data."""
    _require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "integrity check failed")
    digest = hashlib.sha256()
    for statement in db.iterdump():
        digest.update(statement.encode("utf-8") + b"\0")
    return digest.digest(), db.execute("PRAGMA user_version").fetchone()[0], db.execute("PRAGMA application_id").fetchone()[0]


def _snapshot(source: Path, stage: Path) -> None:
    # Work on a private copy so opening a WAL DB cannot checkpoint the original
    # or create a shared-memory sidecar inside the production tree.
    scratch = stage.with_name("scratch")
    _require(source.stat().st_size > 0, "empty database")
    shutil.copyfile(source, scratch)
    for suffix in ("-wal", "-journal"):
        sidecar = Path(str(source) + suffix)
        _require(not sidecar.is_symlink(), "unsafe sidecar")
        if sidecar.exists():
            shutil.copyfile(sidecar, Path(str(scratch) + suffix))
    with closing(sqlite3.connect(scratch)) as old, closing(sqlite3.connect(stage)) as new:
        old.execute("PRAGMA trusted_schema=OFF")
        new.execute("PRAGMA trusted_schema=OFF")
        before = _signature(old)
        old.backup(new)
        new.execute("PRAGMA journal_mode=DELETE")
        _require(before == _signature(new), "database mismatch")


def _digest(path: Path) -> bytes:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def upgrade_database(source: Path, target: Path, mode: str) -> bool:
    """Publish only verified copies. The original and its WAL remain in place."""
    _require(source.is_file() and not source.is_symlink(), "missing database")
    _require(not target.is_symlink() and source.resolve() != target.resolve(), "invalid destination")
    _require(target.parent.is_dir(), "prepare a protected destination directory first")
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = Path(str(target) + suffix)
        _require(not sidecar.exists() and not sidecar.is_symlink(), "destination has sidecars")
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        stage = Path(folder) / "snapshot"
        _snapshot(source, stage)
        if target.exists():
            _require(_digest(stage) == _digest(target), "destination changed")
            if mode != "rollback":
                return False
            _publish(target, target.with_name(target.name + ".rolled-back"))
            target.unlink()
            _fsync_directory(target.parent)
        elif mode == "rollback":
            return False
        elif mode == "apply":
            _publish(stage, target)
            _require(_digest(stage) == _digest(target), "database readback failed")
    return True


def existing_cipher() -> AesGcmFieldCipher:
    """Maintenance must never generate a replacement key for an existing store."""
    configured = storage_key()
    if configured:
        return cipher_from_key_text(configured, source="AI_STORAGE_KEY")
    path, explicit = storage_key_location()
    if path.is_file():
        return cipher_from_key_file(path)
    message = "AI_STORAGE_KEY_FILE does not exist" if explicit else "no at-rest key is configured"
    raise StorageKeyError(message)


def _pending_records(payload: str, owners: dict[str, str]) -> dict[str, dict]:
    """Require independent, per-request owner evidence. Never infer a tenant."""
    records = json.loads(payload)
    _require(isinstance(records, dict) and isinstance(owners, dict) and records.keys() == owners.keys(),
             "owner inventory mismatch")
    for request_id, entry in records.items():
        owner = owners[request_id]
        _require(isinstance(entry, dict) and bool(request_id) and isinstance(owner, str) and bool(owner.strip()),
                 "invalid pending entry")
        _require("owner" not in entry or entry["owner"] == owner, "conflicting owner")
        _require(isinstance(entry.get("session_id"), str) and bool(entry["session_id"].strip()), "missing session")
        _require(isinstance(entry.get("tool"), str) and entry["tool"] not in RETIRED_TOOL_NAMES,
                 "retired tool, finish with the previous release")
        validate_steps(entry["steps"] if "steps" in entry else [])
        if entry["tool"] == "application_action":
            params = entry.get("params")
            _require(isinstance(params, dict) and validate_action_params(params)[1] is None, "stale action")
        entry["owner"] = owner
    return records


def upgrade_pending(source: Path, target: Path, owners: Path, mode: str) -> bool:
    """Compare or stage a sealed queue from a frozen copy under a verified owner map."""
    _require(source.is_file() and not source.is_symlink() and not target.is_symlink()
             and source.resolve() != target.resolve() and target.parent.is_dir(), "unsafe pending paths")
    cipher = existing_cipher()
    context = "pending.actions"
    inventory = json.loads(owners.read_text("utf-8"))
    payload = cipher.open(source.read_text("utf-8"), context=context)
    records = _pending_records(payload, inventory)
    if target.exists():
        current = json.loads(cipher.open(target.read_text("utf-8"), context=context))
        _require(records == current, "pending queue changed")
        if mode != "rollback":
            return False
        _publish(target, target.with_name(target.name + ".rolled-back"))
        target.unlink()
        _fsync_directory(target.parent)
    elif mode == "rollback":
        return False
    elif mode == "apply":
        with tempfile.TemporaryDirectory(dir=target.parent) as folder:
            stage = Path(folder) / "pending"
            _write(stage, cipher.seal(json.dumps(records), context=context).encode("ascii"))
            _require(json.loads(cipher.open(stage.read_text("ascii"), context=context)) == records, "queue mismatch")
            _publish(stage, target)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for option in ("check", "apply", "rollback"):
        mode.add_argument("--" + option, dest="mode", action="store_const", const=option)
    files = parser.add_mutually_exclusive_group(required=True)
    files.add_argument("--key", type=Path)
    files.add_argument("--sqlite", type=Path, nargs=2, metavar=("SOURCE", "TARGET"))
    files.add_argument("--pending", type=Path, nargs=3, metavar=("SOURCE", "TARGET", "OWNERS"))
    args = parser.parse_args(argv)
    started = time.monotonic()
    try:
        if args.key:
            changed = upgrade_key(args.key, args.mode)
        elif args.pending:
            changed = upgrade_pending(*args.pending, args.mode)
        else:
            changed = upgrade_database(*args.sqlite, args.mode)
    except (StorageCryptoError, OSError, ValueError, sqlite3.Error) as error:
        # Native exceptions may include a path, SQL or key. Do not echo them.
        print(json.dumps(dict(total=1, completed=0, failed=1, pending=0, error=type(error).__name__)))
        return 1
    print(json.dumps(dict(total=1, completed=1, failed=0, pending=0, changes=int(changed),
                          elapsedMs=round((time.monotonic() - started) * 1000))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
