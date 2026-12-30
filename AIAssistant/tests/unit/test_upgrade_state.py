"""Exercise only temporary profiles and private synthetic records."""
from __future__ import annotations

import io
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import upgrade_state as upgrade


class OfflineUpgradeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def invoke(self, mode, option, *paths, failed=False):
        output = io.StringIO()
        with redirect_stdout(output):
            result = upgrade.main(["--" + mode, "--" + option, *map(str, paths)])
        self.assertEqual(result, int(failed), output.getvalue())
        self.assertNotIn("sensitive", output.getvalue())
        report = json.loads(output.getvalue())
        self.assertEqual(report["failed"], int(failed))
        return report.get("changes")

    @unittest.skipUnless(os.name == "nt", "Requires real Windows DPAPI")
    def test_key_is_recoverable_and_never_replaces_a_newer_key(self):
        key = self.root / "local.key"
        original = b"hex:" + b"25" * 32 + b"\r\n"
        key.write_bytes(original)
        self.assertEqual(self.invoke("check", "key", key), 1)
        with patch.object(upgrade.os, "replace", side_effect=OSError("disk full")):
            self.invoke("apply", "key", key, failed=True)
        self.assertEqual(key.read_bytes(), original)
        self.assertNotIn(original, (self.root / "local.key.dpapi-backup").read_bytes())
        self.assertEqual(self.invoke("apply", "key", key), 1)
        protected = key.read_bytes()
        self.assertTrue(protected.startswith(b"dpapi:v1:"))
        self.assertEqual(self.invoke("apply", "key", key), 0)
        key.write_text(upgrade.protect_local_key(b"z" * 32), encoding="ascii")
        self.invoke("rollback", "key", key, failed=True)
        key.write_bytes(protected)
        self.assertEqual(self.invoke("rollback", "key", key), 1)
        self.assertEqual(key.read_bytes(), original)
        self.assertEqual(self.invoke("rollback", "key", key), 0)

    def test_malformed_key_and_db_fail_without_disclosure_or_partial_writes(self):
        source = self.root / "input"
        source.write_bytes(b"sensitive")
        self.invoke("apply", "key", source, failed=True)
        self.invoke("apply", "sqlite", source, self.root / "target", failed=True)
        self.assertEqual(source.read_bytes(), b"sensitive")
        self.assertEqual(list(self.root.iterdir()), [source])

    def test_pending_requires_an_exact_verified_owner_inventory(self):
        source, target, mapping = [self.root / name for name in ("frozen", "queue", "owners")]
        with patch.dict(os.environ, {"AI_STORAGE_KEY": "hex:" + "42" * 32}):
            cipher = upgrade.existing_cipher()
            entry = {"tool": "application_action", "params": {"action": "mail.open"},
                     "session_id": "s1", "ui_ack": True, "steps": []}

            def write_queue(path, **fields):
                payload = json.dumps({"request": dict(entry, **fields)})
                path.write_text(cipher.seal(payload, context="pending.actions"), encoding="utf-8")

            def run(mode, *, failed=False):
                return self.invoke(mode, "pending", source, target, mapping, failed=failed)

            mapping.write_text('{"request": "alice"}', encoding="utf-8")
            for change in ({"owner": "bob"}, {"tool": "app_action_viewer"},
                           {"params": {"action": "mail.inbox"}}, {"session_id": ""}):
                write_queue(source, **change)
                run("apply", failed=True)
                self.assertFalse(target.exists())
            write_queue(source)
            original = source.read_bytes()
            for invalid in ("{}", '{"request": ""}', '{"other": "alice"}'):
                mapping.write_text(invalid, encoding="utf-8")
                run("apply", failed=True)
            mapping.write_text('{"request": "alice"}', encoding="utf-8")
            self.assertEqual(run("check"), 1)
            self.assertFalse(target.exists())
            self.assertEqual(run("apply"), 1)
            saved = target.read_bytes()
            queue = json.loads(cipher.open(saved.decode("utf-8"), context="pending.actions"))
            self.assertEqual(queue, {"request": dict(entry, owner="alice")})
            self.assertEqual(run("apply"), 0)
            write_queue(target, owner="alice", session_id="s2")
            run("rollback", failed=True)
            target.write_bytes(saved)
            self.assertEqual(run("rollback"), 1)
            self.assertEqual(run("rollback"), 0)
            self.assertEqual(source.read_bytes(), original)

    def test_wal_is_copied_with_owners_and_pending_state_without_touching_source(self):
        old = self.root / "tasks.sqlite"
        dest = self.root / "Cache" / old.name
        dest.parent.mkdir()
        row = ("request-3", "alice", "waiting", "sensitive")
        with closing(sqlite3.connect(old)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA user_version=4")
            conn.execute("CREATE TABLE tasks(id TEXT, owner TEXT, status TEXT, message TEXT)")
            conn.execute("INSERT INTO tasks VALUES (?,?,?,?)", row)
            conn.commit()
            wal = Path(str(old) + "-wal")
            original = old.read_bytes(), wal.read_bytes()
            self.assertEqual(self.invoke("check", "sqlite", old, dest), 1)
            self.assertFalse(dest.exists())
            with patch.object(upgrade.os, "link", side_effect=OSError("disk full")):
                self.invoke("apply", "sqlite", old, dest, failed=True)
            self.assertFalse(dest.exists())
            self.assertEqual(self.invoke("apply", "sqlite", old, dest), 1)
            self.assertEqual(self.invoke("apply", "sqlite", old, dest), 0)
            with closing(sqlite3.connect(dest)) as after:
                self.assertEqual(after.execute("SELECT * FROM tasks").fetchall(), [row])
                self.assertEqual(after.execute("PRAGMA user_version").fetchone(), (4,))
            self.assertEqual(self.invoke("rollback", "sqlite", old, dest), 1)
            self.assertFalse(dest.exists())
            self.assertEqual(self.invoke("rollback", "sqlite", old, dest), 0)
            self.assertEqual((old.read_bytes(), wal.read_bytes()), original)

    def test_never_overwrite_a_new_or_active_target(self):
        source, target = self.root / "checkpoint.sql", self.root / "checkpoint.sqlite"
        with closing(sqlite3.connect(source)) as db:
            db.execute("CREATE TABLE checkpoint(data BLOB)")
        self.invoke("apply", "sqlite", source, target)
        with closing(sqlite3.connect(target)) as db:
            db.execute("INSERT INTO checkpoint VALUES ('new')")
            db.commit()
        before = target.read_bytes()
        for mode in ("apply", "rollback"):
            self.invoke(mode, "sqlite", source, target, failed=True)
        self.assertEqual(before, target.read_bytes())
        self.invoke("apply", "sqlite", source, source, failed=True)
