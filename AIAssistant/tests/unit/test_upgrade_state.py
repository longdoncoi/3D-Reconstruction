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
from unittest.mock import MagicMock, patch

from ai_assistant.adapters.persistence import PendingActionStore
from ai_assistant.agents.approval_service import ApprovalService
from ai_assistant.agents.models import AgentApproveRequest, AgentUiActionResultRequest
from ai_assistant.agents.ui_action_service import UIActionService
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
                     "session_id": "s1", "task": "open mail", "ui_ack": True, "steps": []}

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
            run("check", failed=True)
            run("rollback", failed=True)
            target.write_bytes(saved)
            self.assertEqual(run("rollback"), 1)
            self.assertEqual(run("rollback"), 0)
            self.assertEqual(source.read_bytes(), original)

    def test_rollback_keeps_preexisting_identical_destinations(self):
        source, target = self.root / "db", self.root / "target"
        with closing(sqlite3.connect(source)) as db:
            db.execute("CREATE TABLE records(id)")
        # An independently produced snapshot has exactly the destination bytes.
        upgrade._snapshot(source, target)
        queue, existing, owners = [self.root / name for name in ("frozen", "queue", "owners")]
        owners.write_text("{}", encoding="utf-8")
        with patch.dict(os.environ, {"AI_STORAGE_KEY": "hex:" + "42" * 32}):
            cipher = upgrade.existing_cipher()
            for path in (queue, existing):
                path.write_text(cipher.seal("{}", context="pending.actions"), encoding="ascii")
            for option, paths in (("sqlite", (source, target)), ("pending", (queue, existing, owners))):
                with self.subTest(option=option):
                    before = paths[1].read_bytes()
                    for mode in ("check", "apply", "rollback", "rollback"):
                        self.assertEqual(self.invoke(mode, option, *paths), 0)
                        self.assertEqual(paths[1].read_bytes(), before)
                    self.assertFalse(list(self.root.glob("*.rolled-back")))

    def test_rollback_requires_the_original_published_file(self):
        source, target = self.root / "db", self.root / "target"
        with closing(sqlite3.connect(source)) as db:
            db.execute("CREATE TABLE records(id)")
        self.assertEqual(self.invoke("apply", "sqlite", source, target), 1)
        receipt = self.root / "target.upgrade-v1"
        self.assertTrue(receipt.is_file())
        original_check = Path.is_symlink
        with patch.object(Path, "is_symlink", lambda path: path == receipt or original_check(path)):
            self.invoke("rollback", "sqlite", source, target, failed=True)
        self.assertTrue(target.exists())
        other = self.root / "replacement"
        original = target.read_bytes()
        other.write_bytes(original)
        other.replace(target)
        self.invoke("rollback", "sqlite", source, target, failed=True)
        self.assertEqual(target.read_bytes(), original)

    def test_chained_ack_and_approval_survive_migration_and_restart(self):
        from tests.contract.test_five_cases import Harness

        source, target, owners = [self.root / name for name in ("frozen", "queue", "owners")]
        with patch.dict(os.environ, {"AI_STORAGE_KEY": "hex:" + "42" * 32}):
            cipher = upgrade.existing_cipher()
            store = PendingActionStore(source, cipher=cipher)
            store["first"] = {
                "session_id": "s1", "owner": "alice", "task": "two actions", "ui_ack": True,
                "params": {"action": "mail.open"}, "next_actions": [{"action": "admin.change_avatar"}],
            }
            chained = UIActionService(pending_actions=store).ui_action_result(
                AgentUiActionResultRequest(session_id="s1", request_id="first", success=True))
            key = chained["request_id"]
            self.assertNotIn("tool", store[key])
            task = "Thời gian làm việc"
            state = Harness([task], needs_approval=lambda _: True).turn()
            store["approve"] = dict(state["pending_tool"], session_id="s2", task=task, messages=[],
                                    iteration=2, temperature=0.3, steps=state["steps"])
            store.save()
            owners.write_text(json.dumps({key: "alice", "approve": "bob"}), encoding="utf-8")
            for mode, changes in (("check", 1), ("apply", 1), ("check", 0)):
                self.assertEqual(self.invoke(mode, "pending", source, target, owners), changes)
            migrated = PendingActionStore(target, cipher=cipher)
            migrated.load()
            self.assertEqual(migrated[key], store[key])
            self.assertEqual(migrated["approve"]["owner"], "bob")
            done = UIActionService(pending_actions=migrated).ui_action_result(
                AgentUiActionResultRequest(session_id="s1", request_id=key, success=True))
            self.assertEqual(done["status"], "completed")
            rejected = ApprovalService(pending_actions=migrated, llm_runtime=MagicMock()).approve(
                AgentApproveRequest(session_id="s2", action_id="approve", approved=False))
            self.assertEqual(rejected["status"], "rejected")
            reloaded = PendingActionStore(target, cipher=cipher)
            reloaded.load()
            self.assertEqual(len(reloaded), 0)

    def test_malformed_acks_and_approvals_are_rejected_before_publication(self):
        source, target, owners = [self.root / name for name in ("frozen", "queue", "owners")]
        owners.write_text('{"r": "alice"}', encoding="utf-8")
        ack = {"session_id": "s", "task": "open mail", "ui_ack": True, "tool": "application_action",
               "params": {"action": "mail.open"}}
        approval = dict(ack, ui_ack=False, messages=[], iteration=1, steps=[], temperature=0.3)
        invalid = [dict(ack, **change) for change in (
            {"temperature": -1}, {"task": ""}, {"tool": "web_search"}, {"params": {}}, {"ui_ack": "true"},
            {"params": {"action": "mail.open", "request_id": "other"}},
            {"next_actions": [{"action": "retired"}]}, {"messages": ["bad"]},
            {"messages": [{"role": "system", "content": "system"}]}, {"iteration": "1"},
        )]
        invalid.append(dict(approval, tool="web_search", params=None))
        invalid.append(dict(approval, tool="app_action_viewer"))
        invalid.extend({k: v for k, v in record.items() if k != field} for record, fields in (
            (ack, ["task"]), (approval, ["task", "params", "messages", "steps", "iteration", "temperature", "tool"])
        ) for field in fields)
        with patch.dict(os.environ, {"AI_STORAGE_KEY": "hex:" + "42" * 32}):
            cipher = upgrade.existing_cipher()
            for i, record in enumerate(invalid):
                with self.subTest(case=i):
                    data = cipher.seal(json.dumps({"r": record}), context="pending.actions")
                    source.write_text(data, encoding="ascii")
                    self.invoke("check", "pending", source, target, owners, failed=True)
                    self.invoke("apply", "pending", source, target, owners, failed=True)
                    self.assertFalse(target.exists())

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
            link = os.link

            def fail_publication(staged, destination):
                if destination == dest:
                    raise OSError
                link(staged, destination)

            with patch.object(upgrade.os, "link", side_effect=fail_publication):
                self.invoke("apply", "sqlite", old, dest, failed=True)
            self.assertEqual(list(dest.parent.iterdir()), [])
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
