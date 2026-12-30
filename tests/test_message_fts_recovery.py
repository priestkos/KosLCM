"""Exercise real SQLite segment merges, not a simulated exception."""
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from hermes_lcm import db_bootstrap, sqlite_util
from hermes_lcm.store import MessageStore, build_message_fts_spec


class MessageFtsReopen(unittest.TestCase):
    def test_windows_open_requests_binary_mode(self):
        # Exercise the Windows flag selection on POSIX CI as well.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch.object(sqlite_util, "os") as win:
            win.name = "nt"
            win.O_RDWR, win.O_CREAT, win.O_CLOEXEC = os.O_RDWR, os.O_CREAT, 0
            win.O_BINARY = 0x8000
            sqlite_util._prepare_private_sqlite_file(Path(tmp.name) / "lcm.db")
            win.open.assert_called_once()
            self.assertTrue(win.open.call_args.args[1] & win.O_BINARY)

    @unittest.skipUnless(os.name == "nt", "Windows CRT text-mode EOF handling")
    def test_reopen_preserves_terminal_ctrl_z(self):
        # Two separate commits put an FTS leaf at EOF on 4 KiB pages.
        # The penultimate term makes the final offset delta exactly 0x1a.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "lcm.db"
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA page_size=4096")
            db.execute("VACUUM")
        terms = " ".join(f"b{i:05}" for i in range(260))
        content = "a" * 21 + " " + terms + " " + "y" * 20 + " zz"
        with closing(MessageStore(path)) as store:
            for _ in range(2):
                store.append("s", {"role": "user", "content": content})
            self.assertEqual(store.connection.execute("PRAGMA integrity_check").fetchall(), [("ok",)])
        before = path.read_bytes()
        self.assertEqual(before[-1:], b"\x1a")
        with closing(MessageStore(path)) as store:
            db = store.connection
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchall(), [("ok",)])
            self.assertEqual(path.stat().st_size, len(before))
            self.assertEqual(db.execute(
                "SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'zz' ORDER BY rowid"
            ).fetchall(), [(1,), (2,)])


class MessageFtsRecovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = MessageStore(Path(tmp.name) / "lcm.db")
        self.db = self.store._conn
        self.addCleanup(self.db.close)
        self.store.append("s", {"role": "user", "content": "original"})
        with self.db:
            # Damage the first segment page, not the structure or totals records.
            self.db.execute("UPDATE messages_fts_data SET block=x'ff' WHERE id>10")
        with self.assertRaises(sqlite3.DatabaseError):
            with self.db:
                self.db.execute("INSERT INTO messages_fts(messages_fts,rank) VALUES('integrity-check',1)")

    def recover(self):
        return db_bootstrap.recover_message_fts_after_corruption(self.db, build_message_fts_spec())

    def test_other_writer_already_repaired(self):
        with self.db:
            self.db.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')")
        trace = []
        self.db.set_trace_callback(trace.append)
        self.assertTrue(self.recover())
        self.assertFalse(any("rebuild" in sql for sql in trace))

    def test_low_disk_preserves_index(self):
        with patch.object(db_bootstrap, "_check_disk_space", return_value=False) as space:
            self.assertFalse(self.recover())
            space.assert_called_once()
        self.assertFalse(self.db.in_transaction)

    def test_unrelated_damage_is_not_repaired(self):
        self.db.executescript("""
            CREATE TABLE other(x INTEGER CHECK(x>0));
            PRAGMA ignore_check_constraints=ON;
            INSERT INTO other VALUES(-1);
            PRAGMA ignore_check_constraints=OFF;
        """)
        self.assertTrue(any("other" in row[0] for row in self.db.execute("PRAGMA integrity_check")))
        self.assertFalse(self.recover())

    def test_failed_verification_rolls_back_rebuild(self):
        before = self.db.execute("SELECT * FROM messages_fts_data ORDER BY id").fetchall()
        trace = []
        self.db.set_trace_callback(trace.append)
        def deny_second_insert(action, table, column, schema, trigger):
            if action == sqlite3.SQLITE_INSERT and table == "messages_fts" and any(
                "VALUES('rebuild')" in sql for sql in trace
            ):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        self.db.set_authorizer(deny_second_insert)
        try:
            with self.assertRaisesRegex(sqlite3.DatabaseError, "authorized"):
                self.recover()
        finally:
            self.db.set_authorizer(None)
        self.assertTrue(any("VALUES('rebuild')" in sql for sql in trace))
        self.assertFalse(self.db.in_transaction)
        self.assertEqual(self.db.execute("SELECT * FROM messages_fts_data ORDER BY id").fetchall(), before)

    def test_single_append(self):
        for i in range(24):
            self.assertEqual(self.store.append("s", {"role": "user", "content": "single"}), i + 2)
        self.assertEqual(self.db.execute(
            "SELECT count(*) FROM messages_fts WHERE messages_fts MATCH 'single'"
        ).fetchone(), (24,))

    def test_merge_recovers_once_without_replaying_committed_rows(self):
        trace = []
        self.db.set_trace_callback(trace.append)
        for i in range(24):
            batch = [{"role": "user", "content": f"fresh {i} {n}"} for n in range(2)]
            self.assertEqual(self.store.append_batch("s", batch), [2*i+2, 2*i+3])
        self.assertEqual(self.db.execute("PRAGMA integrity_check").fetchall(), [("ok",)])
        self.assertEqual(self.db.execute(
            "SELECT count(*) FROM messages_fts WHERE messages_fts MATCH 'original OR fresh'"
        ).fetchone(), (49,))
        self.assertEqual(sum("VALUES('rebuild')" in sql for sql in trace), 1)
