"""Real file-backed failures, observed from a separate SQLite connection."""
import sqlite3
import tempfile
import unittest
from pathlib import Path

from hermes_lcm.db_bootstrap import join_background_integrity_scans
from hermes_lcm.store import MessageStore


class StorageFaults(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "lcm.db"
        self.store = MessageStore(self.path)
        self.addCleanup(self.store.close)
        join_background_integrity_scans()
        self.db = self.store.connection
        self.peer = sqlite3.connect(self.path, timeout=0.1)
        self.addCleanup(self.peer.close)

    def test_failed_metadata_cannot_escape_into_next_commit(self):
        self.db.execute("""CREATE TEMP TRIGGER reject BEFORE INSERT ON metadata
            WHEN NEW.key='bad' BEGIN SELECT RAISE(ABORT,'second key'); END""")
        for nested in (False, True):
            with self.subTest(nested=nested):
                if nested:
                    self.db.execute("INSERT INTO metadata VALUES('outer','1')")
                with self.assertRaisesRegex(sqlite3.IntegrityError, 'second key'):
                    self.store.write_metadata_json(['first', 'bad'], '2')
                self.assertEqual(self.db.in_transaction, nested)
                self.assertIsNone(self.store.read_metadata_json('first'))
                if nested:
                    self.assertEqual(self.store.read_metadata_json('outer'), 1)
                    self.db.rollback()
                self.peer.execute('BEGIN IMMEDIATE')
                self.peer.rollback()
                self.store.append('s', {'role': 'user', 'content': 'later'})
                self.assertIsNone(self.peer.execute("SELECT value FROM metadata WHERE key='first'").fetchone())

    def test_mutations_respect_outer_rollback(self):
        row = self.store.append('s', {'role': 'tool', 'content': 'before'})
        self.db.execute('BEGIN')
        self.store.pin(row)
        self.store.unpin(row)
        self.store.gc_externalized_tool_result(row, 'after')
        self.store.write_metadata_json(['inner'], '1')
        self.store.append('s', {'role': 'user', 'content': 'later'})
        self.store.reassign_session_messages('s', 'moved')
        self.store.delete_session_messages('moved')
        self.db.rollback()
        self.assertEqual(self.peer.execute('SELECT session_id, content, pinned FROM messages').fetchall(),
                         [('s', 'before', 0)])
        self.assertIsNone(self.store.read_metadata_json('inner'))

    def test_batch_requires_one_estimate_per_row(self):
        messages = [{'role': 'user', 'content': x} for x in ('first', 'last')]
        for estimates in ([], [1], [1, 2, 3]):
            with self.assertRaises(ValueError):
                self.store.append_batch('s', messages, estimates)
        self.assertEqual(self.peer.execute('SELECT count(*) FROM messages').fetchone(), (0,))
        self.assertEqual(len(self.store.append_batch('s', messages, [1, 2])), 2)
        self.assertEqual(len(self.store.append_batch('s', messages)), 2)
