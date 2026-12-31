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

    def test_archive_failure_rolls_back_rewrite_and_releases_writer(self):
        from types import SimpleNamespace

        from hermes_lcm.engine import LCMEngine

        engine = SimpleNamespace(_config=SimpleNamespace(embeddings_enabled=True))
        row = self.store.append('s', {'role': 'tool', 'content': 'original'})
        self.db.executescript("""
            CREATE TABLE lcm_chunk_meta(store_id INTEGER, archived INTEGER);
            CREATE TABLE lcm_embedding_profile(data_version INTEGER);
            CREATE TEMP TRIGGER reject BEFORE UPDATE ON lcm_chunk_meta
                BEGIN SELECT RAISE(ABORT,'archive fault'); END;
        """)
        self.db.execute('INSERT INTO lcm_chunk_meta VALUES(?, 0)', (row,))
        self.db.commit()

        def archive(conn, sid):
            LCMEngine._archive_chunks_for_messages(engine, [sid], connection=conn)

        query = 'SELECT content, archived FROM messages JOIN lcm_chunk_meta USING(store_id)'
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'archive fault'):
            self.store.gc_externalized_tool_result(row, 'changed', before_commit=archive)
        self.peer.execute('BEGIN IMMEDIATE')
        self.peer.rollback()
        self.assertEqual(self.peer.execute(query).fetchall(), [('original', 0)])
        self.db.execute('DROP TRIGGER reject')
        self.assertTrue(self.store.gc_externalized_tool_result(row, 'changed', before_commit=archive))
        self.assertEqual(self.peer.execute(query).fetchall(), [('changed', 1)])

    def test_cleanup_fault_after_publication_preserves_frontier(self):
        from unittest.mock import patch

        from hermes_lcm.config import LCMConfig
        from hermes_lcm.engine import LCMEngine

        config = LCMConfig(database_path=str(self.path), fresh_tail_count=4, leaf_chunk_tokens=100)
        engine = LCMEngine(config=config, hermes_home=str(self.path.parent))
        self.addCleanup(engine.shutdown)
        engine._session_id = 's'
        messages = [{'role': ('user', 'assistant')[i % 2], 'content': str(i) + ' word' * 100}
                    for i in range(20)]
        with patch('hermes_lcm.engine.summarize_with_escalation', return_value=('Summary of the session.', 1)), \
                patch.object(engine, '_maybe_gc_compacted_tool_results', side_effect=sqlite3.IntegrityError('fault')) as gc:
            with self.assertLogs(level='WARNING') as logs:
                result = engine.compress(messages)
            self.assertIn('cleanup failed after leaf publication', str(logs.output))
        self.assertTrue(gc.called)
        nodes = engine._dag.get_session_nodes('s')
        self.assertTrue(nodes)
        self.assertTrue(result)
        self.assertLess(len(result), len(messages))
        self.assertEqual(engine._last_compacted_store_id, max(nodes[0].source_ids))

    def test_failed_leaf_and_carryover_release_writer(self):
        from hermes_lcm.dag import SummaryDAG, SummaryNode

        dag = SummaryDAG(self.path)
        self.addCleanup(dag.close)
        join_background_integrity_scans()
        row = self.store.append('s', {'role': 'user', 'content': 'source'})
        leaf = SummaryNode(session_id='s', summary='leaf', source_ids=[row])
        for operation in ('INSERT', 'UPDATE'):
            with self.subTest(operation=operation):
                dag._conn.execute(f"""CREATE TEMP TRIGGER reject_{operation} BEFORE {operation}
                    ON summary_nodes BEGIN SELECT RAISE(ABORT,'publication fault'); END""")
                with self.assertRaisesRegex(sqlite3.IntegrityError, 'publication fault'):
                    if operation == 'INSERT':
                        dag.add_node(leaf)
                    else:
                        dag.reassign_session_nodes('s', 'new')
                dag._conn.execute(f'DROP TRIGGER reject_{operation}')
                self.assertFalse(dag._conn.in_transaction)
                self.peer.execute('BEGIN IMMEDIATE')
                self.peer.rollback()
            if operation == 'INSERT':
                self.assertFalse(dag.get_session_nodes('s'))
                dag.add_node(leaf)
        self.assertEqual(dag.get_session_nodes('s')[0].source_ids, [row])

    def test_telemetry_does_not_abort_caller(self):
        self.db.execute("INSERT INTO metadata(key,value) VALUES('caller','1')")
        with self.assertRaises(sqlite3.OperationalError):
            self.store.increment_compaction_telemetry('c', 1, {})
        self.assertTrue(self.db.in_transaction)
        self.assertEqual(self.store.read_metadata_json('caller'), 1)
        self.db.rollback()
        self.assertEqual(self.store.increment_compaction_telemetry('c', 1, {})['total_compactions'], 1)

    def test_backup_cannot_commit_a_failed_rewrite(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        row = self.store.append('s', {'role': 'tool', 'content': 'original'})
        started = Event()

        def flush():
            started.set()
            self.store.commit()

        with ThreadPoolExecutor(1) as pool:
            def interrupt(conn, sid):
                task = pool.submit(flush)
                self.assertTrue(started.wait(3))
                from concurrent.futures import wait
                wait([task], timeout=0.1)
                raise RuntimeError('interrupt')

            with self.assertRaisesRegex(RuntimeError, 'interrupt'):
                self.store.gc_externalized_tool_result(row, 'partial', before_commit=interrupt)
        self.assertEqual(self.peer.execute('SELECT content FROM messages').fetchall(), [('original',)])

    def test_flush_waits_for_summary_and_lifecycle_writers(self):
        from concurrent.futures import ThreadPoolExecutor, wait
        from threading import Event
        from types import SimpleNamespace

        from hermes_lcm.dag import SummaryDAG
        from hermes_lcm.lifecycle_state import LifecycleStateStore
        from hermes_lcm.maintenance import flush_engine_connections

        dag = SummaryDAG(self.path)
        self.addCleanup(dag.close)
        life = LifecycleStateStore(self.path)
        self.addCleanup(life.close)
        engine = SimpleNamespace(_dag=dag, _store=self.store, _lifecycle=life)
        join_background_integrity_scans()
        with ThreadPoolExecutor(1) as pool:
            for owner, lock in ((dag, dag._db_lock), (life, life._lock)):
                started = Event()

                def flush():
                    started.set()
                    flush_engine_connections(engine)

                with lock:
                    owner._conn.execute('BEGIN IMMEDIATE')
                    task = pool.submit(flush)
                    self.assertTrue(started.wait(3))
                    wait([task], timeout=0.1)
                    pending = owner._conn.in_transaction
                    owner._conn.rollback()
                task.result(timeout=3)
                with self.subTest(owner=type(owner).__name__):
                    self.assertTrue(pending)

    def test_same_second_backups_restore_distinct_histories(self):
        from contextlib import closing
        from types import SimpleNamespace
        from unittest.mock import patch

        from hermes_lcm.dag import SummaryDAG, SummaryNode
        from hermes_lcm.maintenance import backup_database, rotate_backup_database

        dag = SummaryDAG(self.path)
        self.addCleanup(dag.close)
        join_background_integrity_scans()
        home = self.path.parent / 'backups'
        engine = SimpleNamespace(_store=self.store, _dag=dag, backup_dir=lambda: home,
                                 rotate_backup_path=lambda: home / 'rolling.db')
        row = self.store.append('s', {'role': 'user', 'content': 'original'})
        dag.add_node(SummaryNode(session_id='s', summary='leaf', source_ids=[row]))
        with patch('hermes_lcm.maintenance.datetime') as clock:
            clock.now.return_value.strftime.return_value = '20261231_120000'
            first = backup_database(engine)['backup_path']
            self.store.append('s', {'role': 'user', 'content': 'later'})
            second = backup_database(engine)['backup_path']
        self.assertNotEqual(first, second)
        self.assertTrue(rotate_backup_database(engine)['ok'])
        for path, count in ((first, 1), (second, 2), (engine.rotate_backup_path(), 2)):
            with closing(sqlite3.connect(path)) as restored:
                self.assertEqual(restored.execute('PRAGMA integrity_check').fetchall(), [('ok',)])
                self.assertEqual(restored.execute('SELECT count(*) FROM messages').fetchone(), (count,))
                self.assertEqual(restored.execute('SELECT summary,source_ids FROM summary_nodes').fetchall(),
                                 [('leaf', str([row]))])
                self.assertEqual(restored.execute(
                    "SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'original'").fetchall(), [(row,)])

    def test_failed_snapshots_never_publish_or_delete_another_writers_temp(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from hermes_lcm.maintenance import backup_database, rotate_backup_database

        home = self.path.parent / 'backups'
        home.mkdir()
        other = home / 'rolling.db.tmp'
        other.write_bytes(b'other writer')
        engine = SimpleNamespace(_store=self.store, _dag=SimpleNamespace(_conn=self.db),
                                 backup_dir=lambda: home, rotate_backup_path=lambda: home / 'rolling.db')
        with patch.object(self.store, 'backup', side_effect=sqlite3.OperationalError('full')):
            for operation in (backup_database, rotate_backup_database):
                self.assertFalse(operation(engine)['ok'])
        self.assertEqual(list(home.iterdir()), [other])
        self.assertEqual(other.read_bytes(), b'other writer')

    def test_damaged_payloads_do_not_block_reexternalization(self):
        from hermes_lcm.config import LCMConfig
        from hermes_lcm.externalize import load_externalized_payload, maybe_externalize_payload

        options = dict(config=LCMConfig(large_output_externalization_enabled=True),
                       hermes_home=str(self.path.parent))
        content = 'original π'
        item = maybe_externalize_payload(content, force=True, **options)
        path = item['path']
        valid = path.read_bytes()
        path.unlink()
        self.assertIsNone(load_externalized_payload(path.name, **options))
        for damaged in (valid[:-1], bytes([255]), b'[]', b'{}', b'{"content":42}',
                        b'{"content":"short","content_chars":100}'):
            with self.subTest(damaged=damaged):
                path.write_bytes(damaged)
                self.assertIsNone(load_externalized_payload(path.name, **options))
                replacement = maybe_externalize_payload(content, force=True, **options)['path']
                self.assertNotEqual(path, replacement)
                self.assertEqual(load_externalized_payload(replacement.name, **options)['content'], content)
                replacement.unlink()

    def test_low_space_and_failed_index_visible_without_rescanning(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import patch

        from hermes_lcm.config import LCMConfig
        from hermes_lcm.engine import LCMEngine
        from hermes_lcm.tools import lcm_status

        engine = LCMEngine(config=LCMConfig(database_path=str(self.path)), hermes_home=str(self.path.parent))
        self.addCleanup(engine.shutdown)
        engine._session_id = 's'
        join_background_integrity_scans()
        trace = []
        engine._store.connection.set_trace_callback(trace.append)
        key = 'fts_integrity_failed:messages_fts'
        self.store.write_metadata_json([key], '{"at":123}')
        with patch('shutil.disk_usage', return_value=SimpleNamespace(free=10)) as space:
            with self.assertLogs(level='WARNING') as logs:
                engine._store.append('s', {'role': 'user', 'content': 'before failure'})
                engine._store.append('s', {'role': 'user', 'content': 'still saved'})
            self.assertEqual(space.call_count, 1)
            self.assertIn('low_disk', str(logs.output))
            status = json.loads(lcm_status({}, engine=engine))
            self.assertIn('low_disk', status['storage_warnings'])
            self.assertIn('messages_fts', status['storage_warnings'])
        with self.db:
            self.db.execute('DELETE FROM metadata WHERE key=?', (key,))
        with patch('shutil.disk_usage', return_value=SimpleNamespace(free=10**12)):
            self.assertEqual(json.loads(lcm_status({}, engine=engine))['storage_warnings'], [])
        self.assertFalse(any('integrity_check' in sql.lower() for sql in trace))

    def test_sqlite_full_releases_writer_and_preserves_original_error(self):
        pages = self.db.execute('PRAGMA page_count').fetchone()[0]
        self.assertEqual(self.db.execute(f'PRAGMA max_page_count={pages}').fetchone()[0], pages)
        self.db.execute('BEGIN')
        with self.assertRaises(sqlite3.Error) as caught:
            self.store.write_metadata_json(['huge'], 'x' * 500000)
        self.assertEqual(caught.exception.sqlite_errorcode, sqlite3.SQLITE_FULL)
        self.assertFalse(self.db.in_transaction)
        self.assertIsNone(self.store.read_metadata_json('huge'))
        self.peer.execute('BEGIN IMMEDIATE')
        self.peer.rollback()
        self.db.execute('PRAGMA max_page_count=10000')
        self.assertTrue(self.store.write_metadata_json(['retry'], '1'))

    def test_interrupted_migration_reopens_and_retries(self):
        from hermes_lcm import db_bootstrap as boot

        row = self.store.append('s', {'role': 'user', 'content': 'preserved'})
        with self.db:
            boot.set_schema_version(self.db, 2)
            self.db.execute('DELETE FROM lcm_migration_state')
        self.db.execute("""CREATE TEMP TRIGGER stop BEFORE INSERT ON lcm_migration_state
            WHEN NEW.step_name LIKE 'v4%' BEGIN SELECT RAISE(ABORT,'interrupted'); END""")
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'interrupted'):
            boot.run_versioned_migrations(self.db)
        self.store.close()
        resumed = MessageStore(self.path)
        self.addCleanup(resumed.close)
        join_background_integrity_scans()
        self.assertEqual(boot.get_schema_version(resumed.connection), boot.SCHEMA_VERSION)
        self.assertEqual(resumed.get(row)['content'], 'preserved')
        self.assertEqual(self.peer.execute('PRAGMA integrity_check').fetchall(), [('ok',)])

    def test_restart_replays_only_new_turn(self):
        from hermes_lcm.config import LCMConfig
        from hermes_lcm.engine import LCMEngine

        config = LCMConfig(database_path=str(self.path))
        messages = []
        for n in range(2):
            engine = LCMEngine(config=config, hermes_home=str(self.path.parent))
            try:
                engine.on_session_start('s', platform='cli', conversation_id='c', context_length=200000)
                messages.extend([{'role': 'user', 'content': 'repeated question'},
                                 {'role': 'assistant', 'content': f'reply {n}'}])
                engine._ingest_messages(messages)
                rows = self.store.get_session_messages('s')
                self.assertEqual([r['content'] for r in rows], [m['content'] for m in messages])
            finally:
                engine.shutdown()

    def test_fts_scope_preserves_sqlite_automatic_rollback(self):
        from hermes_lcm.db_bootstrap import _fts_repair_ownership

        self.db.execute('BEGIN')
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'UNIQUE'):
            with _fts_repair_ownership(self.db):
                self.db.execute("INSERT OR ROLLBACK INTO metadata VALUES('schema_version', '0')")
        self.assertFalse(self.db.in_transaction)
