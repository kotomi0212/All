from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
import asyncio
import queue

from .recording_sync import DATA, SyncError, sync_recordings
from .control_app import ControlApp


def git(repo, *args):
    return subprocess.run(['git', *args], cwd=repo, check=True, capture_output=True,
                          encoding='utf-8').stdout.strip()


class SyncTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.remote, self.local, self.other = [base / name for name in ('remote', 'pc', 'other')]
        git(base, 'init', '--bare', '-b', 'main', 'remote')
        for repo in (self.local, self.other):
            git(base, 'clone', str(self.remote), repo.name)
            git(repo, 'config', 'user.name', 'Test')
            git(repo, 'config', 'user.email', 'test@example.org')
            git(repo, 'config', 'commit.gpgsign', 'false')
            if repo == self.local:
                self.save(repo, DATA + 'naming_preferences.json', 'base')
        self.path = DATA + 'session-1/events.jsonl'

    def save(self, repo, name, value):
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
        git(repo, 'add', name)
        git(repo, 'commit', '-m', 'test')
        git(repo, 'push', 'origin', 'main')

    def test_merge_and_scope(self):
        self.save(self.other, 'analysis.txt', 'remote')
        path = self.local / self.path
        path.parent.mkdir()
        path.write_text('data')
        (path.parent / '.control-token').write_text('private')
        (self.local / 'notes').write_text('draft')
        sync_recordings(self.local)
        self.assertEqual(git(self.remote, 'show', 'main:' + self.path), 'data')
        self.assertEqual((self.local / 'analysis.txt').read_text(), 'remote')
        self.assertNotIn('notes', git(self.remote, 'ls-tree', '-r', 'main'))
        self.assertNotIn('control-token', git(self.remote, 'ls-tree', '-r', 'main'))
        sync_recordings(self.local)

    def test_conflict(self):
        name = DATA + 'naming_preferences.json'
        self.save(self.other, name, 'theirs')
        (self.local / name).write_text('ours')
        with self.assertRaisesRegex(SyncError, '競合'):
            sync_recordings(self.local)
        self.assertEqual(git(self.local, 'show', 'HEAD:' + name), 'ours')
        self.assertEqual(git(self.remote, 'show', 'main:' + name), 'theirs')
        self.assertEqual(git(self.local, 'diff', '--name-only', '--diff-filter=U'), name)

    def test_offline_retry_preserves_staging(self):
        (self.local / 'notes').write_text('draft')
        git(self.local, 'add', 'notes')
        name = DATA + 'naming_preferences.json'
        (self.local / name).write_text('new')
        git(self.local, 'remote', 'set-url', 'origin', '../missing')
        with self.assertRaises(SyncError):
            sync_recordings(self.local)
        self.assertEqual(git(self.local, 'show', 'HEAD:' + name), 'new')
        git(self.local, 'remote', 'set-url', 'origin', str(self.remote))
        sync_recordings(self.local)
        self.assertEqual(git(self.remote, 'show', 'main:' + name), 'new')
        self.assertEqual(git(self.local, 'diff', '--cached', '--name-only'), 'notes')


class ShutdownTests(unittest.TestCase):
    def test_other_window_recording(self):
        app = Mock(connection_task=None, server_process=None, events=queue.Queue())
        with patch('research_sync.control_app.sync_recordings') as sync:
            asyncio.run(ControlApp.close_async(app))
        sync.assert_not_called()
        self.assertEqual(app.events.get_nowait()[0], 'sync_failed')

    def test_sync_after_wait(self):
        app = Mock(connection_task=None, events=queue.Queue())
        steps = []
        app.server_process.wait.side_effect = lambda timeout: steps.append('wait')
        with patch('research_sync.control_app.sync_recordings', side_effect=lambda: steps.append('sync')):
            asyncio.run(ControlApp.close_async(app))
        self.assertEqual(steps, ['wait', 'sync'])
        self.assertEqual(list(app.events.queue), [('syncing', None), ('closed', None)])
