"""Synchronize acquisition data after the local recording service exits."""
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DATA = 'research_sync/recordings/'
COMMIT = '計測ソフト終了時の記録を保存'
MERGE = '計測記録と origin/main の更新を統合'


class SyncError(RuntimeError):
    pass


def sync_recordings(root=ROOT):
    def git(*args, paths=None):
        result = subprocess.run(
            ['git', '--literal-pathspecs', *args], cwd=root,
            input=paths, capture_output=True, timeout=300,
            env={**os.environ, 'GIT_TERMINAL_PROMPT': '0', 'GCM_INTERACTIVE': 'never',
                 'GIT_MERGE_AUTOEDIT': 'no'},
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if result.returncode:
            detail = (result.stderr or result.stdout).decode('utf-8', 'replace')
            raise SyncError(f'git {args[0]} に失敗しました。\n{detail[-800:]}')
        return result.stdout.decode('utf-8', 'replace').strip('\r\n')

    if git('rev-parse', '--show-prefix') or git('branch', '--show-current') != 'main':
        raise SyncError('自動同期は計測リポジトリの main ブランチ専用です。')
    git_dir = Path(git('rev-parse', '--absolute-git-dir'))
    if any((git_dir / name).exists() for name in (
            'MERGE_HEAD', 'CHERRY_PICK_HEAD', 'REVERT_HEAD', 'rebase-merge', 'rebase-apply', 'sequencer')):
        raise SyncError('進行中の Git 操作を手動で完了してください。')

    # Only new or modified recording files. Never stage local deletions or other work.
    changed = git('ls-files', '-z', '-o', '--exclude-standard', '--', DATA)
    changed += git('diff', 'HEAD', '--name-only', '--no-renames', '--diff-filter=AM',
                   '-z', '--', DATA)
    files = [p for p in changed.split('\0')
             if (p == DATA + 'naming_preferences.json' or
                 p.startswith((DATA + 'saved/', DATA + 'session-')))
             and (root / p).is_file() and not (root / p).is_symlink()
             and not p.endswith(('.control-token', '.request', '.log'))]
    if files:
        paths = ('\0'.join(files) + '\0').encode()
        spec = ['--pathspec-from-file=-', '--pathspec-file-nul']
        git('add', *spec, paths=paths)
        git('commit', '--only', '-m', COMMIT, *spec, paths=paths)

    # Fetch separately so offline commits survive and rejected pushes can be retried.
    for attempt in range(2):
        git('fetch', 'origin', 'refs/heads/main:refs/remotes/origin/main')
        ahead = git('log', '--format=%s', 'origin/main..HEAD').splitlines()
        if any(subject not in (COMMIT, MERGE) for subject in ahead):
            raise SyncError('計測以外の未送信コミットがあります。内容を確認して手動で同期してください。')
        if git('rev-list', '-1', 'HEAD..origin/main'):
            if git('diff', '--cached', '--name-only'):
                raise SyncError('ステージ済みの変更があるため、自動マージを保留しました。')
            try:
                git('merge', '--ff', '--no-edit', '--no-autostash', '-m', MERGE, 'origin/main')
            except SyncError:
                conflicts = git('diff', '--name-only', '--diff-filter=U', '-z')
                if conflicts:
                    names = '\n'.join(conflicts.rstrip('\0').split('\0')[:8])
                    raise SyncError('競合のためプッシュを停止しました。両方の履歴は残っています。\n'
                                    '内容を確認し、競合を解消してコミット・プッシュしてください。\n' + names)
                raise
        if not ahead:
            return
        try:
            git('push', 'origin', 'HEAD:refs/heads/main')
            return
        except SyncError:
            if attempt:
                raise
