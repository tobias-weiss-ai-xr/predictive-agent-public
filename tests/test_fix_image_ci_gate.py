"""Tests for the FixImageAction gitops CI gate (R2-T3).

The gitops mode must not commit/push a manifest edit until a configured CI
gate (``FIX_IMAGE_GITOPS_CI_GATE`` / ``gitops_ci_gate``) passes:

- gate passes  -> manifest committed (exactly one new commit)
- gate fails   -> repo unchanged (manifest restored, no commit), failure reported
- gate empty   -> gate disabled, commit proceeds as before
- dry-run      -> simulation only: the gate is never run, nothing is written

Real temp git repos are used (no git mocking) so staging/commit/rollback
behaviour is exercised end to end; only the kubectl deployment lookup is mocked.
"""

from __future__ import annotations

import subprocess
from unittest.mock import patch

import pytest

from predictive_agent.actions.fix_image import FixImageAction
from predictive_agent.remediator import ActionContext

OLD_IMAGE = "172.25.24.36:5001/open-webui/open-webui@sha256:old"
NEW_IMAGE = "172.25.24.36:5001/openedusuite-nix/open-webui:v0.13.3-nix"

MANIFEST = (
    "apiVersion: apps/v1\n"
    "kind: Deployment\n"
    "metadata:\n"
    "  name: open-webui\n"
    "spec:\n"
    "  template:\n"
    "    spec:\n"
    "      containers:\n"
    f"      - name: open-webui\n"
    f"        image: {OLD_IMAGE}\n"
)

TARGETS = [
    {
        "namespace": "llm",
        "deployment": "open-webui",
        "container": "open-webui",
        "image": NEW_IMAGE,
        "mode": "gitops",
    }
]


class GitRepo:
    """Tiny wrapper around a real temp git checkout used as a gitops repo."""

    def __init__(self, path):
        self.path = path

    def git(self, *args, check=True):
        res = subprocess.run(
            ["git", "-C", str(self.path), *args],
            capture_output=True, text=True, check=check,
        )
        return res

    def commit_count(self) -> int:
        return int(self.git("rev-list", "--count", "HEAD").stdout.strip())

    def manifest_text(self) -> str:
        return (self.path / "deploy.yaml").read_text()

    def is_clean(self) -> bool:
        return self.git("status", "--porcelain").stdout.strip() == ""


@pytest.fixture()
def gitops_repo(tmp_path):
    """A real git repo with one committed manifest holding a single image line."""
    repo = GitRepo(tmp_path / "gitops")
    repo.path.mkdir()
    repo.git("init", "-q")
    repo.git("config", "user.email", "agent@example.com")
    repo.git("config", "user.name", "Predictive Agent")
    (repo.path / "deploy.yaml").write_text(MANIFEST)
    repo.git("add", "deploy.yaml")
    repo.git("commit", "-q", "-m", "initial manifest")
    return repo


def _action(repo, gate):
    return FixImageAction(
        targets=TARGETS,
        enabled=True,
        require_log_signature=False,
        gitops_repo_dir=str(repo.path),
        gitops_manifest="deploy.yaml",
        gitops_branch="main",
        gitops_push=False,
        gitops_ci_gate=gate,
    )


def _execute(action):
    with patch("predictive_agent.actions.fix_image.resolve_deployment_name") as mock_res:
        mock_res.return_value = "open-webui"
        return action.execute("open-webui-x", ActionContext(namespace="llm", dry_run=False))


class TestGitOpsCIGate:
    def test_passing_gate_commits_exactly_once(self, gitops_repo):
        before = gitops_repo.commit_count()
        res = _execute(_action(gitops_repo, "true"))
        assert res.success is True
        assert gitops_repo.commit_count() == before + 1  # exactly one new commit
        new_text = gitops_repo.manifest_text()
        assert NEW_IMAGE in new_text
        assert OLD_IMAGE not in new_text
        assert "CI gate passed" in res.message
        assert gitops_repo.is_clean()

    def test_failing_gate_restores_manifest_and_skips_commit(self, gitops_repo):
        before = gitops_repo.commit_count()
        res = _execute(_action(gitops_repo, "false"))
        assert res.success is False
        assert "gate failed" in res.message
        assert gitops_repo.commit_count() == before  # no new commit
        assert gitops_repo.manifest_text() == MANIFEST  # original image restored
        assert gitops_repo.is_clean()  # index/worktree cleaned, nothing staged

    def test_empty_gate_is_disabled_and_commits(self, gitops_repo):
        before = gitops_repo.commit_count()
        res = _execute(_action(gitops_repo, ""))
        assert res.success is True
        assert gitops_repo.commit_count() == before + 1
        assert NEW_IMAGE in gitops_repo.manifest_text()
        assert "CI gate passed" not in res.message

    def test_dry_run_never_runs_the_gate(self, gitops_repo):
        before = gitops_repo.commit_count()
        action = _action(gitops_repo, "false")  # gate would fail if it ran
        with patch("predictive_agent.actions.fix_image.resolve_deployment_name") as mock_res, \
                patch("predictive_agent.actions.fix_image.subprocess.run") as mock_run:
            mock_res.return_value = "open-webui"
            res = action.execute("open-webui-x", ActionContext(namespace="llm", dry_run=True))
        assert res.dry_run is True
        assert res.success is True
        assert mock_run.call_count == 0  # simulation-only: nothing executed
        assert gitops_repo.commit_count() == before
        assert gitops_repo.manifest_text() == MANIFEST

    def test_gate_runs_from_the_repo_directory(self, gitops_repo):
        # `test -f deploy.yaml` only succeeds when the cwd is the repo root.
        res = _execute(_action(gitops_repo, "test -f deploy.yaml"))
        assert res.success is True
        assert NEW_IMAGE in gitops_repo.manifest_text()

    def test_gate_sees_the_staged_edit_before_commit(self, gitops_repo):
        # A realistic gate: inspect the staged diff for the new image ref.
        gate = f"git diff --cached -- deploy.yaml | grep -q {NEW_IMAGE}"
        res = _execute(_action(gitops_repo, gate))
        assert res.success is True
        assert gitops_repo.commit_count() == 2

    def test_gate_default_comes_from_environment(self, gitops_repo, monkeypatch):
        monkeypatch.setenv("FIX_IMAGE_GITOPS_CI_GATE", "true")
        action = FixImageAction(
            targets=TARGETS,
            enabled=True,
            require_log_signature=False,
            gitops_repo_dir=str(gitops_repo.path),
            gitops_manifest="deploy.yaml",
            gitops_branch="main",
            gitops_push=False,
        )
        assert action.gitops_ci_gate == "true"
        res = _execute(action)
        assert res.success is True
        assert "CI gate passed" in res.message

    def test_explicit_gate_overrides_environment(self, gitops_repo, monkeypatch):
        monkeypatch.setenv("FIX_IMAGE_GITOPS_CI_GATE", "true")
        action = _action(gitops_repo, "false")
        assert action.gitops_ci_gate == "false"
        res = _execute(action)
        assert res.success is False
        assert gitops_repo.manifest_text() == MANIFEST

    def test_failing_gate_reports_gate_output(self, gitops_repo):
        res = _execute(_action(gitops_repo, 'echo "lint: image not allowed" >&2; exit 1'))
        assert res.success is False
        assert "gitops CI gate failed" in res.message
        assert "lint: image not allowed" in res.message
