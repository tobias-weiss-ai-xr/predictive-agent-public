"""Tests for the FixImageAction target allowlist (R3-P1T5).

A ``FIX_IMAGE_TARGETS`` mapping declares *how* to fix a deployment; it must not
by itself be permission to touch it. R3-P1T5 adds a second, independent
operator declaration — ``FIX_IMAGE_TARGET_ALLOWLIST`` (comma-separated
``namespace/deployment`` or bare ``deployment`` names) — and ``should_execute``
returns False unless the pod's owning deployment is both mapped and
allowlisted, and ``FIX_IMAGE_ENABLED`` is true.

Covers:
- parsing: whitespace, duplicates, malformed entries, bare deployment names
- allowlisted target executes (dry-run and review-approved)
- non-allowlisted target is skipped by ``should_execute`` *and* by ``execute``
  (the POMDP planner path bypasses ``should_execute``)
- empty allowlist (the default) skips everything
- the action stays destructive tier / review-gated — the allowlist never
  auto-approves anything, and intercom-service is NOT allowlisted
- the gitops CI gate still runs for an allowlisted target (R2-T3 unchanged)
"""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, patch

import pytest

from predictive_agent.actions.fix_image import (
    FixImageAction,
    is_allowlisted,
    parse_target_allowlist,
)
from predictive_agent.remediator import (
    ActionContext,
    RemediationManager,
    RemediationOutcome,
)

OLD_IMAGE = "172.25.24.36:5001/open-webui/open-webui@sha256:old"
NEW_IMAGE = "172.25.24.36:5001/openedusuite-nix/open-webui:v0.13.3-nix"
INTERCOM_IMAGE = "172.25.24.36:5001/intercom/intercom-service:v2.1.0"

TARGETS = [
    {
        "namespace": "llm",
        "deployment": "open-webui",
        "container": "open-webui",
        "image": NEW_IMAGE,
        "mode": "patch",
    },
    {
        # Declared mapping but deliberately NOT allowlisted: a mapping alone
        # must never be enough (the R3-P1T5 finding).
        "namespace": "default",
        "deployment": "intercom-service",
        "container": "intercom-service",
        "image": INTERCOM_IMAGE,
        "mode": "patch",
    },
]


def _pod(namespace="llm", name="open-webui-x", node_name="clrz14-07"):
    return MagicMock(namespace=namespace, name=name, node_name=node_name,
                     state="FAILED", restart_count=52)


def _action(allowlist="llm/open-webui", **kwargs):
    kwargs.setdefault("targets", TARGETS)
    kwargs.setdefault("enabled", True)
    kwargs.setdefault("require_log_signature", False)
    return FixImageAction(target_allowlist=allowlist, **kwargs)


def _should_execute(action, pod=None):
    pod = pod or _pod()
    with patch("predictive_agent.actions.fix_image.resolve_deployment_name") as mock_res:
        mock_res.return_value = "open-webui" if pod.namespace == "llm" else "intercom-service"
        return action.should_execute(pod, None, 0.9)


def _execute(action, pod="open-webui-x", namespace="llm", dry_run=True):
    with patch("predictive_agent.actions.fix_image.resolve_deployment_name") as mock_res:
        mock_res.return_value = "open-webui" if namespace == "llm" else "intercom-service"
        return action.execute(pod, ActionContext(namespace=namespace, dry_run=dry_run))


class TestAllowlistParsing:
    def test_none_and_empty_parse_to_nothing(self):
        assert parse_target_allowlist(None) == ()
        assert parse_target_allowlist("") == ()

    def test_whitespace_around_entries_is_ignored(self):
        assert parse_target_allowlist("  llm/open-webui ,  default/intercom-service  ") == (
            "llm/open-webui",
            "default/intercom-service",
        )

    def test_whitespace_around_the_separator_is_ignored(self):
        assert parse_target_allowlist(" llm / open-webui ") == ("llm/open-webui",)

    def test_trailing_and_empty_entries_are_dropped(self):
        assert parse_target_allowlist("llm/open-webui,,default/api,") == (
            "llm/open-webui",
            "default/api",
        )

    def test_duplicates_collapse(self):
        assert parse_target_allowlist("llm/open-webui,llm/open-webui") == ("llm/open-webui",)

    def test_bare_deployment_name(self):
        assert parse_target_allowlist("open-webui") == ("open-webui",)

    def test_iterable_input_is_accepted(self):
        assert parse_target_allowlist([" llm/open-webui", "api"]) == ("llm/open-webui", "api")

    def test_malformed_entries_never_match_everything(self):
        # "llm/" and "/webui" are dropped: a typo must not become allow-all.
        allowlist = parse_target_allowlist("llm/,/webui")
        assert allowlist == ()
        assert is_allowlisted(allowlist, "llm", "webui") is False

    def test_matching_rules(self):
        allowlist = parse_target_allowlist("llm/open-webui, api")
        assert is_allowlisted(allowlist, "llm", "open-webui") is True
        assert is_allowlisted(allowlist, "default", "open-webui") is False  # ns-scoped entry
        assert is_allowlisted(allowlist, "llm", "api") is True  # bare name: any namespace
        assert is_allowlisted(allowlist, "llm", "ollama") is False
        assert is_allowlisted(allowlist, "llm", "") is False

    def test_empty_allowlist_matches_nothing(self):
        assert is_allowlisted((), "llm", "open-webui") is False
        assert is_allowlisted(None, "llm", "open-webui") is False


class TestShouldExecuteAllowlist:
    def test_allowlisted_target_is_eligible(self):
        assert _should_execute(_action("llm/open-webui")) is True

    def test_bare_deployment_entry_is_eligible(self):
        assert _should_execute(_action("open-webui")) is True

    def test_non_allowlisted_target_is_skipped(self):
        action = _action("llm/open-webui")
        assert _should_execute(action, _pod(namespace="default", name="intercom-service-x")) is False

    def test_intercom_service_is_not_auto_enabled(self):
        # Explicitly listed in the mapping, absent from the allowlist -> skipped.
        action = _action("")
        assert action.target_allowlist == ()
        assert _should_execute(action, _pod(namespace="default", name="intercom-service-x")) is False

    def test_empty_allowlist_skips_all(self):
        action = _action("")
        assert _should_execute(action) is False
        assert _should_execute(action, _pod(namespace="default", name="intercom-service-x")) is False

    def test_still_requires_enabled(self):
        action = _action("llm/open-webui", enabled=False)
        assert action.should_execute(_pod(), None, 0.9) is False

    def test_env_allowlist_is_honoured(self, monkeypatch):
        monkeypatch.setenv("FIX_IMAGE_TARGET_ALLOWLIST", " llm/open-webui ")
        action = FixImageAction(targets=TARGETS, enabled=True, require_log_signature=False)
        assert action.target_allowlist == ("llm/open-webui",)
        assert _should_execute(action) is True

    def test_env_allowlist_empty_skips_all(self, monkeypatch):
        monkeypatch.setenv("FIX_IMAGE_TARGET_ALLOWLIST", "")
        action = FixImageAction(targets=TARGETS, enabled=True, require_log_signature=False)
        assert action.target_allowlist == ()
        assert _should_execute(action) is False

    def test_explicit_allowlist_beats_environment(self, monkeypatch):
        monkeypatch.setenv("FIX_IMAGE_TARGET_ALLOWLIST", "llm/open-webui")
        action = _action("")
        assert action.target_allowlist == ()
        assert _should_execute(action) is False

    def test_default_allowlist_is_empty_on_the_config_path(self, monkeypatch):
        # The production wiring (bootstrap) never injects targets: the
        # allowlist comes from the environment and defaults to empty.
        monkeypatch.delenv("FIX_IMAGE_TARGET_ALLOWLIST", raising=False)
        monkeypatch.setattr("predictive_agent.config.FIX_IMAGE_TARGETS", TARGETS, raising=False)
        action = FixImageAction(enabled=True, require_log_signature=False)
        assert action.target_allowlist == ()
        assert _should_execute(action) is False

    def test_injected_mapping_declares_its_own_allowlist(self, monkeypatch):
        """Back-compat for programmatic wiring (embedders/unit tests).

        When the mapping itself is injected via ``targets=...`` and no allowlist
        is configured anywhere, the injected mapping doubles as the operator's
        allowlist — injection is code, not configuration, and it is already an
        explicit per-deployment declaration. The config path used in production
        (previous test) stays deny-by-default.
        """
        monkeypatch.delenv("FIX_IMAGE_TARGET_ALLOWLIST", raising=False)
        action = FixImageAction(targets=TARGETS, enabled=True, require_log_signature=False)
        assert action.target_allowlist == ("llm/open-webui", "default/intercom-service")
        assert _should_execute(action) is True


class TestExecuteAllowlist:
    @patch("predictive_agent.actions.fix_image.subprocess.run")
    def test_allowlisted_target_executes_in_dry_run(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout=OLD_IMAGE, stderr="")
        res = _execute(_action("llm/open-webui"), dry_run=True)
        assert res.success is True
        assert res.dry_run is True
        assert "--dry-run" in res.command
        assert NEW_IMAGE in res.command

    @patch("predictive_agent.actions.fix_image.subprocess.run")
    def test_non_allowlisted_target_is_refused_by_execute(self, mock_run):
        # execute() re-checks the allowlist: the POMDP planner path never calls
        # should_execute(), so this is the last line of defence.
        action = _action("llm/open-webui")
        res = _execute(action, pod="intercom-service-x", namespace="default", dry_run=False)
        assert res.success is False
        assert "FIX_IMAGE_TARGET_ALLOWLIST" in res.message
        assert mock_run.call_count == 0  # nothing was executed at all

    @patch("predictive_agent.actions.fix_image.subprocess.run")
    def test_empty_allowlist_refuses_every_target(self, mock_run):
        res = _execute(_action(""), dry_run=False)
        assert res.success is False
        assert "FIX_IMAGE_TARGET_ALLOWLIST" in res.message
        assert mock_run.call_count == 0


class TestReviewGateUnchanged:
    """The allowlist narrows *what* may run; it never lowers the review bar."""

    def test_action_stays_destructive_and_reversible(self):
        action = _action("llm/open-webui")
        assert action.risk_tier == "destructive"
        assert action.name == "fix_image"

    @patch("predictive_agent.actions.fix_image.FixImageAction._log_matches")
    @patch("predictive_agent.actions.fix_image.resolve_deployment_name")
    def test_allowlisted_target_is_deferred_for_review(self, mock_res, mock_log):
        mock_res.return_value = "open-webui"
        mock_log.return_value = True
        action = _action("llm/open-webui", require_log_signature=True)
        rem = RemediationManager(dry_run=True, risk_threshold=0.1, review_tier="moderate")
        rem.register_action(action)
        results = rem.evaluate(_pod(), None, risk_score=0.95)
        assert results[0].outcome == RemediationOutcome.REVIEW_REQUIRED.value
        assert len(rem.list_reviews()) == 1

    @patch("predictive_agent.actions.fix_image.FixImageAction._log_matches")
    @patch("predictive_agent.actions.fix_image.resolve_deployment_name")
    def test_non_allowlisted_target_never_reaches_the_review_queue(self, mock_res, mock_log):
        mock_res.return_value = "intercom-service"
        mock_log.return_value = True
        action = _action("llm/open-webui", require_log_signature=True)
        rem = RemediationManager(dry_run=True, risk_threshold=0.1, review_tier="moderate")
        rem.register_action(action)
        results = rem.evaluate(
            _pod(namespace="default", name="intercom-service-x"), None, risk_score=0.95
        )
        assert results[0].outcome == RemediationOutcome.SKIPPED.value
        assert rem.list_reviews() == []


MANIFEST = (
    "apiVersion: apps/v1\n"
    "kind: Deployment\n"
    "metadata:\n"
    "  name: open-webui\n"
    "spec:\n"
    "  template:\n"
    "    spec:\n"
    "      containers:\n"
    "      - name: open-webui\n"
    f"        image: {OLD_IMAGE}\n"
)


class TestCIGateStillApplies:
    """R2-T3 behaviour is unchanged: an allowlisted gitops target still needs
    a passing CI gate before anything is committed."""

    @pytest.fixture()
    def gitops_repo(self, tmp_path):
        repo = tmp_path / "gitops"
        repo.mkdir()
        subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "agent@example.com"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "Predictive Agent"], check=True)
        (repo / "deploy.yaml").write_text(MANIFEST)
        subprocess.run(["git", "-C", str(repo), "add", "deploy.yaml"], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "initial manifest"], check=True)
        return repo

    def _gitops_action(self, repo, gate):
        return FixImageAction(
            targets=[
                {
                    "namespace": "llm",
                    "deployment": "open-webui",
                    "container": "open-webui",
                    "image": NEW_IMAGE,
                    "mode": "gitops",
                }
            ],
            enabled=True,
            require_log_signature=False,
            gitops_repo_dir=str(repo),
            gitops_manifest="deploy.yaml",
            gitops_branch="main",
            gitops_push=False,
            gitops_ci_gate=gate,
            target_allowlist="llm/open-webui",
        )

    def _commit_count(self, repo) -> int:
        res = subprocess.run(
            ["git", "-C", str(repo), "rev-list", "--count", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return int(res.stdout.strip())

    def test_allowlisted_target_commits_after_the_gate_passes(self, gitops_repo):
        action = self._gitops_action(gitops_repo, "true")
        res = _execute(action, dry_run=False)
        assert res.success is True
        assert "CI gate passed" in res.message
        assert self._commit_count(gitops_repo) == 2

    def test_failing_gate_still_blocks_the_commit(self, gitops_repo):
        action = self._gitops_action(gitops_repo, "false")
        res = _execute(action, dry_run=False)
        assert res.success is False
        assert "gate failed" in res.message
        assert self._commit_count(gitops_repo) == 1
        assert (gitops_repo / "deploy.yaml").read_text() == MANIFEST
