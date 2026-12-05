"""R4 external state backup: best-effort S3 upload, no reconcile breakage."""

from predictive_agent import config
from predictive_agent import state_backup as sb


def _fake_put(endpoint, bucket, key, payload, access_key, secret_key):
    return None


def test_state_backup_uploads_small_state_files(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STATE_MODEL_FILE", str(tmp_path / "state-model.json"))
    monkeypatch.setattr(config, "ACTION_HISTORY_FILE", str(tmp_path / "action-history.json"))
    monkeypatch.setattr(config, "PREDICTIONS_FILE", str(tmp_path / "predictions.json"))
    for name in ("seasonal-state.json", "decision_model.json", "q_table.json", "remediation-budget.json"):
        (tmp_path / name).write_text('{"x": 1}', encoding="utf-8")
    (tmp_path / "state-model.json").write_text('{"chain": []}', encoding="utf-8")
    (tmp_path / "action-history.json").write_text("[]", encoding="utf-8")
    (tmp_path / "predictions.json").write_text("[]", encoding="utf-8")

    monkeypatch.setattr(sb, "put_object", _fake_put)
    backup = sb.StateBackup(
        endpoint="http://example.invalid:8333",
        bucket="bucket",
        prefix="predictive-agent/state",
        access_key="key",
        secret_key="secret",
        interval_s=1,
    )
    result = backup.maybe_backup(force=True)
    assert len(result) == 7
    assert result["predictive-agent/state/state-model.json"] == len('{"chain": []}')
    assert all(isinstance(v, int) for v in result.values())


def test_state_backup_disabled_returns_empty(tmp_path):
    backup = sb.StateBackup(
        endpoint="http://example.invalid:8333",
        bucket="bucket",
        access_key="",
        secret_key="",
    )
    assert backup.enabled() is False
    assert backup.maybe_backup(force=True) == {}


def test_state_backup_failure_is_recorded_and_does_not_raise(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STATE_MODEL_FILE", str(tmp_path / "state-model.json"))
    monkeypatch.setattr(config, "ACTION_HISTORY_FILE", str(tmp_path / "action-history.json"))
    monkeypatch.setattr(config, "PREDICTIONS_FILE", str(tmp_path / "predictions.json"))
    (tmp_path / "state-model.json").write_text("{}", encoding="utf-8")

    def boom(*args, **kwargs):
        raise RuntimeError("S3 down")

    monkeypatch.setattr(sb, "put_object", boom)
    backup = sb.StateBackup(
        endpoint="http://example.invalid:8333",
        bucket="bucket",
        access_key="key",
        secret_key="secret",
        interval_s=1,
    )
    result = backup.maybe_backup(force=True)
    assert result["predictive-agent/state/state-model.json"].startswith("error:")
