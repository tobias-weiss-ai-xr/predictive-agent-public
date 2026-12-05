"""Persist per-deployment remediation budgets across operator restarts."""

from predictive_agent.persistence import StateStore
from predictive_agent.remediator import RemediationManager


def test_state_store_roundtrips_budget_state(tmp_path):
    store = StateStore(state_model_file=str(tmp_path / "state-model.json"))
    data = {
        "deployment_budgets": {
            "openedusuite/intercom-service/pod_restart": 1,
            "openedusuite/snipeit/pod_restart": 1,
        },
        "budget_holds": 3,
    }
    store.save_remediation_budget(data)
    assert store.load_remediation_budget() == data


def test_state_store_ignores_missing_and_corrupt_budget(tmp_path):
    store = StateStore(state_model_file=str(tmp_path / "state-model.json"))
    assert store.load_remediation_budget() is None
    (tmp_path / "remediation-budget.json").write_text("not-json", encoding="utf-8")
    assert store.load_remediation_budget() is None


def test_manager_restore_parses_serialized_keys():
    manager = RemediationManager()
    restored = manager.restore_deployment_budgets(
        {"ns/dep/pod_restart": 1}, holds=2
    )
    assert restored == 1
    assert manager.deployment_budget_usage() == {"ns/dep/pod_restart": 1}
    assert manager.budget_holds == 2


def test_manager_restore_rejects_bad_entries():
    manager = RemediationManager()
    restored = manager.restore_deployment_budgets(
        {"bad": 1, "ns/dep/act": "x"}, holds=-1
    )
    assert restored == 0
    assert manager.deployment_budget_usage() == {}
    assert manager.budget_holds == 0
