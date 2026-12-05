"""State persistence to PVC (JSON files)."""

import json
import os
import threading

from predictive_agent.config import ACTION_HISTORY_FILE, PREDICTIONS_FILE
from predictive_agent.markov import MarkovChain


class StateStore:
    """Save/load Markov chain state and predictions to JSON files.

    Creates parent directories on save and returns sensible defaults when
    loading from nonexistent or corrupted files.

    Thread-safe: all save/load operations are guarded by an internal lock.
    """

    def __init__(self, state_model_file, predictions_file=PREDICTIONS_FILE,
                 action_history_file=ACTION_HISTORY_FILE):
        self.state_model_file = state_model_file
        self.predictions_file = predictions_file
        self.action_history_file = action_history_file
        self._lock = threading.Lock()

    def save_markov(self, chain):
        """Persist a MarkovChain to the state-model JSON file (atomic write)."""
        with self._lock:
            self._ensure_dir(self.state_model_file)
            self._atomic_write(self.state_model_file, chain.to_dict())

    def load_markov(self):
        """Load a MarkovChain from file; return a fresh chain if missing/corrupt."""
        with self._lock:
            if not os.path.exists(self.state_model_file):
                return MarkovChain()
            try:
                with open(self.state_model_file, encoding="utf-8") as f:
                    return MarkovChain.from_dict(json.load(f))
            except (json.JSONDecodeError, OSError, ValueError):
                # Corrupted state file (e.g. truncated write on PVC eviction);
                # fall back to a fresh chain rather than crashing the operator.
                return MarkovChain()

    def save_predictions(self, predictions):
        """Persist predictions (list of dicts) to the predictions JSON file (atomic write)."""
        with self._lock:
            self._ensure_dir(self.predictions_file)
            self._atomic_write(self.predictions_file, predictions)

    def load_predictions(self):
        """Load predictions from file; return an empty list if missing/corrupt."""
        with self._lock:
            if not os.path.exists(self.predictions_file):
                return []
            try:
                with open(self.predictions_file, encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError, ValueError):
                # Corrupted predictions file; fall back to empty list.
                return []

    def save_action_history(self, entries):
        """Persist structured remediation/action history (atomic JSON write)."""
        with self._lock:
            self._ensure_dir(self.action_history_file)
            self._atomic_write(self.action_history_file, entries)

    def load_action_history(self):
        """Load persisted action history; [] if missing/corrupt or not a list."""
        with self._lock:
            if not os.path.exists(self.action_history_file):
                return []
            try:
                with open(self.action_history_file, encoding="utf-8") as f:
                    value = json.load(f)
                return value if isinstance(value, list) else []
            except (json.JSONDecodeError, OSError, ValueError):
                return []

    def _decision_model_file(self):
        """Path for the POMDP decision model's learned action transitions."""
        directory = os.path.dirname(self.state_model_file)
        return os.path.join(directory, "decision_model.json")

    def save_decision_model(self, data):
        """Persist the decision model's learned action counts (atomic write)."""
        with self._lock:
            self._ensure_dir(self._decision_model_file())
            self._atomic_write(self._decision_model_file(), data)

    def load_decision_model(self):
        """Load the decision model dict; return None if missing/corrupt."""
        path = self._decision_model_file()
        with self._lock:
            if not os.path.exists(path):
                return None
            try:
                with open(path, encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError, ValueError):
                return None

    def _q_table_file(self):
        """Path for the Q-learning policy's learned Q-table (#8)."""
        directory = os.path.dirname(self.state_model_file)
        return os.path.join(directory, "q_table.json")

    def save_q_table(self, data):
        """Persist the Q-learning policy's Q-table (atomic write)."""
        with self._lock:
            self._ensure_dir(self._q_table_file())
            self._atomic_write(self._q_table_file(), data)

    def load_q_table(self):
        """Load the Q-table dict; return None if missing/corrupt."""
        path = self._q_table_file()
        with self._lock:
            if not os.path.exists(path):
                return None
            try:
                with open(path, encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError, ValueError):
                return None

    def _seasonal_file(self):
        """Path for the persisted Holt-Winters warm-up/fitted state.

        Kept out of state-model.json because that file is rewritten every
        reconcile cycle while this blob is much larger and only needs a slow
        cadence; a daily fit needs ~30h of samples, so losing it to a
        redeploy means the daily seasonal model can never warm up.
        """
        directory = os.path.dirname(self.state_model_file)
        return os.path.join(directory, "seasonal-state.json")

    def save_seasonal(self, data):
        """Persist seasonal model state (atomic write)."""
        with self._lock:
            self._ensure_dir(self._seasonal_file())
            self._atomic_write(self._seasonal_file(), data)

    def load_seasonal(self):
        """Load seasonal model state; return {} if missing/corrupt/not a dict."""
        path = self._seasonal_file()
        with self._lock:
            if not os.path.exists(path):
                return {}
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
            except (json.JSONDecodeError, OSError, ValueError):
                return {}
            return data if isinstance(data, dict) else {}


    def _remediation_budget_file(self):
        """Path for the persisted per-deployment remediation budget state."""
        directory = os.path.dirname(self.state_model_file)
        return os.path.join(directory, "remediation-budget.json")

    def save_remediation_budget(self, data):
        """Persist deployment-budget usage/holds atomically."""
        with self._lock:
            self._ensure_dir(self._remediation_budget_file())
            self._atomic_write(self._remediation_budget_file(), data)

    def load_remediation_budget(self):
        """Load deployment-budget state; return None if missing/corrupt."""
        path = self._remediation_budget_file()
        with self._lock:
            if not os.path.exists(path):
                return None
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
            except (json.JSONDecodeError, OSError, ValueError):
                return None
            return data if isinstance(data, dict) else None
    @staticmethod
    def _ensure_dir(path):
        """Create the parent directory of ``path`` if it does not exist."""
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

    @staticmethod
    def _atomic_write(path, data):
        """Write JSON atomically: write to a temp file then os.replace.

        This prevents readers from observing a half-written (corrupted) file
        if the process is killed mid-write, e.g. during pod eviction.
        Uses a unique temp file per write to avoid collisions under concurrent
        access (the public save_* methods hold a lock, but the uniqueness
        also protects callers that bypass the lock).
        """
        tmp_path = f"{path}.tmp.{threading.get_ident()}.{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp_path, path)
