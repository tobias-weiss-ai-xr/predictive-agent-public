"""R4: external operator-state backup to the k8up SeaweedFS S3 backend.

The operator's state PVC is ReadWriteOnce and permanently mounted by the
operator pod, so k8up cannot mount it concurrently without Multi-Attach. This
module uploads the small, bounded state files directly to S3 using stdlib
AWS Signature V4. Failures are logged and never break the reconcile loop.
"""

import hashlib
import hmac
import logging
import os
import time
from datetime import datetime, timezone
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from predictive_agent import config

logger = logging.getLogger("predictive-agent")

_S3_REGION = "us-east-1"
_S3_SERVICE = "s3"
_S3_ALGORITHM = "AWS4-HMAC-SHA256"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _signing_key(secret_key: str, date_stamp: str) -> bytes:
    key = hmac.new(b"AWS4" + secret_key.encode(), date_stamp.encode(), hashlib.sha256).digest()
    key = hmac.new(key, _S3_REGION.encode(), hashlib.sha256).digest()
    key = hmac.new(key, _S3_SERVICE.encode(), hashlib.sha256).digest()
    key = hmac.new(key, b"aws4_request", hashlib.sha256).digest()
    return key


def _sigv4_headers(access_key: str, secret_key: str, host: str, path: str,
                   payload: bytes) -> dict:
    """Build AWS Signature V4 headers for a path-style S3 PUT request."""
    now = datetime.now(timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")
    payload_hash = _sha256(payload)
    signed_headers = "host;x-amz-content-sha256;x-amz-date"
    canonical_headers = (
        f"host:{host}\n"
        f"x-amz-content-sha256:{payload_hash}\n"
        f"x-amz-date:{amz_date}\n"
    )
    canonical_request = f"PUT\n{path}\n\n{canonical_headers}\n{signed_headers}\n{payload_hash}"
    scope = f"{date_stamp}/{_S3_REGION}/{_S3_SERVICE}/aws4_request"
    string_to_sign = (
        f"{_S3_ALGORITHM}\n{amz_date}\n{scope}\n{_sha256(canonical_request.encode())}"
    )
    signature = hmac.new(
        _signing_key(secret_key, date_stamp), string_to_sign.encode(), hashlib.sha256
    ).hexdigest()
    authorization = (
        f"{_S3_ALGORITHM} Credential={access_key}/{scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )
    return {
        "Authorization": authorization,
        "x-amz-content-sha256": payload_hash,
        "x-amz-date": amz_date,
    }


def put_object(endpoint: str, bucket: str, key: str, payload: bytes,
               access_key: str, secret_key: str, timeout: float = 10.0) -> None:
    """Upload one object to the path-style S3 endpoint."""
    endpoint = endpoint.rstrip("/")
    parsed = urlsplit(endpoint)
    host = parsed.netloc
    path = f"/{quote(bucket, safe='')}/{quote(key, safe='/')}"
    headers = _sigv4_headers(access_key, secret_key, host, path, payload)
    req = Request(endpoint + path, data=payload, headers=headers, method="PUT")
    with urlopen(req, timeout=timeout) as resp:
        if resp.status >= 300:
            raise RuntimeError(f"S3 PUT failed: HTTP {resp.status}")


def _state_files():
    """Small, bounded files that are worth backing up every interval."""
    directory = os.path.dirname(config.STATE_MODEL_FILE)
    return [
        config.STATE_MODEL_FILE,
        config.ACTION_HISTORY_FILE,
        config.PREDICTIONS_FILE,
        os.path.join(directory, "seasonal-state.json"),
        os.path.join(directory, "decision_model.json"),
        os.path.join(directory, "q_table.json"),
        os.path.join(directory, "remediation-budget.json"),
    ]


class StateBackup:
    """Periodic, best-effort S3 upload of the operator's small state files."""

    def __init__(self, endpoint: str = config.STATE_BACKUP_S3_ENDPOINT,
                 bucket: str = config.STATE_BACKUP_S3_BUCKET,
                 prefix: str = config.STATE_BACKUP_S3_PREFIX,
                 access_key: str = config.STATE_BACKUP_S3_ACCESS_KEY,
                 secret_key: str = config.STATE_BACKUP_S3_SECRET_KEY,
                 interval_s: int = config.STATE_BACKUP_INTERVAL_S):
        self.endpoint = endpoint.rstrip("/")
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.access_key = access_key
        self.secret_key = secret_key
        self.interval_s = max(1, int(interval_s))
        self._last_backup_at = 0.0

    def enabled(self) -> bool:
        return bool(self.access_key and self.secret_key and self.bucket)

    def maybe_backup(self, force: bool = False, now: float | None = None) -> dict:
        """Upload state files when the interval has elapsed.

        Returns ``{s3_key: bytes}`` for successful uploads, or ``{s3_key: error}``
        for failures. Never raises.
        """
        if not self.enabled():
            return {}
        now = time.time() if now is None else float(now)
        if not force and now - self._last_backup_at < self.interval_s:
            return {}
        results: dict[str, int | str] = {}
        for path in _state_files():
            if not os.path.exists(path):
                continue
            try:
                with open(path, "rb") as fh:
                    payload = fh.read()
                key = f"{self.prefix}/{os.path.basename(path)}"
                put_object(
                    self.endpoint, self.bucket, key, payload,
                    self.access_key, self.secret_key,
                )
                results[key] = len(payload)
            except Exception as e:  # noqa: BLE001 - backup must never break reconcile
                key = f"{self.prefix}/{os.path.basename(path)}"
                results[key] = f"error: {e}"
                logger.warning("State backup failed for %s: %s", path, e)
        self._last_backup_at = now
        if results:
            ok = sum(isinstance(v, int) for v in results.values())
            logger.info("State backup uploaded %d/%d files", ok, len(results))
        return results
