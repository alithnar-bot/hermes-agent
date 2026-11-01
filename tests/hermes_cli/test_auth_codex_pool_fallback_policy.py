"""The pool-only fallback of ``resolve_codex_runtime_credentials`` obeys the pool's own policy.

When the singleton (``providers.openai-codex.tokens``) is empty, the resolver serves a row from
``credential_pool.openai-codex`` (#32992). That fallback used to check only "has a token and no
future ``last_error_reset_at``": a DEAD row (refresh grant rejected) or a row benched by a recent
401 was served again, and an access token whose JWT ``exp`` had already passed went out on the
wire unrefreshed, guaranteeing an HTTP 401 ``token_expired``. These tests pin that the fallback
refreshes an expired row through the pool's single-use refresh machinery or fails closed, never
serves an excluded row, and stays a pure read for status callers.
"""

from __future__ import annotations

import base64
import json
import logging
import time
from pathlib import Path

import pytest

from hermes_cli.auth import AuthError, DEFAULT_CODEX_BASE_URL, resolve_codex_runtime_credentials

_SECRET_MARKERS = ("SENTINELAT", "SENTINELRT", "sentinel-user@example.invalid", "acct-SENTINEL")


def _b64(payload: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).rstrip(b"=").decode("utf-8")


def _jwt(exp_offset: int, *, tag: str) -> str:
    claims = {
        "exp": int(time.time()) + exp_offset, "sub": "user-sub-SENTINEL",
        "email": "sentinel-user@example.invalid",
        "https://api.openai.com/auth": {"chatgpt_account_id": "acct-SENTINEL"},
    }
    return f"{_b64({'alg': 'none'})}.{_b64(claims)}.SENTINELAT{tag}"


def _row(row_id: str, token: str, **status) -> dict:
    return {"id": row_id, "label": row_id, "auth_type": "oauth", "source": "device_code", "priority": 0,
            "request_count": 0, "access_token": token, "refresh_token": f"SENTINELRT-{row_id}",
            "base_url": DEFAULT_CODEX_BASE_URL, **status}


def _write_pool(home: Path, rows: list[dict]) -> Path:
    path = home / "auth.json"
    path.write_text(json.dumps({"version": 1, "credential_pool": {"openai-codex": rows}}), encoding="utf-8")
    return path


@pytest.fixture
def codex_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "no-codex-cli"))
    return home


@pytest.fixture
def token_endpoint(monkeypatch):
    """Controllable stand-in for the OAuth token endpoint (the pool's refresh seam)."""
    from hermes_cli import auth

    state = {"calls": [], "fail": False}

    def _refresh(access_token, refresh_token, *args, **kwargs):
        state["calls"].append(refresh_token)
        if state["fail"]:
            raise AuthError("Codex token refresh failed with status 503.", provider="openai-codex",
                            code="codex_refresh_failed")
        return {"access_token": _jwt(3600, tag="fresh"), "refresh_token": "SENTINELRT-rotated",
                "last_refresh": "2026-11-01T00:00:00Z"}

    monkeypatch.setattr(auth, "refresh_codex_oauth_pure", _refresh)
    return state


def _assert_no_secrets(text: str) -> None:
    for marker in _SECRET_MARKERS:
        assert marker not in text


def test_expired_pool_only_credential_is_refreshed_before_use(codex_home, token_endpoint, caplog):
    expired = _jwt(-600, tag="expired")
    path = _write_pool(codex_home, [_row("row-a", expired)])

    with caplog.at_level(logging.DEBUG):
        creds = resolve_codex_runtime_credentials()

    assert creds["source"] == "credential_pool"
    assert creds["api_key"] != expired
    assert creds["api_key"].endswith("SENTINELATfresh")
    assert token_endpoint["calls"] == ["SENTINELRT-row-a"]  # the row's single-use token, spent once
    persisted = json.loads(path.read_text(encoding="utf-8"))["credential_pool"]["openai-codex"][0]
    assert persisted["refresh_token"] == "SENTINELRT-rotated"
    _assert_no_secrets(caplog.text)


def test_expired_pool_only_credential_fails_closed_when_refresh_fails(codex_home, token_endpoint, caplog):
    token_endpoint["fail"] = True
    _write_pool(codex_home, [_row("row-a", _jwt(-600, tag="expired"))])

    with caplog.at_level(logging.DEBUG), pytest.raises(AuthError) as excinfo:
        resolve_codex_runtime_credentials()

    assert excinfo.value.code == "codex_pool_refresh_failed"
    assert token_endpoint["calls"] == ["SENTINELRT-row-a"]
    record = next(r for r in caplog.records if "codex_pool_refresh_failed" in r.getMessage()
                  or "outcome=failed" in r.getMessage())
    assert "provider=openai-codex" in record.getMessage()
    assert "credential_id=row-a" in record.getMessage()
    assert "expiry_state=expired" in record.getMessage()
    _assert_no_secrets(caplog.text + str(excinfo.value))


@pytest.mark.parametrize("excluded", [
    # A rejected refresh grant: DEAD never re-enters by TTL, even with no reset stamp.
    {"last_status": "dead", "last_error_reason": "invalid_grant", "last_status_at": time.time() - 60},
    # DEAD with an opaque token: an unreadable expiry must not lift the status exclusion.
    {"last_status": "dead", "last_status_at": time.time() - 60, "access_token": "opaque-SENTINELAT-dead"},
    # Benched by a 401 seconds ago: still inside the pool's own exhaustion TTL.
    {"last_status": "exhausted", "last_error_code": 401, "last_status_at": time.time() - 5},
], ids=["dead", "dead-malformed-expiry", "exhausted-401-in-ttl"])
def test_excluded_pool_rows_are_skipped_by_the_fallback(codex_home, token_endpoint, excluded):
    healthy = _jwt(3600, tag="healthy")
    bad = _row("row-bad", _jwt(3600, tag="bad"), **excluded)
    _write_pool(codex_home, [bad, {**_row("row-ok", healthy), "priority": 1}])

    assert resolve_codex_runtime_credentials()["api_key"] == healthy
    assert token_endpoint["calls"] == []

    _write_pool(codex_home, [bad])
    with pytest.raises(AuthError):
        resolve_codex_runtime_credentials()
    with pytest.raises(AuthError):
        resolve_codex_runtime_credentials(read_only=True)
    assert token_endpoint["calls"] == []


def test_read_only_fallback_never_refreshes_or_writes(codex_home, token_endpoint):
    expired = _jwt(-600, tag="expired")
    path = _write_pool(codex_home, [_row("row-a", expired)])
    before = path.read_bytes()

    creds = resolve_codex_runtime_credentials(read_only=True, force_refresh=True)

    assert creds["api_key"] == expired  # reports stored state as-is
    assert token_endpoint["calls"] == []
    assert path.read_bytes() == before
    assert not (codex_home / "auth.lock").exists()


def test_opaque_pool_token_without_expiry_is_served_unrefreshed(codex_home, token_endpoint):
    """No provable expiry (a gateway key, not a JWT) is not grounds to spend a refresh token."""
    _write_pool(codex_home, [_row("row-a", "opaque-gateway-key")])

    assert resolve_codex_runtime_credentials()["api_key"] == "opaque-gateway-key"
    assert token_endpoint["calls"] == []


def test_profile_borrowing_root_pool_rotates_the_root_row(tmp_path, monkeypatch, token_endpoint):
    """A profile with no Codex rows reads root's pool; the refresh must rotate ROOT's chain and never
    copy the grant into the profile (a profile copy would fork the single-use refresh token)."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    profile = root / "profiles" / "coder"
    profile.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "no-codex-cli"))
    root_path = _write_pool(root, [_row("root-row", _jwt(-600, tag="expired"))])
    (profile / "auth.json").write_text(json.dumps({"version": 1}), encoding="utf-8")

    creds = resolve_codex_runtime_credentials()

    assert creds["api_key"].endswith("SENTINELATfresh")
    root_row = json.loads(root_path.read_text(encoding="utf-8"))["credential_pool"]["openai-codex"][0]
    assert root_row["refresh_token"] == "SENTINELRT-rotated"
    profile_store = json.loads((profile / "auth.json").read_text(encoding="utf-8"))
    assert not (profile_store.get("credential_pool") or {}).get("openai-codex")
