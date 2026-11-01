"""401 recovery for an openai-codex agent whose store was rotated by a peer.

``_try_refresh_codex_client_credentials`` refuses to adopt the singleton when its token differs
from the agent's, so a manual pool account is never silently swapped for the device_code login.
But a peer (another process, root's write-through) rotating the SAME principal's grant also
leaves a different token in the store: the agent then 401s on its expired bearer while a fresh
credential for the same account sits on disk. The account-isolation guard must hold for a
different or unprovable principal and must let a provably same-principal rotation through,
via the authoritative resolver (no extra refresh-token spend when the store copy is fresh).
"""

from __future__ import annotations

import base64
import json
import logging
import sys
import time
import types

import pytest

sys.modules.setdefault("fire", types.SimpleNamespace(Fire=lambda *a, **k: None))
sys.modules.setdefault("firecrawl", types.SimpleNamespace(Firecrawl=object))
sys.modules.setdefault("fal_client", types.SimpleNamespace())

import run_agent
from hermes_cli.auth import DEFAULT_CODEX_BASE_URL

_SECRET_MARKERS = ("SENTINELAT", "SENTINELRT", "example.invalid", "acct-SENTINEL", "sub-SENTINEL")


def _b64(payload: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).rstrip(b"=").decode("utf-8")


def _jwt(exp_offset: int, *, account: str = "acct-SENTINEL-1", sub: str = "sub-SENTINEL-1", tag: str) -> str:
    claims = {"exp": int(time.time()) + exp_offset, "sub": sub, "email": f"{sub}@example.invalid",
              "https://api.openai.com/auth": {"chatgpt_account_id": account}}
    return f"{_b64({'alg': 'none'})}.{_b64(claims)}.SENTINELAT{tag}"


@pytest.fixture
def codex_store(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "no-codex-cli"))

    def _write(access_token: str) -> None:
        (home / "auth.json").write_text(json.dumps({
            "version": 1, "active_provider": "openai-codex",
            "providers": {"openai-codex": {
                "auth_mode": "chatgpt", "last_refresh": "2026-10-31T13:18:00Z",
                "tokens": {"access_token": access_token, "refresh_token": "SENTINELRT-store"}}},
        }), encoding="utf-8")

    return _write


@pytest.fixture
def token_endpoint(monkeypatch):
    from hermes_cli import auth

    calls: list = []

    def _refresh(access_token, refresh_token, *args, **kwargs):
        calls.append(refresh_token)
        return {"access_token": _jwt(3600, tag="minted"), "refresh_token": "SENTINELRT-minted",
                "last_refresh": "2026-11-01T00:00:00Z"}

    monkeypatch.setattr(auth, "refresh_codex_oauth_pure", _refresh)
    return calls


def _codex_agent(monkeypatch, api_key: str):
    monkeypatch.setattr("model_tools.get_tool_definitions", lambda **kwargs: [])
    monkeypatch.setattr("model_tools.check_toolset_requirements", dict)
    agent = run_agent.AIAgent(
        model="gpt-5-codex", provider="openai-codex", api_mode="codex_responses",
        base_url=DEFAULT_CODEX_BASE_URL, api_key=api_key, quiet_mode=True, max_iterations=2,
        skip_context_files=True, skip_memory=True,
    )
    monkeypatch.setattr("agent.process_bootstrap.OpenAI", lambda **kwargs: types.SimpleNamespace(**kwargs))
    monkeypatch.setattr(agent, "_retire_shared_openai_client", lambda client, *, reason: None)
    return agent


def _assert_no_secrets(text: str) -> None:
    for marker in _SECRET_MARKERS:
        assert marker not in text


def test_same_account_peer_rotation_is_adopted_without_spending_a_refresh(
        monkeypatch, codex_store, token_endpoint, caplog):
    stale = _jwt(-60, tag="stale")
    fresh = _jwt(3600, tag="peer")
    codex_store(fresh)
    agent = _codex_agent(monkeypatch, stale)

    with caplog.at_level(logging.DEBUG):
        assert agent._try_refresh_codex_client_credentials(force=True) is True

    assert agent.api_key == fresh
    assert agent.client.api_key == fresh
    assert agent.base_url == DEFAULT_CODEX_BASE_URL
    assert token_endpoint == []  # the peer already rotated: the stored refresh token stays unspent
    _assert_no_secrets(caplog.text)


def test_same_account_expired_store_refreshes_through_the_resolver(monkeypatch, codex_store, token_endpoint):
    codex_store(_jwt(-30, tag="peer-expired"))
    agent = _codex_agent(monkeypatch, _jwt(-60, tag="stale"))

    assert agent._try_refresh_codex_client_credentials(force=True) is True

    assert agent.api_key.endswith("SENTINELATminted")
    assert token_endpoint == ["SENTINELRT-store"]


@pytest.mark.parametrize(("agent_token", "store_token", "reason"), [
    (_jwt(-60, tag="stale"), _jwt(3600, account="acct-SENTINEL-2", sub="sub-SENTINEL-2", tag="other"),
     "different_account"),
    # Same workspace, different member: own subject, own quota — still a different principal.
    (_jwt(-60, tag="stale"), _jwt(3600, sub="sub-SENTINEL-2", tag="teammate"), "different_account"),
    ("opaque-SENTINELAT-agent", _jwt(3600, tag="peer"), "unknown_identity"),
    (_jwt(-60, tag="stale"), "opaque-SENTINELAT-store", "unknown_identity"),
], ids=["other-account", "same-workspace-other-member", "agent-unprovable", "store-unprovable"])
def test_different_or_unprovable_account_stays_blocked(
        monkeypatch, codex_store, token_endpoint, caplog, agent_token, store_token, reason):
    codex_store(store_token)
    agent = _codex_agent(monkeypatch, agent_token)
    client_before = agent.client

    with caplog.at_level(logging.DEBUG):
        assert agent._try_refresh_codex_client_credentials(force=True) is False

    assert agent.api_key == agent_token
    assert agent.client is client_before
    assert token_endpoint == []
    rejection = next(r.getMessage() for r in caplog.records if "outcome=rejected" in r.getMessage())
    assert f"reason={reason}" in rejection
    assert "provider=openai-codex" in rejection
    assert "credential_source=hermes-auth-store" in rejection
    _assert_no_secrets(caplog.text)
