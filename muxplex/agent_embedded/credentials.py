# pyright: reportMissingImports=false
# amplifier-agent (amplifier_agent_cli) is an OPTIONAL dependency -- see
# runner.py's module-level note for why every import of it below is
# deliberately lazy (inside a function, inside a try/except ImportError).
"""Embedded-mode credential status, validation, and persistence.

Alongside ``runner.py``'s turn execution, this module owns the Settings ->
Agent credential lifecycle for ``MUXPLEX_AGENT_MODE=embedded`` (the
default): resolving per-provider status for
``GET /api/agent/provider-credential``, validating a candidate key with a
real (but throwaway) provider call before it is ever persisted, and
writing a validated key to the SAME credentials file amplifier-agent's own
library already reads on every turn --
``~/.amplifier-agent/credentials.json`` (or ``$AMPLIFIER_AGENT_HOME`` if
set; see ``amplifier_agent_lib.persistence.amplifier_agent_home``).

Resolution order (env first, per the owner's explicit direction -- "I'd
prefer to read env first, do it right") is NOT reimplemented here: it
already lives in
``amplifier_agent_cli.provider_sources.resolve_credential_detailed`` and is
used verbatim by both this module's status reporting (:func:`resolve_status`)
and by ``runner.py``'s per-turn ``inject_provider`` call. This module only
adds a WRITE path (persist a validated key) that mirrors
``amplifier-agent auth set``'s own file format, so a key saved through
muxplex's Settings -> Agent panel is picked up automatically the moment the
environment variable is absent -- one mechanism (the credentials file),
never two.

No subprocess, no ``aa-svc``, no ``systemctl`` -- the sidecar's design
(``docs/designs/agent-credentials.md``) shells out to a separate OS process
because ITS credential store belongs to a different, isolated user. In
embedded mode the credential store belongs to muxplex's own process, so
every operation here is a plain, in-process function call.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger("muxplex.agent_embedded.credentials")

#: Mirrors main.py's ``_AGENT_CREDENTIAL_ALLOWED_PROVIDERS`` -- providers this
#: UI may ever set. Originally only anthropic/openai (key-only); ollama and
#: openrouter are now accepted by owner signoff (see
#: docs/designs/agent-credentials.md §3.6/§7.3 -- the caller-controlled-endpoint
#: exfiltration channel is reopened deliberately).
#: ``azure-openai``/``github-copilot`` stay refused. Duplicated here (not
#: imported from main.py) so this module has no dependency on the FastAPI app --
#: main.py imports FROM here, never the reverse. A test pins the two constants
#: stay equal.
ALLOWED_PROVIDERS: frozenset[str] = frozenset(
    {"anthropic", "openai", "openrouter", "ollama"}
)

#: Providers that keep the env-first resolution model (env wins, a UI POST is a
#: no-op when env is set -> configured_shadowed). Mirrors main.py's
#: ``_ENV_FIRST_PROVIDERS``. The two endpoint providers (openrouter, ollama) are
#: file-first -- UI is source of truth, env is a first-run fallback only.
ENV_FIRST_PROVIDERS: frozenset[str] = frozenset({"anthropic", "openai"})

#: api_key env var per provider. Mirrors main.py's ``_AGENT_PROVIDER_ENV_VARS``
#: (duplicated so this module stays a leaf; a test pins them equal).
ENV_VARS: dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "ollama": "OLLAMA_API_KEY",  # optional -- ollama local needs no key
}

#: endpoint/host env var per file-first provider (env as first-run fallback).
#: Key-only providers have no host env var. Mirrors main.py's
#: ``_AGENT_PROVIDER_HOST_ENV_VARS`` (pinned equal by a test).
HOST_ENV_VARS: dict[str, str] = {
    "ollama": "OLLAMA_HOST",
    "openrouter": "OPENROUTER_BASE_URL",
}

#: Default endpoint when no file entry and no env var is set. ollama local
#: works zero-config (design §14.5); openrouter defaults to its public API.
DEFAULT_ENDPOINTS: dict[str, str] = {
    "ollama": "http://localhost:11434",
    "openrouter": "https://openrouter.ai/api/v1",
}


def _mask(value: str) -> str:
    """Display-safe redaction: first 6 + last 4 chars.

    Matches the exact convention ``amplifier_agent_cli.admin.auth._mask``
    uses, reimplemented locally (a handful of lines) rather than importing
    a leading-underscore symbol across a package boundary for a one-line
    display convention -- see IMPLEMENTATION_PHILOSOPHY.md's "conventions
    via instructions, not code."
    """
    if not value:
        return "<not set>"
    if len(value) <= 12:
        return "***"
    return f"{value[:6]}...{value[-4:]}"


def resolve_file_first(provider: str) -> dict[str, Any]:
    """File-first credential resolution for the endpoint providers (openrouter,
    ollama) -- the UI is the source of truth and env is a first-run fallback
    only (design §3.2 / owner decision 4). File entry wins over env; a
    built-in default endpoint (ollama localhost, openrouter public API) wins
    over nothing; ollama local is zero-config (design §14.5).

    Returns ``{"source", "api_key", "endpoint"}`` where *source* is the
    provenance tag:

    * ``"file"``        -- a credentials.json entry exists for this provider.
    * ``"env_default"`` -- no file entry, but an env var (``OPENROUTER_API_KEY``,
                          ``OLLAMA_HOST``, ...) supplied the value.
    * ``"default"``     -- no file, no env, but a built-in default endpoint
                          applies (ollama ``http://localhost:11434``).
    * ``"not_set"``     -- nothing resolvable.

    Reads the SAME credentials.json :func:`persist_key` writes, via the
    library's own ``_load_credentials`` primitive (no format reimplementation,
    same rationale as persist_key).
    """
    from amplifier_agent_cli.admin.auth import _load_credentials

    try:
        data = _load_credentials()
    except Exception:  # noqa: BLE001 -- missing/corrupt file -> treat as no entry
        data = {}
    providers = data.get("providers") if isinstance(data, dict) else None
    entry = providers.get(provider) if isinstance(providers, dict) else None
    if isinstance(entry, dict) and (entry.get("api_key") or entry.get("endpoint")):
        return {
            "source": "file",
            "api_key": entry.get("api_key", ""),
            "endpoint": entry.get("endpoint", ""),
        }

    # No file entry -> env as first-run fallback.
    api_key = os.environ.get(ENV_VARS.get(provider, ""), "") if provider in ENV_VARS else ""
    endpoint = (
        os.environ.get(HOST_ENV_VARS[provider], "")
        if provider in HOST_ENV_VARS
        else ""
    )
    if api_key or endpoint:
        return {"source": "env_default", "api_key": api_key, "endpoint": endpoint}

    # No env either -> built-in default endpoint, if any (ollama localhost).
    default_ep = DEFAULT_ENDPOINTS.get(provider, "")
    if default_ep:
        return {"source": "default", "api_key": "", "endpoint": default_ep}
    return {"source": "not_set", "api_key": "", "endpoint": ""}


def resolve_status(provider: str) -> dict[str, Any]:
    """Resolve one provider's credential status for the Settings -> Agent
    panel: source (``"env"`` | ``"file"`` | ``"env_default"`` | ``"default"`` |
    ``"not_set"``), masked display value, the env var name a user would export
    to override a stored key, and (for endpoint providers) the resolved
    endpoint.

    Two resolution strategies (design §3): env-first for the key-only providers
    (anthropic, openai -- env wins, ``configured_shadowed`` when set), file-first
    for the endpoint providers (openrouter, ollama -- UI is source of truth).

    Pure and synchronous -- env-first imports
    ``amplifier_agent_cli.provider_sources`` (no bundle preparation), file-first
    imports ``amplifier_agent_cli.admin.auth._load_credentials``; both are cheap
    to call on every ``GET /api/agent/provider-credential`` without waiting on
    the embedded runner's ``_get_prepared()``.
    """
    if provider not in ENV_FIRST_PROVIDERS:
        resolved = resolve_file_first(provider)
        masked = _mask(resolved["api_key"]) if resolved["api_key"] else None
        status: dict[str, Any] = {
            "source": resolved["source"],
            "masked": masked,
            "env_var": ENV_VARS.get(provider, ""),
        }
        if provider in HOST_ENV_VARS:
            status["endpoint"] = resolved["endpoint"]
        return status

    from amplifier_agent_cli.provider_sources import resolve_credential_detailed

    resolution = resolve_credential_detailed(provider)
    api_key = resolution.fields.get("api_key", "")
    masked = _mask(api_key) if resolution.resolved and api_key else None
    return {
        "source": resolution.source if resolution.resolved else "not_set",
        "masked": masked,
        "env_var": resolution.env_var,
    }


def _validation_credentials(
    provider: str, api_key: str | None, endpoint: str | None
) -> dict[str, str]:
    """Build the credentials dict :func:`validate_key` passes to
    ``_try_instantiate_provider``, which unpacks ``api_key``/``base_url``/
    ``host`` into the provider constructor kwargs and tries the
    Azure/OpenAI and Ollama signatures (design §4.3).

    * openrouter reuses the openai module -> ``base_url``.
    * ollama -> ``host`` (no key for local; ``api_key`` only if the caller
      supplied one, for Ollama Cloud / bearer proxies -- the constructor
      signature that accepts it is the one that wins).
    * anthropic/openai -> ``api_key`` only (key-only providers).
    """
    if provider == "openrouter":
        return {
            "api_key": api_key or "",
            "base_url": endpoint or DEFAULT_ENDPOINTS["openrouter"],
        }
    if provider == "ollama":
        creds: dict[str, str] = {"host": endpoint or DEFAULT_ENDPOINTS["ollama"]}
        if api_key:
            creds["api_key"] = api_key
        return creds
    return {"api_key": api_key or ""}


def _provider_module_name(provider: str) -> str:
    """The amplifier provider-module short-name to load/resolve for *provider*.
    openrouter reuses the openai module (design §1); every other provider maps
    to itself."""
    return "openai" if provider == "openrouter" else provider


def _load_provider_instance(
    provider: str, api_key: str | None, endpoint: str | None
) -> tuple[Any, tuple[str, str] | None]:
    """Load + instantiate *provider*'s provider class with provider-aware
    credentials. Returns ``(instance, error)`` where *error* is a ``(verdict,
    detail)`` pair on failure or ``None`` on success.

    Shared by :func:`validate_key` (which classifies the ``list_models`` call
    into verdicts) and :func:`list_provider_models` (which returns the list).
    Reaching into ``amplifier_agent_cli.admin.models``' leading-underscore
    helpers is deliberate, not an accident: there is no public
    validate-without-persisting API upstream yet, and ``load_provider_class``
    alone collapses "module not installed" and "no provider class found" into a
    silent None, which would lose the bad_key/unreachable/module_missing
    distinction -- so the private loader is used directly to keep that taxonomy.
    """
    try:
        from amplifier_agent_cli.admin.models import (
            _load_provider_module,
            _try_instantiate_provider,
            load_provider_class,
        )
    except ImportError as exc:
        return None, ("error", f"amplifier-agent CLI package not importable: {exc}")

    module = _provider_module_name(provider)
    try:
        _load_provider_module(module)
    except ImportError as exc:
        return None, (
            "module_missing",
            f"provider module not installed for {provider!r}: {exc}",
        )
    provider_class = load_provider_class(module)
    if provider_class is None:
        return None, ("error", f"no provider class found for {provider!r}")

    creds = _validation_credentials(provider, api_key, endpoint)
    if provider == "ollama":
        # _try_instantiate_provider tries `provider_class(api_key=..., config=...)`
        # FIRST for every provider (its shared multi-signature guesser).
        # OllamaProvider's real __init__ accepts that shape fine -- host
        # stays None, its SDK client builds lazily -- so the guesser
        # "succeeds" with no host at all, and the failure only surfaces
        # later, deep inside list_models(), as a bare
        # ValueError("host must be provided for API calls") misclassified as
        # "unreachable". ollama's constructor kwarg is known (`host`), so
        # instantiate it directly instead of trusting the ambiguous guesser.
        try:
            instance = provider_class(host=creds["host"], api_key=api_key or None, config={})
        except Exception as exc:  # noqa: BLE001 -- surfaced like the guesser's own failure
            return None, (
                "error",
                f"could not instantiate the {provider!r} provider class: {exc}",
            )
        return instance, None

    instance = _try_instantiate_provider(provider_class, credentials=creds)
    if instance is None:
        return None, ("error", f"could not instantiate the {provider!r} provider class")
    return instance, None


async def validate_key(
    provider: str,
    api_key: str | None = None,
    endpoint: str | None = None,
    *,
    timeout_seconds: float = 15.0,
) -> tuple[str, str]:
    """Validate *api_key* / *endpoint* for *provider* with a REAL, lightweight
    provider call -- the in-process equivalent of the sidecar's scratch-home
    ``auth set`` + ``models list --provider`` validation (see
    docs/designs/agent-credentials.md SS3.3). Never touches the credentials
    file or any process-wide state: the candidate key is used to instantiate
    the provider class directly and discarded when this function returns, so
    a concurrent turn using the REAL stored/env credential is never at risk.

    *endpoint* is passed to the provider constructor as ``base_url``
    (openrouter, reusing the openai module) or ``host`` (ollama) via the
    credentials dict -- ``_try_instantiate_provider`` unpacks those into
    constructor kwargs and tries the Azure/OpenAI and Ollama signatures
    (design §4.3; confirmed against amplifier-agent's
    ``admin.models._try_instantiate_provider``).

    Returns ``(verdict, detail)``:

    * ``"ok"``             -- key accepted; detail names how many models came back.
    * ``"host_ok"``        -- ollama host reachable (no key needed); detail names
                            the model count (possibly 0 -- not a separate verdict).
    * ``"bad_key"``        -- the provider rejected the credential (401/auth error).
    * ``"unreachable"``    -- timeout or a non-auth connection error.
    * ``"module_missing"`` -- the provider's Python module isn't installed.
    * ``"error"``          -- couldn't even attempt the call (bad plumbing).
    """
    instance, err = _load_provider_instance(provider, api_key, endpoint)
    if err is not None:
        return err

    try:
        list_models = instance.list_models
        if asyncio.iscoroutinefunction(list_models):
            models = await asyncio.wait_for(list_models(), timeout=timeout_seconds)
        else:
            models = await asyncio.wait_for(
                asyncio.to_thread(list_models), timeout=timeout_seconds
            )
    except TimeoutError:
        return (
            "unreachable",
            f"timed out after {timeout_seconds}s calling {provider!r}'s API",
        )
    except Exception as exc:  # noqa: BLE001 -- classified by the provider's own error text below
        combined = str(exc).lower()
        bad_key_markers = (
            "authenticationerror",
            "401",
            "unauthorized",
            "invalid api key",
            "invalid x-api-key",
            "incorrect api key",
        )
        if any(marker in combined for marker in bad_key_markers):
            return "bad_key", f"{type(exc).__name__}: {exc}"
        return "unreachable", f"{type(exc).__name__}: {exc}"
    finally:
        close = getattr(instance, "close", None)
        if callable(close):
            with contextlib.suppress(Exception):
                if asyncio.iscoroutinefunction(close):
                    await close()
                else:
                    close()

    # ollama local: a reachable host is a success even with no key (host_ok).
    # An empty model list is NOT a separate verdict -- the detail string
    # carries that, reusing the azure-openai "0 models" pattern (design §4.3).
    success_verdict = "host_ok" if provider == "ollama" else "ok"
    if not models:
        # Some providers (azure-openai) legitimately return an empty list
        # by design even with a valid key -- matches list_provider_models's
        # own "no live model list available" advisory rather than treating
        # empty as failure (see amplifier_agent_cli/admin/models.py's
        # docstring contract table).
        return success_verdict, "0 models returned (may be expected for this provider)"
    return success_verdict, f"{len(models)} model(s) returned"


async def list_provider_models(
    provider: str, *, timeout_seconds: float = 15.0
) -> dict[str, Any]:
    """Return ``{"models": [...], "source": ...}`` for *provider*'s model picker
    (design §7), using the provider's strategy-resolved credentials (env-first
    for anthropic/openai, file-first for openrouter/ollama). On any failure
    returns ``{"models": [], "source": ..., "detail": ...}`` -- the picker
    surfaces *detail* as an advisory (e.g. ollama reachable but no model pulled,
    or openrouter key invalid). Shares :func:`_load_provider_instance` with
    :func:`validate_key` so the picker and the validator never drift.
    """
    if provider in ENV_FIRST_PROVIDERS:
        from amplifier_agent_cli.provider_sources import resolve_credential_detailed

        resolution = resolve_credential_detailed(provider)
        if not resolution.resolved:
            return {"models": [], "source": "not_set", "detail": "no credential resolvable"}
        api_key = resolution.fields.get("api_key", "")
        endpoint = None
        source = resolution.source
    else:
        resolved = resolve_file_first(provider)
        api_key = resolved["api_key"]
        endpoint = resolved["endpoint"]
        source = resolved["source"]

    instance, err = _load_provider_instance(provider, api_key, endpoint)
    if err is not None:
        return {"models": [], "source": source, "detail": err[1]}
    try:
        list_models = instance.list_models
        if asyncio.iscoroutinefunction(list_models):
            models = await asyncio.wait_for(list_models(), timeout=timeout_seconds)
        else:
            models = await asyncio.wait_for(
                asyncio.to_thread(list_models), timeout=timeout_seconds
            )
    except TimeoutError:
        return {"models": [], "source": source, "detail": f"timed out after {timeout_seconds}s"}
    except Exception as exc:  # noqa: BLE001 -- surfaced verbatim to the picker
        return {"models": [], "source": source, "detail": f"{type(exc).__name__}: {exc}"}
    finally:
        close = getattr(instance, "close", None)
        if callable(close):
            with contextlib.suppress(Exception):
                if asyncio.iscoroutinefunction(close):
                    await close()
                else:
                    close()

    return {
        "models": [getattr(m, "id", str(m)) for m in (models or [])],
        "source": source,
    }


def persist_key(
    provider: str, api_key: str | None = None, endpoint: str | None = None
) -> Path:
    """Write *api_key* and/or *endpoint* to the SAME credentials file
    ``resolve_credential_detailed`` / :func:`resolve_file_first` (and therefore
    every embedded turn) already reads -- ``~/.amplifier-agent/credentials.json``
    / ``$AMPLIFIER_AGENT_HOME``, mode 0600. Reuses the library's own load/save
    primitives (``amplifier_agent_cli.admin.auth._load_credentials`` /
    ``_save_credentials``) rather than hand-writing the file's JSON, for the
    exact reason docs/designs/agent-credentials.md SS3.2 gives for the
    sidecar's ``auth set`` call: the v1 envelope + legacy-shape upgrade path is
    owned by amplifier-agent, not muxplex, and reimplementing it creates a
    drift surface that breaks silently on an amplifier-agent upgrade.

    *api_key*/*endpoint* are written only when not None, so an ollama host-only
    POST (no key) does not overwrite an existing key with an empty string, and an
    openrouter key-only POST does not clobber a previously-set endpoint. Only
    ever called after :func:`validate_key` returns a success verdict -- see
    docs/designs/agent-credentials.md SS3.3 ("validate before persisting").
    """
    from amplifier_agent_cli.admin.auth import (
        _load_credentials,
        _save_credentials,
    )

    data = _load_credentials()
    providers = data.setdefault("providers", {})
    if not isinstance(providers, dict):
        providers = {}
        data["providers"] = providers
    entry = providers.get(provider) or {}
    if not isinstance(entry, dict):
        entry = {}
    if api_key is not None:
        entry["api_key"] = api_key
    if endpoint is not None:
        entry["endpoint"] = endpoint
    providers[provider] = entry
    return _save_credentials(data)


async def full_status() -> dict[str, Any]:
    """Compose the full ``GET /api/agent/provider-credential`` response
    body for embedded mode.

    ``state`` (and therefore whether the chat panel's gate opens) is
    anchored on the SAME provider ``runner.py`` actually mounts for a turn
    (:func:`muxplex.agent_embedded.runner.active_provider`) -- not on
    "is any allowlisted provider configured". The two are not
    interchangeable: the credential form offers both anthropic and openai,
    but the embedded runner only ever mounts one provider per turn. A key
    stored for a provider the runner does not use must never flip the gate
    open (muxplex-fx1's whole point: never claim the agent is usable and
    then fail on the first real turn).

    ``providers`` still reports every allowlisted provider's resolution --
    that part IS purely informational, matching the sidecar's shape so the
    Settings -> Agent tab's per-provider display code (chat.js
    ``_renderAgentCredentialStatus``) works unmodified for both modes.
    """
    from . import runner as _runner

    library_reason = await _runner.library_unavailable_reason()
    if library_reason:
        return {
            "state": "not_installed",
            "message": library_reason,
            "providers": {},
            "sidecar": "running",
            "models": [],
            "mode": "embedded",
        }

    providers = {p: resolve_status(p) for p in sorted(ALLOWED_PROVIDERS)}
    active = _runner.active_provider()
    active_status = providers.get(active) or resolve_status(active)

    if _runner.credential_resolution_message(active) is not None:
        state = "not_configured"
        message = (
            "The Agent has no model provider credential. It cannot run until one is set."
        )
    elif active in ENV_FIRST_PROVIDERS and active_status["source"] == "env":
        # env-first providers only: env wins, a UI POST is a no-op (shadowed).
        # File-first providers never report shadowed -- a UI value always wins
        # over the env fallback (design §6 / owner decision 4).
        state = "configured_shadowed"
        message = "Embedded agent ready (using an environment-variable credential)."
    else:
        state = "configured"
        message = "Embedded agent ready."

    return {
        "state": state,
        "message": message,
        "providers": providers,
        # Always "running": embedded mode has no separate service process
        # to be down, and (unlike the sidecar) NEVER needs a restart to
        # pick up a newly-stored credential -- see persist_key's docstring.
        # This is also what keeps chat.js's restart-warning banner hidden
        # in every embedded state (its visibility is driven by this exact
        # field), which is correct: that warning describes a cost embedded
        # mode never has.
        "sidecar": "running",
        "models": [],
        "mode": "embedded",
    }


__all__ = [
    "ALLOWED_PROVIDERS",
    "full_status",
    "persist_key",
    "resolve_status",
    "validate_key",
]
