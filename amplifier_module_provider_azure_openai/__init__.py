"""
Azure OpenAI provider module for Amplifier.

Wraps the OpenAI provider implementation while adding Azure-specific authentication.
"""

__all__ = ["mount", "AzureOpenAIProvider"]

# Amplifier module metadata
__amplifier_module_type__ = "provider"

import asyncio
import copy
import logging
import os
from collections.abc import Awaitable
from collections.abc import Callable
from collections.abc import Mapping
from contextlib import AsyncExitStack
from decimal import Decimal
from typing import Any

from amplifier_core import ConfigField
from amplifier_core import ModelInfo
from amplifier_core import ModuleCoordinator
from amplifier_core import ProviderInfo
from amplifier_core.llm_errors import ProviderUnavailableError
from openai import AsyncOpenAI, DefaultAsyncHttpxClient, Timeout

from ._cost import compute_cost
from ._model_listing import ModelFilters, listing_info

logger = logging.getLogger(__name__)

# Cached reference to OpenAIProvider (lazy loaded)
_OpenAIProvider: type | None = None
_openai_import_attempted: bool = False

# This module's own config keys, declared to provider-openai's unknown-key
# sweep (added in amplifier-module-provider-openai#69, extension point added
# in #70) via `OpenAIProvider.EXTRA_KNOWN_CONFIG_KEYS`. AzureOpenAIProvider
# SUBCLASSES OpenAIProvider and passes its own config straight through the
# same `config` dict the parent constructor reads (see
# `_create_azure_provider` below), so without this declaration every one of
# these legitimate keys was flagged as "unrecognized" -- a false positive on
# valid config. Audited against every `config.get(...)` / `self.config.get(...)`
# call site in this module:
#   - azure_endpoint, api_key, api_version, use_managed_identity,
#     use_default_credential, managed_identity_client_id: read in mount()
#   - deployment_type: read in _convert_to_chat_response (PTU short-circuit)
#   - default_deployment: legacy alias for default_model, read in __init__
#   - deployment_name: not read directly (Azure's unified /openai/v1/ API
#     doesn't route by deployment name in the URL), but it IS a documented
#     ConfigField (see _get_azure_provider_info) offered by the setup
#     wizard, so declaring it here keeps that documented, wizard-offered
#     value from warning as "unrecognized" too.
# `api_key` is omitted: it's already an infrastructure key known to
# provider-openai (`_INFRASTRUCTURE_CONFIG_KEYS`).
# Ceiling on how long close() waits for the HTTP client to shut down. An
# httpx transport with a wedged connection can leave AsyncOpenAI.close()
# pending indefinitely; without a bound, that hangs session cleanup for the
# whole process. See _AzureOpenAIProvider.close().
DEFAULT_CLOSE_TIMEOUT = 5.0  # seconds

_AZURE_EXTRA_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        # Declared here because THIS module reads `close_timeout` in its own
        # __init__ (see _create_azure_provider) rather than inheriting the
        # parent's value -- the base class is resolved dynamically and may be
        # an older provider-openai that has never heard of the key. Declaring
        # it keeps the parent's unknown-key sweep quiet either way.
        "close_timeout",
        "azure_endpoint",
        "api_version",
        "use_managed_identity",
        "use_default_credential",
        "chat_enabled",
        "decisions",
        "azure_ad_token_file",
        "managed_identity_client_id",
        "deployment_name",
        "deployment_type",
        "default_deployment",
        "deployments",
        "deployment_mapping",
        "model_filters",
    }
)


def _get_openai_provider_class() -> type | None:
    """Lazily import and cache the OpenAI provider class.

    This function handles the runtime dependency on the OpenAI provider module.
    The import is done lazily (not at module load time) to handle the case where
    provider modules are installed in alphabetical order during `amplifier init`.

    Returns:
        The OpenAIProvider class if available, None otherwise.
    """
    import importlib
    import sys

    global _OpenAIProvider, _openai_import_attempted

    # Return cached value if we've already successfully imported
    if _OpenAIProvider is not None:
        return _OpenAIProvider

    # Clear any cached import failures - the module might have been installed
    # since this module was first loaded (e.g., during provider auto-install)
    importlib.invalidate_caches()

    # Remove any cached failed import attempts from sys.modules
    # This handles the case where an earlier import attempt failed
    module_name = "amplifier_module_provider_openai"
    if module_name in sys.modules and sys.modules[module_name] is None:
        del sys.modules[module_name]

    # Retry import each time if previous attempt failed
    # (the module might have been installed since last attempt)
    try:
        from amplifier_module_provider_openai import OpenAIProvider

        _OpenAIProvider = OpenAIProvider
        _openai_import_attempted = True
        return _OpenAIProvider
    except ImportError:
        _openai_import_attempted = True
        return None


def _is_azure_identity_available() -> bool:
    """Check if azure-identity package is available."""
    try:
        from azure.identity import DefaultAzureCredential  # noqa: F401

        return True
    except ImportError:
        return False


class _AzureAccountCleanupError(RuntimeError):
    """An account could not release credentials allocated during construction."""


class _AzureAccount:
    """Resolved account shared by chat and decision-only hooks; no chat client."""

    def __init__(self, config, api_key, token_provider, credential, base_url, api_version, auth_summary):
        self.config = config
        self._api_key = api_key
        self._token_provider = token_provider
        self._credential = credential
        self.base_url = base_url
        self.api_version = api_version
        self.auth_summary = auth_summary

    async def close(self):
        credential, self._credential = self._credential, None
        if credential is not None:
            await asyncio.wait_for(asyncio.to_thread(credential.close), DEFAULT_CLOSE_TIMEOUT)


def _resolve_azure_account(config):
    """Resolve the existing account configuration without requesting a token."""
    azure_endpoint = (
        config.get("azure_endpoint")
        or os.environ.get("AZURE_OPENAI_ENDPOINT")
        or os.environ.get("AZURE_OPENAI_BASE_URL")
    )

    if not azure_endpoint:
        logger.warning("No azure_endpoint found for Azure OpenAI provider")
        return None

    base_url = f"{azure_endpoint.rstrip('/')}/openai/v1/"
    api_version = (
        config.get("api_version")
        or os.environ.get("AZURE_OPENAI_API_VERSION")
        or "2024-10-01-preview"
    )

    api_key = (
        config.get("api_key")
        or os.environ.get("AZURE_OPENAI_API_KEY")
        or os.environ.get("AZURE_OPENAI_KEY")
    )

    use_managed_identity = _get_bool(
        config, "use_managed_identity", os.environ.get("AZURE_USE_MANAGED_IDENTITY")
    )
    use_default_credential = _get_bool(
        config, "use_default_credential", os.environ.get("AZURE_USE_DEFAULT_CREDENTIAL")
    )
    managed_identity_client_id = config.get(
        "managed_identity_client_id"
    ) or os.environ.get("AZURE_MANAGED_IDENTITY_CLIENT_ID")

    credential = None
    token_provider: Callable[[], Awaitable[str]] | None = None

    if api_key:
        auth_summary = "api key"
    elif config.get("azure_ad_token_file"):
        from pathlib import Path
        import json
        import time
        token_path = Path(config["azure_ad_token_file"]).expanduser()
        async def token_provider():
            record = json.loads(await asyncio.to_thread(token_path.read_text))
            if float(record.get("expires_on", 0)) <= time.time()+30:
                raise ValueError("Azure account token expired; refresh the configured credential file")
            return record["accessToken"]
        auth_summary = "host-managed Entra token file"
    elif use_managed_identity or use_default_credential:
        if not _is_azure_identity_available():
            logger.error(
                "Managed identity authentication requires the 'azure-identity' package. "
                "Install with: pip install azure-identity"
            )
            return None

        try:
            from azure.identity import DefaultAzureCredential
            from azure.identity import ManagedIdentityCredential
            from azure.identity import get_bearer_token_provider

            if use_default_credential:
                credential = DefaultAzureCredential(
                    exclude_managed_identity_credential=True
                )
                auth_summary = "DefaultAzureCredential"
            elif managed_identity_client_id:
                credential = ManagedIdentityCredential(
                    client_id=managed_identity_client_id
                )
                auth_summary = f"ManagedIdentityCredential (client_id={managed_identity_client_id})"
            else:
                credential = DefaultAzureCredential()
                auth_summary = (
                    "DefaultAzureCredential (with managed identity preference)"
                )

            sync_token_provider = get_bearer_token_provider(
                credential, "https://cognitiveservices.azure.com/.default"
            )

            async def async_token_provider() -> str:
                return await asyncio.to_thread(sync_token_provider)

            token_provider = async_token_provider
        except BaseException as exc:
            # The factory has not returned an owner yet. Release anything it
            # allocated before reporting ordinary unavailability to a host.
            logger.error("Failed to initialize Azure credential (%s)", type(exc).__name__)
            if credential is not None:
                try:
                    credential.close()
                except BaseException:
                    raise _AzureAccountCleanupError(
                        "Azure credential construction cleanup failed"
                    ) from None
            if not isinstance(exc, Exception):
                raise
            return None
    else:
        logger.warning("No authentication method configured for Azure OpenAI provider")
        return None

    return _AzureAccount(
        {**config, "azure_endpoint": azure_endpoint}, api_key, token_provider,
        credential, base_url, api_version, auth_summary,
    )


async def mount(coordinator: ModuleCoordinator, config: dict[str, Any] | None = None):
    """Mount the Azure OpenAI provider and return a cleanup coroutine if successful."""
    # Check runtime dependency on OpenAI provider module (lazy check)
    OpenAIProviderClass = _get_openai_provider_class()
    if OpenAIProviderClass is None:
        logger.error(
            "Azure OpenAI provider requires the OpenAI provider module. "
            "Ensure 'provider-openai' is installed before 'provider-azure-openai'. "
            "Run 'amplifier init' or install manually."
        )
        return None

    config = config or {}

    account = _resolve_azure_account(config)
    if account is None:
        return None
    base_url, api_version, auth_summary = account.base_url, account.api_version, account.auth_summary
    api_key, token_provider = account._api_key, account._token_provider

    # Create the provider instance using the dynamically loaded class
    _totals: dict = {"cost_usd": None, "has_data": False}

    def _add_cost(cost) -> None:
        if cost is not None:
            _totals["cost_usd"] = (_totals["cost_usd"] or Decimal("0")) + (
                cost if isinstance(cost, Decimal) else Decimal(str(cost))
            )
            _totals["has_data"] = True

    cleanup = AsyncExitStack()
    cleanup.push_async_callback(account.close)
    try:
        provider = _create_azure_provider(
            OpenAIProviderClass,
            base_url=base_url,
            api_key=api_key,
            token_provider=token_provider,
            # Keep the resolved account resource available to optional adapters,
            # including when it came from either supported environment variable.
            # Copy the caller's settings; decision-specific endpoints still override it.
            config=account.config,
            coordinator=coordinator,
            add_cost=_add_cost,
        )

        cleanup.push_async_callback(provider.close)
        if (config.get("decisions") or {}).get("enabled") is True:
            from .decisions import FoundryDecisions
            from amplifier_decisions.runtime import register
            from amplifier_decisions.config import configured_backends
            for identity, row in configured_backends(config, "azure-decisions").items():
                transport = FoundryDecisions(provider, row, coordinator)
                cleanup.push_async_callback(transport.close)
                cleanup.push_async_callback(register(coordinator, identity, transport.backend))
        if config.get("chat_enabled", True) is not False:
            await coordinator.mount("providers", provider, name=provider.name)
        logger.info(
            "Mounted AzureOpenAIProvider (Responses API, endpoint: %s, version: %s, auth: %s)",
            base_url,
            api_version,
            auth_summary,
        )

        # Issue #321's compaction-reset subscription was removed here: the shared
        # OpenAI provider base class is now stateless-only, so the
        # `_reset_chain_on_next_request` flag this used to flip (and the
        # previous_response_id chaining it protected) no longer exist. There is no
        # response chain to break on compaction anymore -- every request already
        # sends the full converted input with store=false.

        coordinator.register_contributor(
            "session.cost",
            "provider-azure-openai",
            lambda: (
                {
                    "cost_usd": str(_totals["cost_usd"])
                    if _totals["cost_usd"] is not None
                    else None
                }
                if _totals["has_data"]
                else None
            ),
        )
    except BaseException as error:
        try:
            await cleanup.aclose()
        except BaseException as cleanup_error:
            error.add_note(f"Azure mount rollback failed: {type(cleanup_error).__name__}")
        raise
    return cleanup.pop_all().aclose


class _ConfiguredDeploymentListing:
    """Shared local catalog/support facts for setup and runtime instances.

    This layer never resolves an account, loads the OpenAI provider, or creates
    a transport. Keep the recommendation policy identical at both public seams.
    """

    def _init_deployment_listing(self, config: dict[str, Any] | None) -> None:
        listing_config = config or {}
        mapping = listing_config.get("deployment_mapping", {})
        if not isinstance(mapping, Mapping) or any(
            not isinstance(value, str) or not value.strip()
            for pair in mapping.items() for value in pair
        ):
            raise ValueError("deployment_mapping must map nonblank model IDs to deployment names")
        self._deployment_mapping = dict(mapping)
        self._deployment_models = {deployment: model for model, deployment in mapping.items()}
        if len(self._deployment_models) != len(mapping) or any(
            deployment in mapping and deployment != model
            for model, deployment in mapping.items()
        ):
            raise ValueError("deployment_mapping must be unambiguous (no shared aliases or chains)")
        self._deployment_filters = ModelFilters.parse(listing_config.get("model_filters", {}))
        configured = listing_config.get("deployments")
        if "deployments" in listing_config:
            if not isinstance(configured, (list, tuple)) or any(
                not isinstance(name, str) or not name.strip() for name in configured
            ):
                raise ValueError("deployments must be a list of nonblank deployment names")
            self._deployment_names = tuple(configured)
        else:
            # Only explicit user settings are evidence of a configured alias.
            # Never advertise the inherited/hardcoded inference default.
            names = [
                listing_config[key] for key in
                ("default_model", "deployment_name", "default_deployment")
                if listing_config.get(key) is not None
            ]
            if any(not isinstance(name, str) or not name.strip() for name in names):
                raise ValueError("configured deployment names must be nonblank strings")
            self._deployment_names = (
                tuple(self._deployment_mapping.get(name, name) for name in names)
                + tuple(self._deployment_mapping.values())
                if names or self._deployment_mapping else None
            )

    def get_model_list_info(self) -> dict[str, Any]:
        """Configured names are not an account deployment enumeration."""
        return listing_info(
            "configured" if self._deployment_names is not None else "unsupported",
            self._deployment_filters,
        )

    def get_media_request_support(
        self, *, model: str, request_options: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """No Azure deployment has qualified image positions on this route yet.

        A deployment alias, even one spelled like a public OpenAI model, is
        not evidence about the deployed model or its supported wire format.
        Do not inherit the OpenAI base's public-model support declaration.
        The host's media projector uses this result to freeze unavailable
        text at the original image position BEFORE budgeting/counting.

        This is a support fact, not permission to resolve pixels. Neither
        caller options nor configured deployment metadata can enable vision.
        """
        return {
            "v": 1,
            "positions": [],
            "mime_types": ["image/png", "image/jpeg"],
            "reason": (
                "Azure deployment image support is unqualified on this route; "
                "no pixels supplied"
            ),
        }

    async def list_models(
        self, *, filters: Mapping[str, object] | None = None
    ) -> list[ModelInfo]:
        """List configured customer aliases without requiring Azure management access."""
        policy = self._deployment_filters if filters is None else ModelFilters.parse(filters)
        if self._deployment_names is None:
            raise ProviderUnavailableError(
                "Azure deployment enumeration is unavailable. Configure deployments "
                "or enter an exact deployment_name/default_model; no management login is required.",
                provider=self.name,
                retryable=False,
            )
        return [
            ModelInfo(id=name, display_name=name, context_window=0, max_output_tokens=0)
            for name in policy.select(list(self._deployment_names))
        ]


def _create_azure_provider(
    base_class: type,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    token_provider: Callable[[], Awaitable[str]] | None = None,
    config: dict[str, Any] | None = None,
    coordinator: ModuleCoordinator | None = None,
    add_cost=None,
) -> Any:
    """Create an AzureOpenAIProvider instance that inherits from OpenAIProvider.

    This factory function creates the provider class dynamically at runtime,
    allowing us to defer the inheritance until OpenAIProvider is actually available.
    """

    class _AzureOpenAIProvider(_ConfiguredDeploymentListing, base_class):  # type: ignore[valid-type,misc]
        """Azure-specific wrapper around the OpenAI provider implementation."""

        name = "azure-openai"
        api_label = "Azure OpenAI"
        # Declares this module's own config keys to the parent's
        # unknown-config-key sweep -- see `_AZURE_EXTRA_CONFIG_KEYS` above.
        EXTRA_KNOWN_CONFIG_KEYS = _AZURE_EXTRA_CONFIG_KEYS

        def __init__(
            self,
            *,
            base_url: str | None = None,
            api_key: str | None = None,
            token_provider: Callable[[], Awaitable[str]] | None = None,
            config: dict[str, Any] | None = None,
            coordinator: ModuleCoordinator | None = None,
            add_cost=None,
        ):
            """Initialize Azure OpenAI provider."""
            self._init_deployment_listing(config)
            # Store for lazy client creation
            self._base_url = base_url
            self._token_provider = token_provider
            self._azure_client: AsyncOpenAI | None = None
            # Ceiling on how long close() will wait for the HTTP client to
            # shut down before abandoning it. Read here rather than inherited:
            # the base class is resolved dynamically at runtime and may be a
            # provider-openai build that has no close_timeout of its own.
            self._close_timeout: float = _get_float(
                config or {}, "close_timeout", DEFAULT_CLOSE_TIMEOUT
            )
            # Current parents price every billed attempt through this hook and
            # accumulate once after continuation. Older parents stamp costs
            # inside conversion, so retain their no-op/corrected-cost adapter.
            self._uses_attempt_cost = callable(
                getattr(base_class, "_compute_attempt_cost", None)
            )
            self._azure_add_cost = (
                add_cost if add_cost is not None else (lambda _c: None)
            )
            # Call parent with no client - we override the client property
            super().__init__(
                api_key=api_key,
                config=config,
                coordinator=coordinator,
                client=None,
                add_cost=self._azure_add_cost
                if self._uses_attempt_cost
                else (lambda _c: None),
            )

            # Override base_url from parent
            self.base_url = base_url
            self.token_provider = token_provider
            self._auth_mode = (
                "api_key" if api_key else "token_provider" if token_provider else "none"
            )

            # Fallback chain: default_model (canonical) -> deployment_name
            # (setup-wizard-written configs use this key exclusively -- see
            # app-cli's configure_provider() short-circuit, which sets
            # default_model FROM deployment_name at prompt time, but a
            # hand-written config that sets only deployment_name would
            # otherwise silently fall through to the hardcoded default) ->
            # default_deployment (legacy alias) -> hardcoded default.
            self.default_model = (
                self.config.get("default_model")
                or self.config.get("deployment_name")
                or self.config.get("default_deployment")
                or "gpt-5.4"
            )

            if base_url:
                logger.debug(
                    "AzureOpenAIProvider configured (auth=%s, default_model=%s, base_url=%s)",
                    self._auth_mode,
                    self.default_model,
                    base_url,
                )

        def _policy_model(self, model: str) -> str:
            """An explicit mapping, never the spelling of a customer alias, is evidence."""
            return self._deployment_models.get(model, model)

        def _policy_params(self, params: dict[str, Any]) -> dict[str, Any]:
            # Only model identities change; don't recopy potentially huge inputs.
            planned = dict(params)
            if "model" in planned:
                planned["model"] = self._policy_model(planned["model"])
            if isinstance(planned.get("extra_body"), dict):
                planned["extra_body"] = dict(planned["extra_body"])
                if "model" in planned["extra_body"]:
                    planned["extra_body"]["model"] = self._policy_model(planned["extra_body"]["model"])
            return planned

        def _resolve_request_model(self, request, override=None):
            return self._policy_model(super()._resolve_request_model(request, override))

        def _assemble_initial_responses_params(self, request, **kwargs):
            if not self._deployment_mapping:
                return super()._assemble_initial_responses_params(request, **kwargs)
            # Plan against the real model policy in an isolated copy. Do not
            # mutate the configured default, caller request, or shared registry.
            planner = copy.copy(self)
            planner.extra_request_params = self._policy_params(self.extra_request_params)
            effective = planner._resolve_request_model(request, kwargs.get("model"))
            effective = planner.extra_request_params.get("model", effective)
            body = planner.extra_request_params.get("extra_body")
            if isinstance(body, dict):
                effective = body.get("model", effective)
            params, state, records = base_class._assemble_initial_responses_params(
                planner, request, **{**kwargs, "model": effective}
            )
            # The SDK sees only customer deployment identities, including its
            # last-wins extra_body overlay. No canonical model ID leaks to Azure.
            params["model"] = self._deployment_mapping.get(params["model"], params["model"])
            body = params.get("extra_body")
            if isinstance(body, dict) and "model" in body:
                body["model"] = self._deployment_mapping.get(body["model"], body["model"])
            return params, state, records

        def _prepare_gpt_6_params(self, params: dict[str, Any]) -> None:
            if not self._deployment_mapping:
                return super()._prepare_gpt_6_params(params)
            # Continuations also pass this seam. Reuse the parent's exact-model
            # validation without rewriting either deployment identity.
            planned = self._policy_params(params)
            super()._prepare_gpt_6_params(planned)
            if "model" in params:
                planned["model"] = params["model"]
            if isinstance(params.get("extra_body"), dict) and "model" in params["extra_body"]:
                planned.setdefault("extra_body", {})["model"] = params["extra_body"]["model"]
            params.clear()
            params.update(planned)

        def _budget_input_limit(self, params: dict[str, Any]) -> int:
            if not self._deployment_mapping:
                return super()._budget_input_limit(params)
            planned = self._policy_params(params)
            if isinstance(planned.get("extra_body"), dict) and "model" in planned["extra_body"]:
                planned = {**planned, "model": planned["extra_body"]["model"]}
            return super()._budget_input_limit(planned)

        def _tool_output_cache_breakpoints_supported(self, model: str) -> bool:
            # PTU-M does not support explicit breakpoints. Deployment aliases
            # cannot establish an underlying model's capabilities by name.
            from amplifier_module_provider_openai import _supports_tool_output_cache_breakpoints
            return self.config.get("deployment_type") != "PTU" and _supports_tool_output_cache_breakpoints(self._policy_model(model))

        @property
        def client(self) -> AsyncOpenAI:
            """Lazily initialize the Azure OpenAI client on first access."""
            if self._azure_client is None:
                if not self._base_url:
                    raise ValueError("base_url is required for API calls")
                if self._api_key is None and self._token_provider is None:
                    raise ValueError(
                        "api_key or token_provider must be provided for API calls"
                    )
                self._azure_client = AsyncOpenAI(
                    base_url=self._base_url,
                    timeout=Timeout(getattr(self, "timeout", None), connect=5.0, pool=5.0),
                    # When using managed identity, self._token_provider is an async
                    # callable (not a string). This works because the OpenAI SDK
                    # (>= 1.0) natively accepts Callable as api_key:
                    #   api_key: str | Callable[[], Awaitable[str]] | None
                    # The SDK stores the callable and calls it per-request via
                    # _refresh_api_key(), enabling automatic token refresh for
                    # Azure managed identity authentication.
                    api_key=self._api_key or self._token_provider,
                    max_retries=0,  # Amplifier manages retries via retry_with_backoff
                    # A redirect is another physical request outside the
                    # provider's per-attempt media/connection witness. Match
                    # the base provider's protected transport policy.
                    http_client=DefaultAsyncHttpxClient(follow_redirects=False),
                )
            return self._azure_client

        @staticmethod
        def get_decision_info():
            from .decisions import decision_info
            return decision_info()

        def get_info(self) -> ProviderInfo:
            """Get provider metadata."""
            return _get_azure_provider_info()

        def _compute_attempt_cost(self, response: Any) -> Any:
            """Price original vendor usage, before public normalization or summing."""
            def field(obj, name, default=None):
                if isinstance(obj, dict):
                    return obj.get(name, default)
                return getattr(obj, name, default)

            usage = field(response, "usage")
            if self.config.get("deployment_type") == "PTU" or usage is None:
                return None
            prompt = field(usage, "prompt_tokens")
            completion = field(usage, "completion_tokens")
            if prompt is None:
                prompt = field(usage, "input_tokens", 0)
            if completion is None:
                completion = field(usage, "output_tokens", 0)
            details = field(usage, "prompt_tokens_details")
            cached = field(details, "cached_tokens")
            if cached is None:
                cached = field(field(usage, "input_tokens_details"), "cached_tokens", 0)
            return compute_cost(
                field(response, "model", ""),
                prompt_tokens=prompt,
                completion_tokens=completion,
                cached_tokens=cached or 0,
            )

        def _convert_to_chat_response(self, response: Any, **conversion_options: Any) -> Any:
            """Keep older parents compatible; current parents own accumulation."""
            chat_response = super()._convert_to_chat_response(response, **conversion_options)
            if self._uses_attempt_cost or chat_response.usage is None:
                return chat_response
            cost = self._compute_attempt_cost(response)
            usage = chat_response.usage.model_copy(update={"cost_usd": cost})
            self._azure_add_cost(cost)
            return chat_response.model_copy(update={"usage": usage})

        async def close(self) -> None:
            """Close the Azure OpenAI client, within a time bound.

            Bounded by ``self._close_timeout`` (config key ``close_timeout``,
            default 5.0s). ``mount()``'s ``cleanup()`` delegates here, so an
            unbounded await hangs Amplifier's session cleanup for the whole
            process whenever the httpx transport has a wedged connection and
            ``AsyncOpenAI.close()`` never returns.

            ``asyncio.shield`` keeps the close running to completion if the
            *enclosing* task is cancelled; ``asyncio.wait_for`` caps how long
            we wait for it. On timeout we log a WARNING naming this provider
            instance and the abandoned client, then return -- a slow close
            must never become a hung session.

            ``self._azure_client`` is cleared before the await so the
            lazy-init ``client`` property rebuilds a fresh client on next
            use, and so a client whose close raised or timed out is not left
            behind to be reused.
            """
            client = self._azure_client
            if client is None:
                return
            self._azure_client = None
            try:
                await asyncio.wait_for(
                    asyncio.shield(client.close()), timeout=self._close_timeout
                )
            except TimeoutError:
                logger.warning(
                    "[PROVIDER] %s: HTTP client close did not complete within "
                    "%.1fs; abandoning client %r. Its transport may leak until "
                    "the process exits. Raise 'close_timeout' in this "
                    "provider's config if a slow close is expected.",
                    self.name,
                    self._close_timeout,
                    client,
                )

    return _AzureOpenAIProvider(
        base_url=base_url,
        api_key=api_key,
        token_provider=token_provider,
        config=config,
        coordinator=coordinator,
        add_cost=add_cost,
    )


def _get_azure_provider_info() -> ProviderInfo:
    """Get Azure OpenAI provider metadata.

    This is a standalone function so it can be called without needing
    the OpenAI provider to be available (for discovery/display purposes).
    """
    return ProviderInfo(
        id="azure-openai",
        display_name="Azure OpenAI",
        credential_env_vars=["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"],
        capabilities=["streaming", "tools", "reasoning", "batch", "json_mode"],
        defaults={
            "model": "gpt-5.4",
            "max_tokens": 16384,
            "temperature": None,
            "timeout": None,
            "context_window": 272000,
            "max_output_tokens": 128000,
        },
        config_fields=[
            ConfigField(
                id="azure_endpoint",
                display_name="Azure Endpoint",
                field_type="text",
                prompt="Enter your Azure OpenAI endpoint URL",
                env_var="AZURE_OPENAI_ENDPOINT",
            ),
            ConfigField(
                id="api_key",
                display_name="API Key",
                field_type="secret",
                prompt="Enter your Azure OpenAI API key (or leave empty for managed identity)",
                env_var="AZURE_OPENAI_API_KEY",
                required=False,
            ),
            ConfigField(
                id="api_version",
                display_name="API Version",
                field_type="text",
                prompt="Enter API version",
                env_var="AZURE_OPENAI_API_VERSION",
                default="2024-10-01-preview",
                required=False,
            ),
            ConfigField(
                id="use_managed_identity",
                display_name="Use Managed Identity",
                field_type="boolean",
                prompt="Use Azure Managed Identity for authentication?",
                env_var="AZURE_USE_MANAGED_IDENTITY",
                default="false",
                required=False,
            ),
            ConfigField(
                id="managed_identity_client_id",
                display_name="Managed Identity Client ID",
                field_type="text",
                prompt="Enter Managed Identity Client ID (for user-assigned identity)",
                env_var="AZURE_MANAGED_IDENTITY_CLIENT_ID",
                required=False,
                show_when={"use_managed_identity": "true"},
            ),
            ConfigField(
                id="deployment_name",
                display_name="Deployment Name",
                field_type="text",
                prompt="Enter your Azure OpenAI deployment name",
                required=False,
            ),
        ],
    )


class AzureOpenAIProvider(_ConfiguredDeploymentListing):
    """Public setup and configured-catalog interface, without runtime credentials.

    Metadata and local listing work without the OpenAI provider installed.
    This object does not implement inference or own account resources. Use
    mount() for the dynamically created runtime provider and its cleanup.
    """

    name = "azure-openai"
    api_label = "Azure OpenAI"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self._init_deployment_listing(config)

    @staticmethod
    def get_decision_info():
        from .decisions import decision_info
        return decision_info()

    @staticmethod
    def get_info() -> ProviderInfo:
        """Get provider metadata.

        This works without the OpenAI provider being installed,
        allowing provider discovery to succeed.
        """
        return _get_azure_provider_info()


def _get_float(config: dict[str, Any], name: str, default: float) -> float:
    """Resolve a float configuration value, warning and defaulting on garbage.

    Same motivation as `_get_bool`: config wizards and settings.yaml persist
    numbers as strings, so the value must be parsed rather than assumed.
    """
    value = config.get(name)
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        logger.warning(
            "[PROVIDER] Config key '%s' has invalid float value %r; "
            "defaulting to %s.",
            name,
            value,
            default,
        )
        return default


def _get_bool(config: dict[str, Any], key: str, env_value: str | None) -> bool:
    """Resolve a boolean configuration value from config dict or environment.

    Config wizards persist booleans as the strings "true"/"false" --
    ``bool("false")`` is ``True`` in Python, so a naive ``bool(config[key])``
    cast silently inverted the user's intent (live bug on the
    use_managed_identity managed-identity path). Parse the string content
    instead of relying on truthiness.
    """
    if key in config:
        value = config[key]
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes"}
        return bool(value)
    if env_value is None:
        return False
    return env_value.lower() in {"true", "1", "yes"}
