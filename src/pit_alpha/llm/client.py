"""Guarded Gemini client wrapper with Secret Manager in-memory loading & live SDK transport."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pit_alpha.llm.guard import BudgetGuard
from pit_alpha.llm.ledger import CallPurpose
from pit_alpha.llm.models import PromptTask, resolve_fallback_model, validate_generation_params
from pit_alpha.llm.pricing import CallMode, compute_cost_usd

WINDOWS_GCLOUD_PATHS: tuple[Path, ...] = (
    Path(r"C:\Users\Ishaan\AppData\Local\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"),
    Path(r"C:\Program Files (x86)\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"),
)


@dataclass(frozen=True)
class MockableResponse:
    text: str
    prompt_tokens: int
    cached_tokens: int
    candidates_tokens: int
    thoughts_tokens: int


def resolve_gcloud_binary() -> str:
    """Resolve gcloud executable on PATH or standard Windows Cloud SDK install paths."""
    found = shutil.which("gcloud") or shutil.which("gcloud.cmd")
    if found:
        return found
    for candidate in WINDOWS_GCLOUD_PATHS:
        if candidate.is_file():
            return str(candidate)
    raise RuntimeError("gcloud CLI not found in PATH or standard Cloud SDK directories.")


def load_secret_in_memory(secret_id: str, *, project_id: str = "mutantbench-ishaanseth") -> str:
    """Read a Secret Manager secret into memory via SDK (on GCP) or gcloud (locally); never log."""
    try:
        from google.cloud import secretmanager  # type: ignore[import-untyped]

        sm_client = secretmanager.SecretManagerServiceClient()
        name = f"projects/{project_id}/secrets/{secret_id}/versions/latest"
        resp = sm_client.access_secret_version(request={"name": name})
        secret = resp.payload.data.decode("utf-8").strip()
        if secret:
            return secret
    except Exception:
        pass

    gcloud_bin = resolve_gcloud_binary()
    proc = subprocess.run(
        [
            gcloud_bin,
            "secrets",
            "versions",
            "access",
            "latest",
            f"--secret={secret_id}",
            f"--project={project_id}",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    secret = proc.stdout.strip()
    if not secret:
        raise RuntimeError(f"Secret {secret_id!r} returned empty payload.")
    return secret


def _extract_non_thought_text(resp: Any) -> str:
    """Extract non-thought text parts cleanly from a google.genai response."""
    candidates = getattr(resp, "candidates", None) or []
    if candidates:
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or []
        texts = [
            str(getattr(p, "text", ""))
            for p in parts
            if getattr(p, "text", None) and not getattr(p, "thought", False)
        ]
        if texts:
            return "\n".join(texts)
    raw = getattr(resp, "text", None)
    return str(raw) if raw is not None else ""


class GoogleGenAITransport:
    """Live Google GenAI SDK transport enforcing pinned thinking_level & max_output_tokens."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        secret_id: str = "mutantbench-gemini-api-key",
        project_id: str = "mutantbench-ishaanseth",
        max_retries: int = 4,
    ) -> None:
        from google import genai

        key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or load_secret_in_memory(secret_id, project_id=project_id)
        )
        self._client = genai.Client(api_key=key)
        self._max_retries = max_retries

    @property
    def raw_client(self) -> Any:
        return self._client

    def __call__(self, model: str, prompt: str, params: dict[str, Any]) -> MockableResponse:
        from google.genai import types

        thinking_level = str(params["thinking_config"]["thinking_level"]).upper()
        max_output_tokens = int(params["max_output_tokens"])
        config = types.GenerateContentConfig(
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json",
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel(thinking_level)
            ),
        )

        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=config,
                )
                usage = getattr(resp, "usage_metadata", None)
                return MockableResponse(
                    text=_extract_non_thought_text(resp),
                    prompt_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
                    cached_tokens=int(getattr(usage, "cached_content_token_count", 0) or 0),
                    candidates_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
                    thoughts_tokens=int(getattr(usage, "thoughts_token_count", 0) or 0),
                )
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if any(tok in msg for tok in ("403", "404", "permission", "not found")):
                    raise PermissionError(str(exc)) from exc
                if attempt < self._max_retries and any(
                    tok in msg
                    for tok in ("429", "503", "resource_exhausted", "unavailable", "reset")
                ):
                    time.sleep(min(20.0, 1.5 * (2**attempt)))
                    continue
                raise
        raise RuntimeError(f"Gemini live call exhausted retries: {last_exc}")


class GuardedGeminiClient:
    """Enforces model policy, parameter hygiene, fallback, and BudgetGuard around every call."""

    def __init__(
        self,
        guard: BudgetGuard,
        *,
        transport: Callable[[str, str, dict[str, Any]], MockableResponse] | None = None,
    ) -> None:
        self.guard = guard
        self._transport = transport

    def generate(
        self,
        *,
        model: str,
        prompt: str,
        mode: CallMode,
        purpose: CallPurpose,
        estimated_input_tokens: int,
        estimated_output_tokens: int,
        task: PromptTask = "extraction",
        params: dict[str, Any] | None = None,
        request_id: str | None = None,
        at_utc: datetime | None = None,
    ) -> tuple[str, MockableResponse]:
        """Validate policy & budget, call transport, log ledger row, return (model, resp)."""
        sanitized = validate_generation_params(
            model,
            dict(params or {}),
            self.guard.models_cfg,
            task=task,
        )
        est_cost = compute_cost_usd(
            self.guard.pricing_cfg,
            model=model,
            mode=mode,
            prompt_tokens=estimated_input_tokens,
            candidates_tokens=estimated_output_tokens,
            thoughts_tokens=0,
            cached_tokens=0,
            at_utc=at_utc,
            assume_zero_cache=True,
        )
        self.guard.validate_request(
            model=model,
            mode=mode,
            purpose=purpose,
            estimated_cost_usd=est_cost,
            n_requests=1,
            at_utc=at_utc,
        )
        if self._transport is None:
            raise RuntimeError(
                "No live transport attached; live Gemini calls are disabled "
                "unless explicitly configured."
            )

        active_model = model
        try:
            response = self._transport(active_model, prompt, sanitized)
        except PermissionError:
            fb = resolve_fallback_model(active_model, 403, self.guard.models_cfg)
            if fb is None:
                raise
            active_model = fb
            sanitized = validate_generation_params(
                active_model,
                dict(params or {}),
                self.guard.models_cfg,
                task=task,
            )
            response = self._transport(active_model, prompt, sanitized)

        actual_cost = compute_cost_usd(
            self.guard.pricing_cfg,
            model=active_model,
            mode=mode,
            prompt_tokens=response.prompt_tokens,
            candidates_tokens=response.candidates_tokens,
            thoughts_tokens=response.thoughts_tokens,
            cached_tokens=response.cached_tokens,
            at_utc=at_utc,
            assume_zero_cache=False,
        )
        self.guard.ledger.record_call(
            model=active_model,
            mode=mode,
            purpose=purpose,
            prompt_tokens=response.prompt_tokens,
            cached_tokens=response.cached_tokens,
            candidates_tokens=response.candidates_tokens,
            thoughts_tokens=response.thoughts_tokens,
            cost_usd=actual_cost,
            request_id=request_id,
            created_utc=at_utc,
        )
        return active_model, response
