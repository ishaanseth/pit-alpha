"""Token-chunked Batch JSONL builder, submission, polling, and ledger accounting (Rule R6)."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pit_alpha.config import ModelsConfig
from pit_alpha.llm.guard import BudgetGuard
from pit_alpha.llm.ledger import CallPurpose
from pit_alpha.llm.models import PromptTask
from pit_alpha.llm.pricing import compute_cost_usd
from pit_alpha.llm.prompts import build_generation_config

_TERMINAL_STATES: frozenset[str] = frozenset(
    {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
        "JOB_STATE_PARTIALLY_SUCCEEDED",
    }
)


@dataclass(frozen=True)
class BatchRequestItem:
    custom_id: str
    model: str
    condition: str
    form: str
    accession_number: str
    prompt: str
    estimated_input_tokens: int


@dataclass(frozen=True)
class BatchRunSummary:
    model: str
    purpose: CallPurpose
    chunks_completed: int
    responses_ok: int
    responses_error: int
    total_cost_usd: float
    prompt_tokens: int
    cached_tokens: int
    candidates_tokens: int
    thoughts_tokens: int
    output_jsonl: Path


def estimate_tokens(text: str) -> int:
    """Conservative ~4 chars/token estimator for Batch chunk sizing."""
    return max(1, (len(text) + 3) // 4)


def chunk_batch_requests(
    items: list[BatchRequestItem],
    *,
    max_input_tokens: int = 1_500_000,
) -> list[list[BatchRequestItem]]:
    """Sort deterministically per model and split into <= max_input_tokens chunks (Rule R6)."""
    if max_input_tokens <= 0:
        raise ValueError("max_input_tokens must be positive")
    ordered = sorted(
        items,
        key=lambda x: (x.model, x.condition, x.form, x.accession_number, x.custom_id),
    )
    chunks: list[list[BatchRequestItem]] = []
    current: list[BatchRequestItem] = []
    current_tokens = 0
    for item in ordered:
        if item.estimated_input_tokens > max_input_tokens:
            raise ValueError(
                f"Single request {item.custom_id} ({item.estimated_input_tokens} tok) "
                f"exceeds chunk cap {max_input_tokens}."
            )
        if current and (
            current_tokens + item.estimated_input_tokens > max_input_tokens
            or current[0].model != item.model
        ):
            chunks.append(current)
            current = []
            current_tokens = 0
        current.append(item)
        current_tokens += item.estimated_input_tokens
    if current:
        chunks.append(current)
    return chunks


def _to_batch_gen_config(gen_cfg: dict[str, Any]) -> dict[str, Any]:
    """Convert validated generation params to Gemini Batch JSONL camelCase generationConfig."""
    level = str(gen_cfg["thinking_config"]["thinking_level"]).upper()
    return {
        "maxOutputTokens": int(gen_cfg["max_output_tokens"]),
        "responseMimeType": "application/json",
        "thinkingConfig": {"thinkingLevel": level},
    }


def write_batch_jsonl_chunks(
    items: list[BatchRequestItem],
    *,
    out_dir: Path,
    models_cfg: ModelsConfig,
    task: PromptTask = "extraction",
    max_input_tokens: int = 1_500_000,
) -> list[Path]:
    """Emit sanitized, prefix-ordered Batch JSONL chunk files ready for sequential submission."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks = chunk_batch_requests(items, max_input_tokens=max_input_tokens)
    written: list[Path] = []
    for idx, chunk in enumerate(chunks, start=1):
        model = chunk[0].model
        gen_cfg = _to_batch_gen_config(build_generation_config(model, models_cfg, task=task))
        path = out_dir / f"batch_{model}_{task}_chunk_{idx:03d}.jsonl"
        lines: list[str] = []
        for req in chunk:
            record: dict[str, Any] = {
                "key": req.custom_id,
                "request": {
                    "contents": [{"role": "user", "parts": [{"text": req.prompt}]}],
                    "generationConfig": gen_cfg,
                },
            }
            lines.append(json.dumps(record, separators=(",", ":")))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(path)
    return written


def _extract_batch_resp_text(resp_obj: dict[str, Any]) -> str:
    candidates = resp_obj.get("candidates") or []
    if not candidates:
        return ""
    content = candidates[0].get("content") or {}
    parts = content.get("parts") or []
    texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and not p.get("thought")]
    if not texts:
        texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text")]
    return "\n".join(t for t in texts if t)


def _state_name(state: Any) -> str:
    if state is None:
        return "UNKNOWN"
    val = getattr(state, "name", None)
    return str(val) if val else str(state)


def submit_and_collect_model_batches(
    *,
    items: list[BatchRequestItem],
    model: str,
    purpose: CallPurpose,
    task: PromptTask,
    work_dir: Path,
    output_jsonl: Path,
    guard: BudgetGuard,
    genai_client: Any,
    pilot_p95_output_tokens: int = 1000,
    poll_interval_sec: float = 20.0,
    job_state_path: Path | None = None,
    on_checkpoint: Callable[[], None] | None = None,
) -> BatchRunSummary:
    """Submit and collect <= 1.5M-token chunks sequentially for one model (preemption-resumable)."""
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed_keys: set[str] = set()
    if output_jsonl.exists():
        for ln in output_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                if row.get("key") and not row.get("error"):
                    completed_keys.add(str(row["key"]))

    active_jobs: dict[str, str] = {}
    if job_state_path is not None and job_state_path.exists():
        active_jobs = json.loads(job_state_path.read_text(encoding="utf-8"))

    def _save_jobs() -> None:
        if job_state_path is not None:
            job_state_path.parent.mkdir(parents=True, exist_ok=True)
            job_state_path.write_text(json.dumps(active_jobs, indent=2), encoding="utf-8")
        if on_checkpoint is not None:
            on_checkpoint()

    pending = [it for it in items if it.custom_id not in completed_keys]
    if not pending:
        return BatchRunSummary(
            model=model,
            purpose=purpose,
            chunks_completed=0,
            responses_ok=len(completed_keys),
            responses_error=0,
            total_cost_usd=0.0,
            prompt_tokens=0,
            cached_tokens=0,
            candidates_tokens=0,
            thoughts_tokens=0,
            output_jsonl=output_jsonl,
        )

    chunk_paths = write_batch_jsonl_chunks(
        pending,
        out_dir=work_dir / f"{model}_{purpose}_{task}",
        models_cfg=guard.models_cfg,
        task=task,
        max_input_tokens=guard.budget_cfg.gemini.max_batch_chunk_input_tokens,
    )

    chunks_done = 0
    ok_count = 0
    err_count = 0
    cost_sum = 0.0
    in_sum = 0
    cache_sum = 0
    cand_sum = 0
    think_sum = 0

    for c_idx, chunk_path in enumerate(chunk_paths, start=1):
        lines = [ln for ln in chunk_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        n_reqs = len(lines)
        mean_in = max(1, int(chunk_path.stat().st_size / max(1, n_reqs) / 4))
        ts = datetime.now(UTC)
        chunk_slot = f"{model}::{purpose}::{task}::chunk_{c_idx:03d}"
        batch_id = f"pit-{model}-{purpose}-{c_idx}-{uuid.uuid4().hex[:8]}"
        existing_job_name = active_jobs.get(chunk_slot)

        if not existing_job_name:
            proj = guard.estimate_and_check_batch(
                model=model,
                purpose=purpose,
                n_requests=n_reqs,
                mean_input_tokens=mean_in,
                pilot_p95_output_tokens=pilot_p95_output_tokens,
                at_utc=ts,
            )
            guard.ledger.reserve_batch(batch_id, model, proj.projected_usd)

        try:
            if existing_job_name:
                job_name = existing_job_name
            else:
                uploaded = genai_client.files.upload(
                    file=str(chunk_path),
                    config={"mime_type": "jsonl", "display_name": chunk_path.name},
                )
                job = genai_client.batches.create(
                    model=model,
                    src=str(uploaded.name),
                    config={"display_name": batch_id},
                )
                job_name = str(job.name)
                active_jobs[chunk_slot] = job_name
                _save_jobs()

            while True:
                status_job = genai_client.batches.get(name=job_name)
                state = _state_name(getattr(status_job, "state", None))
                if state in _TERMINAL_STATES:
                    break
                time.sleep(poll_interval_sec)

            if state not in ("JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"):
                raise RuntimeError(f"Batch {job_name} ended in state {state}")

            dest = getattr(status_job, "dest", None)
            result_file = getattr(dest, "file_name", None)
            if not result_file:
                raise RuntimeError(f"Batch {job_name} missing dest.file_name")

            raw_bytes = genai_client.files.download(file=str(result_file))
            raw_text = (
                raw_bytes.decode("utf-8")
                if isinstance(raw_bytes, (bytes, bytearray))
                else str(raw_bytes)
            )
        finally:
            if not existing_job_name:
                guard.ledger.release_batch(batch_id, status="COMPLETED")

        ts_done = datetime.now(UTC)
        with output_jsonl.open("a", encoding="utf-8") as out_fh:
            for ln in raw_text.splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                key = str(obj.get("key", ""))
                resp_obj = obj.get("response")
                if not isinstance(resp_obj, dict) or obj.get("error"):
                    err_count += 1
                    out_fh.write(
                        json.dumps({"key": key, "model": model, "error": str(obj.get("error"))})
                        + "\n"
                    )
                    continue
                usage = resp_obj.get("usageMetadata") or {}
                p_tok = int(usage.get("promptTokenCount") or 0)
                c_tok = int(usage.get("cachedContentTokenCount") or 0)
                cand_tok = int(usage.get("candidatesTokenCount") or 0)
                th_tok = int(usage.get("thoughtsTokenCount") or 0)
                cost = compute_cost_usd(
                    guard.pricing_cfg,
                    model=model,
                    mode="batch",
                    prompt_tokens=p_tok,
                    candidates_tokens=cand_tok,
                    thoughts_tokens=th_tok,
                    cached_tokens=c_tok,
                    at_utc=ts_done,
                    assume_zero_cache=False,
                )
                guard.ledger.record_call(
                    model=model,
                    mode="batch",
                    purpose=purpose,
                    prompt_tokens=p_tok,
                    cached_tokens=c_tok,
                    candidates_tokens=cand_tok,
                    thoughts_tokens=th_tok,
                    cost_usd=cost,
                    request_id=key,
                    created_utc=ts_done,
                )
                text_out = _extract_batch_resp_text(resp_obj)
                out_fh.write(
                    json.dumps(
                        {
                            "key": key,
                            "model": model,
                            "purpose": purpose,
                            "text": text_out,
                            "prompt_tokens": p_tok,
                            "cached_tokens": c_tok,
                            "candidates_tokens": cand_tok,
                            "thoughts_tokens": th_tok,
                            "cost_usd": cost,
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                ok_count += 1
                cost_sum += cost
                in_sum += p_tok
                cache_sum += c_tok
                cand_sum += cand_tok
                think_sum += th_tok
        active_jobs.pop(chunk_slot, None)
        _save_jobs()
        chunks_done += 1

    return BatchRunSummary(
        model=model,
        purpose=purpose,
        chunks_completed=chunks_done,
        responses_ok=ok_count,
        responses_error=err_count,
        total_cost_usd=round(cost_sum, 6),
        prompt_tokens=in_sum,
        cached_tokens=cache_sum,
        candidates_tokens=cand_sum,
        thoughts_tokens=think_sum,
        output_jsonl=output_jsonl,
    )
