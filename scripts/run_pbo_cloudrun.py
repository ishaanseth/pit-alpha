"""Lightweight local dispatcher for Phase 3 C++20 128k/1.65B CPCV-PBO sweep on Cloud Run Jobs."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

from pit_alpha.config import load_budget_config, repo_root
from pit_alpha.infra.gcp_ledger import GcpSpendLedger
from pit_alpha.llm.client import resolve_gcloud_binary

IMAGE_TAG = "phase5-cpp"
JOBS = ("pit-alpha-pbo-prep", "pit-alpha-pbo-sweep", "pit-alpha-pbo-agg")


def _log(msg: str) -> None:
    print(f"[pbo-cloudrun] {msg}", flush=True)


def _gcloud(
    gcloud_bin: str, args: list[str], *, check: bool = True
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [gcloud_bin, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def _cleanup_jobs(gcloud_bin: str, project_id: str, region: str) -> None:
    _log("Deleting ephemeral Cloud Run Jobs...")
    for job in JOBS:
        _gcloud(
            gcloud_bin,
            [
                "run",
                "jobs",
                "delete",
                job,
                f"--project={project_id}",
                f"--region={region}",
                "--quiet",
            ],
            check=False,
        )


def _verify_idle(
    gcloud_bin: str, project_id: str, region: str
) -> tuple[list[Any], list[Any], list[Any]]:
    inst = json.loads(
        _gcloud(
            gcloud_bin, ["compute", "instances", "list", f"--project={project_id}", "--format=json"]
        ).stdout
        or "[]"
    )
    disks = json.loads(
        _gcloud(
            gcloud_bin, ["compute", "disks", "list", f"--project={project_id}", "--format=json"]
        ).stdout
        or "[]"
    )
    jobs = json.loads(
        _gcloud(
            gcloud_bin,
            [
                "run",
                "jobs",
                "list",
                f"--project={project_id}",
                f"--region={region}",
                "--format=json",
            ],
        ).stdout
        or "[]"
    )
    return inst, disks, jobs


def _deploy_and_exec_job(
    *,
    gcloud_bin: str,
    project_id: str,
    region: str,
    sa_email: str,
    image_uri: str,
    labels_arg: str,
    job_name: str,
    cmd_arg: str,
    tasks: int,
    parallelism: int,
    cpu: str,
    memory: str,
    timeout: str,
) -> None:
    _log(
        f"Deploying Cloud Run Job {job_name} "
        f"(tasks={tasks}, parallelism={parallelism}, cpu={cpu}, mem={memory})..."
    )
    dep = _gcloud(
        gcloud_bin,
        [
            "run",
            "jobs",
            "deploy",
            job_name,
            f"--project={project_id}",
            f"--region={region}",
            f"--image={image_uri}",
            f"--service-account={sa_email}",
            f"--labels={labels_arg}",
            f"--args={cmd_arg}",
            f"--tasks={tasks}",
            f"--parallelism={parallelism}",
            f"--cpu={cpu}",
            f"--memory={memory}",
            f"--task-timeout={timeout}",
            "--max-retries=1",
            "--set-env-vars=SEC_USER_AGENT=Ishaan Seth ishaanseth2005@gmail.com",
        ],
        check=False,
    )
    if dep.returncode != 0:
        raise RuntimeError(f"Deploy {job_name} failed: {dep.stderr.strip()}")

    _log(f"Executing {job_name} (--wait)...")
    ex = _gcloud(
        gcloud_bin,
        [
            "run",
            "jobs",
            "execute",
            job_name,
            f"--project={project_id}",
            f"--region={region}",
            "--wait",
        ],
        check=False,
    )
    if ex.returncode != 0:
        raise RuntimeError(f"Execute {job_name} failed: {ex.stderr.strip()[:500]}")
    _log(f"Job {job_name} SUCCEEDED.")


def main() -> int:
    root = repo_root()
    data_dir = root / "data"
    cfg = load_budget_config()
    gcloud_bin = resolve_gcloud_binary()
    project_id = cfg.gcp.project_id
    region = cfg.gcp.region
    bucket = cfg.gcp.bucket
    prefix = cfg.gcp.gcs_prefix
    sa_email = f"mb-generator@{project_id}.iam.gserviceaccount.com"
    image_uri = f"{region}-docker.pkg.dev/{project_id}/mutantbench/pit-alpha-cpp-worker:{IMAGE_TAG}"
    labels_arg = ",".join(f"{k}={v}" for k, v in sorted(cfg.gcp.vm_labels.items()))
    state_uri = f"gs://{bucket}/{prefix}/state"

    # 1. Dual lock sentinel + killswitch check
    for rel in cfg.gcp.lock_sentinels:
        chk = _gcloud(gcloud_bin, ["storage", "ls", f"gs://{bucket}/{rel}"], check=False)
        if chk.returncode == 0:
            raise RuntimeError(f"LOCK sentinel present: gs://{bucket}/{rel}")
    ks = _gcloud(
        gcloud_bin,
        [
            "functions",
            "describe",
            cfg.gcp.killswitch_function,
            f"--region={region}",
            f"--project={project_id}",
            "--gen2",
            "--format=value(state)",
        ],
    ).stdout.strip()
    if ks != "ACTIVE":
        raise RuntimeError(f"Killswitch not ACTIVE: {ks!r}")
    _log(f"Preflight PASSED (killswitch={ks}, locks clear).")

    gcp_ledger = GcpSpendLedger(
        data_dir / "gcp_ledger.sqlite",
        cumulative_cap_usd=cfg.gcp.cumulative_cap_usd,
        single_launch_cap_usd=cfg.gcp.single_launch_cap_usd,
    )
    gcp_ledger.check_and_record_launch(
        workload="pbo_cloudrun_200vcpu",
        estimated_gross_usd=3.50,
        notes="Cloud Build C++20 + 50x4vCPU Cloud Run Jobs 128k configs / 1.65B CPCV paths",
    )

    # 2. Build C++20 pybind11 worker container via Cloud Build (unless --skip-build)
    if "--skip-build" not in sys.argv:
        _log(f"Building {image_uri} via Cloud Build (includes build-time C++ parity check)...")
        bp = _gcloud(
            gcloud_bin,
            [
                "builds",
                "submit",
                "--config=cloudbuild/cpp-worker.yaml",
                f"--project={project_id}",
                f"--substitutions=_TAG={IMAGE_TAG}",
                str(root),
            ],
            check=False,
        )
        if bp.returncode != 0:
            print(bp.stdout)
            print(bp.stderr, file=sys.stderr)
            raise RuntimeError("Cloud Build failed for pit-alpha-cpp-worker.")
        _log("Cloud Build succeeded (C++20 parity verified at build time).")

    # Clear stale shards before fresh run
    _gcloud(gcloud_bin, ["storage", "rm", "-r", f"{state_uri}/pbo/shards"], check=False)

    try:
        # 3. Prep job (1 task x 4 vCPU)
        _deploy_and_exec_job(
            gcloud_bin=gcloud_bin,
            project_id=project_id,
            region=region,
            sa_email=sa_email,
            image_uri=image_uri,
            labels_arg=labels_arg,
            job_name="pit-alpha-pbo-prep",
            cmd_arg="pbo-prep",
            tasks=1,
            parallelism=1,
            cpu="4",
            memory="8Gi",
            timeout="900s",
        )

        # 4. Massive parallel sweep job (50 tasks x 4 vCPU = 200 vCPUs; graceful quota fallback)
        sweep_ok = False
        for par in (50, 25, 16):
            try:
                _deploy_and_exec_job(
                    gcloud_bin=gcloud_bin,
                    project_id=project_id,
                    region=region,
                    sa_email=sa_email,
                    image_uri=image_uri,
                    labels_arg=labels_arg,
                    job_name="pit-alpha-pbo-sweep",
                    cmd_arg="pbo-shard",
                    tasks=50,
                    parallelism=par,
                    cpu="4",
                    memory="8Gi",
                    timeout="1800s",
                )
                sweep_ok = True
                break
            except RuntimeError as exc:
                _log(f"Sweep parallelism={par} failed ({str(exc)[:140]}); lowering concurrency...")
        if not sweep_ok:
            raise RuntimeError("All Cloud Run sweep parallelism attempts failed.")

        # 5. Aggregator job (1 task x 8 vCPU, 16 GiB RAM for 1.65B CPCV paths + 20k CBB + BQ)
        _deploy_and_exec_job(
            gcloud_bin=gcloud_bin,
            project_id=project_id,
            region=region,
            sa_email=sa_email,
            image_uri=image_uri,
            labels_arg=labels_arg,
            job_name="pit-alpha-pbo-agg",
            cmd_arg="pbo-agg",
            tasks=1,
            parallelism=1,
            cpu="8",
            memory="16Gi",
            timeout="1800s",
        )
    finally:
        _cleanup_jobs(gcloud_bin, project_id, region)
        inst, disks, jobs = _verify_idle(gcloud_bin, project_id, region)
        _log(f"Post-cleanup idle verify: instances={inst}, disks={disks}, run_jobs={jobs}")

    # 6. Sync lightweight outputs locally
    for rel, dest in (
        ("results/site_summary.json", root / "site" / "data" / "summary.json"),
        ("pbo/pbo_results.json", data_dir / "pbo_results.json"),
    ):
        dest.parent.mkdir(parents=True, exist_ok=True)
        _gcloud(gcloud_bin, ["storage", "cp", f"{state_uri}/{rel}", str(dest)], check=False)

    _log(f"PBO_CLOUDRUN_COMPLETE: gcp_est_total=${gcp_ledger.cumulative_spent_usd():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
