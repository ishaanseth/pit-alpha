"""Lightweight local GCP dispatcher: preflight, build, Spot VM, resume, and teardown."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from typing import Any

from pit_alpha.config import load_budget_config, repo_root
from pit_alpha.infra.gcp_ledger import GcpSpendLedger
from pit_alpha.infra.preflight import QuotaSnapshot, evaluate_preflight
from pit_alpha.llm.client import resolve_gcloud_binary

ZONES = ("us-central1-a", "us-central1-b", "us-central1-c", "us-central1-f")
IMAGE_TAG = "phase4"


def _log(msg: str) -> None:
    print(f"[gcp-dispatch] {msg}", flush=True)


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=check)


def _gcloud(
    gcloud_bin: str, args: list[str], *, check: bool = True
) -> subprocess.CompletedProcess[str]:
    return _run([gcloud_bin, *args], check=check)


def _check_gcs_exists(gcloud_bin: str, uri: str) -> bool:
    return _gcloud(gcloud_bin, ["storage", "ls", uri], check=False).returncode == 0


def _read_gcs_json(gcloud_bin: str, uri: str) -> dict[str, Any] | None:
    proc = _gcloud(gcloud_bin, ["storage", "cat", uri], check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    return json.loads(proc.stdout)


def _teardown_pit_alpha(gcloud_bin: str, project_id: str) -> None:
    """Delete all Compute Engine instances and disks matching labels.workload=pit-alpha."""
    _log("Running guaranteed teardown strictly filtered on labels.workload=pit-alpha...")
    inst_proc = _gcloud(
        gcloud_bin,
        [
            "compute",
            "instances",
            "list",
            f"--project={project_id}",
            "--filter=labels.workload=pit-alpha",
            "--format=json",
        ],
        check=False,
    )
    for vm in json.loads(inst_proc.stdout or "[]"):
        name = str(vm["name"])
        zone = str(vm["zone"]).rsplit("/", 1)[-1]
        _log(f"Deleting VM {name} in {zone}...")
        _gcloud(
            gcloud_bin,
            [
                "compute",
                "instances",
                "delete",
                name,
                f"--zone={zone}",
                f"--project={project_id}",
                "--quiet",
            ],
            check=False,
        )

    disk_proc = _gcloud(
        gcloud_bin,
        [
            "compute",
            "disks",
            "list",
            f"--project={project_id}",
            "--filter=labels.workload=pit-alpha",
            "--format=json",
        ],
        check=False,
    )
    for disk in json.loads(disk_proc.stdout or "[]"):
        name = str(disk["name"])
        zone = str(disk["zone"]).rsplit("/", 1)[-1]
        _log(f"Deleting disk {name} in {zone}...")
        _gcloud(
            gcloud_bin,
            [
                "compute",
                "disks",
                "delete",
                name,
                f"--zone={zone}",
                f"--project={project_id}",
                "--quiet",
            ],
            check=False,
        )


def _verify_idle(gcloud_bin: str, project_id: str) -> tuple[list[Any], list[Any]]:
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
    return inst, disks


def _ensure_generator_iam(gcloud_bin: str, project_id: str, bucket: str, sa_email: str) -> None:
    """Ensure mb-generator SA has least-privilege AR, GCS, Logging, and BigQuery roles."""
    for role in (
        "roles/artifactregistry.reader",
        "roles/logging.logWriter",
        "roles/bigquery.dataEditor",
        "roles/bigquery.jobUser",
    ):
        _gcloud(
            gcloud_bin,
            [
                "projects",
                "add-iam-policy-binding",
                project_id,
                f"--member=serviceAccount:{sa_email}",
                f"--role={role}",
                "--quiet",
            ],
            check=False,
        )
    _gcloud(
        gcloud_bin,
        [
            "storage",
            "buckets",
            "add-iam-policy-binding",
            f"gs://{bucket}",
            f"--member=serviceAccount:{sa_email}",
            "--role=roles/storage.objectAdmin",
            "--quiet",
        ],
        check=False,
    )


def main() -> int:
    root = repo_root()
    data_dir = root / "data"
    cfg = load_budget_config()
    project_id = cfg.gcp.project_id
    region = cfg.gcp.region
    bucket = cfg.gcp.bucket
    prefix = cfg.gcp.gcs_prefix
    sa_email = f"mb-generator@{project_id}.iam.gserviceaccount.com"
    image_uri = f"{region}-docker.pkg.dev/{project_id}/mutantbench/pit-alpha-worker:{IMAGE_TAG}"

    gcloud_bin = resolve_gcloud_binary()
    gcp_ledger = GcpSpendLedger(
        data_dir / "gcp_ledger.sqlite",
        cumulative_cap_usd=cfg.gcp.cumulative_cap_usd,
        single_launch_cap_usd=cfg.gcp.single_launch_cap_usd,
    )

    # 1. Dual lock sentinel & kill-switch preflight
    for rel in cfg.gcp.lock_sentinels:
        uri = f"gs://{bucket}/{rel}"
        if _check_gcs_exists(gcloud_bin, uri):
            raise RuntimeError(f"CIRCUIT_BREAKER_A: Lock sentinel present at {uri}")

    ks_state = _gcloud(
        gcloud_bin,
        [
            "functions",
            "describe",
            cfg.gcp.killswitch_function,
            "--gen2",
            f"--region={region}",
            f"--project={project_id}",
            "--format=value(state)",
        ],
    ).stdout.strip()
    topic_ok = (
        _gcloud(
            gcloud_bin,
            [
                "pubsub",
                "topics",
                "describe",
                cfg.gcp.budget_alerts_topic,
                f"--project={project_id}",
            ],
            check=False,
        ).returncode
        == 0
    )

    proj_q = json.loads(
        _gcloud(
            gcloud_bin,
            [
                "compute",
                "project-info",
                "describe",
                f"--project={project_id}",
                "--format=json(quotas)",
            ],
        ).stdout
    ).get("quotas", [])
    reg_q = json.loads(
        _gcloud(
            gcloud_bin,
            [
                "compute",
                "regions",
                "describe",
                region,
                f"--project={project_id}",
                "--format=json(quotas)",
            ],
        ).stdout
    ).get("quotas", [])

    def _qval(qlist: list[dict[str, Any]], metric: str) -> int:
        for q in qlist:
            if q.get("metric") == metric:
                return int(float(q.get("limit", 0)) - float(q.get("usage", 0)))
        return 0

    quotas = QuotaSnapshot(
        cpus_all_regions=_qval(proj_q, "CPUS_ALL_REGIONS"),
        c2d_cpus=_qval(reg_q, "C2D_CPUS"),
        preemptible_cpus=_qval(reg_q, "PREEMPTIBLE_CPUS"),
        cpus=_qval(reg_q, "CPUS"),
    )
    inst_now, _ = _verify_idle(gcloud_bin, project_id)
    active_pit = sum(
        1 for vm in inst_now if (vm.get("labels") or {}).get("workload") == "pit-alpha"
    )
    pf = evaluate_preflight(
        quotas=quotas,
        killswitch_active=(ks_state == "ACTIVE"),
        budget_topic_exists=topic_ok,
        active_pit_alpha_vms=active_pit,
        budget_cfg=cfg,
    )
    _log(
        f"Preflight PASSED: usable_vcpus={pf.usable_vcpus}, "
        f"machine={pf.machine_type}, killswitch={ks_state}"
    )

    expand_mode = "--mode" in sys.argv and "expand" in sys.argv
    worker_cmd = "worker-expand" if expand_mode else "worker-run"
    done_marker = "DONE_EXPAND.json" if expand_mode else "DONE.json"

    # 2. Ensure least-privilege IAM on mb-generator SA & seed GCS state from local
    _ensure_generator_iam(gcloud_bin, project_id, bucket, sa_email)
    state_uri = f"gs://{bucket}/{prefix}/state"
    # Remove any stale terminal markers from earlier runs
    _gcloud(
        gcloud_bin,
        ["storage", "rm", f"{state_uri}/{done_marker}", f"{state_uri}/CIRCUIT_BREAKER.json"],
        check=False,
    )

    seed_files = [
        ("llm_ledger.sqlite", data_dir / "llm_ledger.sqlite"),
        ("universe_public_equity_2022.parquet", data_dir / "universe_public_equity_2022.parquet"),
        ("survivorship_clean_report.json", data_dir / "survivorship_clean_report.json"),
        ("pilot/pilot_100.json", data_dir / "pilot" / "pilot_100.json"),
        ("pilot/pilot_results.jsonl", data_dir / "pilot" / "pilot_results.jsonl"),
        (
            "pilot/pilot_l3_tightened_reid.jsonl",
            data_dir / "pilot" / "pilot_l3_tightened_reid.jsonl",
        ),
    ]
    for rel, path in seed_files:
        if path.is_file():
            _gcloud(gcloud_bin, ["storage", "cp", str(path), f"{state_uri}/{rel}"])
    _log("Seeded local checkpoints & SQLite ledger to GCS.")

    # 3. Build worker container via Cloud Build (unless --skip-build)
    if "--skip-build" not in sys.argv:
        _log(f"Building {image_uri} via Cloud Build...")
        build_proc = _gcloud(
            gcloud_bin,
            [
                "builds",
                "submit",
                "--config=cloudbuild/worker.yaml",
                f"--project={project_id}",
                f"--substitutions=_TAG={IMAGE_TAG}",
                str(root),
            ],
            check=False,
        )
        if build_proc.returncode != 0:
            print(build_proc.stdout)
            print(build_proc.stderr, file=sys.stderr)
            raise RuntimeError("Cloud Build failed for pit-alpha-worker.")
        _log("Cloud Build succeeded.")
    else:
        _log(f"Skipping Cloud Build; reusing {image_uri}.")

    # 4. Launch ephemeral 1 x c2d-highcpu-8 Spot VM with dual labels & guaranteed finally teardown
    meta_url = (
        "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
    )
    py_tok = "import sys,json; print(json.load(sys.stdin)['access_token'])"
    startup_script = f"""#!/bin/bash
set -euo pipefail
trap 'sudo poweroff' EXIT
export HOME=/tmp
export DOCKER_CONFIG=/tmp/.docker
mkdir -p "$DOCKER_CONFIG"
TOKEN=$(curl -s -H "Metadata-Flavor: Google" "{meta_url}" | python3 -c "{py_tok}")
echo "$TOKEN" | docker login -u oauth2accesstoken --password-stdin https://{region}-docker.pkg.dev
docker pull {image_uri}
docker run --rm --network=host \\
  -e SEC_USER_AGENT="Ishaan Seth ishaanseth2005@gmail.com" \\
  {image_uri} {worker_cmd} || true
"""
    startup_file = data_dir / "worker_startup.sh"
    startup_file.write_text(startup_script, encoding="utf-8", newline="\n")

    labels_arg = ",".join(f"{k}={v}" for k, v in sorted(cfg.gcp.vm_labels.items()))
    max_attempts = 4
    terminal_payload: dict[str, Any] | None = None
    terminal_kind = ""

    try:
        for attempt in range(max_attempts):
            zone = ZONES[attempt % len(ZONES)]
            vm_name = f"pit-alpha-w-{int(time.time()) % 100000}"
            # Estimate <= $0.60 per 5h c2d-highcpu-8 Spot launch
            gcp_ledger.check_and_record_launch(
                workload=f"spot_worker_{attempt}",
                estimated_gross_usd=0.60,
                notes=f"{cfg.gcp.worker_machine_type} in {zone}",
            )
            _log(
                f"Launching standalone Spot VM {vm_name} "
                f"({cfg.gcp.worker_machine_type}) in {zone}..."
            )
            create_proc = _gcloud(
                gcloud_bin,
                [
                    "compute",
                    "instances",
                    "create",
                    vm_name,
                    f"--project={project_id}",
                    f"--zone={zone}",
                    f"--machine-type={cfg.gcp.worker_machine_type}",
                    "--provisioning-model=SPOT",
                    "--instance-termination-action=DELETE",
                    "--max-run-duration=5h",
                    "--image-family=cos-stable",
                    "--image-project=cos-cloud",
                    f"--boot-disk-size={cfg.gcp.worker_disk_gb}GB",
                    f"--boot-disk-type={cfg.gcp.worker_disk_type}",
                    "--boot-disk-auto-delete",
                    "--subnet=default",
                    f"--service-account={sa_email}",
                    "--scopes=cloud-platform",
                    f"--labels={labels_arg}",
                    f"--metadata-from-file=startup-script={startup_file}",
                ],
                check=False,
            )
            if create_proc.returncode != 0:
                _log(f"Launch in {zone} failed: {create_proc.stderr.strip()[:200]}")
                continue

            # Poll GCS status & VM state until DONE, CIRCUIT_BREAKER, or preemption
            while True:
                time.sleep(30)
                done_obj = _read_gcs_json(gcloud_bin, f"{state_uri}/{done_marker}")
                if done_obj is not None:
                    terminal_kind = "DONE"
                    terminal_payload = done_obj
                    break
                cb_obj = _read_gcs_json(gcloud_bin, f"{state_uri}/CIRCUIT_BREAKER.json")
                if cb_obj is not None:
                    terminal_kind = "CIRCUIT_BREAKER"
                    terminal_payload = cb_obj
                    break

                st = _read_gcs_json(gcloud_bin, f"{state_uri}/worker_status.json")
                if st:
                    _log(f"Worker status: stage={st.get('stage')} detail={json.dumps(st)[:180]}")

                desc = _gcloud(
                    gcloud_bin,
                    [
                        "compute",
                        "instances",
                        "describe",
                        vm_name,
                        f"--zone={zone}",
                        f"--project={project_id}",
                        "--format=value(status)",
                    ],
                    check=False,
                )
                if desc.returncode != 0 or desc.stdout.strip() in ("", "TERMINATED", "STOPPING"):
                    _log(
                        f"VM {vm_name} exited/preempted "
                        f"(status={desc.stdout.strip()!r}); checking terminal markers..."
                    )
                    done_obj = _read_gcs_json(gcloud_bin, f"{state_uri}/{done_marker}")
                    cb_obj = _read_gcs_json(gcloud_bin, f"{state_uri}/CIRCUIT_BREAKER.json")
                    if done_obj is not None:
                        terminal_kind, terminal_payload = "DONE", done_obj
                    elif cb_obj is not None:
                        terminal_kind, terminal_payload = "CIRCUIT_BREAKER", cb_obj
                    break

            if terminal_kind:
                break
    finally:
        _teardown_pit_alpha(gcloud_bin, project_id)
        inst_after, disks_after = _verify_idle(gcloud_bin, project_id)
        _log(f"Post-teardown verify: instances={inst_after}, disks={disks_after}")

    # 5. Sync lightweight results & updated ledger back locally
    sync_pairs = [
        ("llm_ledger.sqlite", data_dir / "llm_ledger.sqlite"),
        ("pilot/l4_pilot_summary.json", data_dir / "pilot" / "l4_pilot_summary.json"),
        ("results/final_results.json", data_dir / "results" / "final_results.json"),
        ("results/expanded_summary.json", data_dir / "results" / "expanded_summary.json"),
        ("results/site_summary.json", root / "site" / "data" / "summary.json"),
        (done_marker, data_dir / done_marker),
    ]
    for rel, dest in sync_pairs:
        dest.parent.mkdir(parents=True, exist_ok=True)
        _gcloud(gcloud_bin, ["storage", "cp", f"{state_uri}/{rel}", str(dest)], check=False)

    _log(
        f"REMOTE_COMPLETE: kind={terminal_kind or 'INCOMPLETE'} "
        f"gcp_est_usd=${gcp_ledger.cumulative_spent_usd():.2f}"
    )
    if terminal_payload is not None:
        print(json.dumps({"terminal": terminal_kind, "summary": terminal_payload}, indent=2)[:4000])
    return 0 if terminal_kind in ("DONE", "CIRCUIT_BREAKER") else 1


if __name__ == "__main__":
    raise SystemExit(main())
