param(
    [string]$ProjectId = "mutantbench-ishaanseth",
    [string]$Region = "us-central1",
    [string]$Bucket = "mutantbench-ishaanseth-mb-artifacts"
)

$ErrorActionPreference = "Stop"

Write-Host "Checking PIT-Alpha GCP preflight in project $ProjectId ($Region)..."

# 1. Check both kill-switch lock sentinels
$sentinels = @(
    "gs://$Bucket/control/LOCKED",
    "gs://$Bucket/pit-alpha/control/LOCKED"
)
foreach ($uri in $sentinels) {
    gcloud storage ls $uri 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) {
        throw "LOCKED sentinel detected at $uri. Aborting preflight."
    }
}

# 2. Verify kill-switch Cloud Function and Pub/Sub topic exist
gcloud functions describe mb-budget-killswitch --gen2 --region=$Region --project=$ProjectId --format="value(state)" | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Kill-switch function mb-budget-killswitch not found in $Region." }

gcloud pubsub topics describe budget-alerts --project=$ProjectId --format="value(name)" | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Pub/Sub topic budget-alerts not found in $ProjectId." }

# 3. Inspect regional & global CPU quotas
gcloud compute project-info describe --project=$ProjectId --format="json(quotas)"
if ($LASTEXITCODE -ne 0) { throw "Failed to query project-info quotas." }

gcloud compute regions describe $Region --project=$ProjectId --format="json(quotas)"
if ($LASTEXITCODE -ne 0) { throw "Failed to query region quotas." }

Write-Host "Preflight checks completed."
