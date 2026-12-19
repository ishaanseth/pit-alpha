param(
    [string]$ProjectId = "mutantbench-ishaanseth"
)

$ErrorActionPreference = "Stop"

Write-Host "Tearing down PIT-Alpha compute resources (labels.workload=pit-alpha) in $ProjectId..."

$instances = gcloud compute instances list --project=$ProjectId --filter="labels.workload=pit-alpha" --format="value(name,zone)"
if ($LASTEXITCODE -ne 0) { throw "Failed to list instances." }

foreach ($line in $instances) {
    if ([string]::IsNullOrWhiteSpace($line)) { continue }
    $parts = $line -split "\s+"
    $name = $parts[0]
    $zone = $parts[1]
    Write-Host "Deleting instance $name in $zone..."
    gcloud compute instances delete $name --zone=$zone --project=$ProjectId --quiet
    if ($LASTEXITCODE -ne 0) { throw "Failed to delete instance $name." }
}

$disks = gcloud compute disks list --project=$ProjectId --filter="labels.workload=pit-alpha" --format="value(name,zone)"
if ($LASTEXITCODE -ne 0) { throw "Failed to list disks." }

foreach ($line in $disks) {
    if ([string]::IsNullOrWhiteSpace($line)) { continue }
    $parts = $line -split "\s+"
    $name = $parts[0]
    $zone = $parts[1]
    Write-Host "Deleting disk $name in $zone..."
    gcloud compute disks delete $name --zone=$zone --project=$ProjectId --quiet
    if ($LASTEXITCODE -ne 0) { throw "Failed to delete disk $name." }
}

Write-Host "Verifying `$0.00/hr idle state across project $ProjectId..."
$remInstances = gcloud compute instances list --project=$ProjectId --format="json"
$remDisks = gcloud compute disks list --project=$ProjectId --format="json"
Write-Host "Remaining instances: $remInstances"
Write-Host "Remaining disks: $remDisks"
