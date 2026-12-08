param(
  [Parameter(Mandatory=$true)][string]$EndpointId,
  [Parameter(Mandatory=$true)][string]$SourceJob,
  [Parameter(Mandatory=$true)][string]$InputSha256,
  [ValidateSet("capture-shape","replay-shape","capture-sparse","capture-coordinate-shape","validate-sparse-sdpa-glb")][string]$Mode="capture-shape",
  [string]$ApiKey=$env:SPATIALA_RUNPOD_1536_API_KEY
)
$ErrorActionPreference="Stop"
if (-not $ApiKey) { throw "Set SPATIALA_RUNPOD_1536_API_KEY, or pass -ApiKey securely." }
if ($SourceJob -notmatch '^[0-9a-f]{32}$' -or $InputSha256 -notmatch '^[0-9a-f]{64}$') {
  throw "Invalid source ID or SHA256"
}
$job=[guid]::NewGuid().ToString("N")
$payload=@{input=@{
    diagnostic=$Mode
    schema_version=1
    client_job_id=$job
    source_job_id=$SourceJob
    input_sha256=$InputSha256
    params=@{
        pipeline_type="1536_cascade";seed=42;decimation_target=2000000;texture_size=2048
        remesh=$true;remesh_band=1.0;remesh_project=0.0;preprocess_image=$true;extension_webp=$false
    }
}}
Write-Host "Diagnostic job ID: $job (save this before submitting)"
$receipt=Join-Path $PWD ("diagnostic-"+$job+".json")
$payload|ConvertTo-Json -Depth 8|Set-Content -Encoding utf8 $receipt
$headers=@{Authorization="Bearer $ApiKey"}
$reply=Invoke-RestMethod -Method Post -Uri "https://api.runpod.ai/v2/$EndpointId/run" -Headers $headers -ContentType "application/json" -Body ($payload|ConvertTo-Json -Depth 8 -Compress)
@{job_id=$job;request_id=$reply.id;status=$reply.status;source_job_id=$SourceJob;mode=$Mode}|ConvertTo-Json|Set-Content -Encoding utf8 $receipt
Write-Host "RunPod request ID: $($reply.id)"
Write-Host "Receipt: $receipt"
Write-Host "Check RunPod Jobs for terminal state; do not resubmit if response is interrupted."
