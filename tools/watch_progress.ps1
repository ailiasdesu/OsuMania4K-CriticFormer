$ErrorActionPreference = "SilentlyContinue"
$root = Split-Path -Parent $PSScriptRoot
$progress = Join-Path $root "runs\full_training\progress.json"
$log = Join-Path $root "runs\full_training\pipeline.log"
$run = Join-Path $root "runs\full_training"
while ($true) {
    Clear-Host
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host " OsuMania4K-CriticFormer - live training progress" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
    if (Test-Path $progress) {
        try {
            $p = Get-Content -LiteralPath $progress -Raw | ConvertFrom-Json
            $eta = "-"
            if ($null -ne $p.eta_seconds) { $eta = "{0:N1} h" -f ($p.eta_seconds / 3600.0) }
            Write-Host ("stage      : {0}" -f $p.stage) -ForegroundColor Green
            Write-Host ("epoch      : {0}" -f $p.epoch) -ForegroundColor Green
            Write-Host ("optim step : {0} / {1}" -f $p.step, $p.total_step_target) -ForegroundColor Green
            Write-Host ("progress   : {0:P1}" -f $p.progress) -ForegroundColor Green
            Write-Host ("loss       : {0:N4}" -f $p.loss) -ForegroundColor Yellow
            Write-Host ("learning   : {0}" -f $p.lr) -ForegroundColor Gray
            Write-Host ("speed      : {0:N2} min/step" -f (1.0 / [double]$p.steps_per_second / 60.0)) -ForegroundColor Gray
            Write-Host ("ETA        : {0}" -f $eta) -ForegroundColor Cyan
            Write-Host ("updated    : {0}" -f $p.updated_at) -ForegroundColor Gray
        } catch {
            Write-Host "progress.json exists but is being written..." -ForegroundColor Yellow
        }
    } else {
        Write-Host "waiting for progress.json (first optimizer step)..." -ForegroundColor Yellow
    }
    Write-Host ""
    Write-Host "checkpoints:" -ForegroundColor White
    Get-ChildItem -LiteralPath $run -File -Filter "stage*_step*.pt" | Sort-Object LastWriteTime -Descending | Select-Object -First 2 Name,LastWriteTime | Format-Table -AutoSize
    Get-ChildItem -LiteralPath $run -File -Filter "stage*_paused.pt" | Select-Object Name,LastWriteTime | Format-Table -AutoSize
    Write-Host "GPU:" -ForegroundColor White
    nvidia-smi --query-gpu=utilization.gpu,power.draw,clocks.sm,temperature.gpu,memory.used,memory.free --format=csv,noheader
    Write-Host ""
    Write-Host "last log:" -ForegroundColor White
    Get-Content -LiteralPath $log -Tail 6
    Start-Sleep -Seconds 2
}
