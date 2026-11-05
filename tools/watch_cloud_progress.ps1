param(
    [string]$SshHost = "connect.westd.seetacloud.com",
    [int]$Port = 32781,
    [string]$SshUser = "root",
    [string]$KeyPath = "$env:USERPROFILE/.ssh/id_ed25519"
)
$ErrorActionPreference = "SilentlyContinue"
$remoteRoot = "/root/autodl-tmp/osu_mania_4k_critic"
$remoteCache = "/root/autodl-tmp/osu_critic_cache_all"
$prevCacheCount = -1
$prevCacheTime = Get-Date
$lastText = ""
try {
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class ConsoleQuickEdit {
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern IntPtr GetStdHandle(int nStdHandle);
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern bool GetConsoleMode(IntPtr hConsoleHandle, out uint lpMode);
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern bool SetConsoleMode(IntPtr hConsoleHandle, uint dwMode);
}
"@
    $handle = [ConsoleQuickEdit]::GetStdHandle(-11)
    $mode = 0
    [ConsoleQuickEdit]::GetConsoleMode($handle, [ref]$mode) | Out-Null
    [ConsoleQuickEdit]::SetConsoleMode($handle, $mode -band (-bnot 0x0040)) | Out-Null
} catch {}
[Console]::CursorVisible = $false
Clear-Host
$statusFile = Join-Path (Split-Path -Parent $PSScriptRoot) "runs\full_training\cloud_status.txt"
while ($true) {
    $text = Get-Content -LiteralPath $statusFile -Raw -ErrorAction SilentlyContinue
    if (-not $text) { $text = "" }
    $parts = $text -split "---"
    $progressText = $parts[0]
    $gpuText = ""
    if ($parts.Count -gt 1) {
        $gpuCandidates = @($parts[1] -split "\n" | Where-Object { $_.Trim() -ne "" } | Select-Object -First 1)
        if ($gpuCandidates.Count -gt 0) { $gpuText = $gpuCandidates[0].Trim() }
    }
    $sysText = if ($parts.Count -gt 2) { $parts[2].Trim() } else { "" }
    $ckptText = if ($parts.Count -gt 3) { $parts[3].Trim() } else { "-" }
    $cacheText = if ($parts.Count -gt 4) { $parts[4].Trim() } else { "-" }
    $logText = if ($parts.Count -gt 5) { $parts[5].Trim() } else { "-" }
    $lines = New-Object System.Collections.Generic.List[string]
    $lines.Add("=====================================================================")
    $lines.Add(" OsuMania4K-CriticFormer - CLOUD RTX PRO 6000 96GB - live training")
    $lines.Add(" $SshUser@$SshHost : $Port    local " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss"))
    $lines.Add("=====================================================================")
    if ($progressText -and $progressText.Trim().StartsWith("{")) {
        try {
            $p = $progressText | ConvertFrom-Json
            $eta = "-"
            if ($null -ne $p.eta_seconds) { $eta = "{0:N1} h" -f ($p.eta_seconds / 3600.0) }
            $elapsed = "{0:N1} min" -f ($p.elapsed_seconds / 60.0)
            $lines.Add(("stage      : {0}    epoch: {1}" -f $p.stage, $p.epoch))
            $lines.Add(("optim step : {0} / {1}" -f $p.step, $p.total_step_target))
            $lines.Add(("progress   : {0:P2}" -f $p.progress))
            $lines.Add(("loss       : {0:N5}" -f $p.loss))
            $lines.Add(("learning   : {0}" -f $p.lr))
            $lines.Add(("speed      : {0:N2} min/step" -f (1.0 / [double]$p.steps_per_second / 60.0)))
            $lines.Add(("elapsed    : {0}    ETA: {1}" -f $elapsed, $eta))
            $lines.Add(("updated    : {0}" -f $p.updated_at))
        } catch {
            $lines.Add("Progress JSON is being written...")
        }
    } else {
        $lines.Add("Training not started yet; waiting for cache upload...")
    }
    $lines.Add("---------------------------------------------------------------------")
    if ($gpuText) {
        $g = $gpuText.Split(",")
        if ($g.Count -ge 11) {
            $lines.Add(("GPU        : {0}" -f $g[0]))
            $fanText = if ($g[7].Trim() -eq "[N/A]") { "host-controlled" } else { $g[7].Trim() }
            $lines.Add(("GPU state  : util {0}  power {1}  SM {2}  mem {3}  temp {4}  fan {5}" -f $g[1], $g[2], $g[4], $g[5], $g[6], $fanText))
            $lines.Add(("GPU memory : used {0}  free {1}  total {2}" -f $g[8], $g[9], $g[10]))
        } else { $lines.Add("GPU        : " + $gpuText) }
    } else { $lines.Add("GPU        : -") }
    $cacheCount = 0
    if ($cacheText) {
        $cl = @($cacheText -split "\n" | Where-Object { $_.Trim() -ne "" })
        $cacheCount = [int]($cl[0].Trim())
        $cacheSize = if ($cl.Count -gt 1) { $cl[1].Trim() } else { "-" }
        $now = Get-Date
        $rate = "-"
        $rateValue = 0.0
        if ($prevCacheCount -ge 0) {
            $sec = [Math]::Max(1, ($now - $prevCacheTime).TotalSeconds)
            $rateValue = (($cacheCount - $prevCacheCount) / $sec) * 60.0
            $rate = "{0:N1} files/min" -f $rateValue
        }
        $prevCacheCount = $cacheCount
        $prevCacheTime = $now
        $cacheTarget = 14710
        $cachePct = 100.0 * $cacheCount / $cacheTarget
        $cacheEta = "-"
        if ($rateValue -gt 0.1) { $cacheEta = "{0:N0} min" -f (($cacheTarget - $cacheCount) / $rateValue) }
        $lines.Add(("CACHE      : {0} / {1} files ({2:N1}%)  {3}  rate {4}  ETA {5}" -f $cacheCount, $cacheTarget, $cachePct, $cacheSize, $rate, $cacheEta))
    }
    $lines.Add("---------------------------------------------------------------------")
    foreach ($s in ($sysText -split "\n")) { if ($s.Trim() -and $s -notmatch "bash -c cat" -and $s -notmatch "pgrep -af run_full_training") { $lines.Add($s.Trim()) } }
    $lines.Add("---------------------------------------------------------------------")
    $lines.Add("checkpoints:")
    foreach ($s in ($ckptText -split "`n")) { if ($s.Trim()) { $lines.Add("  " + $s.Trim()) } }
    $lines.Add("last log:")
    foreach ($s in ($logText -split "`n")) { if ($s.Trim()) { $lines.Add("  " + $s.Trim()) } }
    $maxLines = [Math]::Max(20, [int]([Console]::WindowHeight - 1))
    while ($lines.Count -lt $maxLines) { $lines.Add("") }
    if ($lines.Count -gt $maxLines) { $lines.RemoveRange($maxLines, $lines.Count - $maxLines) }
    $width = [Math]::Max(80, [int]([Console]::WindowWidth - 1))
    $rendered = ($lines | ForEach-Object { $_.PadRight($width).Substring(0, $width) }) -join "`n"
    [Console]::SetCursorPosition(0,0)
    [Console]::Write($rendered)
    Start-Sleep -Seconds 1
}