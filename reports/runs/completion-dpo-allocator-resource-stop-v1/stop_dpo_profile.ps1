$ErrorActionPreference='Stop'
$root=(Get-Location).Path
$folder=Join-Path $root 'reports/runs/completion-dpo-allocator-resource-stop-v1'
New-Item -ItemType Directory -Path $folder -ErrorAction Stop | Out-Null
$invocation=Join-Path $root 'reports/runs/completion-dpo-beta01-v1-invocation/run.json'
$child=Join-Path $root 'reports/runs/completion-dpo-beta01-v1/run.json'
$record=Get-Content -LiteralPath $invocation -Raw | ConvertFrom-Json
if ($record.status -ne 'running' -or $record.owned_pid -ne 53032) {throw 'Unexpected owned job identity'}
$processes=Get-CimInstance Win32_Process | Where-Object {$_.ProcessId -in 53032,47676}
$launcher=$processes|Where-Object ProcessId -eq 53032
$worker=$processes|Where-Object ProcessId -eq 47676
if (!$launcher -or !$worker -or $worker.ParentProcessId -ne 53032 -or $worker.CommandLine -notlike '*train_completion_lf_dpo.py*') {throw 'Owned process lineage mismatch'}
Copy-Item -LiteralPath $invocation -Destination (Join-Path $folder 'invocation.before-stop.json')
Copy-Item -LiteralPath $child -Destination (Join-Path $folder 'training.before-stop.json')
$observation=@{
 observed_at=[DateTimeOffset]::Now.ToString('o')
 processes=@($processes|Select-Object ProcessId,ParentProcessId,CreationDate,ExecutablePath,CommandLine)
 gpu_process_memory=@(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | Where-Object Name -Like 'pid_47676_*' | Select-Object Name,DedicatedUsage,SharedUsage,TotalCommitted,LocalUsage,NonLocalUsage)
 process_counters=@(Get-CimInstance Win32_PerfFormattedData_PerfProc_Process | Where-Object IDProcess -eq 47676 | Select-Object IDProcess,PercentProcessorTime,IOReadBytesPersec,IOWriteBytesPersec,PageFaultsPersec,WorkingSetPrivate)
 nvidia_smi=(& nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,noheader)
 reason='Bounded resource investigation: variable-length formal DPO training has reached six optimizer updates but significant shared GPU allocation and prolonged microbatches; retain partial attempt and revise allocator policy. Not an observed CUDA OOM.'
 optimizer_updates_observed=6
 completed_microbatch_count=$null
 profile_run_sha256=(Get-FileHash -LiteralPath $child -Algorithm SHA256).Hash
 invocation_run_sha256=(Get-FileHash -LiteralPath $invocation -Algorithm SHA256).Hash
 action='Terminate only recorder-owned launcher 53032 and its confirmed current descendants; do not rewrite original child run status'
}
$observation | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $folder 'before-stop-observation.json') -Encoding utf8
& taskkill /PID 53032 /T /F 1> (Join-Path $folder 'taskkill.stdout.txt') 2> (Join-Path $folder 'taskkill.stderr.txt')
$killExit=$LASTEXITCODE
@{recorded_at=[DateTimeOffset]::Now.ToString('o');actual_taskkill_exit_code=$killExit;still_present=@(Get-Process -Id 53032,47676 -ErrorAction SilentlyContinue|Select-Object Id,StartTime)} | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $folder 'after-stop.json') -Encoding utf8
Copy-Item -LiteralPath $PSCommandPath -Destination (Join-Path $folder 'stop_dpo_profile.ps1')
Write-Output $folder

