param([Parameter(Mandatory=$true)][string]$Job)
$ErrorActionPreference='Stop'
if ($Job -notmatch '^[a-z0-9-]+$') { throw 'Invalid job name' }
$taskRoot = (Get-Location).Path
$folder = Join-Path 'artifacts/completion-detached-launches' $Job
$config = Join-Path $folder 'config.json'
if (-not (Test-Path -LiteralPath $config)) { throw 'Missing config' }
if (Test-Path -LiteralPath (Join-Path $folder 'launch.json')) { throw 'Refuse duplicate job launch' }
$p = Start-Process -FilePath 'C:/Users/43441/AppData/Local/Python/pythoncore-3.14-64/python.exe' -ArgumentList '-X','utf8','artifacts/completion-detached-launches/supervise.py',$config -WorkingDirectory $taskRoot -WindowStyle Hidden -PassThru
@{pid=$p.Id;start_time=$p.StartTime.ToString('o');launched_at=[DateTimeOffset]::Now.ToString('o');window_style='Hidden';
  supervisor_sha256=(Get-FileHash -LiteralPath 'artifacts/completion-detached-launches/supervise.py' -Algorithm SHA256).Hash;
  config_sha256=(Get-FileHash -LiteralPath $config -Algorithm SHA256).Hash} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $folder 'launch.json') -Encoding utf8
$p | Select-Object Id,StartTime
