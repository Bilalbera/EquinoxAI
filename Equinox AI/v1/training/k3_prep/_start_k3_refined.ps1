# K3 refinement eğitimini ayrı (detached) bir süreç olarak başlatır.
# Kullanım: powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\training\k3_prep\_start_k3_refined.ps1
$ErrorActionPreference = 'Stop'

$root = 'C:\Users\musab\OneDrive\Belgeler\VisualStudioCode\EquinoxAI\Equinox AI\v1'
$python = 'C:\Users\musab\OneDrive\Belgeler\VisualStudioCode\EquinoxAI\Equinox AI\.venv\Scripts\python.exe'
$env:PYTHONIOENCODING = 'utf-8'

$log = Join-Path $root 'training\k3_prep\k3_refined_train.log'
$err = Join-Path $root 'training\k3_prep\k3_refined_train.err.log'

$arguments = @(
  'training\train.py',
  '--init-from', 'training\checkpoints\equinoxai_k3_best.pt',
  '--checkpoint', 'training\checkpoints\equinoxai_k3_refined.pt',
  '--steps', '1000',
  '--eval-every', '100',
  '--eval-batches', '100',
  '--benchmark-every', '100',
  '--patience', '8'
)

$proc = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -WindowStyle Hidden
$proc.Id | Out-File -Encoding ascii (Join-Path $root 'training\k3_prep\k3_refined_train.pid')
Write-Output ("PID=" + $proc.Id)
