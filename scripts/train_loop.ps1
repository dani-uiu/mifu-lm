# Reinicio automático del entrenamiento (plan, sección 6.2).
# Relanza src\train.py desde el último checkpoint si el proceso muere. Se detiene si termina bien
# (código 0) o si la pérdida diverge (código 3: hay que reanudar a mano con el LR más bajo).
#
# Uso (desde la raíz del repo):
#   powershell -ExecutionPolicy Bypass -File scripts\train_loop.ps1 -Config configs\dami.json
#   (opcional: -RunName dami-qat para guardar checkpoints y logs con otro nombre)
param(
    [Parameter(Mandatory = $true)][string]$Config,
    [string]$Python = "C:\Proyectos\.venv\Scripts\python.exe",
    [int]$MaxRestarts = 50,
    [string]$RunName = ""
)
$extra = @()
if ($RunName -ne "") { $extra = @("--run-name", $RunName) }
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
$restarts = 0
while ($true) {
    Write-Output ("[{0}] arranco train.py (reinicios: {1})" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $restarts)
    & $Python src\train.py --config $Config @extra
    $code = $LASTEXITCODE
    if ($code -eq 0) { Write-Output "entrenamiento terminado"; exit 0 }
    if ($code -eq 3) { Write-Output "divergencia: no reinicio; bajar lr_peak y reanudar a mano"; exit 3 }
    $restarts++
    if ($restarts -gt $MaxRestarts) { Write-Output "demasiados reinicios; me detengo"; exit 1 }
    Write-Output ("[{0}] train.py terminó con código {1}; reinicio en 60 s" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $code)
    Start-Sleep -Seconds 60
}
