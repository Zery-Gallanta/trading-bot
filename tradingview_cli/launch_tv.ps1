# launch_tv.ps1 - Launcher for TradingView Desktop with CDP enabled
# Run this script in PowerShell to launch TradingView with debugging enabled.

# 1. Kill existing TradingView processes
Write-Host "Closing existing TradingView instances..." -ForegroundColor Yellow
Stop-Process -Name "TradingView" -Force -ErrorAction SilentlyContinue

# 2. Check if port 9222 is occupied
Write-Host "Checking if port 9222 is occupied..." -ForegroundColor Yellow
$conn = Get-NetTCPConnection -LocalPort 9222 -ErrorAction SilentlyContinue
if ($conn) {
    foreach ($c in $conn) {
        $owningPid = $c.OwningProcess
        $proc = Get-Process -Id $owningPid -ErrorAction SilentlyContinue
        if ($proc) {
            Write-Host "Process '$($proc.ProcessName)' (PID: $owningPid) is occupying port 9222. Closing it..." -ForegroundColor Cyan
            Stop-Process -Id $owningPid -Force -ErrorAction SilentlyContinue
        }
    }
}

# 3. Find TradingView Windows Store App path
Write-Host "Locating TradingView Desktop installation..." -ForegroundColor Yellow
$pkg = Get-AppxPackage -Name "*TradingView.Desktop*"
if (-not $pkg) {
    Write-Error "TradingView Desktop AppX package not found! Please ensure it is installed."
    exit 1
}

$installDir = $pkg.InstallLocation
$tvExe = Join-Path $installDir "TradingView.exe"

if (-not (Test-Path $tvExe)) {
    Write-Error "TradingView.exe not found at: $tvExe"
    exit 1
}

# 4. Launch TradingView with debugging flag
Write-Host "Launching TradingView Desktop with --remote-debugging-port=9222 and origins flag..." -ForegroundColor Green
Start-Process -FilePath $tvExe -ArgumentList "--remote-debugging-port=9222", "--remote-allow-origins=*"

Write-Host "TradingView launched successfully! You can now run the MCP connection check." -ForegroundColor Green
