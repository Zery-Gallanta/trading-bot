# navigate_tv.ps1 - Programmatically open the chart page in TradingView Desktop
# This connects to the CDP WebSocket and triggers a navigation to the chart page.

$ErrorActionPreference = "Stop"

Write-Host "Fetching open pages from TradingView Desktop on port 9222..." -ForegroundColor Yellow
$targets = Invoke-RestMethod -Uri http://localhost:9222/json
$target = $targets | Where-Object { $_.type -eq "page" -and ($_.title -eq "New tab" -or $_.url -like "*new-tab*") } | Select-Object -First 1

if (-not $target) {
    Write-Host "No active 'New tab' found. Current targets:" -ForegroundColor Cyan
    $targets | Format-Table Title, Url, Type
    exit 0
}

$wsUrl = $target.webSocketDebuggerUrl
Write-Host "Connecting to debugger WebSocket: $wsUrl" -ForegroundColor Green

# Setup .NET ClientWebSocket
$ws = New-Object System.Net.WebSockets.ClientWebSocket
$cts = New-Object System.Threading.CancellationTokenSource
$connectTask = $ws.ConnectAsync($wsUrl, $cts.Token)
$connectTask.Wait()

# Build navigate command
$payload = @{
    id = 1
    method = "Page.navigate"
    params = @{
        url = "https://www.tradingview.com/chart/"
    }
} | ConvertTo-Json -Compress

$bytes = [System.Text.Encoding]::UTF8.GetBytes($payload)
$buffer = New-Object System.ArraySegment[Byte] -ArgumentList @(,$bytes)

# Send command
Write-Host "Sending navigation command to open TradingView chart..." -ForegroundColor Yellow
$sendTask = $ws.SendAsync($buffer, [System.Net.WebSockets.WebSocketMessageType]::Text, $true, $cts.Token)
$sendTask.Wait()

# Wait a second for execution
Start-Sleep -Seconds 1

# Close connection
$closeTask = $ws.CloseAsync([System.Net.WebSockets.WebSocketCloseStatus]::NormalClosure, "Finished", $cts.Token)
$closeTask.Wait()

Write-Host "Navigation command sent successfully! The TradingView window should now be loading the chart." -ForegroundColor Green
