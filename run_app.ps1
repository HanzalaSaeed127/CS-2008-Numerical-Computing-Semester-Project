# Start the app from its project folder so local imports resolve correctly.
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

if (Get-Command python -ErrorAction SilentlyContinue) {
    & python (Join-Path $projectRoot "app.py")
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3 (Join-Path $projectRoot "app.py")
} else {
    throw "Python 3 is required. Install Python and try again."
}

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
