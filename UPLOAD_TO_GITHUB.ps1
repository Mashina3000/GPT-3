$ErrorActionPreference = 'Stop'
$RepositoryUrl = 'https://github.com/Mashina3000/GPT-3.git'
$SourceRoot = $PSScriptRoot
$TargetRoot = Join-Path $env:USERPROFILE 'NEXUS-RU-GPT-3'

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw 'Git is not installed. Install Git for Windows, then run this script again.'
}

if (-not (Test-Path (Join-Path $TargetRoot '.git'))) {
    if (Test-Path $TargetRoot) {
        throw "Target folder already exists but is not a Git repository: $TargetRoot"
    }
    git clone $RepositoryUrl $TargetRoot
    if ($LASTEXITCODE -ne 0) { throw 'Could not clone the GitHub repository.' }
}

Get-ChildItem -LiteralPath $SourceRoot -Force | Where-Object {
    $_.Name -notin @('.git', '.venv', '__pycache__', '.pytest_cache') -and
    $_.Extension -ne '.zip'
} | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination $TargetRoot -Recurse -Force
}

git -C $TargetRoot add --all
if ($LASTEXITCODE -ne 0) { throw 'git add failed.' }

git -C $TargetRoot diff --cached --quiet
if ($LASTEXITCODE -eq 0) {
    Write-Host 'No new changes to commit.'
    exit 0
}

$gitName = git -C $TargetRoot config user.name
$gitEmail = git -C $TargetRoot config user.email
if (-not $gitName -or -not $gitEmail) {
    throw 'Set your Git commit identity first: git config --global user.name "Your Name" and git config --global user.email "your-email".'
}

git -C $TargetRoot commit -m 'Build NEXUS-RU from-scratch training pipeline'
if ($LASTEXITCODE -ne 0) { throw 'git commit failed.' }

git -C $TargetRoot push -u origin HEAD:main
if ($LASTEXITCODE -ne 0) { throw 'git push failed. Check GitHub authorization and repository access.' }

Write-Host "NEXUS-RU uploaded successfully: https://github.com/Mashina3000/GPT-3"
