<#
.SYNOPSIS
Runs an AiClusterHub DeepSWE evaluation under WSL 2.
.DESCRIPTION
Requires an x64 WSL 2 Linux distribution with Python 3.10+, Git, curl, tar,
and access to a Linux Docker daemon with the Compose and Buildx plugins.
The first run installs the pinned benchmark runtime and caches task files
and Agent dependencies in the selected distribution.
.PARAMETER ApiKey
SecureString API key. Defaults to OPENAI_API_KEY or a masked prompt.
Use -NoAuth for endpoints that accept the EMPTY placeholder.
.PARAMETER DatasetPath
Optional Windows or WSL path to an existing directory of Harbor tasks.
.PARAMETER WslUser
Optional account in the chosen WSL distribution. This account needs Docker access.
.PARAMETER PrepareOnly
Downloads and checks the runtime and dataset without sending model requests.
.EXAMPLE
.\run-deepswe-wsl.ps1 -Dataset DeepSWE-mini -ApiBase https://gateway.example/v1 -Model my-model
.EXAMPLE
.\run-deepswe-wsl.ps1 -Dataset DeepSWE -ApiBase http://host.docker.internal:8000/v1 -Model org/model -NoAuth -Concurrency 2 -Attempts 1 -TimeoutMultiplier 1.5 -LlmCallKwargs 'temperature=1, top_p=0.95, max_tokens=8192'
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [ValidateSet('DeepSWE', 'DeepSWE-mini')] [string] $Dataset,
    [Parameter(Mandatory)] [uri] $ApiBase,
    [Parameter(Mandatory)] [ValidateNotNullOrEmpty()] [string] $Model,
    [securestring] $ApiKey,
    [switch] $NoAuth,
    [ValidateRange(1, 2147483647)] [int] $Attempts = 1,
    [ValidateRange(1, 2147483647)] [int] $Concurrency = 5,
    [double] $TimeoutMultiplier = 1.0,
    [AllowEmptyString()] [string] $LlmCallKwargs = 'temperature=1, top_p=0.95, max_tokens=16384',
    [string] $Distribution,
    [string] $WslUser,
    [string] $DatasetPath,
    [string] $OutputDirectory = (Join-Path (Get-Location).Path 'deepswe-results'),
    [switch] $PrepareOnly
)

$ErrorActionPreference = 'Stop'
if ($NoAuth -and $ApiKey) { throw 'Choose either -ApiKey or -NoAuth.' }
if ([double]::IsNaN($TimeoutMultiplier) -or [double]::IsInfinity($TimeoutMultiplier) -or
    $TimeoutMultiplier -lt 0.1) {
    throw 'TimeoutMultiplier must be finite and at least 0.1.'
}
if (-not $ApiBase.IsAbsoluteUri -or $ApiBase.Scheme -notin 'http', 'https' -or
    $ApiBase.UserInfo -or $ApiBase.Query -or $ApiBase.Fragment -or
    $ApiBase.AbsolutePath.TrimEnd('/').EndsWith('/chat/completions')) {
    throw 'Use an HTTP(S) OpenAI API base URL such as https://gateway.example/v1.'
}
if ($DatasetPath -and -not $DatasetPath.StartsWith('/')) {
    $DatasetPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($DatasetPath)
}

$wsl = (Get-Command wsl.exe -ErrorAction SilentlyContinue).Source
if (-not $wsl) { throw 'WSL is unavailable. Install an x64 Linux distribution with wsl --install.' }
$wslArgs = @()
if ($Distribution) { $wslArgs += @('--distribution', $Distribution) }
if ($WslUser) { $wslArgs += @('--user', $WslUser) }
$wslArgs += @('--cd', $PSScriptRoot, '--exec')
$probe = & $wsl @wslArgs uname -rm
if ($LASTEXITCODE -ne 0 -or ($probe -join '').Trim() -notmatch 'WSL2.*\s+x86_64$') {
    throw 'An x86_64 WSL 2 distribution with python3 is required. Check wsl --list --verbose.'
}

$key = ''
if (-not $PrepareOnly) {
    if ($NoAuth) {
        $key = 'EMPTY'
    } elseif ($ApiKey) {
        $key = [System.Net.NetworkCredential]::new('', $ApiKey).Password
    } elseif ($env:OPENAI_API_KEY) {
        $key = $env:OPENAI_API_KEY
    } else {
        $secureKey = Read-Host 'OpenAI-compatible API key' -AsSecureString
        $key = [System.Net.NetworkCredential]::new('', $secureKey).Password
    }
    if ([string]::IsNullOrWhiteSpace($key)) { throw 'Supply an API key, or use -NoAuth.' }
}

$inputJson = @{
    dataset = $Dataset
    dataset_path = $DatasetPath
    api_base = $ApiBase.AbsoluteUri
    api_key = $key
    model = $Model
    attempts = $Attempts
    concurrency = $Concurrency
    timeout_multiplier = $TimeoutMultiplier
    llm_call_kwargs = $LlmCallKwargs
    output_directory = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
    prepare_only = [bool] $PrepareOnly
} | ConvertTo-Json -Compress

$previousInput = $env:AICLUSTERHUB_DEEPSWE_INPUT
$previousWslEnv = $env:WSLENV
try {
    $env:AICLUSTERHUB_DEEPSWE_INPUT = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($inputJson))
    $wslEnvEntries = @($previousWslEnv -split ':' | Where-Object {
        $_ -and $_ -notmatch '^AICLUSTERHUB_DEEPSWE_INPUT(?:/.*)?$'
    })
    $env:WSLENV = ($wslEnvEntries + 'AICLUSTERHUB_DEEPSWE_INPUT/u') -join ':'
    & $wsl @wslArgs python3 -B ./run-deepswe-wsl.py
    $status = $LASTEXITCODE
} finally {
    $env:AICLUSTERHUB_DEEPSWE_INPUT = $previousInput
    $env:WSLENV = $previousWslEnv
}
exit $status
