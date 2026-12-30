# Shared by setup.ps1 (first setup) and components.ps1 (install / remove parts from the editor).
# Dot-source it: . (Join-Path $PSScriptRoot 'components-lib.ps1')
# Functions that run uv call Run-Uv, which the caller defines (setup.ps1 prints steps, components.ps1 reports progress).

$script:TorchSpec = @('torch==2.10.0', 'torchaudio==2.10.0', 'torchvision==0.25.0')
# Packages that only exist for PyTorch. The venv base (Python, MeCab, tokenizers, Flask ...) is shared with the Rust engine and is never removed.
$script:PytorchPackageNames = @('torch', 'torchaudio', 'torchvision', 'torchao', 'torchcodec')
$script:PytorchDirs = @('torch', 'functorch', 'torchgen', 'torchaudio', 'torchvision', 'torchao', 'torchcodec')

# Triton for Windows. The Linux CUDA wheel of torch brings its own triton; the Windows one does not. torch 2.10 pairs with triton 3.6.
$script:TritonWindowsSpec = 'triton-windows<3.7'

function Get-TorchIndexName([string]$Backend) {
    if ($Backend -eq 'cuda') { return 'cu128' }
    return 'cpu'
}

# torch + the requirements that follow it in the first setup (requirements-app.txt also pins torchao / torchcodec).
function Install-PytorchStack([string]$Python, [string]$Backend, [string]$ToolsDir) {
    $index = Get-TorchIndexName $Backend
    $torchArgs = @('pip', 'install', '--python', $Python) + $script:TorchSpec
    if ($env:KATARIBE_TORCH_FIND_LINKS) {
        # Development / tests only: install from a local wheel folder instead of download.pytorch.org.
        $torchArgs += @('--no-index', '--find-links', $env:KATARIBE_TORCH_FIND_LINKS)
    } else {
        $torchArgs += @('--index-url', "https://download.pytorch.org/whl/$index")
    }
    Run-Uv $torchArgs
    $reqArgs = @('pip', 'install', '--python', $Python, '-r', (Join-Path $ToolsDir 'requirements-app.txt'))
    if ($env:KATARIBE_TORCH_FIND_LINKS) { $reqArgs += @('--find-links', $env:KATARIBE_TORCH_FIND_LINKS) }
    Run-Uv $reqArgs
}

# Pinned like the first setup always did. silentcipher is installed without its dependencies (Flask, unpinned torch, ...).
$script:SilentcipherSpec = 'silentcipher @ https://github.com/SesameAILabs/silentcipher/archive/d46d7d0893a583d8968ab3a6626e2289faec9152.zip'
$script:DacvaeSpec = 'dacvae @ https://github.com/facebookresearch/dacvae/archive/414c20785fc3a28373073ea8ef7a1316eeeaca6e.zip'

# The Python-side foundation (Rust uses it too): the packages of requirements-base.txt.
function Install-Foundation([string]$Python, [string]$ToolsDir) {
    Run-Uv @('pip', 'install', '--python', $Python, '-r', (Join-Path $ToolsDir 'requirements-base.txt'))
}

# Everything the PyTorch engine needs on top of the foundation, up to (not including) the model download.
function Install-PytorchPart([string]$Python, [string]$Backend, [string]$ToolsDir) {
    # torch and the requirements after it (requirements-app.txt)
    Install-PytorchStack $Python $Backend $ToolsDir
    # descript-audiotools pins protobuf below 3.20, while modern ONNX needs
    # protobuf 3.20.2+; install the audio stack first, then the ONNX stack
    # without asking the resolver to reconcile those incompatible metadata.
    # ONNX 1.23 needs protobuf 6.31+ and fails to import on protobuf 5, which
    # --no-deps would not catch; keep it below 1.23 to match the protobuf cap.
    Run-Uv @('pip','install','--python',$Python,'--upgrade','protobuf>=4.25.1,<6','ml_dtypes>=0.5.4','flatbuffers==25.12.19','coloredlogs','packaging','sympy')
    Run-Uv @('pip','install','--python',$Python,'--no-deps','onnx>=1.16,<1.23','onnxruntime>=1.24,<2','onnxscript>=0.2','onnx_ir>=0.1')
    # A pinned DACVAE revision: this package comes from a git archive rather than a release, so a moving branch
    # would silently change the exported codec. Bump the commit hash deliberately.
    Run-Uv @('pip','install','--python',$Python,'--no-deps',$script:DacvaeSpec)
    Run-Uv @('pip','install','--python',$Python,'--no-deps',$script:SilentcipherSpec)
}

# First setup (Windows / CUDA): add triton-windows. It is optional, so a failure only prints a warning and the setup goes on with
# CUDA; it can be installed later from the editor (components.ps1 -Component triton-windows).
function Install-TritonWindowsOptional([string]$Python) {
    try {
        Run-Uv @('pip', 'install', '--python', $Python, $script:TritonWindowsSpec)
        & $Python -c "import triton; print('triton', triton.__version__)"
        if ($LASTEXITCODE -ne 0) { throw 'triton-windows was installed but cannot be imported.' }
    } catch {
        Write-Warning "triton-windows could not be installed: $($_.Exception.Message)"
        Write-Warning 'Setup continues with CUDA. You can install win-triton later from the editor settings.'
    }
}

function Ensure-Uv([string]$StateDir) {
    $uvInstallDir = Join-Path $StateDir 'bin'
    $uv = Join-Path $uvInstallDir 'uv.exe'
    $uvVersion = '0.9.7'
    if (!(Test-Path -LiteralPath $uv -PathType Leaf)) {
        Write-Host "[UV] Installing uv $uvVersion into $uvInstallDir..." -ForegroundColor Cyan
        $env:UV_INSTALL_DIR = $uvInstallDir
        $env:UV_NO_MODIFY_PATH = '1'
        $installerUrl = "https://astral.sh/uv/$uvVersion/install.ps1"
        try {
            Invoke-Expression (Invoke-RestMethod -Uri $installerUrl -ErrorAction Stop)
        }
        catch {
            throw "Failed to install uv $uvVersion from $installerUrl. Install uv manually from https://docs.astral.sh/uv/ and run setup again. $($_.Exception.Message)"
        }
        if (!(Test-Path -LiteralPath $uv -PathType Leaf)) {
            throw "uv installer completed but $uv was not created."
        }
    }
    return $uv
}

# .local\components.json remembers which parts were removed on purpose, so the launcher's setup check
# does not try to repair them, and how big they were (for the "about N GB" shown before reinstalling).
function Read-ComponentState([string]$StateDir) {
    $file = Join-Path $StateDir 'components.json'
    try {
        if (Test-Path -LiteralPath $file) {
            $state = Get-Content -LiteralPath $file -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($state) { return $state }
        }
    } catch {}
    return [pscustomobject]@{}
}

function Write-ComponentState([string]$StateDir, $State) {
    New-Item -ItemType Directory -Force $StateDir | Out-Null
    $file = Join-Path $StateDir 'components.json'
    $State | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath ($file + '.tmp') -Encoding UTF8
    Move-Item -LiteralPath ($file + '.tmp') -Destination $file -Force
}

function Set-ComponentStateValue([string]$StateDir, [string]$Component, [hashtable]$Values) {
    $state = Read-ComponentState $StateDir
    $current = @{}
    if ($state.PSObject.Properties[$Component]) {
        foreach ($p in $state.$Component.PSObject.Properties) { $current[$p.Name] = $p.Value }
    }
    foreach ($key in $Values.Keys) { $current[$key] = $Values[$key] }
    $state | Add-Member -NotePropertyName $Component -NotePropertyValue ([pscustomobject]$current) -Force
    Write-ComponentState $StateDir $state
}

function Test-PytorchRemovedOnPurpose([string]$StateDir) {
    $state = Read-ComponentState $StateDir
    return [bool]($state.PSObject.Properties['pytorch'] -and $state.pytorch.removed)
}

function Get-DirBytes([string]$Path) {
    if (!(Test-Path -LiteralPath $Path)) { return [int64]0 }
    $item = Get-Item -LiteralPath $Path -Force
    if (!$item.PSIsContainer) { return [int64]$item.Length }
    [int64]$sum = 0
    try {
        foreach ($f in [IO.Directory]::EnumerateFiles($Path, '*', [IO.SearchOption]::AllDirectories)) {
            try { $sum += ([IO.FileInfo]$f).Length } catch {}
        }
    } catch {}
    return $sum
}

# ---- NVIDIA TensorRT license ------------------------------------------------------------------------------------------
# TensorRT is downloaded from NVIDIA's servers (Python wheel, or the DLLs the Rust engine fetches). Before that, the user
# must agree to NVIDIA's license. kataribe shows only the link and a checkbox / Y-N prompt; the text is NVIDIA's own.
# No page exists for 11.3 alone: this is NVIDIA's current "License Agreement - NVIDIA TensorRT" page; the exact terms of the
# downloaded version are in the LICENSE.txt that comes with the wheel (placed next to the DLLs).
$script:TrtLicenseVersion = '11.3'
$script:TrtLicenseUrl = 'https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html'
$script:TrtWheelIndexUrl = 'https://pypi.nvidia.com/tensorrt-cu13-libs/'
$script:TrtWheelName = 'tensorrt_cu13_libs-11.3.0.99-py3-none-win_amd64.whl'

function Get-TrtLicenseConsent([string]$StateDir) {
    $state = Read-ComponentState $StateDir
    if ($state.PSObject.Properties['tensorrtLicense'] -and $state.tensorrtLicense.version -eq $script:TrtLicenseVersion) { return $state.tensorrtLicense }
    return $null
}

function Set-TrtLicenseConsent([string]$StateDir, [string]$Via) {
    $state = Read-ComponentState $StateDir
    $state | Add-Member -NotePropertyName 'tensorrtLicense' -NotePropertyValue ([pscustomobject]@{
        version = $script:TrtLicenseVersion; acceptedAt = [DateTime]::UtcNow.ToString('o'); via = $Via; url = $script:TrtLicenseUrl }) -Force
    Write-ComponentState $StateDir $state
}

# Console prompt for the bat files. Returns $true when agreed (or agreed before for this version).
function Confirm-TrtLicenseConsole([string]$StateDir) {
    if (Get-TrtLicenseConsent $StateDir) { return $true }
    Write-Host ''
    Write-Host 'TensorRT is downloaded from NVIDIA. Its use is subject to the NVIDIA TensorRT license agreement:' -ForegroundColor Yellow
    Write-Host "  $script:TrtLicenseUrl"
    Write-Host 'The original text at that link is what applies.'
    $answer = Read-Host 'Do you agree to the NVIDIA TensorRT license? [y/N]'
    if ($answer -notmatch '^(?i:y|yes)$') { return $false }
    Set-TrtLicenseConsent $StateDir 'console'
    return $true
}

# Put the wheel's LICENSE.txt next to the DLLs. Only the wheel's zip directory and that one entry are downloaded (HTTP range requests).
function Save-TrtWheelLicense([string]$Directory) {
    $target = Join-Path $Directory 'LICENSE.txt'
    if (Test-Path -LiteralPath $target) { return $true }
    try {
        $index = (Invoke-WebRequest -UseBasicParsing -Uri $script:TrtWheelIndexUrl).Content
        $m = [regex]::Match($index, 'href="([^"#]*' + [regex]::Escape($script:TrtWheelName) + ')')
        if (!$m.Success) { return $false }
        $wheelUrl = [Uri]::new([Uri]$script:TrtWheelIndexUrl, $m.Groups[1].Value).AbsoluteUri
        function Get-Range([long]$From, [long]$To) {
            $req = [Net.HttpWebRequest]::Create($wheelUrl)
            $req.AddRange($From, $To)
            $resp = $req.GetResponse()
            try {
                $ms = New-Object IO.MemoryStream
                $resp.GetResponseStream().CopyTo($ms)
                return $ms.ToArray()
            } finally { $resp.Dispose() }
        }
        $head = [Net.HttpWebRequest]::Create($wheelUrl); $head.Method = 'HEAD'
        $hr = $head.GetResponse(); $length = $hr.ContentLength; $hr.Dispose()
        $tailSize = [Math]::Min([long]262144, $length)
        $tail = Get-Range ($length - $tailSize) ($length - 1)
        $eocd = -1
        for ($i = $tail.Length - 22; $i -ge 0; $i--) { if ($tail[$i] -eq 0x50 -and $tail[$i+1] -eq 0x4b -and $tail[$i+2] -eq 5 -and $tail[$i+3] -eq 6) { $eocd = $i; break } }
        if ($eocd -lt 0) { return $false }
        $cdSize = [BitConverter]::ToUInt32($tail, $eocd + 12); $cdOffset = [BitConverter]::ToUInt32($tail, $eocd + 16)
        $cdStart = $cdOffset - ($length - $tailSize)
        if ($cdStart -lt 0) { $tail = Get-Range $cdOffset ($cdOffset + $cdSize - 1); $cdStart = 0 }
        $pos = [int]$cdStart
        $end = $pos + [int]$cdSize
        while ($pos -lt $end -and $tail[$pos+2] -eq 1 -and $tail[$pos+3] -eq 2) {
            $method = [BitConverter]::ToUInt16($tail, $pos + 10)
            $csize = [BitConverter]::ToUInt32($tail, $pos + 20)
            $nameLen = [BitConverter]::ToUInt16($tail, $pos + 28); $extraLen = [BitConverter]::ToUInt16($tail, $pos + 30); $commentLen = [BitConverter]::ToUInt16($tail, $pos + 32)
            $localOffset = [BitConverter]::ToUInt32($tail, $pos + 42)
            $name = [Text.Encoding]::UTF8.GetString($tail, $pos + 46, $nameLen)
            if ($name -match '\.dist-info/LICENSE\.txt$') {
                $local = Get-Range $localOffset ($localOffset + 30 + 512 + $csize)
                $dataStart = 30 + [BitConverter]::ToUInt16($local, 26) + [BitConverter]::ToUInt16($local, 28)
                $data = New-Object byte[] $csize
                [Array]::Copy($local, $dataStart, $data, 0, $csize)
                if ($method -eq 8) {
                    $ds = New-Object IO.Compression.DeflateStream((New-Object IO.MemoryStream (, $data)), [IO.Compression.CompressionMode]::Decompress)
                    $out = New-Object IO.MemoryStream; $ds.CopyTo($out); $data = $out.ToArray()
                }
                New-Item -ItemType Directory -Force $Directory | Out-Null
                [IO.File]::WriteAllBytes($target, $data)
                return $true
            }
            $pos += 46 + $nameLen + $extraLen + $commentLen
        }
    } catch { return $false }
    return $false
}
