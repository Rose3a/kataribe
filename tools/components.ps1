# Install / remove the heavy parts of the kataribe folder from the editor (settings > capacity).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\components.ps1 -Action list
#   ... -Action install -Component pytorch|trt-python|triton-windows|rust [-Backend cuda|cpu]
#   ... -Action remove  -Component pytorch|trt-python|triton-windows|rust|rust-plan|uv-cache [-Name <plan id>] [-PurgeCache]
#   Anything that downloads TensorRT (install trt-python, install rust, remove trt-python while Rust needs its own copy) needs the
#   NVIDIA TensorRT license agreed first: pass -AcceptTrtLicense once the user agreed (recorded in .local\components.json).
#
# list prints one JSON line. install / remove print one line each:
#   PROGRESS <0-100> <text>   LOG <text>   DONE <bytes>   ERROR <code>: <reason>
# (messages are English on purpose; the editor shows its own Japanese text for each code.)
# Error codes: engine-running, rust-source-missing, rust-plans-missing, uv-missing, venv-missing,
#              trt-fetch-unsupported, trt-fetch-failed, trt-license-required, install-failed, remove-failed, bad-argument.
# Stop the engine before install / remove of a part it uses: the editor does that, and this script refuses when it finds
# a process running from the part.
# Environment (development): KATARIBE_RS_SOURCE = folder with kataribe-rs.exe (or target\release\kataribe-rs.exe); only the exe
# is taken from there: the ONNX and plans are made on this PC with the installed PyTorch (tools\rust\export_onnx.py),
# KATARIBE_TORCH_FIND_LINKS = local wheel folder used instead of download.pytorch.org.
param(
    [Parameter(Mandatory)][ValidateSet('list', 'install', 'remove', 'accept-trt-license')][string]$Action,
    [ValidateSet('pytorch', 'trt-python', 'triton-windows', 'rust', 'rust-plan', 'uv-cache')][string]$Component,
    [string]$Name,
    [ValidateSet('auto', 'cuda', 'cpu')][string]$Backend = 'auto',
    [switch]$PurgeCache,
    [switch]$AcceptTrtLicense,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'components-lib.ps1')
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false
$box = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$stateDir = Join-Path $box '.local'
$venv = Join-Path $stateDir 'venv'
$python = Join-Path $venv 'Scripts\python.exe'
$sitePackages = Join-Path $venv 'Lib\site-packages'
$rustDir = Join-Path $stateDir 'rust-engine'
$rustExe = Join-Path $rustDir 'kataribe-rs.exe'
$rustPlans = Join-Path $rustDir 'plans'
$rustTrt = Join-Path $rustDir 'trt'
$uvCache = Join-Path $stateDir 'uv-cache'
$partialMarker = Join-Path $rustDir 'install.partial'
$sourcesFile = Join-Path $PSScriptRoot 'components.json'

function Emit([string]$Line) { [Console]::Out.WriteLine($Line); [Console]::Out.Flush() }
$script:lastPercent = 0
# Never goes backwards (uv runs several times; each one measures its own growth).
function Emit-Progress([int]$Percent, [string]$Text) {
    $p = [Math]::Max($script:lastPercent, [Math]::Max(0, [Math]::Min(100, $Percent)))
    $script:lastPercent = $p
    Emit ("PROGRESS {0} {1}" -f $p, $Text)
}
function Fail([string]$Code, [string]$Reason) { Emit "ERROR ${Code}: $Reason"; exit 1 }

function Get-SetupBackend {
    if ($Backend -ne 'auto') { return $Backend }
    try {
        $saved = Get-Content (Join-Path $stateDir 'setup.json') -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($saved.backend -eq 'cuda') { return 'cuda' }
    } catch {}
    return 'cpu'
}

function Get-SitePackageDirs([string[]]$Names) {
    # <name> and <name>-<version>.dist-info, case-insensitive, '-' and '_' are the same
    $result = @()
    if (!(Test-Path -LiteralPath $sitePackages)) { return $result }
    foreach ($entry in Get-ChildItem -LiteralPath $sitePackages -Force -Directory -ErrorAction SilentlyContinue) {
        $n = $entry.Name.ToLowerInvariant()
        foreach ($want in $Names) {
            $w = $want.ToLowerInvariant()
            if ($n -eq $w -or $n -match ('^' + [regex]::Escape($w) + '-[0-9][^-]*\.(dist|egg)-info$')) { $result += $entry.FullName; break }
        }
    }
    return $result
}

function Get-InstalledDistNames([string]$Pattern) {
    $names = @()
    if (!(Test-Path -LiteralPath $sitePackages)) { return $names }
    foreach ($entry in Get-ChildItem -LiteralPath $sitePackages -Force -Directory -Filter '*.dist-info' -ErrorAction SilentlyContinue) {
        if ($entry.Name -match $Pattern) { $names += (($Matches[1]) -replace '_', '-') }
    }
    return $names
}

function Get-TrtDirs {
    $dirs = @()
    foreach ($entry in Get-ChildItem -LiteralPath $sitePackages -Force -Directory -ErrorAction SilentlyContinue) {
        if ($entry.Name -match '^tensorrt') { $dirs += $entry.FullName }
    }
    return $dirs
}

function Get-TritonDirs {
    $dirs = @()
    foreach ($entry in Get-ChildItem -LiteralPath $sitePackages -Force -Directory -ErrorAction SilentlyContinue) {
        if ($entry.Name -match '^triton') { $dirs += $entry.FullName }
    }
    return $dirs
}

# A folder that holds kataribe-rs.exe directly (e.g. ...\target\release) or the developer layout (exe under target\release).
function Resolve-RustDir([string]$Dir) {
    if (!$Dir -or !(Test-Path -LiteralPath $Dir -PathType Container)) { return $null }
    foreach ($exe in @((Join-Path $Dir 'kataribe-rs.exe'), (Join-Path $Dir 'target\release\kataribe-rs.exe'))) {
        if (Test-Path -LiteralPath $exe -PathType Leaf) {
            return [pscustomobject]@{ kind = 'env'; exe = $exe; dir = (Split-Path $exe -Parent) }
        }
    }
    return $null
}

# Where the exe comes from: KATARIBE_RS_SOURCE, else `rustSource` (a folder) in .local\components.json, else rustReleaseUrl.
function Get-RustSource {
    $found = Resolve-RustDir $env:KATARIBE_RS_SOURCE
    if ($found) { return $found }
    $configured = ''
    try { $configured = [string](Read-ComponentState $stateDir).rustSource } catch {}
    $found = Resolve-RustDir $configured
    if ($found) { return $found }
    $url = ''
    try { $url = [string]((Get-Content -LiteralPath $sourcesFile -Raw -Encoding UTF8 | ConvertFrom-Json).rustReleaseUrl) } catch {}
    if ($url) { return [pscustomobject]@{ kind = 'release'; url = $url } }
    return $null
}

# `kataribe-rs.exe version` -> {version, trt, plan_format, compat}
function Get-RustExeVersion([string]$Exe) {
    try { return ((& $Exe version) -join '' | ConvertFrom-Json) } catch { return $null }
}

function Get-ExportVersion {
    $text = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'rust\export_onnx.py') -Raw -Encoding UTF8
    if ($text -match '(?m)^EXPORT_VERSION\s*=\s*(\d+)') { return [int]$Matches[1] }
    return 0
}

function Get-GpuSm {
    try {
        $cap = (& nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1)
        return ([string]$cap).Trim().Replace('.', '')
    } catch { return '' }
}

function Read-RustVersionFile {
    try { return (Get-Content -LiteralPath (Join-Path $rustDir 'version.json') -Raw -Encoding UTF8 | ConvertFrom-Json) } catch { return $null }
}

# The plans must be made again when the exe's plan format, the export tool, TensorRT or the GPU changed (or nothing was built).
function Test-RustPlansStale($Old, $New) {
    if (!$Old -or !$New) { return $true }
    if (!$Old.models -or @($Old.models).Count -eq 0) { return $true }
    if ("$($Old.plan_format)" -ne "$($New.plan_format)") { return $true }
    if ("$($Old.trt)" -ne "$($New.trt)") { return $true }
    if ("$($Old.export_version)" -ne "$(Get-ExportVersion)") { return $true }
    $sm = Get-GpuSm
    if ($sm -and "$($Old.sm)" -ne $sm) { return $true }
    return $false
}

function Test-RustTrtPresent {
    if (Test-Path -LiteralPath (Join-Path $sitePackages 'tensorrt_libs\nvinfer_11.dll')) { return $true }
    if ($env:KATARIBE_NVINFER -and (Test-Path -LiteralPath $env:KATARIBE_NVINFER)) { return $true }
    return (Test-Path -LiteralPath (Join-Path $rustTrt 'nvinfer_11.dll'))
}

function Get-RunningFrom([string]$Needle, [string[]]$ProcessNames) {
    # Processes whose executable lives under $Needle (the engine is still using the part).
    $hits = @()
    try {
        foreach ($p in Get-CimInstance Win32_Process -ErrorAction Stop) {
            if ($ProcessNames -contains $p.Name.ToLowerInvariant() -and $p.ExecutablePath -and
                $p.ExecutablePath.StartsWith($Needle, [StringComparison]::OrdinalIgnoreCase)) { $hits += $p.ProcessId }
        }
    } catch {}
    return $hits
}

function Assert-NotRunning([string]$Component) {
    $hits = @()
    if ($Component -in @('pytorch', 'trt-python', 'triton-windows')) { $hits += @(Get-RunningFrom $venv @('python.exe', 'pythonw.exe')) }
    if ($Component -in @('rust', 'rust-plan', 'trt-python')) { $hits += @(Get-RunningFrom $rustDir @('kataribe-rs.exe')) }
    if ($hits.Count -gt 0) { Fail 'engine-running' "The engine is still running (PID $($hits -join ', ')). Stop it first." }
}

# ---- uv ------------------------------------------------------------------------------------------------------------
$script:uv = $null
$script:progressFrom = 0
$script:progressTo = 100
$script:expectedBytes = [int64]0
function Prepare-Uv {
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $stateDir 'python'
    $env:UV_CACHE_DIR = $uvCache
    $env:PYTHONUTF8 = '1'
    $uvPath = Join-Path $stateDir 'bin\uv.exe'
    if (!(Test-Path -LiteralPath $uvPath -PathType Leaf)) {
        if ($DryRun) { $script:uv = $uvPath; return }
        Emit-Progress 1 'Installing uv'
        try { $uvPath = Ensure-Uv $stateDir } catch { Fail 'uv-missing' $_.Exception.Message }
    }
    $script:uv = $uvPath
}

function Quote-Arg([string]$a) { if ($a -match '[\s"]') { return '"' + ($a -replace '"', '\"') + '"' } return $a }

# Runs a tool and reports progress by watching how much the given folders grew (uv and prepare.py print no progress to a pipe).
function Run-Tool([string]$Exe, [string[]]$Arguments, [string[]]$Watch) {
    if ($DryRun) { Emit ("CMD " + (Split-Path $Exe -Leaf) + " " + ($Arguments -join ' ')); return }
    $out = [IO.Path]::GetTempFileName(); $err = [IO.Path]::GetTempFileName()
    $start = @{}
    foreach ($w in $Watch) { $start[$w] = Get-DirBytes $w }
    try {
        $p = Start-Process -FilePath $Exe -ArgumentList (($Arguments | ForEach-Object { Quote-Arg $_ }) -join ' ') `
            -NoNewWindow -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
        $null = $p.Handle  # without this, ExitCode can come back empty after the process ends
        $lastLog = ''
        while (!$p.HasExited) {
            Start-Sleep -Milliseconds 1500
            if ($script:expectedBytes -gt 0) {
                [int64]$grown = 0
                foreach ($w in $Watch) { $grown = [Math]::Max($grown, (Get-DirBytes $w) - $start[$w]) }
                $ratio = [Math]::Min(1.0, [double]$grown / [double]$script:expectedBytes)
                Emit-Progress ([int]($script:progressFrom + ($script:progressTo - $script:progressFrom) * $ratio)) $script:progressText
            }
            $tail = @(Get-Content -LiteralPath $err -Tail 1 -ErrorAction SilentlyContinue) -join ''
            if (!$tail) { $tail = @(Get-Content -LiteralPath $out -Tail 1 -ErrorAction SilentlyContinue) -join '' }
            if ($tail -and $tail -ne $lastLog) { $lastLog = $tail; Emit ("LOG " + $tail.Trim()) }
        }
        $p.WaitForExit()
        if ($p.ExitCode -ne 0) {
            $msg = (@(Get-Content -LiteralPath $err -Tail 6 -ErrorAction SilentlyContinue) -join ' | ')
            throw "$(Split-Path $Exe -Leaf) failed ($($p.ExitCode)): $($Arguments[0..1] -join ' '): $msg"
        }
    } finally { Remove-Item -LiteralPath $out, $err -Force -ErrorAction SilentlyContinue }
}
$script:progressText = 'Downloading and installing packages'
function Run-Uv([string[]]$Arguments) { Run-Tool $script:uv $Arguments @($uvCache, $sitePackages) }

# ---- list ------------------------------------------------------------------------------------------------------------
function Get-DefaultInstallBytes([string]$Id, [string]$Backend) {
    $state = Read-ComponentState $stateDir
    if ($state.PSObject.Properties[$Id] -and $state.$Id.lastBytes) { return [int64]$state.$Id.lastBytes }
    # Measured on the Windows wheels (torch 2.10: cu128 about 4.6 GB on disk, cpu about 0.5 GB).
    if ($Id -eq 'pytorch') { if ($Backend -eq 'cuda') { return [int64]4600000000 } else { return [int64]500000000 } }
    if ($Id -eq 'trt-python') { return [int64]2400000000 }
    if ($Id -eq 'triton-windows') { return [int64]180000000 }
    return [int64]0
}

function Do-List {
    $backend = Get-SetupBackend
    $torchDirs = @(Get-SitePackageDirs $script:PytorchDirs) + @(Get-SitePackageDirs $script:PytorchPackageNames)
    $torchInstalled = Test-Path -LiteralPath (Join-Path $sitePackages 'torch\__init__.py')
    [int64]$torchBytes = 0
    foreach ($d in ($torchDirs | Select-Object -Unique)) { $torchBytes += Get-DirBytes $d }
    $trtDirs = @(Get-TrtDirs)
    $trtInstalled = Test-Path -LiteralPath (Join-Path $sitePackages 'tensorrt_libs')
    [int64]$trtBytes = 0
    foreach ($d in $trtDirs) { $trtBytes += Get-DirBytes $d }
    $tritonDirs = @(Get-TritonDirs)
    $tritonInstalled = Test-Path -LiteralPath (Join-Path $sitePackages 'triton\__init__.py')
    $tritonCacheDir = Join-Path $box '.cache\triton'
    [int64]$tritonBytes = Get-DirBytes $tritonCacheDir
    foreach ($d in $tritonDirs) { $tritonBytes += Get-DirBytes $d }
    $source = Get-RustSource
    $rustInstalled = (Test-Path -LiteralPath $rustExe -PathType Leaf) -and !(Test-Path -LiteralPath $partialMarker)
    [int64]$rustBytes = 0
    if (Test-Path -LiteralPath $rustDir) {
        foreach ($e in Get-ChildItem -LiteralPath $rustDir -Force) { if ($e.Name -ne 'plans') { $rustBytes += Get-DirBytes $e.FullName } }
    }
    # The exe is taken from the source; the plans are made here (about 5 GB, and about 5 GB more in the work folder meanwhile).
    [int64]$rustInstallBytes = 0
    $rustNote = ''
    if ($source -and $source.kind -eq 'env') {
        $rustInstallBytes = (Get-Item -LiteralPath $source.exe).Length + 5000000000
        if (!(Test-RustTrtPresent)) { $rustInstallBytes += 800000000 }
    } elseif ($source) {
        $rustNote = 'release'
    } else { $rustNote = 'no-distribution' }
    $plans = @()
    if (Test-Path -LiteralPath $rustPlans) {
        [int64]$shared = 0
        foreach ($e in Get-ChildItem -LiteralPath $rustPlans -Force) { if ($e.Name -ne 'models') { $shared += Get-DirBytes $e.FullName } }
        $plans += [pscustomobject]@{ id = 'shared'; label = 'shared'; bytes = $shared }
        $models = Join-Path $rustPlans 'models'
        if (Test-Path -LiteralPath $models) {
            foreach ($m in Get-ChildItem -LiteralPath $models -Force -Directory) {
                $label = $m.Name
                try { $label = [string](Get-Content -LiteralPath (Join-Path $m.FullName 'model.json') -Raw -Encoding UTF8 | ConvertFrom-Json).label } catch {}
                $plans += [pscustomobject]@{ id = $m.Name; label = $label; bytes = (Get-DirBytes $m.FullName) }
            }
        }
    }
    [int64]$plansBytes = 0
    foreach ($p in $plans) { $plansBytes += $p.bytes }
    $components = @(
        [pscustomobject]@{ id = 'pytorch'; installed = [bool]$torchInstalled; bytes = $torchBytes
            approxInstallBytes = (Get-DefaultInstallBytes 'pytorch' $backend); canInstall = $true; note = $backend
            removedOnPurpose = (Test-PytorchRemovedOnPurpose $stateDir) },
        [pscustomobject]@{ id = 'trt-python'; installed = [bool]$trtInstalled; bytes = $trtBytes
            approxInstallBytes = (Get-DefaultInstallBytes 'trt-python' $backend); canInstall = $torchInstalled; note = '' },
        [pscustomobject]@{ id = 'triton-windows'; installed = [bool]$tritonInstalled; bytes = $tritonBytes
            approxInstallBytes = (Get-DefaultInstallBytes 'triton-windows' $backend); canInstall = [bool]($torchInstalled -and $backend -eq 'cuda')
            note = $(if (!$torchInstalled) { 'pytorch-required' } elseif ($backend -ne 'cuda') { 'cuda-only' } else { '' }) },
        [pscustomobject]@{ id = 'rust'; installed = [bool]$rustInstalled; bytes = $rustBytes
            approxInstallBytes = $rustInstallBytes; canInstall = [bool]($source -and $torchInstalled); note = $(if ($source -and !$torchInstalled) { 'pytorch-required' } else { $rustNote }) }
    )
    $version = $null
    try { $version = Get-Content -LiteralPath (Join-Path $rustDir 'version.json') -Raw -Encoding UTF8 | ConvertFrom-Json } catch {}
    # An exe in the source that is newer than what is installed (plan format / TensorRT) means the plans must be rebuilt.
    $sourceVersion = $null
    $plansStale = $false
    if ($source -and $source.kind -eq 'env' -and $rustInstalled) {
        $sourceVersion = Get-RustExeVersion $source.exe
        $plansStale = [bool](Test-RustPlansStale $version $sourceVersion)
    }
    $result = [ordered]@{
        box = $box; backend = $backend; venvPresent = (Test-Path -LiteralPath $python -PathType Leaf)
        components = $components; rustPlans = $plans; rustPlansBytes = $plansBytes
        rustVersion = $version; uvCacheBytes = (Get-DirBytes $uvCache)
        rustSourceVersion = $sourceVersion
        rustExportVersion = (Get-ExportVersion)
        rustPlansStale = $plansStale
        rustNeedsTrtDownload = [bool](!(Test-RustTrtPresent))
        rustOwnTrtMissing = [bool](!(Test-Path -LiteralPath (Join-Path $rustTrt 'nvinfer_11.dll')))
        trtLicense = [ordered]@{ version = $script:TrtLicenseVersion; url = $script:TrtLicenseUrl; accepted = [bool](Get-TrtLicenseConsent $stateDir) }
        nvidiaGpu = [bool]((@(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Where-Object { $_.Name -match 'NVIDIA|GeForce|Quadro|Tesla' })).Count -gt 0)
    }
    Emit ($result | ConvertTo-Json -Depth 6 -Compress)
}

# ---- install / remove --------------------------------------------------------------------------------------------
function Remove-Quietly([string]$Path) {
    if (!(Test-Path -LiteralPath $Path)) { return }
    Remove-Item -LiteralPath $Path -Recurse -Force -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $Path) { Fail 'remove-failed' "Could not delete $Path (is something using it?)" }
}

function Do-InstallPytorch {
    if (!(Test-Path -LiteralPath $python -PathType Leaf)) { Fail 'venv-missing' 'The Python environment is missing. Run the first setup instead.' }
    Prepare-Uv
    $b = Get-SetupBackend
    Emit-Progress 3 "Installing PyTorch ($b)"
    $script:progressFrom = 5; $script:progressTo = 65
    # packages (torch, transformers, onnx ...) are about 5.5 GB for CUDA and 1.5 GB for CPU
    $script:expectedBytes = (Get-DefaultInstallBytes 'pytorch' $b) + 1000000000
    try { Install-PytorchPart $python $b $PSScriptRoot } catch { Fail 'install-failed' $_.Exception.Message }
    if ($DryRun) { Emit 'CMD prepare.py (model download and runtime check)'; Emit 'CMD generate_runtime_licenses.py'; Emit 'DONE 0'; return }
    # The Python engine's model (about 3 GB) and the runtime check.
    $script:progressFrom = 66; $script:progressTo = 94; $script:progressText = 'Downloading the model'
    $script:expectedBytes = 3300000000
    $prep = if ($b -eq 'radeon') { 'cpu' } else { $b }
    $env:HF_HOME = Join-Path $box '.cache\huggingface'
    try { Run-Tool $python @((Join-Path $PSScriptRoot 'prepare.py'), '--backend', $prep) @((Join-Path $box 'models'), (Join-Path $box '.cache\huggingface')) }
    catch { Fail 'install-failed' $_.Exception.Message }
    Emit-Progress 95 'Collecting runtime notices'
    & $python (Join-Path $PSScriptRoot 'generate_runtime_licenses.py') | Out-Null
    Emit-Progress 98 'Checking torch'
    & $python -c "import torch; print(torch.__version__)" | Out-Null
    if ($LASTEXITCODE -ne 0) { Fail 'install-failed' 'torch was installed but cannot be imported.' }
    Set-ComponentStateValue $stateDir 'pytorch' @{ removed = $false }
    Emit-Progress 100 'Done'
    Emit ("DONE " + (Get-DirBytes (Join-Path $sitePackages 'torch')))
}

function Do-RemovePytorch {
    Assert-NotRunning 'pytorch'
    $names = @(Get-InstalledDistNames '^(torch|torchaudio|torchvision|torchao|torchcodec)-[0-9]')
    [int64]$before = 0
    foreach ($d in (@(Get-SitePackageDirs $script:PytorchDirs) + @(Get-SitePackageDirs $script:PytorchPackageNames) | Select-Object -Unique)) { $before += Get-DirBytes $d }
    Emit-Progress 5 'Removing PyTorch packages'
    if ($names.Count -gt 0) {
        Prepare-Uv
        $script:expectedBytes = 0
        try { Run-Uv (@('pip', 'uninstall', '--python', $python) + $names) } catch { Fail 'remove-failed' $_.Exception.Message }
    }
    if (!$DryRun) {
        foreach ($d in $script:PytorchDirs) { Remove-Quietly (Join-Path $sitePackages $d) }
        Set-ComponentStateValue $stateDir 'pytorch' @{ removed = $true; lastBytes = $before; removedAt = [DateTime]::UtcNow.ToString('o') }
    }
    [int64]$freed = $before
    if ($PurgeCache) {
        Emit-Progress 70 'Deleting the downloaded wheels from the uv cache'
        Prepare-Uv
        $b0 = Get-DirBytes $uvCache
        try { Run-Uv (@('cache', 'clean') + @('torch', 'torchaudio', 'torchvision', 'torchao', 'torchcodec')) } catch { Fail 'remove-failed' $_.Exception.Message }
        if (!$DryRun) { $freed += [Math]::Max([int64]0, $b0 - (Get-DirBytes $uvCache)) }
    }
    Emit-Progress 100 'Done'
    Emit "DONE $freed"
}

function Assert-TrtLicense {
    if (Get-TrtLicenseConsent $stateDir) { return }
    if (!$AcceptTrtLicense) { Fail 'trt-license-required' "The NVIDIA TensorRT license ($script:TrtLicenseUrl) must be agreed to first." }
    if (!$DryRun) { Set-TrtLicenseConsent $stateDir 'editor' }
}

function Do-InstallTrtPython {
    if (!(Test-Path -LiteralPath $python -PathType Leaf)) { Fail 'venv-missing' 'The Python environment is missing. Run the first setup instead.' }
    Assert-TrtLicense
    Prepare-Uv
    Emit-Progress 3 'Installing TensorRT for Python'
    $script:progressFrom = 5; $script:progressTo = 68
    $script:expectedBytes = Get-DefaultInstallBytes 'trt-python' ''
    try { Run-Uv @('pip', 'install', '--python', $python, '-r', (Join-Path $box 'irodori-tts\requirements-trt.txt')) } catch { Fail 'install-failed' $_.Exception.Message }
    if ($DryRun) { Emit 'CMD trt_prepare.py (codec and DiT plans)'; Emit 'DONE 0'; return }
    # The plans the Python engine would build on its first TensorRT synthesis: the codec and the selected model's DiT.
    $checkpoint = ''
    try { $checkpoint = (Get-SelectedModel).checkpoint } catch {}
    $script:progressFrom = 70; $script:progressTo = 98; $script:progressText = 'Building the TensorRT plans for this GPU'
    $script:expectedBytes = 600000000
    Emit-Progress 70 $script:progressText
    $env:KATARIBE_HOME = $box
    try { Run-Tool $python @('-I', '-X', 'utf8', (Join-Path $PSScriptRoot 'trt_prepare.py'), $checkpoint) @((Join-Path $box '.cache\trt'), (Join-Path $box '.cache\trt-codec')) }
    catch { Fail 'install-failed' $_.Exception.Message }
    Emit-Progress 100 'Done'
    Emit ("DONE " + (Get-DirBytes (Join-Path $sitePackages 'tensorrt_libs')))
}

function Do-RemoveTrtPython {
    Assert-NotRunning 'trt-python'
    $names = @(Get-InstalledDistNames '^(tensorrt[a-z0-9_]*)-[0-9]')
    [int64]$before = 0
    foreach ($d in (Get-TrtDirs)) { $before += Get-DirBytes $d }
    # The Rust engine looks for the DLLs in this folder first; keep it working by fetching its own copy first.
    if ((Test-Path -LiteralPath $rustExe) -and !(Test-Path -LiteralPath (Join-Path $rustTrt 'nvinfer_11.dll')) -and !$DryRun) {
        Assert-TrtLicense
        Emit-Progress 3 'Fetching the TensorRT DLLs for the Rust engine'
        Fetch-Trt 3 60
    }
    Emit-Progress 65 'Removing TensorRT packages'
    if ($names.Count -gt 0) {
        Prepare-Uv
        $script:expectedBytes = 0
        try { Run-Uv (@('pip', 'uninstall', '--python', $python) + $names) } catch { Fail 'remove-failed' $_.Exception.Message }
    }
    if (!$DryRun) {
        foreach ($d in (Get-TrtDirs)) { Remove-Quietly $d }
        Set-ComponentStateValue $stateDir 'trt-python' @{ lastBytes = $before }
    }
    Emit-Progress 100 'Done'
    Emit "DONE $before"
}

function Do-InstallTritonWindows {
    if (!(Test-Path -LiteralPath $python -PathType Leaf)) { Fail 'venv-missing' 'The Python environment is missing. Run the first setup instead.' }
    Prepare-Uv
    Emit-Progress 3 'Installing triton-windows'
    $script:progressFrom = 5; $script:progressTo = 85; $script:progressText = 'Installing triton-windows'
    $script:expectedBytes = Get-DefaultInstallBytes 'triton-windows' ''
    try { Run-Uv @('pip', 'install', '--python', $python, $script:TritonWindowsSpec) } catch { Fail 'install-failed' $_.Exception.Message }
    if ($DryRun) { Emit 'DONE 0'; return }
    Emit-Progress 90 'Checking triton'
    & $python -c "import triton; print(triton.__version__)" | Out-Null
    if ($LASTEXITCODE -ne 0) { Fail 'install-failed' 'triton-windows was installed but cannot be imported.' }
    [int64]$installedBytes = 0
    foreach ($d in (Get-TritonDirs)) { $installedBytes += Get-DirBytes $d }
    Emit-Progress 100 'Done'
    Emit "DONE $installedBytes"
}

function Do-RemoveTritonWindows {
    Assert-NotRunning 'triton-windows'
    $names = @(Get-InstalledDistNames '^(triton[a-z0-9_]*)-[0-9]')
    $tritonCacheDir = Join-Path $box '.cache\triton'
    [int64]$before = Get-DirBytes $tritonCacheDir
    foreach ($d in (Get-TritonDirs)) { $before += Get-DirBytes $d }
    Emit-Progress 10 'Removing triton-windows packages'
    if ($names.Count -gt 0) {
        Prepare-Uv
        $script:expectedBytes = 0
        try { Run-Uv (@('pip', 'uninstall', '--python', $python) + $names) } catch { Fail 'remove-failed' $_.Exception.Message }
    }
    if (!$DryRun) {
        foreach ($d in (Get-TritonDirs)) { Remove-Quietly $d }
        Remove-Quietly $tritonCacheDir
        Set-ComponentStateValue $stateDir 'triton-windows' @{ lastBytes = $before }
    }
    Emit-Progress 100 'Done'
    Emit "DONE $before"
}

# kataribe-rs.exe fetch-trt <dir> prints PROGRESS <0-100> <text> / DONE <bytes> / ERROR <reason>
function Fetch-Trt([int]$From, [int]$To) {
    New-Item -ItemType Directory -Force $rustTrt | Out-Null
    $done = $false; $errorText = ''
    & $rustExe fetch-trt $rustTrt | ForEach-Object {
        $line = [string]$_
        if ($line -match '^PROGRESS (\d+) (.*)$') {
            Emit-Progress ([int]($From + ($To - $From) * [int]$Matches[1] / 100)) $Matches[2]
        } elseif ($line -match '^DONE ') { $done = $true }
        elseif ($line -match '^ERROR (.*)$') { $errorText = $Matches[1] }
        elseif ($line.Trim()) { Emit ("LOG " + $line.Trim()) }
    }
    if ($errorText) { Fail 'trt-fetch-failed' $errorText }
    if (Test-Path -LiteralPath (Join-Path $rustTrt 'nvinfer_11.dll')) {
        # The wheel's LICENSE.txt travels with the DLLs (fetch-trt itself does not copy it).
        if (!(Save-TrtWheelLicense $rustTrt)) { Emit 'LOG Could not fetch the TensorRT LICENSE.txt; the license text is at the link the user agreed to.' }
    }
    if (!$done -or !(Test-Path -LiteralPath (Join-Path $rustTrt 'nvinfer_11.dll'))) {
        Fail 'trt-fetch-unsupported' 'This kataribe-rs.exe cannot fetch the TensorRT DLLs (no fetch-trt result).'
    }
}

# The Rust engine reads the text tokenizer from <rust-engine>\tokenizer (removed together with the engine). The foundation's
# huggingface_hub downloads just those files (a few MB), without the model.
function Fetch-RustTokenizer {
    $cfg = $null
    try { $cfg = (Get-Content -LiteralPath $sourcesFile -Raw -Encoding UTF8 | ConvertFrom-Json).rustTokenizer } catch {}
    if (!$cfg -or !(Test-Path -LiteralPath $python -PathType Leaf)) { return }
    $dir = Join-Path $rustDir 'tokenizer'
    if (Test-Path -LiteralPath (Join-Path $dir 'tokenizer\tokenizer.json')) { return }
    Emit-Progress 9 'Fetching the tokenizer'
    $script = Join-Path ([IO.Path]::GetTempPath()) ('kataribe-tokenizer-' + [guid]::NewGuid().ToString('N') + '.py')
    $pyCode = @'
import json, sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], allow_patterns=json.loads(sys.argv[3]), local_dir=sys.argv[4])
'@
    [IO.File]::WriteAllText($script, $pyCode, (New-Object System.Text.UTF8Encoding $false))
    $patternsJson = ConvertTo-Json -InputObject @($cfg.patterns) -Compress
    try { & $python -X utf8 $script ([string]$cfg.repo) ([string]$cfg.revision) $patternsJson $dir | Out-Null }
    finally { Remove-Item -LiteralPath $script -Force -ErrorAction SilentlyContinue }
    if ($LASTEXITCODE -ne 0) { Fail 'install-failed' 'Could not download the tokenizer from Hugging Face.' }
}

# ---- Rust engine: the exe comes from the source; ONNX and plans are made on this PC with the installed PyTorch ---------

# Runs a Python stage of tools\rust\export_onnx.py. "STEP <text>" lines become the progress text; the percentage moves
# from $From to $To by elapsed time against $EstimateSeconds (the stage has no other measure).
function Run-PyStage([string[]]$Arguments, [int]$From, [int]$To, [int]$EstimateSeconds, [string]$Text) {
    if ($DryRun) { Emit ("CMD python " + ($Arguments -join ' ')); return }
    $out = [IO.Path]::GetTempFileName(); $err = [IO.Path]::GetTempFileName()
    $started = Get-Date
    $stepText = $Text
    try {
        $env:KATARIBE_HOME = $box
        $p = Start-Process -FilePath $python -ArgumentList (($Arguments | ForEach-Object { Quote-Arg $_ }) -join ' ') `
            -NoNewWindow -PassThru -RedirectStandardOutput $out -RedirectStandardError $err -WorkingDirectory $box
        $null = $p.Handle
        $seen = 0
        while (!$p.HasExited) {
            Start-Sleep -Milliseconds 1500
            $lines = @(Get-Content -LiteralPath $out -Encoding UTF8 -ErrorAction SilentlyContinue)
            for ($i = $seen; $i -lt $lines.Count; $i++) {
                if ($lines[$i] -match '^STEP (.*)$') { $stepText = $Matches[1] }
                elseif ($lines[$i].Trim()) { Emit ("LOG " + $lines[$i].Trim()) }
            }
            $seen = $lines.Count
            $ratio = [Math]::Min(0.95, ((Get-Date) - $started).TotalSeconds / [double]$EstimateSeconds)
            Emit-Progress ([int]($From + ($To - $From) * $ratio)) $stepText
        }
        $p.WaitForExit()
        $lines = @(Get-Content -LiteralPath $out -Encoding UTF8 -ErrorAction SilentlyContinue)
        for ($i = $seen; $i -lt $lines.Count; $i++) {
            if ($lines[$i] -match '^STEP (.*)$') { $stepText = $Matches[1] }
            elseif ($lines[$i].Trim()) { Emit ("LOG " + $lines[$i].Trim()) }
        }
        if ($p.ExitCode -ne 0) {
            $tail = (@(Get-Content -LiteralPath $err -Tail 8 -ErrorAction SilentlyContinue) -join ' | ')
            throw "export failed ($($p.ExitCode)): $($Arguments[0..2] -join ' '): $tail"
        }
    } finally { Remove-Item -LiteralPath $out, $err -Force -ErrorAction SilentlyContinue }
}

function Get-SelectedModel {
    if ($DryRun) { return [pscustomobject]@{ checkpoint = 'model.safetensors'; id = 'model'; label = 'model'; source = 'model' } }
    $env:KATARIBE_HOME = $box
    $text = (& $python -I -X utf8 (Join-Path $PSScriptRoot 'rust\select_model.py')) -join ''
    if ($LASTEXITCODE -ne 0 -or !$text) { Fail 'install-failed' 'Could not find the model the Python engine has selected.' }
    return ($text | ConvertFrom-Json)
}

function Build-RustPlans([bool]$Fresh, $ExeVersion) {
    # Everything below runs on the PyTorch the user has installed; the work folder (ONNX, several GB) is deleted afterwards.
    if (!(Test-Path -LiteralPath (Join-Path $sitePackages 'torch\__init__.py'))) { Fail 'pytorch-required' 'PyTorch is needed to make the Rust engine plans on this PC.' }
    if (!$DryRun) {
        & $python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
        if ($LASTEXITCODE -ne 0) { Fail 'cuda-required' 'The Rust engine needs an NVIDIA GPU with CUDA PyTorch.' }
    }
    $model = Get-SelectedModel
    Emit ("LOG model: " + $model.label)
    $work = Join-Path $rustDir 'build-tmp'
    $onnx = Join-Path $work 'onnx'
    $built = Join-Path $work 'plans'
    if (!$DryRun) { if (Test-Path -LiteralPath $work) { Remove-Item -LiteralPath $work -Recurse -Force }; New-Item -ItemType Directory -Force $onnx, $built | Out-Null }
    $export = Join-Path $PSScriptRoot 'rust\export_onnx.py'
    $sharedPlans = (!$Fresh) -and (Test-Path -LiteralPath (Join-Path $rustPlans 'codec_decoder.plan')) -and (Test-Path -LiteralPath (Join-Path $rustPlans 'watermark.plan')) -and (Test-Path -LiteralPath (Join-Path $rustPlans 'codec_encoder.plan'))
    $src = @('--source', $model.source)
    $planFmtArgs = if ($ExeVersion -and $ExeVersion.plan_format) { @('--plan-format', [string]$ExeVersion.plan_format) } else { @() }
    $jsonArgs = @('-I', '-X', 'utf8', $export, 'json', $built, '--checkpoint', $model.checkpoint, '--id', $model.id, '--label', $model.label) + $src + $planFmtArgs
    Run-PyStage $jsonArgs 9 10 5 'Checking the model'
    Run-PyStage @('-I', '-X', 'utf8', $export, 'encoders', $onnx, '--checkpoint', $model.checkpoint) 10 40 240 'Exporting the model parts'
    Run-PyStage @('-I', '-X', 'utf8', $export, 'dit', $onnx, '--checkpoint', $model.checkpoint) 40 54 150 'Exporting the DiT'
    if (!$sharedPlans) {
        Run-PyStage @('-I', '-X', 'utf8', $export, 'codec_decoder', $onnx, '--checkpoint', $model.checkpoint) 54 57 40 'Exporting the audio decoder'
        Run-PyStage (@('-I', '-X', 'utf8', $export, 'codec_encoder', $onnx, '--checkpoint', $model.checkpoint) + $planFmtArgs) 57 60 40 'Exporting the reference audio encoder'
        Run-PyStage (@('-I', '-X', 'utf8', $export, 'watermark', $onnx, '--checkpoint', $model.checkpoint) + $planFmtArgs) 60 63 40 'Exporting the watermark'
        Run-PyStage @('-I', '-X', 'utf8', $export, 'voice_latents', (Join-Path $built 'voice_latents')) 63 63 10 'Converting voice latents'
    }
    # build-plans builds every ONNX in the folder, one plan after the other (it prints "<name>: <s>s, <MB>")
    $stems = if ($DryRun) { @() } else { @(Get-ChildItem -LiteralPath $onnx -Filter '*.onnx' | ForEach-Object { $_.BaseName }) }
    $script:progressFrom = 64; $script:progressTo = 94; $script:progressText = 'Building the TensorRT plans for this GPU'
    $script:expectedBytes = 2700000000
    Emit-Progress 64 $script:progressText
    try { Run-Tool $rustExe @('build-plans', $onnx, $built) @($built) } catch { Fail 'install-failed' $_.Exception.Message }
    if ($DryRun) { return }
    Emit-Progress 95 'Placing the plans'
    foreach ($stem in $stems) { if (!(Test-Path -LiteralPath (Join-Path $built "$stem.plan"))) { Fail 'install-failed' "The plan for $stem was not built." } }
    if ($Fresh -and (Test-Path -LiteralPath $rustPlans)) {
        # the new plans replace everything built with the old format
        foreach ($e in @(Get-ChildItem -LiteralPath $rustPlans -Force)) { Remove-Item -LiteralPath $e.FullName -Recurse -Force }
    }
    $modelDir = Join-Path (Join-Path $rustPlans 'models') $model.id
    New-Item -ItemType Directory -Force $modelDir, $rustPlans | Out-Null
    $perModel = @('text', 'dur', 'kv', 'adaln', 'dit', 'caption', 'speaker', 'prefix')
    foreach ($stem in $perModel) {
        $f = Join-Path $built "$stem.plan"
        if (Test-Path -LiteralPath $f) { Copy-Item -LiteralPath $f -Destination $modelDir -Force }
    }
    Copy-Item -LiteralPath (Join-Path $onnx 'assets.safetensors') -Destination $modelDir -Force
    Copy-Item -LiteralPath (Join-Path $built 'model.json') -Destination $modelDir -Force
    if (!$sharedPlans) {
        foreach ($f in @('codec_decoder.plan', 'codec_encoder.plan', 'watermark.plan', 'codec_encoder.json', 'watermark.json')) {
            $src2 = if (Test-Path -LiteralPath (Join-Path $built $f)) { Join-Path $built $f } else { Join-Path $onnx $f }
            if (Test-Path -LiteralPath $src2) { Copy-Item -LiteralPath $src2 -Destination $rustPlans -Force }
        }
        if (Test-Path -LiteralPath (Join-Path $built 'voice_latents')) { Copy-Item -LiteralPath (Join-Path $built 'voice_latents') -Destination $rustPlans -Recurse -Force }
    }
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
    return $model.id
}

function Do-InstallRust {
    Assert-NotRunning 'rust'
    $source = Get-RustSource
    if (!$source) { Fail 'rust-source-missing' 'No Rust engine distribution is published yet (set KATARIBE_RS_SOURCE for development).' }
    if (!(Test-Path -LiteralPath $python -PathType Leaf)) { Fail 'venv-missing' 'The Python environment is missing.' }
    if ($source.kind -eq 'release') {
        # Release zip: kataribe-rs.exe only (the plans are made here). Not published yet.
        Emit-Progress 2 'Downloading the Rust engine'
        $tmp = Join-Path $stateDir ('downloads\rust-' + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Force $tmp | Out-Null
        try {
            $zip = Join-Path $tmp 'rust-engine.zip'
            if ($DryRun) { Emit "CMD download $($source.url)"; Emit 'DONE 0'; return }
            try { Invoke-WebRequest -UseBasicParsing -Uri $source.url -OutFile $zip } catch { Fail 'rust-source-missing' "Download failed: $($_.Exception.Message)" }
            Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $tmp 'x') -Force
            $root = Join-Path $tmp 'x'
            if (!(Test-Path (Join-Path $root 'kataribe-rs.exe'))) { $root = (Get-ChildItem $root -Directory | Select-Object -First 1).FullName }
            $source = [pscustomobject]@{ kind = 'env'; exe = (Join-Path $root 'kataribe-rs.exe'); dir = $root }
            Install-RustFrom $source
        } finally { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue }
        return
    }
    Install-RustFrom $source
}

function Install-RustFrom($source) {
    # The license covers using TensorRT, not only downloading it: ask even when the Python version's DLLs are shared.
    Assert-TrtLicense
    New-Item -ItemType Directory -Force $rustDir | Out-Null
    $oldVersion = Read-RustVersionFile
    $newExe = Get-RustExeVersion $source.exe
    $hasSharedPlans = (Test-Path -LiteralPath (Join-Path $rustPlans 'codec_decoder.plan')) -and
        (Test-Path -LiteralPath (Join-Path $rustPlans 'codec_encoder.plan')) -and
        (Test-Path -LiteralPath (Join-Path $rustPlans 'watermark.plan'))
    $modelsRoot = Join-Path $rustPlans 'models'
    $hasModelPlans = (Test-Path -LiteralPath $modelsRoot) -and (@(Get-ChildItem -LiteralPath $modelsRoot -Force -Directory -ErrorAction SilentlyContinue).Count -gt 0)
    $rebuild = [bool]((Test-RustPlansStale $oldVersion $newExe) -or !$hasSharedPlans -or !$hasModelPlans)
    if ($rebuild -and !(Test-Path -LiteralPath (Join-Path $sitePackages 'torch\__init__.py'))) { Fail 'pytorch-required' 'PyTorch is needed to make the Rust engine plans on this PC.' }
    # The exe is copied again on every install, so pressing "install" again updates it; compatible plans and DLLs stay.
    if (!$DryRun -and $rebuild) { Set-Content -LiteralPath $partialMarker -Value 'installing' -Encoding ASCII }
    Emit-Progress 2 'Copying the engine'
    if (!$DryRun) {
        Copy-Item -LiteralPath $source.exe -Destination $rustExe -Force
        foreach ($dll in Get-ChildItem -LiteralPath $source.dir -Filter '*.dll' -File -ErrorAction SilentlyContinue) {
            Copy-Item -LiteralPath $dll.FullName -Destination $rustDir -Force
        }
    } else { Emit "CMD copy $($source.exe) -> $rustExe" }
    if (Test-RustTrtPresent) {
        Emit-Progress 8 'TensorRT DLLs are already available (shared)'
    } elseif (!$DryRun) {
        Emit-Progress 3 'Fetching the TensorRT DLLs'
        Fetch-Trt 3 9
    }
    Fetch-RustTokenizer
    $modelId = $null
    if ($rebuild) {
        Emit 'LOG The plans need to be rebuilt (about 10 minutes, requires PyTorch)'
        $modelId = Build-RustPlans $true $newExe
    } else {
        Emit-Progress 95 'The existing plans are compatible; they are kept'
    }
    if ($DryRun) { Emit 'DONE 0'; return }
    $exeVersion = Get-RustExeVersion $rustExe
    $now = [DateTime]::UtcNow.ToString('o')
    $models = @()
    if (!$rebuild -and $oldVersion -and $oldVersion.models) { $models = @($oldVersion.models) }
    elseif ($modelId) { $models = @(@{ id = $modelId; plan_format = $exeVersion.plan_format; export_version = (Get-ExportVersion); built = $now }) }
    $version = [ordered]@{
        version = $(if ($exeVersion.version) { [string]$exeVersion.version } else { 'unknown' })
        trt = $(if ($exeVersion.trt) { [string]$exeVersion.trt } else { $null })
        plan_format = $exeVersion.plan_format; compat = $exeVersion.compat
        export_version = (Get-ExportVersion); sm = (Get-GpuSm); installedAt = $now; models = $models
    }
    $version | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $rustDir 'version.json') -Encoding UTF8
    Remove-Item -LiteralPath $partialMarker -Force -ErrorAction SilentlyContinue
    Emit-Progress 100 'Done'
    Emit ("DONE " + (Get-DirBytes $rustDir))
}

function Do-RemoveRust {
    Assert-NotRunning 'rust'
    [int64]$before = 0
    if (Test-Path -LiteralPath $rustDir) {
        foreach ($e in Get-ChildItem -LiteralPath $rustDir -Force) { if ($e.Name -ne 'plans') { $before += Get-DirBytes $e.FullName } }
    }
    Emit-Progress 20 'Removing the Rust engine'
    if (!$DryRun) {
        foreach ($e in @(Get-ChildItem -LiteralPath $rustDir -Force -ErrorAction SilentlyContinue)) {
            if ($e.Name -ne 'plans') { Remove-Quietly $e.FullName }
        }
    }
    Emit-Progress 100 'Done'
    Emit "DONE $before"
}

function Do-RemoveRustPlan {
    Assert-NotRunning 'rust-plan'
    if (!$Name -or $Name -notmatch '^[A-Za-z0-9._-]+$') { Fail 'bad-argument' 'Name is required (a plan id).' }
    $target = if ($Name -eq 'shared') { $null } else { Join-Path (Join-Path $rustPlans 'models') $Name }
    [int64]$bytes = 0
    if ($Name -eq 'shared') {
        foreach ($e in @(Get-ChildItem -LiteralPath $rustPlans -Force -ErrorAction SilentlyContinue)) {
            if ($e.Name -ne 'models') { $bytes += Get-DirBytes $e.FullName; if (!$DryRun) { Remove-Quietly $e.FullName } }
        }
    } else {
        if (!(Test-Path -LiteralPath $target)) { Fail 'bad-argument' "No such plan: $Name" }
        $bytes = Get-DirBytes $target
        if (!$DryRun) {
            Remove-Quietly $target
            $ver = Read-RustVersionFile
            if ($ver -and $ver.models) {
                $ver.models = @($ver.models | Where-Object { $_.id -ne $Name })
                $ver | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $rustDir 'version.json') -Encoding UTF8
            }
        }
    }
    Emit-Progress 100 'Done'
    Emit "DONE $bytes"
}

function Do-RemoveUvCache {
    [int64]$before = Get-DirBytes $uvCache
    Emit-Progress 10 'Cleaning the uv cache'
    Prepare-Uv
    if (Test-Path -LiteralPath $script:uv) {
        try { Run-Uv @('cache', 'clean') } catch { Fail 'remove-failed' $_.Exception.Message }
    } elseif (!$DryRun) { Remove-Quietly $uvCache }
    Emit-Progress 100 'Done'
    Emit ("DONE " + [Math]::Max([int64]0, $before - (Get-DirBytes $uvCache)))
}

try {
    if ($Action -eq 'list') { Do-List; exit 0 }
    if ($Action -eq 'accept-trt-license') { Set-TrtLicenseConsent $stateDir 'editor'; Emit 'DONE 0'; exit 0 }
    if (!$Component) { Fail 'bad-argument' '-Component is required.' }
    switch ("$Action/$Component") {
        'install/pytorch'    { Do-InstallPytorch }
        'remove/pytorch'     { Do-RemovePytorch }
        'install/trt-python'     { Do-InstallTrtPython }
        'remove/trt-python'      { Do-RemoveTrtPython }
        'install/triton-windows' { Do-InstallTritonWindows }
        'remove/triton-windows'  { Do-RemoveTritonWindows }
        'install/rust'       { Do-InstallRust }
        'remove/rust'        { Do-RemoveRust }
        'remove/rust-plan'   { Do-RemoveRustPlan }
        'remove/uv-cache'    { Do-RemoveUvCache }
        default { Fail 'bad-argument' "$Action $Component is not supported." }
    }
    exit 0
} catch {
    Emit ("ERROR install-failed: " + $_.Exception.Message)
    exit 1
}
