<#
rag-lab 命令包装器：解析依赖 venv 并运行，同时把 HF 缓存指到项目内。

解释器解析顺序（相对优先，便于协作；本机历史位置作兜底）：
    1. $env:RAGLAB_PYTHON        显式指定 python.exe 全路径
    2. $env:RAGLAB_VENV          指定 venv 目录
    3. <项目根>\.venv            协作/新克隆的标准位置
    4. D:\rag-lab-venv           本机历史位置（setup.ps1 默认，在 DSH 沙箱之外）

为什么不用写死的绝对路径：这个仓库是要给别人 clone 的。绝对路径换台机器就废，
而且会把本机目录结构带进版本库。所以脚本只认"相对项目根的位置"和两个环境变量。

为什么仍需包装器：本机有 4 个 Python（conda base 3.14 / rag-lab venv 3.12 /
DSH 裸运行时 3.12 / PATH 上的 Store 占位符）。`python` 这个名字不指向任何一个可用的，
直接裸调会得到显式 ModuleNotFoundError，或者更糟——pyyaml 缺失导致的**静默降级**
（配置看起来没生效却跑通了）。

用法（如果执行策略拦住了 `.\run.ps1`，前面加 `powershell -ExecutionPolicy Bypass -File`）：
    .\run.ps1 -m unittest discover -s tests
    .\run.ps1 -m rag.cli ask "RRF 的常数 k 取多少？"
    .\run.ps1 scripts/smoke_offline.py
    .\run.ps1 -c "import torch; print(torch.cuda.is_available())"

实现要点（三个踩过的坑，写在这里避免再犯）：
1. **不声明 param()**：PowerShell 参数名支持前缀匹配，`param([string[]] $CommandArgs)` 会把
   python 的 `-c` 当成 `-CommandArgs` 吃掉；改用 `$args` 才能原样透传。
2. **管道结果必须用 @() 包住**：单元素管道会退化成标量字符串，`$x[0]` 取到的是"第一个字符"，
   于是 `D:\rag-lab-venv` 被截成 `D`，拼出 `D:\Scripts\python.exe` 这种荒谬路径。
3. **本文件必须存成 UTF-8 with BOM**：Windows PowerShell 5.1 会按 ANSI 读无 BOM 的 .ps1，
   中文注释被误读后会破坏引号配对，报出 `Unexpected token ')'` 这种与真实原因无关的错。
#>

$Root = $PSScriptRoot
$CommandArgs = @($args)

if ($CommandArgs.Count -eq 0) {
    Write-Host "用法：.\run.ps1 <python 参数…>      例如 .\run.ps1 -m rag.cli info" -ForegroundColor Yellow
    exit 1
}

# --- 解释器解析：相对优先 ---
$candidates = @()
if ($env:RAGLAB_PYTHON) { $candidates += $env:RAGLAB_PYTHON }
if ($env:RAGLAB_VENV) { $candidates += (Join-Path $env:RAGLAB_VENV 'Scripts\python.exe') }
$candidates += (Join-Path $Root '.venv\Scripts\python.exe')
$candidates += 'D:\rag-lab-venv\Scripts\python.exe'

# 每个候选都过一遍 @()，避免单元素管道退化成字符串
$found = @($candidates | Where-Object { $_ -and (Test-Path $_) })

if ($found.Count -eq 0) {
    Write-Host "未找到依赖 venv，尝试过：" -ForegroundColor Red
    foreach ($c in $candidates) { Write-Host "  $c" -ForegroundColor DarkGray }
    Write-Host "创建：powershell -ExecutionPolicy Bypass -File .\setup.ps1" -ForegroundColor Red
    exit 1
}
$vpy = @($found)[0]



# 模型权重写在项目内方便整体迁移；同时禁止往 venv 写 .pyc（沙箱外不可写，省掉无害告警）
$env:HF_HOME = Join-Path $Root ".hf-cache"
$env:PYTHONDONTWRITEBYTECODE = "1"

# 中文输出在 GBK 控制台下会乱码：让 Python 以 UTF-8 写、控制台以 UTF-8 解码
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

# --- LLM 凭据注入 ---------------------------------------------------------
# 优先级：已有环境变量 > 项目 .env > DSH 凭据库。
# 只写进当前进程的环境，不落盘；RAG_OFFLINE=1 可完全跳过这段。
if (-not $env:RAG_OFFLINE -and -not $env:DEEPSEEK_API_KEY) {
    $envFile = Join-Path $Root ".env"
    if (Test-Path $envFile) {
        $hit = Select-String -Path $envFile -Pattern '^\s*DEEPSEEK_API_KEY\s*=\s*(\S+)' -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($hit) { $env:DEEPSEEK_API_KEY = $hit.Matches[0].Groups[1].Value.Trim().Trim('"').Trim("'") }
    }
    if (-not $env:DEEPSEEK_API_KEY) {
        $cred = Join-Path $env:USERPROFILE ".dsh\.credentials.yaml"
        if (Test-Path $cred) {
            $hit = Select-String -Path $cred -Pattern '^\s*DEEPSEEK_API_KEY:\s*(\S+)' -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($hit) { $env:DEEPSEEK_API_KEY = $hit.Matches[0].Groups[1].Value.Trim() }
        }
    }
}
# 有 key 且调用方没指定配置时，自动切到生成式配置；显式 RAG_CONFIG 永远优先。
if ($env:DEEPSEEK_API_KEY -and -not $env:RAG_CONFIG -and (Test-Path (Join-Path $Root "configs\deepseek.yaml"))) {
    $env:RAG_CONFIG = Join-Path $Root "configs\deepseek.yaml"
}

# 只有项目缓存里还没有模型时才建议镜像（已有缓存时避免多余的联网检查）
if (-not $env:HF_ENDPOINT -and -not (Test-Path (Join-Path $env:HF_HOME "hub\models--BAAI--bge-small-zh-v1.5"))) {
    $env:HF_ENDPOINT = "https://hf-mirror.com"
}

Set-Location $Root
Write-Host "[run] $vpy $($CommandArgs -join ' ')" -ForegroundColor DarkGray
& $vpy @CommandArgs
exit $LASTEXITCODE
