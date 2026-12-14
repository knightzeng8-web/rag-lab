# AGENTS.md · rag-lab 协作约定

> 给 AI 代理和协作者的**环境契约**。读完这一页就应该能直接跑，不需要再猜解释器、再翻 setup 脚本。
> 面向用户的功能说明看 [README.md](README.md)；选型论证看 [PLAN.md](PLAN.md)。

---

## 1. Python：只有一个正确入口

**不要直接调用 `python`。** 本机至少存在 **四个** Python，行为完全不同：

| 解释器 | 版本 | 内容 | 用途 |
| :--- | :--- | :--- | :--- |
| `D:\rag-lab-venv\Scripts\python.exe` | 3.12.14 | torch 2.6.0+cu124、sentence-transformers、faiss、pypdf、fastapi、pyyaml、pytest | ✅ **本项目唯一正确的解释器** |
| `C:\ProgramData\miniconda3\python.exe` | 3.14.6 | requests、httpx、matplotlib 3.11、pydantic、numpy、scipy、pyyaml、pytest、**torch 2.13.0+cu132** | 出图、写需要 `requests` 的临时脚本；**不要**用它跑本项目主链路 |
| `C:\Users\<你>\.dsh\dsh-runtimes\...\python\python.exe` | 3.12.14 | **裸运行时**：只有 numpy / pandas / lxml / office 系 | ❌ 不要拿来跑本项目 |
| PATH 上的 `python` | — | Microsoft Store 占位符（`WindowsApps\python.exe`） | ❌ 不是真解释器，别用 |

> **为什么容易误判**：conda **不在 PATH 上**，也没有 `CONDA_*` 环境变量。
> 用 `Get-Command conda` / `where python` 判断"有没有装 conda"会得到错误结论。
> 判断方式应该是直接检查 `C:\ProgramData\miniconda3\python.exe` 是否存在。

> **编辑器怎么找到它**：项目根下的 `.venv` 是指向 `D:\rag-lab-venv` 的**目录联接（junction）**，
> 所以 VS Code / Cursor / PyCharm 的「自动发现 .venv」都会命中，不用每个编辑器单独配路径。
> 详见 §9。

**出图**要 matplotlib。本项目 venv 里没装，用 conda base 或任何装了 matplotlib 的解释器：

```powershell
$env:RAGLAB_PYTHON = "C:\ProgramData\miniconda3\python.exe"
.\run.ps1 -c "import matplotlib; print(matplotlib.__version__)"
```

裸运行时里**没有** `pyyaml` / `pytest` / `fastapi` / `pypdf`。直接跑会出现两种失败，且第二种更危险：

1. 显式 `ModuleNotFoundError`；
2. **静默降级**——`pyyaml` 缺失时 `load_config` 会退回内置默认值，`generation`/`retrieval` 的改动看起来"没生效却跑通了"。


### 常用第三方库放在哪

`requests` / `httpx` / `scipy` / `pydantic` / `pyyaml` / `pytest` 已装好：

| 库 | rag-lab venv | conda base |
| :--- | :---: | :---: |
| requests | ✅ | ✅ |
| httpx | ✅ | ✅ |
| scipy | ✅ | ✅ |
| pydantic | ✅ | ✅ |
| pyyaml | ✅ | ✅ |
| pytest | ✅ | ✅ |

补装到本项目 venv：

```powershell
.\run.ps1 -m pip install requests scipy
```

所以统一走包装器：

```powershell
.\run.ps1 -m rag.cli ask "混合检索为什么要用 RRF 融合？"
```

`run.ps1` 负责：找 venv → 设 `HF_HOME` / UTF-8 → 注入 LLM 凭据 → 转发参数。

venv 丢失时重建：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1        # CPU torch
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Torch cuda
```

> **venv 为什么在 `D:\` 而不是项目内 `.venv`**：工作区带 `Everyone Deny DeleteSubdirectoriesAndFiles` 的 ACL，pip 解包需要重命名/删除临时文件，会报 `[Errno 13] Permission denied`。放在沙箱外是最省事的解法，不要"优化"回项目内。

---

## 2. `run.ps1` 会设置的环境变量

| 变量 | 值 | 说明 |
| :--- | :--- | :--- |
| `HF_HOME` | `<root>\.hf-cache` | 模型权重放项目内，便于整体迁移 |
| `HF_ENDPOINT` | `https://hf-mirror.com` | 仅当本地还没有该模型缓存时设置 |
| `PYTHONUTF8` / `PYTHONIOENCODING` | `utf-8` | 否则 GBK 控制台下中文全是乱码 |
| `RAG_CONFIG` | `configs/deepseek.yaml` | 探测到可用 API Key 时自动启用生成式配置 |
| `DEEPSEEK_API_KEY` | 从 `~/.dsh/.credentials.yaml` 的 `refs.DEEPSEEK_API_KEY` 解析 | 只写进进程环境，**不落盘到仓库** |

- 想强制离线：`$env:RAG_OFFLINE=1`
- 想自己指定 key：先 `$env:DEEPSEEK_API_KEY="sk-..."` 再跑，`run.ps1` 不会覆盖
- 想换配置：`$env:RAG_CONFIG="configs/default.yaml"`
- 想换解释器：`$env:RAGLAB_PYTHON="<python.exe 全路径>"`，或 `$env:RAGLAB_VENV="<venv 目录>"`
  （解析顺序：`RAGLAB_PYTHON` → `RAGLAB_VENV` → `<项目根>\.venv` → `D:\rag-lab-venv`）

---

## 3. 常用命令

```powershell
.\run.ps1 -m rag.cli ingest data/corpus                  # 建索引
.\run.ps1 -m rag.cli ask "RRF 的常数 k 取多少？" --debug   # 问答 + 阶段耗时
.\run.ps1 -m rag.cli eval --tag baseline                 # 跑评测，写 reports/
.\run.ps1 -m rag.cli serve --port 8000                   # HTTP 服务
.\run.ps1 -m rag.cli info --config-dump                  # 打印生效配置（查"改动为何没生效"）
.\run.ps1 scripts/check_heavy_deps.py                    # 高级组件体检
.\run.ps1 -m rag.mcp.server                              # 手工起 MCP server（stdio）
```

配置覆盖优先级：`内置 DEFAULTS` ← `RAG_CONFIG 指向的文件` ← `--set a.b.c=value`。

---

## 4. 测试

```powershell
.\run.ps1 -m pytest -q
```

当前基线 **175 passed**。`pytest` 只装在 venv 里，裸运行时必然 per-module 报错——这不是代码坏了。

---

## 5. 目录职责

| 路径 | 职责 |
| :--- | :--- |
| `rag/ingest/` | 加载（md/txt/pdf/docx）+ 结构感知分块 |
| `rag/index/` | 向量（hashing / BGE / OpenAI）+ Faiss/NumPy + 手写 BM25 |
| `rag/retrieve/` | 混合召回、RRF 融合、词法/Cross-Encoder/LLM 重排、查询改写 |
| `rag/generate/` | 抽取式兜底 + OpenAI 兼容生成（含强制引用与拒答） |
| `rag/eval/` | 指标（Recall@k / nDCG / MRR / 引用准确率）与评测执行器 |
| `rag/mcp/` | 零依赖 JSON-RPC 2.0 stdio server，暴露 `kb_stats` / `kb_search` / `kb_answer` / `kb_ingest` |
| `rag/api/` | FastAPI + 单文件前端 |
| `configs/` | `default.yaml`（通用基线）、`deepseek.yaml`（本机生成式配置） |
| `data/corpus/` | 语料（md 为主） |
| `data/eval/` | 评测集 `qa.jsonl` / `qa-v2.jsonl` |
| `reports/` | 评测报告 + 消融 CSV，命名 `eval-<时间戳>-<tag>.{json,md}` |
| `scripts/` | 数据构建、消融、体检、MCP 启动器 |
| `.index/` | 落盘索引（可重建，别手改） |

---

## 6. 硬约定

1. **核心链路必须"只装 numpy 就能跑"**。新增重依赖一律进 `pyproject.toml` 的 `optional-dependencies.full`，并在 `check_heavy_deps.py` 里登记探测。
2. **不许把密钥提交进仓库**。key 只走进程环境（`run.ps1`）或 `~/.dsh/.credentials.yaml`。
3. **改配置后必跑 `info --config-dump` 确认生效**。本项目最大的坑是"配置没解析成功、静默用默认值"。
4. **评测结论必须可复现**：新增消融标签写进 `reports/ablation.csv`，别只留一坨 JSON。
5. **离线模式是特性不是降级**：`extractive-offline` 用于把"错在检索"和"错在生成"分开定位，删掉它等于失去归因能力。

---

## 7. 已知坑

| 现象 | 原因 | 处理 |
| :--- | :--- | :--- |
| `ModuleNotFoundError: pytest/pyyaml` | 用了裸运行时 | 走 `run.ps1` |
| 中文输出乱码 | GBK 控制台 | `run.ps1` 已设 UTF-8；自己写脚本时设 `$env:PYTHONUTF8=1` |
| `ask` 冷启动 30s+ | 加载 BGE 模型权重（33s），检索本身只有 26ms | 正常，别误判成检索慢 |
| pip 报 `Permission denied: ...whl.metadata` | 在沙箱工作区内建 venv | venv 放 `D:\`，或换 `-VenvDir` |
| `HF_TOKEN` 警告 | 匿名拉取 HF Hub | 无害；要提速就设 `HF_TOKEN` |
| `.hf-cache` 遍历报 `Access denied` | 历史沙箱留下的 `tmp*` **空目录**带 Deny-Delete 权限项 | **删不掉**（不是"可安全删除"）。0 字节，忽略即可；强行清需管理员改权限 |

---

## 8. DSH 集成（MCP 注册）

本机已把 `rag.mcp.server` 注册进 DeepSeek Harness，模型可直接调用
`mcp__rag__kb_stats` / `kb_search` / `kb_answer` / `kb_ingest`。

配置文件：`~/.dsh/profiles/desktop/cordis.patch.yml`，**修改后需重启 DSH**。

**关键坑**：新增插件条目必须包在 `insert:` 里。

```yaml
# ✅ 正确
- insert:
    - id: mcp-rag
      name: "@deepseek-ai/dsh-mcp-client"
      config: { ... }

# ❌ 错误：会被当成「对已有条目的 id 覆盖」，条目不存在 -> 静默忽略
- id: mcp-rag
  name: "@deepseek-ai/dsh-mcp-client"
  config: { ... }
```

症状是**不报错、不启动、工具不出现**，极难排查。写入后验证方式：

```powershell
# 1) 有没有子进程被拉起来
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'mcp_launch\.py' }
# 2) 模型侧工具表里有没有 mcp__rag__*
```

凭据不进配置文件：由 `scripts/mcp_launch.py` 在子进程内解析
（`dsh-mcp-client` 会清洗掉名字匹配 `KEY|TOKEN|SECRET` 的父进程环境变量）。

---

## 9. 编辑器接入（VS Code / Cursor / PyCharm）

### 为什么是 `.venv` 目录联接

venv 必须在 `D:\`（见 §1 的 ACL 说明），但三个编辑器的「自动发现」都只认**项目根下的 `.venv`**。
所以项目根有一个指向 `D:\rag-lab-venv` 的目录联接（junction）：

```powershell
# 重建（clone 之后必做一次；junction 不进 git）
cmd /c mklink /J "<项目根>\.venv" "D:\rag-lab-venv"
```

它不复制文件、不占空间；`sys.prefix` 会是 `.venv` 路径，`site-packages` 透过联接解析到真实目录。

### 三个编辑器的状态

| 编辑器 | 已做 | 验证方式 |
| :--- | :--- | :--- |
| **VS Code** | `.vscode/settings.json` 指定 `${workspaceFolder}\.venv`；Python / Pylance / Jupyter 扩展已装 | 打开项目 → 右下角解释器显示 `.venv`；`import torch` 能跳转 |
| **Cursor** | 同上；补装了 `ms-python.python` + `anysphere.cursorpyright` + `ms-python.debugpy` | 同上（Cursor 用自己的扩展目录，别以为装了 VS Code 就有了） |
| **PyCharm** | 全局 SDK 表已注册两个解释器；`.idea/misc.xml` 绑定了 `Python 3.12 (rag-lab-venv)` | 打开项目 → Settings → Python Interpreter 应显示该 venv 与已装包 |

### 出了问题的排查顺序

1. 右键 `python.exe` 看得到吗 → `dir <项目根>\.venv\Scripts\python.exe`
2. 目标还在吗 → `D:\rag-lab-venv\Scripts\python.exe`
3. 编辑器里手动选解释器：`<项目根>\.venv\Scripts\python.exe`

> PyCharm 的 SDK 条目改自 `%APPDATA%\JetBrains\PyCharm2026.2\options\jdk.table.xml`，
> 修改前已备份为 `jdk.table.xml.bak`。**PyCharm 运行时不要改这个文件**，它退出时会覆盖。


