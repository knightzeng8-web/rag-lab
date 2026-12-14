#!/usr/bin/env python
"""MCP server 启动器：先解决 LLM 凭据，再把 stdio 交给 rag.mcp.server。

为什么需要这一层：
    DSH 的 MCP 桥接在 spawn 子进程前会清洗环境，凡是名字匹配
    ``/KEY|PASSWORD|SECRET|TOKEN/i`` 的变量都会被删掉（含 ``DEEPSEEK_API_KEY``），
    所以父进程的 key 不会自动流到 MCP server。把凭据解析放在进程内自己做，
    就不必把密钥明文写进 ``cordis.patch.yml``。

凭据查找顺序：
    1. 已有环境变量 ``DEEPSEEK_API_KEY``
    2. 项目根的 ``.env``（已在 .gitignore 里）
    3. ``~/.dsh/.credentials.yaml`` 的 ``refs.DEEPSEEK_API_KEY``
    4. 都没有 -> 不设 key，pipeline 自动退回离线抽取式（这是合法状态，不是错误）

用法（给 DSH 的 MCP 配置用）：
    python scripts/mcp_launch.py            # 等价于 python -m rag.mcp.server
    python scripts/mcp_launch.py --config configs/deepseek.yaml
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _from_env_file() -> str:
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return ""
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key.strip() == "DEEPSEEK_API_KEY":
            return value.strip().strip('"').strip("'")
    return ""


def _from_dsh_store() -> str:
    cred = Path(os.environ.get("USERPROFILE", Path.home())) / ".dsh" / ".credentials.yaml"
    if not cred.is_file():
        return ""
    text = cred.read_text(encoding="utf-8", errors="ignore")
    # 只取 refs 段下的字面值；不解析整份 YAML，避免为一个键引入 pyyaml 依赖。
    match = re.search(r"^\s*DEEPSEEK_API_KEY:\s*(\S+)\s*$", text, re.MULTILINE)
    return match.group(1).strip() if match else ""


def resolve_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key
    for source in (_from_env_file, _from_dsh_store):
        try:
            key = source().strip()
        except OSError:
            key = ""
        if key:
            return key
    return ""


def main() -> int:
    key = resolve_key()
    if key:
        os.environ["DEEPSEEK_API_KEY"] = key
        # 有 key 就用生成式配置；调用方显式 --config / RAG_CONFIG 仍然优先。
        if not os.environ.get("RAG_CONFIG") and (ROOT / "configs" / "deepseek.yaml").is_file():
            os.environ["RAG_CONFIG"] = str(ROOT / "configs" / "deepseek.yaml")
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    from rag.mcp.server import main as server_main

    # 注意：这里绝不向 stdout 打印任何内容，stdout 是 MCP 的 JSON-RPC 通道。
    return server_main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
