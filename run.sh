#!/usr/bin/env bash
# 一键启动：建虚拟环境 → 装依赖 → 起服务 → 打开 http://127.0.0.1:8000
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"

if [ ! -d .venv ]; then
  echo "→ 创建虚拟环境 .venv"
  python3 -m venv .venv
fi
./.venv/bin/pip install -q --upgrade pip
echo "→ 安装依赖（首次含 torch 会较慢；只要界面可先跳过）"
./.venv/bin/pip install -q -e ".[dev]"

if [ ! -f .env ]; then
  echo "！ 未发现 .env，已按 .env.example 生成一份，请填入 DEEPSEEK_API_KEY"
  cp .env.example .env
fi

echo "→ 启动 http://${HOST}:${PORT}"
PYTHONPATH=src ./.venv/bin/python -m uvicorn paper_evidence_qa.api.app:app --host "$HOST" --port "$PORT"
