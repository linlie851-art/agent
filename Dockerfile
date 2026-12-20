# 可复现的验证环境：把 Python 3.13 + 重依赖钉死，用于换机器/交付前跑 pytest。
# 注意：容器里用不到 GPU，不要指望它加速日常检索（那在 PyCharm/Anaconda 里跑）。
FROM python:3.13-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# docling/opencv 需要的系统库（libgl1 给 opencv，glib2.0 给若干 GUI 依赖）
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 先装 CPU 版 torch：避免 pip 解析 embedding extras 时拉几百 MB 的 CUDA 依赖。
# 若 CPU 源在国内太慢，删掉这一行的 --index-url，改用默认源（会更大但通常更快）。
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# 依赖清单。extras 名称与 pyproject.toml 一致：dev(pytest) + embedding(transformers)
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir -e ".[dev,embedding]"

COPY tests/ ./tests/
CMD ["python", "-m", "pytest", "-q"]
