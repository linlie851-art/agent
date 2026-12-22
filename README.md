# 科研文献搜集与证据问答 Agent

课程课题编号 07（S01），AI for Science 类，形态：Agent。

## 一句话说明

系统维护一个**本地科研文献知识库**，也能按需联网搜集合法开放论文。面对一个研究问题时，Agent 先判断本地库够不够用，不够就联网补充，最后给出**每条事实都能追溯到原文页码/章节**的回答；证据不足时明确拒答，而不是编一个答案。

两条路径的证据**不得混写**：回答中的每条事实都标明来源类型（全文证据 / 摘要信息 / 模型推断）。

## 核心特性

- **可追溯问答**：每条事实带 `[n]` 引用，可点开定位到原文页码/章节；无引用不进正文。
- **对话式 Agent**：说人话即可，模型自己决定调哪个工具、要不要联网、是否继续检索。
- **类别检索范围**：界面可选择论文类别或自定义范围，过滤在打分前生效，避免中文查询命中无关文献；用户选的范围不会被模型改掉。
- **论文对比表**：`compare_papers` 把多篇论文按指定字段横向对比成 Markdown 表，每格可追溯到页码，缺字段写 `—` 并注明原因。
- **追问建议**：每轮回答结束给出 3 条「接着可以问」的建议，点击即发送，为用户提供灵感。
- **HyDE 查询改写**（默认关闭）：问题口语化/很短时先写假设段落再做向量召回；BM25 仍用原问题。
- **实时进度**：Web 界面轮询后端真实进度（检索、下载、解析、编码），不是猜时间的静态文案。
- **增量建版**：新论文入库只编码新增块，旧块向量跨版本复用。

## 技术栈

| 层 | 选型 |
| --- | --- |
| 生成模型 | DeepSeek（API） |
| 向量模型 | BGE-M3（本地推理，自动 GPU/CPU） |
| 向量检索 | NumPy 暴力点积（不引向量数据库） |
| 结构化 | Pydantic v2（输入/输出/错误/证据全部 schema 校验） |
| Web / REST | FastAPI + uvicorn（单文件 HTML，零构建、无 CDN） |

## 快速开始

### 1. 环境要求

- Python `>=3.11,<3.14`（推荐 3.13）。
- 独立虚拟环境，不要在 Anaconda base 环境上直接升级 Python。

### 2. 安装依赖

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

python -m pip install -e ".[dev,embedding]"
```

`dev` 是 pytest，`embedding` 是 torch + transformers。若 PyPI 的 torch 太慢/太大，先装 CPU 版：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,embedding]"
```

有 NVIDIA 显卡时装 CUDA 版可获得数量级加速（代码 `device` 默认 `auto`，有 CUDA 自动用）：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu132
```

验收：

```bash
python -c "import paper_evidence_qa, pydantic, fastapi, torch; print('ok')"
```

### 3. 配密钥

在项目根目录新建 `.env`，只写一行（用你自己的密钥）：

```dotenv
DEEPSEEK_API_KEY=sk-你的密钥
```

验收：

```bash
python -c "from paper_evidence_qa.env import load_dotenv; print(bool(load_dotenv('.env').get('DEEPSEEK_API_KEY')))"
```

> 密钥通过环境变量或 `.env` 读取，**已加入 `.gitignore`，不会提交**。环境变量优先级高于 `.env`。

### 4. 准备数据

仓库**不包含**知识库数据和向量模型（体积大、含本机状态），需自行备好：

| 目录/文件 | 作用 | 必需 |
| --- | --- | --- |
| `data/kb.sqlite3` | 已入库论文、分块与向量；没有它本地问答是空库 | 本地问答必需 |
| `data/models/bge-m3/` | BGE-M3 权重，代码用 `local_files_only=True` 加载，不联网下载 | 必需 |
| `data/files/` | 已下载的 PDF；仅在重新入库/解析时才用 | 可选 |

下载 BGE-M3（国内镜像）：

```bash
# Windows PowerShell 下先设镜像与禁用 XET:
$env:HF_ENDPOINT="https://hf-mirror.com"
$env:HF_HUB_DISABLE_XET="1"
huggingface-cli download BAAI/bge-m3 --local-dir data/models/bge-m3
```

也可用环境变量 `PAPER_QA_EMBEDDING_DIR` 指向别处的模型目录。

验收：

```bash
python -c "from paper_evidence_qa.retrieval.embedder import resolve_model_dir; print(resolve_model_dir())"
```

### 5. 启动

**必须在项目根目录**（`data/kb.sqlite3` 是相对路径）：

```bash
python -m uvicorn paper_evidence_qa.api.app:app --host 127.0.0.1 --port 8000
```

浏览器打开 `http://127.0.0.1:8000`，发一句人话即可。验收：输入「库里有几篇论文」，Agent 返回带工具轨迹的回答。

## 使用方式

### Web 界面（推荐）

**证据画布**：单文件 HTML，零构建、零 CDN，`GET /` 直接返回 `src/paper_evidence_qa/api/static/index.html`。

- **首屏**：黑底巨型标题 + 环形粒子轨道，左下输入研究问题，右下是库规模统计（论文数取自后端，分块数无接口时为 `—`）。
- **研究视图**：左侧是证据星图——问题居中、命中论文环绕、虚线表示语义连线，实心 `● LIB` 为全文、空心 `○ ABS` 仅摘要；右侧是阅读面板，结论带圆形编号引用，点编号或节点开论文详情。
- **检索范围**：`SCOPE` 抽屉里的类别来自后端 `/api/v1/paper-qa-tasks/categories`，空库时给出空态提示，不会假装有类别。
- **历史**：会话存浏览器 localStorage（`paperqa.evidence.canvas.v1`），刷新不丢；同会话内多次追问共享检索快照，指代成立。
- **状态条**：`LIVE / N PAPERS` 表示前后端已连通；`API / NO KB` 表示服务在线但知识库不可用；`DEMO / LOCAL` 表示后端未启动，界面用示例数据预览。

后端在线但问答跑不通时，界面不会只报一句 500，而是把缺项列出来（`DEEPSEEK_API_KEY` / `data/models/bge-m3/` / `data/kb.sqlite3`），并给一个「改用示例数据继续预览」的出口。

一键启动（自动建虚拟环境、装依赖、生成 `.env`）：

```bash
./run.sh          # macOS / Linux，然后打开 http://127.0.0.1:8000
```

Windows 最省事：**双击根目录里的 `start.bat`**（它就是下面那条 PowerShell 的包装，不用改执行策略）。

也可以在 PowerShell 里跑：

```powershell
.\run.ps1              # 只装界面/API 最小依赖，够看界面
.\run.ps1 -Full        # 装完整依赖（docling / torch），能跑真实问答
```

被系统拦下（"禁止运行脚本"）时，用：

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

> 根目录指**包含 `pyproject.toml`、`README.md`、`src/`、`tests/` 的那一层**，不是 `src/paper_evidence_qa/` 里面。
> 不想用脚本就手打三行：`python -m venv .venv` → `.venv\Scripts\python -m pip install fastapi uvicorn "pydantic>=2.10" httpx numpy pypdf` → `$env:PYTHONPATH="src"; .venv\Scripts\python -m uvicorn paper_evidence_qa.api.app:app --port 8000`

### 命令行对话

```bash
python -m paper_evidence_qa.chat                       # 交互模式（多轮、能指代上文）
python -m paper_evidence_qa.chat "找几篇讲 chunk size 的论文"   # 单次问答
```

REPL 命令：`/status`（库状态）、`/tools`（工具清单）、`/trace on|off`（工具轨迹）、`/confirm on|off`（写操作确认）、`/reset`（清空上下文）。

### 批量实验入口

```bash
python -m paper_evidence_qa.discover "RAG chunk size" --limit 20          # 只列候选
python -m paper_evidence_qa.discover "chunking strategies" --title "chunk size" --download --ingest --db data/kb.sqlite3
python -m paper_evidence_qa.ask "chunk size 如何影响检索质量"              # 只问答，不联网
python -m evals.cli --dataset fixtures/eval_set_v1.json --mode hybrid --k 5   # 评估对照
```

### HyDE（可选）

```bash
python -m paper_evidence_qa.ask "chunk size 如何影响检索质量" --hyde       # 单次问答开启
python -m evals.cli --dataset fixtures/eval_set_v1.json --mode hybrid --k 5 --hyde
# Web/Agent 默认开启：设环境变量 PAPER_QA_HYDE=1
```

Agent 的 `ask_library` 工具也接受 `use_hyde: true|false`，模型会在问题很口语化时自行决定。

## Agent 工具

| 工具 | 作用 | 写操作 |
| --- | --- | --- |
| `library_status` | 库里多少篇/多少块/当前版本、类别与篇数 | 否 |
| `search_papers` | 联网检索论文元数据、摘要、引用关系与开放全文候选 | 否 |
| `download_papers` | 按检索结果编号下载可合法获取的开放论文 | 是 |
| `ingest_papers` | 解析、分块、建版入库 | 是 |
| `ask_library` | 带 `[n]` 引用回答，支持 `paper` 单篇、`collection` 类别范围、`use_hyde` | 否 |
| `compare_papers` | 多篇论文横向对比 Markdown 表，每格可追溯页码 | 否 |

写操作（下载/入库）默认要人在终端按 `y` 确认；批处理用 `--yes` 显式关掉。

## 目录结构

```text
.
├── src/paper_evidence_qa/      业务代码
│   ├── schemas/                统一数据模型与接口契约
│   ├── sources/                多源在线检索（OpenAlex/Crossref/arXiv/Semantic Scholar）
│   ├── download/               开放获取下载合规层
│   ├── ingest/                 PDF 解析与分块
│   ├── retrieval/              索引、向量召回、BM25、HyDE、检索服务
│   ├── storage/                各类 SQLite 存储（含类别、检索记录）
│   ├── generation/             DeepSeek 生成层
│   ├── agent/                  工具注册、对话循环、追问建议
│   ├── api/                    FastAPI 服务与单文件 Web 界面
│   └── chat/                   命令行对话入口
├── tests/                      单元测试与契约测试（零网络）
├── evals/                      评估脚本与指标
├── fixtures/                   固定脱敏测试数据
├── spec/                       任务规格与状态
├── doc/                        架构、接口、字段、评估设计
├── data/                       （gitignore）知识库、模型、下载文件
├── AGENTS.md                   项目规则（协作与开发纪律）
├── pyproject.toml              依赖与工具配置
└── README.md
```

`spec/` 回答「当前做什么、什么算完成」；`doc/` 回答「系统如何设计、如何接入和使用」。

## 运行测试

```bash
python -m pip install -e ".[dev,embedding]"
python -m pytest
```

当前结果：**1257 passed, 1 skipped**。全部测试零网络：HTTP 客户端通过注入假实现替换（`tests/fakes.py`），响应使用 `fixtures/sources/` 的脱敏样本，断网也能跑全量。

## 文档

- `doc/接口与字段.md`：REST 契约、字段、类别与检索范围、对比表、追问建议。
- `doc/架构设计.md`：模块划分与技术决策。
- `doc/评估设计.md`：评估集、指标与对照实验设计。
- `spec/当前开发任务.md`：当前进度与验收标准。
- `AGENTS.md`：开发纪律与安全规则。

## 安全说明

- 只下载可合法获取的开放论文，不绕过付费墙；无法获取全文时只保存元数据和链接。
- 密钥通过环境变量或 `.env` 读取，不提交到仓库；`.env`、`data/`、`.workbuddy/` 等已在 `.gitignore` 中排除。
- 写操作（下载/入库）需人工确认；事实、评分、结论必须能追溯到证据。
