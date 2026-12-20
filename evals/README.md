# 评估

本目录存放评估脚本与评估记录。**评估数据与结果不是代码的替代品，评估集必须版本化。**

## 规划

评估集按四类问题构建（见 `doc/评估设计.md`）：

1. 可回答：本地库内即可找到支撑证据。
2. 需联网补充：本地库不足，需联网检索并下载开放全文后才能回答。
3. 不可回答：正确行为是拒答。
4. 多跳：需要跨多篇文献、多块证据综合。

## 当前状态（M11 已实现，2026-12-18）

- `metrics.py`：检索排序指标纯函数（recall@K / precision@K / NDCG@K / MRR / hit_rate@K）。
- `dataset.py`：版本化问题集 schema（`EvalDataset` / `EvalCase` / 四类 `QuestionKind`），
  检索类问题必须标注 `relevant_ids`，否则拒绝——没有分母就无法算召回。
- `runner.py`：评估执行器 `evaluate_retrieval` 与 chunk size 对照 `compare_chunk_sizes`。
  只依赖 `RetrievalProtocol.retrieve_ids(query, k)`，与重模型解耦。
- `adapter.py`：把 M6 `Retriever` 适配成评估协议（抽 `Hit.chunk_id`，不改排序）。
- `cli.py`：`python -m evals.cli --dataset ... --kb-version ... --k 5` 跑真实检索评估；
  加 `--chunk-sizes 256,512,1200` 跑对照实验（需库里已有对应 chunk_size 的版本）。
- `fixtures/eval_set_v1.json`：基于真实 chunk_id 的**示例集**。这是框架演示，
  relevant_ids 只是各主题论文的首块；正式科研评估必须由研究者逐题人工标注相关块，
  并升级版本号。

### 评估边界

- 本包只评**检索排序**（可离线复现），不调 LLM、不联网。
- "回答质量"类指标（引用准确率、拒答准确率、答案支持率）需在生成模型上另做，
  不进日常回归——模型输出不稳定，混进来会让指标不可复现。
- 契约测试（tests/）覆盖"规则必须成立"；本包覆盖"排序质量是多少"。
