# Bug 调试文档

每条记录必须包含：触发场景、根因、修复、回归测试、遗留风险。

当前状态：**6 条记录**（M2 阶段，均已修复并有回归测试）。

---

## BUG-001 `BaseSchema` 未导出，M2 全部模型无法定义

- 发现时间：2026-10-11
- 发现来源：首次导入 `sources.base` 时的 `ImportError`
- 影响范围：M2 全部新增模型（`SourceQuery`、`SourceCandidate`、`SourceFetchResult`、`AdapterSettings`、`SearchOutcome` 等）
- 触发场景：`from paper_evidence_qa.schemas import BaseSchema`
- 期望行为：M2 模型与 M1 模型继承同一个基类，保证 `extra=forbid`、`validate_assignment`、`str_strip_whitespace` 等约束一致
- 实际行为：`ImportError: cannot import name 'BaseSchema' from 'paper_evidence_qa.schemas'`
- 根因：M1 的 `common.py` 定义了 `BaseSchema`，但 `schemas/__init__.py` 的导入与 `__all__` 未包含它。M1 阶段所有模型都在同一包内部使用，没有暴露给外部，所以未被发现
- 修复：在 `schemas/__init__.py` 中补上 `BaseSchema` 的导入与 `__all__` 条目。属**纯增量修改**，不改变任何已有字段或校验规则
- 回归测试：M1 的 76 个契约测试全部重跑通过，证明无破坏性影响；M2 的 134 个用例依赖此导入，全部通过
- 是否产生回归：否。改动只增不减
- 遗留风险：无。但暴露了一个纪律问题——**M1 阶段没有"外部消费者视角"的导入测试**，后续应补充"包级公开接口可导入"的用例

---

## BUG-002 `registry.py` 缺少 `Field` 导入

- 发现时间：2026-10-11
- 发现来源：导入 `sources.registry` 时的 `NameError`
- 影响范围：`SearchOutcome` 模型定义
- 触发场景：加载 `sources/registry.py` 即触发，因为 `Field(default_factory=list)` 在**类定义时**求值
- 期望行为：模块可正常导入
- 实际行为：`NameError: name 'Field' is not defined`
- 根因：清理导入语句时误删了 `from pydantic import Field, model_validator` 中的 `Field`
- 修复：恢复 `from pydantic import Field, model_validator`
- 回归测试：`tests/test_sources_service.py` 全部 24 个用例；该模块导入即覆盖
- 是否产生回归：否
- 遗留风险：无。此类问题会在导入期立即暴露，不会潜伏到运行期

---

## BUG-003 `_raise_for_status` 中用 `and` 串联构造异常，产生语义错误

- 发现时间：2026-10-11
- 发现来源：代码自查（在补测试用例前发现）
- 影响范围：所有上游错误状态的翻译逻辑
- 触发场景：

  ```python
  raise UpstreamError(...) .to_error_info() and _as_rate_limited(...)
  ```

- 期望行为：429 抛 `RateLimitedError`，其余非 2xx 抛 `UpstreamError`
- 实际行为：该表达式本身没有语法错误，但语义完全错乱——`and` 会对第一个操作数的**真值**求值，且 `to_error_info()` 返回的是 `ErrorInfo` 而不是异常对象，最终抛出的是被 `and` 短路后的表达式结果而非设计中的异常类型
- 根因：把"构造对象"与"条件分支"两种意图混写在一行，靠 `and` 短路表达分支
- 修复：改写为显式的 `raise RateLimitedError(...)` / `raise UpstreamError(...)` 两个分支；同时删除因此变得多余的 `_as_rate_limited` / `_as_upstream_error` 两个辅助函数
- 回归测试：`tests/test_sources_infra.py` 中 429 与 5xx 的状态码翻译用例；`tests/test_sources_adapters.py` 中"上游返回 500 时记为 `upstream_unavailable`"用例
- 是否产生回归：否
- 遗留风险：无。但这是一类易复发的问题——**异常构造必须用显式 `raise`**，不得用布尔运算符短路

---

## BUG-004 测试中缓存键用占位符，违反 `Sha256` 类型约束

- 发现时间：2026-10-11
- 发现来源：单元测试失败（5 个用例）
- 影响范围：`tests/test_sources_infra.py`、`tests/test_sources_service.py`
- 触发场景：测试中用 `"k1"` 之类的字符串作 `CachedResponse.cache_key`
- 期望行为：测试构造合法的缓存项
- 实际行为：`ValidationError`——`cache_key` 类型为 `Sha256`，要求 64 位小写十六进制
- 根因：**测试数据不满足被测模型自身的约束**。写测试时为了简短用了占位字符串，而 `extra=forbid` 与强类型约束在这里正确地把它们拒了
- 修复：改用 `sha256_hex(...)` 生成真实摘要常量（`KEY_A`、`KEY_MISSING`、`KEY_OLD`、`KEY_NEW`）；同时把"重开数据库后缓存仍可读"的用例中遗留的 `reopened.get("k1")` 一并改为 `reopened.get(KEY_A)`
- 回归测试：`tests/test_sources_infra.py` 的缓存全部用例；`test_cache_persists_across_reopen`
- 是否产生回归：否
- 遗留风险：无。**这个失败是好事**：说明模型约束真的在生效，而不是形同虚设。反之若测试能塞进非法键，就说明约束没起作用

---

## BUG-005 OpenAlex 摘要重建的测试期望字符串与脱敏样本不一致

- 发现时间：2026-10-11
- 发现来源：单元测试失败
- 影响范围：`test_openalex_normalizes_core_fields`
- 触发场景：断言重建后的摘要等于 `"...no real content."`
- 期望行为：断言与 fixture 一致
- 实际行为：实际值为 `"...no real fixture content."`，断言失败
- 根因：断言是先按预期写的，之后才生成脱敏样本（倒排索引）并改了措辞，没回头同步断言
- 修复：把断言改为与 fixture 实际一致的值
- 回归测试：`tests/test_sources_adapters.py` 的 OpenAlex 摘要重建用例
- 是否产生回归：否
- 遗留风险：**fixture 与断言之间的手工同步很脆弱**。当前做法是"fixture 是事实源，断言跟随 fixture"。后续若样本频繁调整，应考虑让断言直接从 fixture 派生期望值，而不是硬编码字符串

---

## BUG-006 `internal_error` 的异常类名断言位置写错

- 发现时间：2026-10-11
- 发现来源：单元测试失败
- 影响范围：`test_unexpected_adapter_defect_is_labelled_internal_error`
- 触发场景：断言 `"RuntimeError" in failed.error.message`
- 期望行为：验证适配器内部缺陷被如实标记为 `internal_error`
- 实际行为：断言失败——异常类名不在 `message` 里
- 根因：实现中异常类名放在 `error.details["exception"]`，而 `message` 只放可读描述。这是有意的设计：`message` 面向人，`details` 面向程序
- 修复：断言改为 `failed.error.details["exception"] == "RuntimeError"`
- 回归测试：同用例
- 是否产生回归：否
- 遗留风险：无。同时确认了"失败必须可归因"这一契约真的落地了——代码缺陷不会被伪装成上游故障

---

## 记录模板

```markdown
## BUG-<序号> <一句话标题>

- 发现时间：YYYY-MM-DD
- 发现来源：（单元测试 / 评估失败样例 / 人工复核 / 教师反馈）
- 影响范围：
- 触发场景：（可复现的最小输入与步骤）
- 期望行为：
- 实际行为：
- 根因：
- 修复：
- 回归测试：（文件与用例名）
- 是否产生回归：
- 遗留风险：
```

---

## 待观察问题（尚未构成 Bug）

| 观察点 | 说明 | 处理计划 |
| --- | --- | --- |
| 解析层文本层缺失 | 扫描件 PDF 无文本层时，若直接空解析会被误判为"成功但无证据" | M5 任务中明确报错，不产出空 Chunk |
| CLOSED 论文无 `oa_url` 时 service 构造记录会崩 | `DownloadRecord.url` 必填非空，契约又规定 CLOSED 不得携带链接——两者在 `download_candidate` 组合会触发校验错误。当前真实链路 M2 对 CLOSED 不给链接故未触发 | M4/M10 落库口径统一时处理（如允许 url 记录上游元数据页或放宽契约，需立项变更） |
| 下载响应身份不校验 | 魔数+SHA256 只证明"是未损坏的 PDF"，不证明"是目标论文"（上游元数据污染或出版商重定向会下错文） | M8 证据溯源层职责：引用页码能与原文对上即间接核验；如需强校验须动契约（新增期望 DOI 字段） |
| 预印本与期刊版共存 | 同一论文多版本入库可能导致同一事实被重复计为"多源支持" | M4 任务中先建立版本族，再统计支持度 |
| 跨轮次 `paper_id` 漂移（M4-2 暴露，已解决） | 合并后的 ID 由**本轮可得的最强键**决定：这轮有 DOI 就按 DOI 派生，下轮 DOI 源失败只剩 arXiv ID 会派生出另一个 ID，同一论文留下两套记录 | 已由 M4-4 闭合：`dedup/identity.py` + `storage/identity_store.py` 按 DOI/arXiv 反查复用。实弹验证三轮：同 query 第二轮 40 篇全部复用，换 query 后 3 篇命中 |
| demo 未落下载记录（M4-2b 发现） | `demo.py` 调 `DownloadService` 下载但从未调 `DownloadStore.save()`，实弹下载的论文在 `download_records` 里查不到；表里那 2 条是早期手工落库留下的 | M10 可追溯性任务中补齐；当前不影响流程正确性，只影响"下载过什么"的审计 |
| 无 DOI 时的弱键误合 | `paper_id` 在缺 DOI 与 arXiv ID 时退化为"标题+年份"，同名综述可能被误合 | M4 复核；必要时引入作者列表作为附加键 |
| 上游字段改名 | 四个上游均可能在无通知的情况下改字段名，`ResponseShapeError` 能捕获结构不符，但不能捕获"字段还在、含义变了" | M11 建立"字段覆盖率"监控：定期实弹跑一次，比对关键字段的非空率 |
| 多进程限流叠加 | 限流器按进程计数，多进程并发会叠加出高于礼仪的请求频率 | 生产化时外部化为独立限流组件；当前单进程使用不构成问题 |
| fixture 与断言的同步成本 | BUG-005 暴露了手工同步的脆弱性 | 若样本调整频率上升，改为从 fixture 派生期望值 |
| 权威版本下不到全文（M4-3 暴露，已处理） | `canonical` 按"正式发表版优先"选出会议/期刊版，但出版版常封闭；能下全文的反而是预印本。若编排层直接用 `canonical` 去下载，会卡在无链接 | 已由 `demo.py` 的 `pick_one_per_family` 处理：权威版可下→权威版；否则退到族内首个可下载成员；全族无链接才用权威版兜底。引用仍用 `canonical`，下载用代表——两个概念不混 |
| 版本族跨轮次漂移（M4-3 暴露，已解决） | `group_id` 用族内成员 ID 排序派生，若下一轮只检索到其中一篇，该篇将不建族、`version_group_id` 为空；若检索到新成员且其 ID 更小，`group_id` 会变 | 已由 `resolve_version_groups` 闭合：族内任一成员在库中有族标识则整族沿用。同一数据跑两次得到同一 `vgr_`（实弹已验证） |
| 作者数据被上游污染（M4-3 实测） | ACL Anthology 等源把版权行当作者（`Association for Computational Linguistics 2025`），`Li, Xiaoxi` 被拆成两个作者，导致作者重叠率虚低 | `author_surnames` 已剔除机构标记并按逗号/末段取姓；阈值定 0.5 而非 0.8 也是为了容忍此类噪声。若后续漏判增多，应在 M2 适配器层清洗而非放宽阈值 |
| CPU 推理吞吐误估（M6-1 实测） | 立项时按"100~150ms/块"预算，实测 **937ms/块**（1200 字 chunk），差近一个数量级。原因不是代码错：BGE-M3 是 568M 参数，CPU 上约 1.5~2ms/token，一个 chunk 250 token 就是 400~500ms | 已做两项优化：①按长度排序再分批（消除 padding 白算，714 → 552ms/块）；②`bs` 默认降到 8。稳定后 424~570ms/块，840 块/版本 ≈ 6~8 分钟。教训：**吞吐估算必须实测，且要测真实长度分布**，用短句测出的 31ms/条会把预算低估 20 倍 |
| CPU 上批量越大越慢（M6-1 实测） | `bs=2` 424ms/块、`bs=8` 552ms、`bs=32` 935ms——与 GPU 的直觉完全相反（CPU 是内存带宽瓶颈，大 batch 撑爆缓存） | 保留 `batch_size` 为显式参数不写死，契约第 14.4 节记录五档实测值，防止后来者"优化"回大批量 |
| 首轮有 2 倍预热惩罚（M6-1 实测） | 同一进程内连续三轮：1049 → 589 → 567 ms/块。oneDNN 原语缓存与 CPU 频率爬坡所致，42 块规模摊不平 | 不修。块数上千后影响可忽略；若 demo 首跑观感太差，可在加载后先 encode 一条空串预热（当前未做，避免掩盖真实成本） |

| 问题 | 现象 | 处置 |
| --- | --- | --- |
| 出版 PDF 提取单词粘连（M5 实弹发现） | 部分出版 PDF 字符间距信息丢失，pypdf 提取结果单词粘连（如 `ADAPTIVEMULTI-TOKENPREDICTION`）；docling 亦可能受上游影响 | 不修——上游提取能力上限，非代码缺陷；影响分块文本质量、不影响页码定位。观察 Docling 换 pipeline 参数（`do_table_structure` / OCR 开关）是否改善；M6 向量化后可通过检索质量指标量化其影响 |
| 视觉换行污染切点（已修复，备查） | 真实出版 PDF 每视觉行末带 `\n`，分块被提前切短（约 400 字符 vs 设定 600） | 已由 `ingest/textnorm.py` 修复（9 例回归测试）；干净 fixture 盖不住此类问题，教训：**每模块必须用真实数据实弹验证一次** |

| 问题 | 现象 | 处置 |
| --- | --- | --- |
| 绝对相似度没有判别力（M6-2 实测） | 同域 query top-1 = 0.5572；跨域（拿"长上下文 RAG"查一篇金融论文）top-1 = 0.4350；"如何评估检索召回率"甚至拿到 0.5009。0.5 左右既可能是相关也可能完全不相关 | 不设全局阈值：`min_score` 默认不过滤，阈值只能按具体语料分布标定。判别力靠 BM25 混合检索 + M7 充分性判断，不靠余弦绝对值 |
| top-1 到 top-5 梯度极平（M6-2 实测） | 同域 0.557→0.502（差 0.055），跨域 0.435→0.406（差 0.029）。1200 字块把语义摊平，排名接近噪声 | 正是课题要观察的"块越大、向量越杂"现象。直接支撑两个决策：①必须做 BM25 混合；②chunk size 对照实验有可测的差异来源。M11 用 nDCG@10 量化梯度，不能只看 top-1 |

| 问题 | 现象 | 处置 |
| --- | --- | --- |
| 中文提问 + 英文语料时 BM25 完全落空（M6-3/M6-5 实测） | 三条中文 query 在混合模式下结果与纯语义**逐条相同**，`routes` 全是 `("semantic",)`；英文 query（`Sharpe ratio hyper parameter`）则正常两路命中 | 不是实现缺陷：字符 bigram 与英文词天然不重叠。要跨语言生效必须在**查询侧**做翻译或术语扩展（M7 查询改写 / M9 意图层），放宽 BM25 阈值无效。当前库是英文文献、提问习惯是中文，做 chunk size 实验前必须先决定用哪种语言提问，否则混合那一路等于没做实验 |
| 长查询的 BM25 部分匹配是噪声源（M6-5 实测） | `transaction cost turnover`：全库无 `turnover`，BM25 只命中 `cost` 一个常见词（分数 4.16），却把只提到 "cost" 的段落从语义第 N 名顶到混合第 1；同批 `Sharpe ratio hyper parameter` 则纠正得很准 | 标准 BM25 无覆盖率门槛，词少但常见时单点命中就能拿高分。候选改进是"查询词覆盖率为门槛"或"长查询按命中词数归一"，但都会改变基线口径，**必须先有 M11 指标再调，不能在 M6 私自加**。当前做法：`weights` 可把某一路调低，已作为实验旋钮暴露 |
| RRF 分数与余弦不可比（M6-4 实测） | 混合模式 top-1 只有 0.03 量级，纯语义同一条是 0.62；若沿用"分数 < 0.5 就过滤"会把混合结果全部丢掉 | RRF 是名次倒数之和，`1/(60+1)+1/(60+1) ≈ 0.033`，量纲与余弦无关。任何阈值逻辑都必须按模式分别标定，`Retriever` 也不提供 `min_score` 参数 |

| 问题 | 现象 | 处置 |
| --- | --- | --- |
| 页边界切出重复碎块（M5，2026-12-02 实库发现） | 42 块里 11 块（26%）被下一块**完整包含**，起点只差 1 字符：`#3(150字, 2997-3148)` 被 `#4(1198字, 2998-4196)` 覆盖。成因：页 1 结束于 3147，`\n\n` 落 3147-3148；`_find_cut` 的 `cut > overlap` 让偏移 150 的 `\n\n` 被拒，回退到 `\n` 命中偏移 151 通过，切出 151 字块；下一块从 `3148-150=2998` 起算，只比碎块晚 1 字符 | 切点新增最小块长 `max(overlap+1, size//2)`，自然边界达不到就硬切；策略名升 `fixed-v2`（`kb_version`/`chunk_id` 随之全变）。原回归用例断言的是"结束偏移不重复"——11 组碎块的 end 各不相同，所以没拦住；已改为断言"不得被下一块包含" |
| 多篇论文在同一版本互相覆盖（M5-5，2026-12-02 实库发现） | 4 篇 PDF 灌入同一 `kb_version`：`kb_versions.chunk_count=211`、向量表 211 条，但 `chunks` 表只有 **91 行**、2 个 `paper_id`；120 条向量成为孤儿（回查不到原文，召回后 `get_chunks` 静默丢弃） | 根因是主键 `(kb_version, chunk_index)`，而 `chunk_index` **按论文**从 0 编号，后一篇的 index 0..N 直接 upsert 覆盖前一篇。主键改为 `(kb_version, chunk_id)`，补 `(kb_version, paper_id, chunk_index)` 索引；旧库打开时自动把表改名 `chunks_legacy_v1` 留档，重入库即可。此前一直单篇验证，所以没触发 |
| 引用核对用"引文片段"代替"整块全文"，导致把正确的引用判成错配（M8，2026-12-03 实测） | 用 `Evidence.quote` 的前 130 字判断"这块是否支撑该断言"，三条被判成错配：断言"LC 优于 RAG"对应块开头是会议书眉；断言"递归分割器按字符列表切分"对应块开头是 `4.99 35.80 46.57…` 的表格数字 | 两块的后半段恰恰是完整支撑句（`when resourced sufficiently, LC consistently outperforms RAG…`、`sequentially attempting to split on a predefined list of characters…`）。**结论反转：零错配。** 教训：`quote` 是整块文本，块开头常是书眉/版权/表格残骸，判断支撑关系必须读全文——用片段判断等价于看目录页评价一本书。由此推翻的待办："过滤低信息密度块"会连正文一起丢，被正确拦下 |
| 兜底文案被当成检索查询（M9，2026-12-03 单测暴露） | `judge_round` 在模型说不出缺什么时，`missing_aspects` 要填兜底句"现有证据不足以支撑回答"（M1 契约强制非空）。`_next_queries` 拿到它去生成下一轮查询 | 兜底句是**占位**，不是缺口描述。拿它去检索，捞回来的是一堆无关段落，还让 `can_continue=True` 多跑一轮 | `_gap_aspects` 改为返回 `(aspects, has_real_gap)`，兜底时 `has_real_gap=False`，`_next_queries` 直接返回空 → `can_continue=False`。契约要求"不足必须说明缺什么"是对的，但它不等于"缺什么都可以拿去查" |
| 拿模型自述的缺口当检索查询，多轮空转（M9，2026-12-03 实弹发现） | 问 `transformer 的注意力复杂度是多少`：轮 1 用原问题查 → 拒答；轮 2 查 `关于 transformer 自注意力机制复杂度（如随序列长度增长的量级、具体公式）的直接陈述` → 新增 2 块；轮 3 再查同类句子 → 新增 3 块。证据 8→13 块，token 3211→3824，**三次回答完全一致** | `missing` 是给人读的缺口说明，不是检索式。中文长句让 BM25 词法匹配全空（M6 已知），带括号注释的长句又把句向量摊平（M6 实测 top1→top5 只差 0.05）。两个失效点同时踩中。更深一层：这一轮之前，`AnswerResult` 根本没把 `missing` 传出来（`ParsedAnswer` 出 service 层即弃），编排层只能拿缺口描述凑合 | ①`AnswerResult` 增 `next_queries`（模型自拟、短语、英文语料用英文、不重复原问题）；②`judge_round` 优先用它，`missing` 只兜底；③原问题与已查过的查询一律不再查。改后第 2 轮检索式自动变成 `Shor algorithm RSA-2048 qubit count`，并在重复时以 `no_new_evidence` 提前终止（2 轮 / 8525 tokens，比 3 轮 / 10725 省 2200） |
