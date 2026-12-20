# Bug 调试文档

每条记录必须包含：触发场景、根因、修复、回归测试、遗留风险。

当前状态：**10 条记录**（M2 + M3 + M10/M11 阶段，均已修复并有回归测试）。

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

## BUG-011 Web 界面点击发送完全无反应（`ensureActive()` 返回值当成会话对象）

- 发现时间：2026-12-19
- 发现来源：人工复核（用户在真实浏览器点击发送无反应；后端 curl 实测正常，遂用 CDP 连真实页面抓运行时异常定位）
- 影响范围：`src/paper_evidence_qa/api/static/index.html` 的 `send()`，Web 界面所有发送（含回车）
- 触发场景：页面加载后，在输入框输入文字并点击发送（或按回车）——输入框不清空、无用户气泡、无任何请求发出
- 期望行为：消息入队、输入框清空、请求发到 `/chat` 并显示回答
- 实际行为：点击后完全无反应。CDP 捕获 `TypeError: Cannot read properties of undefined (reading 'length') at send (index.html:222)`，函数第一步就抛错
- 根因：`ensureActive()` 返回的是**会话 id（字符串）**，`send()` 却写成 `var session=ensureActive()` 当作会话对象，随后访问 `session.messages.length`——字符串没有 `messages` 属性，读 `.length` 抛 TypeError。会话对象实际在 `state.sessions[sid]`。此为重写对话式界面时引入，静态语法检查与后端测试都盖不住（纯前端运行时逻辑）
- 修复：`send()` 改为 `var sid=ensureActive(); var session=state.sessions[sid];`，其余 `session.messages` 访问不变
- 回归测试：`tests/test_api.py::test_ui_send_uses_session_object_not_id`（源码守卫：禁止把 `ensureActive()` 返回值命名为 session 并访问 `.messages`，必须经 `state.sessions[sid]`）
- 是否产生回归：否。全量 `1118 passed + 1 skipped`
- 遗留风险：无。端到端用无头浏览器真实点击验证：输入框清空、用户气泡与回答出现、4 秒收到完整回答（rowCount 1→2），无异常。经验：**纯前端交互 bug 必须实点验证，后端绿不代表界面可用**

---

## BUG-012 每加一篇论文就全库重编码（向量绑死 kb_version）

- 发现时间：2026-12-19
- 发现来源：人工复核（用户反馈"新增论文切块入库越来越慢"，追查入库链路定位）
- 影响范围：`retrieval/index.py::index_chunks`、`storage/vector_store.py`、`discover/service.py::ingest_registered`
- 触发场景：库里已有 N 块，新增 1 篇论文后入库/问答
- 期望行为：只编码新增论文的块，旧块向量复用
- 实际行为：全库 N+M 块全部重新编码，CPU 上十几分钟且随库增长线性变慢
- 根因：向量表主键 `(kb_version, chunk_id, model_name)`；加论文→论文集合变→`kb_id` 变→新版本下所有 chunk_id 在向量表"不存在"→`pending_chunk_ids` 全判缺失。而 `chunk_id = deterministic_id("chk", digest, signature, index)` 只依赖内容哈希+策略+序号，跨版本稳定，本可复用
- 修复：`index_chunks` 编码前先经 `find_vector_sources()` 查其他版本同 chunk_id 的向量，`copy_vectors_from()` 批量 SQL 复制，剩余 pending 才编码。前提：用户确认 chunk size 对照实验不做，解除"版本=完整快照"约束
- 回归测试：`tests/test_retrieval_index.py::TestCrossVersionVectorReuse`（新版本只编码新增块、复用向量与原版一致）
- 是否产生回归：否。全量 `1128 passed + 1 skipped`
- 遗留风险：无。另配合 GPU 支持（BUG 外改造）：`BGEM3Embedder` 默认 device=auto，装 CUDA torch 后自动用 RTX 4060；用户执行 `pip install torch --index-url https://download.pytorch.org/whl/cu132` 后生效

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
| 开放论文的 license 元数据缺失 / 完整 URL 写法被误判为"许可证不允许"（M3，2026-12-16 诊断发现） | 查询 `chunk size retrieval augmented generation evaluation` 展示 40 篇、**可下载 0 篇**：其中 20 篇 `oa_status=open`（上游已确认开放且有链接），全因 `license` 字段为空被 `decide()` 判 `LICENSE_NOT_ALLOWED`；另有论文 license 写成 `http://creativecommons.org/licenses/by/4.0/` 完整 URL，因只做 `.lower()` 也被拒。对另两个查询的 15-16 篇"可下载"做 HTTP 轻量探测，**75-93% 真的是 PDF**，证明下载执行层健康、瓶颈全在合规判定这一关 | 关键区分：OPEN + 缺 license 是**元数据缺失**（非授权被拒），放行；UNKNOWN + 缺 license 仍拒。`normalize_license()` 归一化三类写法（裸代号 / 版本号后缀 / CC 完整 URL）后比对白名单；ND 授权即便写成 URL 仍拒。改动：OPEN+空 license 放行并在 reason 留审计依据。回归：新增 6 个归一化/放行用例，`test_discover_view`/`test_discover_batch` 中"制造拒绝"的夹具由 `license=None` 改为 `all-rights-reserved`；完整 pytest 全通过。复测该查询可下载 0→4 篇（实时数据每次不同，方向稳健）。遗留风险：放行基于"上游 OA 判定可信"这一前提，黑名单/ND/UNKNOWN 三道闸仍守着，未碰付费墙红线 |
| "标了可下载、点下去 404/403"（M3，2026-12-17 用户反馈复现） | 搜「机器学习」展示 20 篇、标可下载 10 篇；实下第 2~6 篇成功 2 失败 3（2×HTTP 404、1×HTTP 403）。逐条探测发现两类根因：①`ojs.omniscient.sg` 等 OJS 站按 User-Agent 拦爬虫——带工具 UA 403，换浏览器 UA 同一 URL 立刻 200 `%PDF`；②`aspub.org` 的 404 换 UA 连落地页也 404（文章已撤），`doi.org→zenodo` 返回 500，属上游元数据过期的真失效链接。`compliance.decide()` 只看元数据，从不验证链接，因此列表的"可下载"只是一句没兑现的承诺 | 两处修：①`Fetcher.fetch` 对 403 用浏览器请求头（`BROWSER_RETRY_HEADERS`）**重试一次**，404/410 不重试；②新增 `download/probe.py` 做链接可用性预检（只读前 4 字节、不落盘、8 并发、8s 超时），`run_discovery(check_links=True)` 把打不开的合规候选改标 `BlockerCode.LINK_UNREACHABLE`（对话式 `search_papers` 默认开，命令行 `discover --check-links` 手动开；默认关以保住离线可复现）。回归：fetcher 增 3 例（403 重试成功/两次 403/404 不重试）、新增 `test_download_probe.py` 7 例、新增 `test_discover_link_check.py` 4 例、agent 工具增 2 例；完整 pytest 全通过。端到端复测同一查询：10 篇"可下载"→7 篇（3 篇改标 404/非 PDF），7 篇逐篇真下载 **7/7 成功**（含原 403 那篇） |
| "神经网络搜出来只有 4 篇可下载"（M2/M9，2026-12-18 用户反馈） | 中文「神经网络」40 篇候选去重 43 篇，仅 4 篇可下载，14 篇卡在"没有开放获取链接"。根因不是匹配不准（HyDE/Qdrant 都救不了），而是对话式 `search_papers` 工具默认 `limit=20` + `oa_only=False`：中文期刊在 OpenAlex/Crossref 多为无 OA 链接的元数据记录，取数又只显示前 20 篇，可下载的被淹没 | Agent 工具层 `_search` 默认值改为 `limit=40` + `oa_only=True`（显式传参可覆盖；`SourceQuery` 冻结契约、`run_discovery` 函数签名、命令行 `discover` 默认值均不变，保住批量评估可复现）。回归：`test_agent_tools.py` 增 2 例（默认值锁定、显式覆盖）；端到端复测中文查询：「神经网络」可下载 4 → 16 篇，「机器学习」→ 22 篇；完整 pytest 全通过 |
| "除了界面还差什么没做完"→ 全部做完（M10/M11/REST，2026-12-18） | 文档严重滞后（spec 停在 12-03「主干B待立项、语料4篇」），真实代码早已到 31 篇/1289 块、主干B完成。按真实代码盘点，真实缺口是 M10 在线检索留痕、M11 评估闭环、REST API、引用标签同页多块。澄清两条过时信息：1289 块未建向量不是 bug（今日新建最新版未编码，其余6版向量数匹配，ask 自动补建）；ask.py dotenv 早已接入。 | 四块全做：①M10 新增 `storage/retrieval_store.py`（retrieval_records 表，每源一条，含失败源/字段利用率指标），run_discovery 加 `record_store` 参数、两入口接线；②M11 新增 `evals/`（metrics 纯函数/dataset 版本化问题集/runner+chunk对照/adapter/cli）+ 示例集 `fixtures/eval_set_v1.json`（标注为演示集，正式需人工标注）；③REST API 新增 `api/`（FastAPI，`/api/v1/paper-qa-tasks`，薄封装 ToolRegistry，每请求隔离 context），新增 fastapi/uvicorn 依赖并先记入架构文档；④引用标签加"块N"区分同页多块。回归：新增 test_retrieval_store/eval_metrics/eval_dataset/eval_runner/eval_adapter/eval_cli/api/citation_label 共 51 例，完整 pytest **1109 passed, 1 skipped**。遗留：对照实验需用户先建不同 chunk_size 的库版本；示例集 relevant_ids 需研究者人工标注替换；回答质量类指标（引用/拒答准确率）需另在生成模型上做，不进回归。 |
| 入库回执仍说"全部 1504 块编码 20 分钟、期间没有输出"（M6/M9，2026-12-19 用户截图反馈） | 下载 2 篇入库后，"综合回答"里照样写"新版本第一次检索要先给全部块编码，1504 块大约需要 20 分钟，期间没有输出，不是卡死"。三处过时逻辑：①`_ingest` 回执用 `outcome.chunks * 0.8 / 60` 硬算分钟数，无视跨版本复用；②`_ask` 用 `pending_chunk_ids`（复用前=整版）估算，把整版误报为待编码；③`SECONDS_PER_CHUNK=0.8` 是 CPU 时代常数——启用 GPU 后实测单块约 0.003 秒（64 块 0.22 秒），差 260 倍。LLM 把工具回执原样复述进回答。实查该版本 `kb_e3e183f7b1da1a21` 向量表 0 行（那次根本没编码），1504 块中 1289 块可从旧版本复用，真正要编码仅 215 块。 | 治本三改：①`index_chunks` 新增 `notify(pending,total)` 回调，在**跨版本复用之后、编码之前**用真实待编码数通知（全命中复用 pending=0 不打扰）；②`_ask` 删掉复用前的 `pending_chunk_ids` 预估，改把 notify 回调传进 `index_chunks`；③`encode_notice` 去掉"每块N秒/约M分钟/期间没有输出/别关窗口"，改为陈述可验证事实（待编码块数 + 旧块已复用 + 进度实时可见），时间交给 `/chat/progress`；④`_ingest` 回执同步改为"只编码新增块、GPU 下通常几秒、进度实时可见"。回归：`test_retrieval_index.py` 新增 notify 报复用后真实数（1/4 而非 4/4），`TestEncodeNotice` 三条改测新语义（先红后绿）；完整 pytest 全通过。 |
| 中文检索「大模型幻觉」OpenAlex 整页 0 条、报"适配器内部错误"（M2，2026-12-19 用户反馈） | 中文查询时 OpenAlex 整页 25 条全部作废，`retrieval_records.error_json` 原文：`OAResolution` 校验失败，`oa_evidence`（`ShortText` 256 上限）收到 `openalex.open_access=true, url=...%E8%A7%A3%E9%87%8A.pdf` 超长。两处根因：①`normalize.resolve_oa_status` 把完整链接拼进 `oa_evidence`，中文期刊 PDF 链接经百分号编码（1 汉字=9 字符）轻易超 256；②`OAResolution.oa_url` 误用 `ShortText`(256) 而 `PaperRecord.oa_url` 是 2048，超过 256 的合法中文链接连 `oa_url` 都过不了；③`ValidationError` 非 `SourceError`，冒泡到 `_safe_fetch` 兜底被记为 `internal_error`，且单条坏记录废掉整页。同轮 S2 429、Crossref 是 `mailto_missing` 提醒被 LLM 混读（另行处理）。 | ①`normalize.py`：`OAResolution.oa_url` 上限对齐 2048；新增 `_evidence_host()`，`oa_evidence` 只写主机名（≤120 字符），完整链接保留在 `oa_url`；②`base.py`：新增 `SourceAdapter._collect_candidates()`，逐条 `try/except ValidationError`，单条字段校验失败只跳过该条并记 `record_invalid` 告警，其余异常仍上抛；③四个适配器解析循环统一改走该方法。验证：先红后绿（3 条新测试：长中文 URL 证据 ≤256 且 `oa_url` 保留、UNKNOWN 分支同样有界、坏记录不废整页）；真实 OpenAlex「大模型幻觉」25/25 条返回 0 跳过（修前 0 条）；完整 pytest 全绿。 | 2026-12-19 |
| 对话里下载失败报 `ProgrammingError: SQLite objects created in a thread can only be used in that same thread`（M9/M10，2026-12-19 用户截图） | FastAPI 的 sync 端点（`POST /chat`、`POST /api/v1/paper-qa-tasks`）跑在线程池里；同一 `session_id` 的 `ToolContext`（含 `KBStore`/`VectorStore` 等已打开的 SQLite 连接）被不同请求复用，而请求可能落在不同线程。`sqlite3.connect(str(db_path))` 默认 `check_same_thread=True`，跨线程一用就抛 `ProgrammingError`，被工具层记为"工具内部报错"。 | 7 个存储类（`kb_store`/`vector_store`/`download_store`/`retrieval_store`/`answer_store`/`identity_store`/`run_store`）的 `sqlite3.connect(..., check_same_thread=False)`；Python 3.13 的 `sqlite3.threadsafety == 3`（serialized），连接本身允许跨线程共享，无需额外锁。测试：新增 `tests/test_storage_threadsafety.py`（参数化 7 个 Store + KBStore 公共读，主线程建连接、子线程使用，先红后绿）；完整 pytest 全绿。 | 2026-12-19 |
| 对话里下载失败报 `ProgrammingError: SQLite objects created in a thread can only be used in that same thread`（M9/M10，2026-12-19 用户截图） | FastAPI 的 sync 端点（`POST /chat`、`POST /api/v1/paper-qa-tasks`）跑在线程池里；同一 `session_id` 的 `ToolContext`（含 `KBStore`/`VectorStore` 等已打开的 SQLite 连接）被不同请求复用，而请求可能落在不同线程。`sqlite3.connect(str(db_path))` 默认 `check_same_thread=True`，跨线程一用就抛 `ProgrammingError`，被工具层记为"工具内部报错"。 | 7 个存储类（`kb_store`/`vector_store`/`download_store`/`retrieval_store`/`answer_store`/`identity_store`/`run_store`）的 `sqlite3.connect(..., check_same_thread=False)`；Python 3.13 的 `sqlite3.threadsafety == 3`（serialized），连接本身允许跨线程共享，无需额外锁。测试：新增 `tests/test_storage_threadsafety.py`（参数化 7 个 Store + KBStore 公共读，主线程建连接、子线程使用，先红后绿）；完整 pytest 全绿。 | 2026-12-19 |

## 2026-12-19 类别检索范围与自定义类别（需求落地，非缺陷）

- 背景：库中 25% 为无关中文论文，中文问题经 BM25 命中的全是自动驾驶/图象图形学报等无关块，导致 c001/c002 两组 hybrid recall@5 全 0；HyDE 对照也被污染。结论是不拆库，改为“检索范围（类别）过滤 + 用户自定义范围”。
- 实现：`storage/category_store.py` 两张表 + 三态解析；`CategoryStore.create_category` 强制 ≥1 篇、查重、别名冲突检查、论文存在校验；`Retriever.retrieve(paper_scope=)` 语义 `SemanticIndex.subset`、BM25 子集重建（缓存）；`ToolContext.set_scope` 请求级范围优先于 `ask_library.collection`；REST 3 个端点 + 前端 chips/自定义面板。
- 验证：全量 `1215 passed + 1 skipped`；真实库 `kb_ab0f7cb3026d2ab7` 上 c001/c002 加 `paper_scope=RAG 与长上下文` 后 Top-5 全部落在该类，c002 前 3 条来自 *Active Retrieval Augmented Generation*。
- 数据变更：`data/kb.sqlite3` 写入 `categories` 6 行、`paper_categories` 43 行；备份 `data/kb.sqlite3.bak-before-categories-20261219-2040`；chunks/向量/kb_version 未改。

## 2026-12-19 论文对比表 compare_papers（需求落地，非缺陷）

- 需求：用户想把几篇论文按同一组字段（方法/数据集/主要结果）放在一张表里比较，每格可追溯到原文页码，答不出的格写 `—` 并注明原因。
- 实现：`agent/tools.py` 新增 `_compare` + 注册只读工具 `compare_papers`（不在 `GATED_TOOLS`）。`papers` 只收标题片段，`_match_papers` 解析成唯一 `paper_id`（0 篇列出库内标题，多篇报错要求更具体，重复报错）；对每篇 × 每字段调一次 `_ask(question="这篇论文的{field}是什么？", resolved_paper=(pid, title))`，复用原有单篇检索与生成，不重写检索逻辑。`_ask` 的 `data` 新增 `claim_items`（断言文本、evidence_ids、引用编号、citation_label、逐字 quote、页码）。每格取第一条带引用断言，全表按 `evidence_id` 统一编号，表下附 `[n] 标签「摘录」`；拒答/无引用格 `—` 并在 `unanswered` 列出原因。`SYSTEM_PROMPT` 增第 11 条。
- 实测发现：初版把一次字段问答的 5~9 条断言全塞进一格，表格宽成一堵墙；按"一格 = 一条 Claim"改为只取第一条带引用断言，只为进表断言分配引用号，表格恢复可读。
- 界面：助手气泡原为 `textContent`，Markdown 表格会显示成竖线原文；`api/static/index.html` 加 `renderBody()` 把连续 `|…|` 行 + 分隔行渲染为 `<table class="mdtable">`（单元格 textContent，不解析 HTML），仅识别表格。
- 验证：新增 `TestComparePapers` 11 例（多篇正常、全局编号与跨字段去重、缺字段 `—`、无引用断言不进表、单 Claim 选取、默认字段、标题多匹配、未知标题、空库、重复论文、参数校验、注册/只读/schema/拒绝 ID 参数）+ 界面渲染 1 例，先红后绿；全量 `1227 passed + 1 skipped`。真实库冒烟（`kb_226e02143c090f0a`，Active RAG × Lost in the Middle × 3 字段）：5 格有引用、1 格（Lost in the Middle · 数据集）拒答记 `—` 并给出原因，引用清单为逐字摘录 + 页码/块号。

## 2026-12-19 互动结束追问建议 followups（需求落地，非缺陷）

- 需求：一轮对话结束时给出几条追问建议，给用户"下一句还能问什么"的灵感。
- 设计取舍：建议是灵感、不是证据，因此**不并进主回答**——① 不进 `System` 主回答正文与 `[n]` 引用，避免用户把推荐当成结论；② 单独 `POST /chat/followups` 端点、独立一次模型调用（`json_mode=True`、温度 0.4、`max_tokens=300`），回答先显示、建议晚 1~3 秒补上，不拖慢主回答；③ 失败只影响建议本身（`ok=false` + 原因），不影响已给出的回答。
- 实现：新增 `agent/followups.py`（`FOLLOWUP_SYSTEM_PROMPT` 要求 3 条 ≤24 字、覆盖 深挖/换角度/往前一步、只提本轮出现过的论文类别；`parse_followups` 去围栏 → `json.loads` → pydantic `FollowUpPayload` → 清洗去序号/引号、去重、4~48 字限长、截到 3 条，任一不合格抛 `FollowUpError` 不兜底）；`describe_turn` 把工具用法压成一行；`ChatAgent` 记 `last_question`/`last_turn`（不落库、`reset()` 清空）并加 `suggest_followups()`/`scope_text()`，建议调用不写进 `messages`、不计入上轮 token；`SessionStore.peek` 只查不建，避免查建议时凭空新建 agent。
- 界面：`send(preset)` 支持点击 chip 时把句子填进输入框走同一路径；`requestFollowUps` 仅当该条回答仍是最后一条才挂 `reply.suggestions`；`makeFollowUps` 渲染「接着可以问：」chips，`makeRow(m, isLast)` 只在最后一条渲染（用户发下一句后旧建议自动隐藏），随消息存 localStorage。原两条界面守卫测试因 `function send(){` 改为带参签名同步更新查找串。
- 验证：新增 `tests/test_agent_followups.py` 30 例（解析清洗 12、生成与错误转换 4、describe_turn 2、ChatAgent 5、REST 5、界面 1 + 参数化合计 30），全量 `1257 passed + 1 skipped`。真实 DeepSeek 冒烟（问题「HyDE 假设段落检索和普通语义检索有什么区别？」，范围「RAG 与长上下文」）返回 3 条 23/26/45 字，覆盖深挖、对比、入库三类方向；据此收紧提示：回答里说已在库的论文不建议再入库。
