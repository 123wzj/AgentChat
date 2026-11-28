# 上下文与长期记忆：实现、配置与迁移

本轮按 `agent-memory-prd.md` v0.3 实施，适用普通智能体会话及其 MCP、Skill 子调用。入口位于「个人中心 → 长期记忆」，也可从聊天输入框进入。真实模型质量与功能检查结果见 `agent-memory-acceptance.md`。

## 1. 已实现的交互

- 默认同一账号跨会话、跨助手检索和更新长期记忆；用户可将默认范围切换为仅当前会话。
- 用户与助手分别控制读取、写入；有效权限取两层开关的交集，助手的 `enable_memory` 是总开关。
- 管理页提供分页、分类/范围/实体/状态筛选、新增、修改、删除、待确认条目确认或拒绝、来源与版本历史、失败任务重试。
- 聊天提供「结束本次活动」入口。普通每轮回复结束不再自动调用事实抽取；活动结束和压缩才创建自动抽取任务。
- 聊天的「记忆范围」可填写任务实体（例如 `project:demo`）和 JSON 场景条件（例如 `{"task":"learning"}`）。空值不会扩大项目记忆的适用范围。
- 删除聊天会话保留已经提取的长期记忆。会话专属记忆继续保留原范围，在管理页可修改或删除，不能因此自动变为用户共享记忆。

## 2. 一次请求如何经过各模块

```mermaid
flowchart TD
    A[登录身份与会话/助手配置校验] --> B[取得本轮运行租约及记忆读写资格]
    B --> C[SQL 读取上下文快照与近期原文]
    C --> D[SQL 过滤用户、范围、状态、有效期]
    D --> E[Chroma 语义召回 + 相关性判断]
    E --> F[SQL 再次核对版本、删除、实体、条件]
    F --> G[最多 8 条 / 4K 记忆注入]
    G --> H[LangChain Agent / LangGraph 执行图]
    H --> I[每次模型调用前预算检查和必要压缩]
    I --> J[工具执行、私有结果外置与授权读取]
    J --> H
    H --> K[流式回复与 SQL 历史保存]
    I --> L[压缩事件创建增量抽取任务]
    K --> M[显式结束或空闲 20 分钟]
    M --> L
    L --> N[后台分批抽取、来源验证与冲突处理]
    N --> O[同一 SQL 事务写正文、版本、进度、索引任务]
    O --> P[后台 Chroma 索引同步]
```

编排继续复用 `create_agent`，压缩和工具结果处理接入 LangChain 中间件。结构化抽取、摘要与相关性判断复用 `with_structured_output` / Pydantic 校验。SQLModel 继续承载 SQLite/MySQL 事务，Chroma 只作为可重建的向量索引，没有增加 Redis、消息队列或新的 Agent 编排框架。

## 3. 短期记忆与容量

短期输入包含系统指令、历史结构化快照、近期消息原文、当前完整用户请求、工具 Schema、已完成/未完成工具交互、证据结果引用，以及本轮检索的长期记忆。原始聊天不因压缩被删除。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| 总窗口 | 256,000 token | 配置目标，仍需按真实模型/网关能力填写 |
| 输入上限 | 200,000 | 与模型输入上限、总窗口减输出额度取最小值 |
| 输出额度 | 8,192，最高 56,000 | 主/子调用受配置与模型上限共同限制 |
| 估算余量 | 8,000 | 小窗口时最多为输入额度的 10% |
| 压缩阈值 | 输入额度的 80% | 200K 时为 160K，包含估算余量 |
| 压缩目标 | 输入额度的 40% | 200K 时为 80K，包含保留内容和余量 |
| 摘要额度 | 6,000，配置上限 8,000 | 摘要生成后的实际 token 再校验 |
| 单工具内联结果 | 最高 8,000 | 小模型进一步缩小，全文保存在私有目录 |

token 使用 tiktoken 加 Schema、包装及图像余量估算，并非供应商精确计费数。模型管理页面可设置每个模型的实际容量，配置变化在新请求重新读取。系统模型启动时同步配置容量。尚未用真实网关验证 200K 输入或 56K 输出，因此这两个值不能视为已认证能力。

压缩保留九类信息：目标、约束、事实与来源、决策、已完成事项、待办、产物/路径/ID、错误恢复信息、未解决问题。快照另带覆盖消息序号、运行引用和需精确保留的机器标识。

截断边界复用 LangChain 的工具配对安全切点。当前用户请求、系统指令和未完成工具调用受保护；已完成的工具步骤可整理。执行图使用消息替换实际缩小状态，不只是向完整历史前追加摘要。压缩失败尝试有明确标识的原文节选；仍无法达到预算时返回容量错误，保留原始记录。

工具原文保存至 `memory.result_path`，不挂载到 `/uploads`。模型只得到节选和 `result_id`，通过 `read_tool_result` 按字符 offset/limit 或关键词读取。HTTP 读取同样验证用户身份。工具取消/失败分别保存 interrupted/error，避免将部分结果视为已完成。

## 4. 长期记忆、冲突与删除

### 抽取时机与内容

自动触发只有上下文压缩、活动段结束（用户显式结束，或空闲达到 20 分钟且无在途调用）。每 60 秒扫描空闲会话。每批默认最多 16K token；普通交互成组，超长来源按可重现字符范围分片。摘要进度与记忆抽取进度分别保存。

语义记忆保存稳定背景、偏好、约定；情景记忆需要可核验结果，无法核验时待确认；程序性建议进入待评审，不自动发布 Skill。模型候选必须引用实际消息和逐字证据，工具来源还须核对用户、会话、运行、完成状态。凭据不进入记忆条目。用户明确要求记住/纠正/忘记时，有独立工具处理，只有实际尝试该操作才额外检查本轮原始输入的授权，不靠逐轮关键词分类。

### 身份、更新与冲突

事实身份由用户、作用范围、类型、实体、subject、predicate、条件和有效起始时间组成。单值事实更新同一身份，多值爱好允许并存。模型可用 `target_memory_id` 引用既有属性，SQL 会复用真实身份字段，防止模型同义改名造成重复。

重复操作有幂等 ID；CRUD 使用 `expected_version` 检查。明确用户纠正更新版本；不确定冲突进入 `needs_review`，不覆盖有效事实。旧来源时间不能覆盖较新明确修改。不同场景/有效时间可同时成立，检索时以明确条件筛选，更具体条件和当前会话条目优先。

同义事实是否被模型正确识别、条件应当新增还是覆盖仍属于模型质量问题；数据库唯一键只保证相同已规范身份的确定性一致性，不承诺任意语义的完全去重。

### 两种删除的边界

| 操作 | 原聊天与短期数据 | 已抽取长期记忆 |
| --- | --- | --- |
| 删除会话/来源会话 | 同事务删除消息、快照、运行和抽取任务；私有工具文件创建清理任务 | 保留正文、版本与来源标识。用户级仍可共享，原会话范围不扩大 |
| 删除记忆 | 默认保留原聊天 | 立即屏蔽读取，清空条目及版本正文/来源，创建向量删除任务 |

遗忘时会禁止相关来源消息再次自动抽取，并使该用户已经准备的抽取候选失效。此规则较保守：同一消息包含多条事实时，该来源整条消息不再用于后续自动抽取；已存在的其他记忆不因此删除。原聊天和历史回答仍可能包含旧信息，需删除原聊天时由用户另行操作。

索引失败自动重试，超过上限可在页面重试。删除/文件清理任务失败后每小时自动重新入队。24 小时是清理目标，存储持续不可用时不能保证完成；SQL 读取屏蔽立即生效。

## 5. 数据与任务设计

| 表或存储 | 用途 |
| --- | --- |
| history | 原消息、事务分配的 seq、本轮资格、用户/助手写入 epoch、完成状态 |
| conversation_context | 短期快照、独立处理边界、预算与运行租约 |
| memory_preference | 用户读写开关、默认 user/conversation 范围、写入 epoch |
| memory_item | 事实正文、身份、版本、范围、条件、来源、有效期、清理状态 |
| memory_revision | 新模块的版本审计与幂等操作；保留旧 memory_history 以兼容旧模块 |
| memory_job | 抽取/索引/删除/私有文件清理的持久任务、租约、重试与批次计划 |
| tool_result + 私有目录 | 工具事件、结果标识、状态、完整文件路径与 token 数 |
| Chroma | 向量与用户/范围/版本元数据，不复制记忆正文 |

`user` 范围使用独立的 user_id 作为归属，scope_id 留空；`conversation` 范围的 scope_id 是会话 ID。每次读取均检查 user_id，空 scope_id 不是匿名共享标识。

任务领取使用 SQL CAS 和租约，同会话按来源顺序执行；模型或网络调用不占用写事务。领取范围固定，重试复用已保存批次与结果。写入前复核用户/助手开关及 epoch，关闭再开启不会复活旧资格。每条向量使用 `memory_id:version`，延迟索引任务不能覆盖新版本；网络调用后再次回查 SQL。

## 6. 检索策略及开销

SQL 授权过滤 → Chroma cosine distance（越小越相关，默认上限 0.7）召回 20 条 → 实体/条件筛选 → 可选结构化相关性判断 → SQL 版本复核 → 最多 8 条且不超过 4K 注入。

语言、解释风格、回答格式等通用偏好及 SQL 精确值匹配可以直接使用，索引延迟时仍有效。其他语义候选默认额外调用一次相关性模型；候选为空时不调用，12 秒超时后舍弃未确认语义候选，保留适用偏好与精确匹配。相关性请求同样受到输入预算检查和内部流式标签隔离。

真实 bge-m3 测试说明单一距离阈值无法可靠分开所有相关/无关事实，因此没有仅调低阈值。可用 `memory.relevance_check: false` 关闭额外判断以降低延迟，但无关注入风险随之增加。本轮没有证明总成本相对逐轮抽取的下降比例。

## 7. 配置和运行

`src/backend/agentchat/config.simple.yaml` 已包含不含凭据的 context/memory 示例。将真实配置放在 Git 忽略的 `config.local*.yaml`，从 `src/backend` 启动：

```powershell
$env:AGENTCHAT_CONFIG = 'agentchat/config.local.simple.yaml'
python -m agentchat.main
```

前端从 `src/frontend` 执行 `npm run dev`；生产构建执行 `npm run build`。反向代理沿用现有部署配置，本轮未更新服务器。

本地已经配置并实测以下 Embedding 服务，实际密钥仅在私有文件中：

```yaml
multi_models:
  embedding:
    base_url: https://api.siliconflow.cn/v1
    model_name: BAAI/bge-m3
    api_key: "在本地私有配置填写"
memory:
  collection: agentchat_memory_bge_m3_v1
```

bge-m3 返回 1024 维。切换模型须用新 collection，不能与旧维度混写。该配置也影响知识库的向量化：已有知识库索引需要按原知识库重建流程处理，不能只换查询向量；本轮未改动已有知识库数据。

## 8. 迁移与回退

1. 停止旧后端，备份 SQL、原配置、旧 Chroma 目录和私有工具目录；SQLite 应在停止写入后备份，或使用 SQLite backup API。
2. 启动新后端，先创建缺失表，再执行 `memory_schema_version` 管理的增量迁移；重复启动不会重复回填。MySQL 首次迁移会修改 history 时间精度，宜单进程执行。
3. 旧消息回填 seq，但保持自动抽取资格关闭，避免把旧聊天突然提交给抽取模型。旧摘要迁为带覆盖边界/需重建标记的快照。
4. 旧 Chroma 记忆通过显式脚本导入，不会自动迁走原始向量：

```powershell
python -m scripts.migrate_legacy_memory --config agentchat/config.local.simple.yaml --path memory_db --collection memory
```

仅可信来源和归属可验证的条目进入用户范围；其余有归属条目以原会话范围待确认，无归属条目只留下无正文隔离标识。脚本幂等，导入后查看管理页。

旧向量的删除需配置受信来源映射，键为脚本采用的「旧目录绝对路径:collection」：

```yaml
memory:
  legacy_sources:
    "E:\\old-memory:memory":
      path: "E:\\old-memory"
      collection: memory
```

映射缺失时删除任务可见失败并保留待重试，不会接受模型提供任意目录；SQL 中已遗忘条目仍不注入。原旧目录在完成迁移验证前保留为备份。

切换 Embedding 后，新 SQL 事实可用脚本为新 collection 重建索引：

```powershell
python -m scripts.reindex_memory --config agentchat/config.local.simple.yaml
```

回退代码前停止新后端。完整数据回退需还原配套 SQL 与向量备份；不建议在共享环境直接删除新增列和表。只暂停记忆读写时在管理页关闭读取/生成；`memory.enabled` 控制后台 worker 的启动，不是用户授权总开关。

## 9. 验证入口

从 `src/backend` 运行：

```powershell
python -m pytest -q --tb=short
python -m scripts.probe_embedding --config agentchat/config.local.simple.yaml
python -m scripts.evaluate_memory --config agentchat/config.local.simple.yaml --output ../../docs/evaluations/local-evaluation.json
```

评测使用构造对话、独立 SQLite/Chroma；真实模型会产生供应商费用。报告只记录模型名、输出、用量和耗时，不保存密钥。

浏览器脚本启动隔离 SQL 和 localhost 前后端，使用真实 API，结束后关闭测试进程，不调用聊天模型：

```powershell
python -m scripts.smoke_memory_browser --playwright-module <已安装的playwright-core目录或模块名>
```

需要已有 Chrome、Node 和 Playwright Core；临时配置、SQL 和截图仅保存在被忽略的 `.runtime`。
