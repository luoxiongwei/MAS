# 工程索赔工作流骨架

## 目录结构

主工作目录为 `E:\MAS_Constructions`。从桌面旧入口打开时，底层读取同一套 E 盘源码和数据。

| 目录 | 内容 |
| --- | --- |
| `claims_workflow/agent/` | 五个业务智能体和模型适配器。后续独立小智能体也归这里。 |
| `claims_workflow/tools/` | 文档解析、切块、索引、证据读取、知识库维护和报告渲染。 |
| `claims_workflow/workflow/` | LangGraph 总控、流程、后台任务、Web 服务和运行入口。 |
| `claims_workflow/prompts/` | 正式前台、分析和报告行动计划提示词。 |
| `test/` | 自动化测试。 |

共享数据契约保留在 `claims_workflow/`。旧平铺导入由 `_compat/` 转接，旧 `tests` 路径转向 `test/`。新代码和文档使用当前结构。


当前版本实现总控编排。五个作业通过 `Workers` 接口注入，随附演示作业以固定数据验证流程。真实模型、报告写作、合同入库、案例检索和业务数据库由后续适配器接入。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m claims_workflow.workflow.demo
.\.venv\Scripts\python.exe -m unittest discover -s test -v
```

## 总控与状态

- `contracts.py` 定义运行输入、五项作业的入参与产物。图状态存 JSON 字符串与少量流程字段，节点恢复时按 Pydantic 模型读回。材料正文由作业产物引用定位。
- `graph.py` 定义固定入口和条件边。前台准备完成后同时派发案例与条款分支，分别写 `cases` 和 `clauses`。汇合边等待两路完成，再进入分析。
- 分析提出 `RetrievalRequest` 时，总控执行一次指定分支补查。补查重选后的同源结果整体交接，退出交付的引用触发对应争点复核。超过额度的请求进入草稿待核项。
- 前台处理后直接进入双路检索。分析作业结合检索结果提出问题时，总控通过独立节点暂停，使用同一 `thread_id` 和 `Command(resume=...)` 恢复并返回分析，保留已完成的前台与检索产物。示例重新打开 SQLite 检查点验证恢复。
- 可预期的检索故障由作业适配器封装为 `RetrievalUnavailable`，总控记录缺口后继续。具体调用的重试、超时与有副作用的写入去重由实际适配器实现。未预期的错误向上抛出供调用方处理。

当前架构与实施路线见[实施规格 v1.2](工程索赔多智能体系统_实施规格_v1.2.md)，测试与联调见[测试方法与注意事项](工程索赔系统_测试方法与注意事项.md)。历史方案见[实施规格 v1.1](工程索赔多智能体系统_实施规格_v1.1.md)。

## 事项受理

安装依赖并构建 Vue 后，从工作区运行本地服务并打开 [受理表单](http://127.0.0.1:8000)。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-front-tools.txt
Push-Location webapp
npm ci
npm run build
Pop-Location
.\.venv\Scripts\python.exe -m uvicorn claims_workflow.workflow.intake_web:app --host 127.0.0.1 --port 8000
```

Vue 表单只有事由描述与相关文件两项。描述栏引导承包人交代背景、时间、双方行为、影响及可核查材料。合同、协议及证据统一上传，支持 PDF、DOCX、JPG、PNG，最多十份、单份上限 50 MB。点击「载入演示」可加载合成事由与合同，随后点击「提交并处理」。页面展示模型实际选择的工具、产物与缺口。

事由验收要求至少五组「事件关键词 → 发包方责任关键词 → 承包方义务关键词」，共至少十五个不重复的规范术语。每组附原文位置和推导理由。图中将双方责任和义务标为待核。能从材料核实的线索不足五组时保留可溯源线索和验收缺口。受理页可插入范本，按时间、双方行为、影响和材料引导用户描述。

提交后，回执与原件按事项 UUID 保存在 `.intake-data/`。本机单用户模式下，配置 `DEEPSEEK_API_KEY` 后提交会调用前台模型。前台结束后点击「启动双源检索与起草」运行后续四个智能体，模型会接收事由、补充答复和选读的材料，产生 API 费用。可在原页面答复追问、恢复中断或重新运行分析。完成后可下载 Markdown，或下载包含本地案例附件的 ZIP。项目索引使用 BGE-M3 与 BM25，Web 和 CLI 共用 `CLAIMS_BGE_M3_PATH` 与 `CLAIMS_QDRANT_PATH`，显式 CLI 参数优先。

### 运行与验收

- 前台每次执行分配独立线程。后续使用事项输入版本和运行 ID 绑定检查点。进程重启后在原页面恢复，换版本或换前台产物请新建运行。
- 前台有独立预算。后续主链按运行 ID 累计请求和已报告的 Token，初值计入前台动作数及其上报用量。默认 `MAS_MAX_CALLS=100`、`MAS_MAX_TOKENS=600000`，可通过环境变量覆盖。每次请求前检查，已发出的并行请求可能超过 Token 阈值。未上报用量的请求仅计调用数。预算记录保存在事项目录的 usage 文件中。
- 两路复核有候选时须有引文支撑的有效处置。反复空提交会降级并保留缺口。复核日志区分自动沿用和本轮核读，案例分别记录全案候选与争点排名。最终最多交付五案。
- 分析须提交全案判断，逐项映射目录争点或说明暂缓原因。允许合并。生成申请退回时先暂停发布，另给分析端六步复核额度，仍受全案上限约束。无法完成时标记工作稿不完整，运行警告保留在工作台。
- 默认启用分阶段上下文视图。设置 `MAS_CONTEXT=off` 关闭可选投影，设置 `MAS_RETRIEVAL=legacy` 切换旧检索回路。复合检索本身仍会分页，关闭投影不会关闭分页。

## 前台工具与 ReAct

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-front-tools.txt
.\.venv\Scripts\python.exe -m unittest discover -s test -v
```

`frontend_tools.py` 注册前台工具。PDF 优先利用可用文本层，扫描页由 RapidOCR 处理，可选用 Docling 解析版式。低内存模式按页运行 PDFium 和 OCR。 `split_clauses` 清理目录、页码和可识别水印，按编号建立条款树，并返回清理统计。 `embed_and_index` 用 BGE-M3 和 BM25 将完整条款单元写入 Qdrant，发布锁定项目与通用库版本的快照。事实工具校验逐字引句并记录其范围。工具参数以运行时注册的 Pydantic schema 为准。

`frontend_react.py` 提供 `prepare_frontend(policy, intake_dir=..., artifact_dir=..., indexer=...)`，返回可传给 `build_workflow(workers, checkpointer, frontend=...)` 的子图。Vue 入口使用 `DeepSeekFrontendPolicy` 运行同一子图，每一步由模型基于工具 schema 和前序观察选择动作。程序校验字段、原文引用、术语数量和工具权限。默认最多 8 次决策，Web 前台最多 10 次决策，缺项通过 `gaps` 交付。合同解析产物留在本机，DeepSeek 接收事由文本和附件处理摘要。

未配置索引后端时，`embed_and_index` 返回可识别的未配置状态。条款模块目前提供基于编号的初版切分及同文件的引用候选，跨附件引用和复杂合同样式需用项目材料继续验证。

### DeepSeek V4.1 Flash 测试

`DeepSeekFrontendPolicy` 通过 DeepSeek 官方接口调用 `deepseek-flash`，可作为 `prepare_frontend` 的模型决策策略。模型选择工具或交付结果，工具执行和校验仍在本地。测试只使用合成事由和临时 DOCX。它检查事实引用、相对方主张归属和条款定位。测试未配置向量后端，索引缺口应随结果输出。

```powershell
.\.venv\Scripts\python.exe -m claims_workflow.workflow.deepseek_smoke --credential-file 'C:/path/to/deepseek-config.txt'
```

也可从运行环境提供 `DEEPSEEK_API_KEY` 后省略 `--credential-file`。密钥只用于请求认证。

真实扫描合同可通过 `python -m claims_workflow.workflow.deepseek_case_check` 检查前台阶段。用 `--statement-file`、`--contract` 和 `--output` 指定事由文件、本机扫描 PDF 和输出目录。这个检查直接读取本机原件，网页上传限制仍由受理接口控制。合同正文和 OCR 坐标保留在本机；模型收到事由、附件代号和处理摘要。`progress.jsonl` 和 `summary.json` 记录监控指标。当前检查入口未配置向量服务。

## 案例检索

案例库以人工 Markdown 切片建索引，登记时核对判决书与切片的归属、案号和指纹。判决书随实际引用案件交付为附件。执行 `python -m claims_workflow.tools.case_library 人工切片目录` 可登记并审计库版本。

各争点用 BM25 和 BGE-M3 召回案卡，经融合、重排后在有界候选案内按关键词与责任类型定位切块。复核智能体可以查人工切块正文、剔除不可比结果、有条件地改写查询或结束。首轮和补查归并为同一份交付，整个事项最多五案、每争点自动推荐最多两个切块，人工切片中经智能体核读并明确纳入的切块优先保留，可超过两个。案号、切块 ID、录入版本及判决书附件引用随结果交接。人工切块所列法条以该切块为出处。

## 合同条款检索

支持完整路径直查，例如 `专用合同条款 → 第十二章 → 第12.4条 → 第12.4.1款`。返回的 `path_lookup` 表明文件范围和各级条号是否都能对应到原文。旧事项可重新切块、入库并发布新快照，以获得新的专用条款层级。

项目合同按协议书、通用条款和专用条款处理，附件排除在合同索引之外。已登记默认通用条款时，缺少通用正文的项目绑定该版本。已提交正文的项目逐段比较规范化文本，确认一致后复用共享索引，有实质差异时保留本事项原文并独立入库。项目快照固定其使用的版本，合同检索分别查询项目和共享索引，并在结果中标明来源。已有事项可通过重新处理附件发布采用该规则的新快照。

后续更换默认版本时，将已核验的通用条款 PDF 登记为新版本。只有确认原文确实为空白的页面才使用 `--blank-page 页码`。旧快照继续引用原版本。
启用默认版本前会核对 PDF 文字层、正文条号和起始页、父子块文字覆盖及 Qdrant 索引点。可用 `python -m claims_workflow.tools.audit_general_terms` 重新审计默认版本。

```powershell
.\.venv\Scripts\python.exe -m claims_workflow.tools.register_general_terms '通用条款.pdf' --dense-model BAAI/bge-m3 --make-default
```

已发布合同快照的事项可直接运行合同检索。输入为事项编号，首次检索按前台事件三元组查找。`--query` 用于定向补查。

```powershell
.\.venv\Scripts\python.exe -m claims_workflow.workflow.clause_search_demo 79d9a7cea11b4dcd81a4cfce62d58033
.\.venv\Scripts\python.exe -m claims_workflow.workflow.clause_search_demo 79d9a7cea11b4dcd81a4cfce62d58033 --query '补查停工费用限制与通知送达'
```

`ClauseRetrievalAgent.local(data_dir)` 接入合同检索节点。每个争点的三个关键词分别走关键词倒排与语义召回，经 RRF 融合与 BGE 重排。通用与专用同号时仅交付专用条款。直接依据优先，支持条款补位，每争点最多 12 条，全事项最多 24 条。满额仍可补查。重选时先保留已核读确认的条款，再保障各查询直接命中，再补充其他直接依据和支持条款。交付正文和编号层级。正式模型运行中，复核智能体可读取已召回条款、按条件补查或登记缺口后结束。结果经 `SearchResult.detail_refs` 交付，动作另行留档。

## 分析智能体

在 E 盘项目目录运行以下命令，将 `事项编号` 换成已生成前台交付的事项 UUID。工具调用使用环境变量 `DEEPSEEK_API_KEY`，会将事由、用户补充以及模型工具查阅的合同条文、案例和其他材料发送给模型。

```powershell
.\.venv\Scripts\python.exe -m claims_workflow.workflow.analysis_run 事项编号
```

若状态为 `awaiting_answer`，输出包含问题、候选答案对分析的影响及关联标识。将答复写入 UTF-8 JSON 文件，保留输出中的三个关联标识。

```json
{
  "text": "填写实际情况，也可以说明目前无法确认。",
  "question_id": "填入返回的 question_id",
  "issue_id": "填入返回的 issue_id",
  "revision_id": "填入返回的 revision_id"
}
```

```powershell
.\.venv\Scripts\python.exe -m claims_workflow.workflow.analysis_run 事项编号 --reply-file reply.json
```

检查点保存在事项目录。同一输入版本与同一 `--run-id` 可跨进程继续，新 `--run-id` 会创建独立运行。完成后输出分析产物路径、一份包含索赔报告、行动策略和权利说明的 Markdown 工作稿，以及内部结构化 `ClaimReport`。分析产物按缔约背景、施工经过、保修运维保存各争点及证据来源。合同和案例补检记录可在该运行的 LangGraph 检查点中查看。

总控通过 `build_workflow(..., analysis_agent=AnalysisAgent(data_dir, policy), report_generator=ReportGenerator(data_dir, action_policy))` 接入生成节点。命令行默认执行到报告生成。加 `--analysis-only` 时停在分析，加 `--deterministic-report` 时使用规则编制内部行动计划。Vue 受理页当前仍运行前台阶段。法条线索只取自所引人工切块的相关法条字段，保留案号和切块出处。


### 从检查点离线生成报告

```powershell
.\.venv\Scripts\python.exe -m claims_workflow.workflow.analysis_run 事项编号 --report-only
```

默认读取该事项中对应 run-id 的分析检查点。对于断点测试或其它入口创建的检查点，可指定 `--checkpoint 路径 --thread-id 线程标识`。Markdown 工作稿包含索赔报告、预防与减损策略、诉讼权利说明。正文计项不计量，计算方式和变量存入结构化报告。实际引用的本地案例随稿附后。结构化报告与流程备查随事项保存。三部分未通过出口校验时状态为 `draft_incomplete`。引用复核不通过的争点进入待核提示；旧分析没有结构化触发条件时，请求仍标记待核。生成端可按需展开争点、修订行动、归并同一路径款项、定位引文并补写权利说明。行动计划失败时按已登记缺口生成任务。

### 交接核验与回放

- 事件可用目录名或 event_id 映射到争点，多个事件可以合并。用户补充后，映射到已有旧判断不能代替重新提交。分析产物的 event_issues 只记录已覆盖事件。
- 两路复核保留明确决定，超额可同批排除旧项再纳入新项。复核记录的 verified_selected、verified_excluded 和 decision_mismatches 区分采纳、排除和偏差。它们衡量执行一致性，检索精确率仍需独立相关性标注。
- 生成按 claim_register 核对己方请求与权利说明。受合同限制或条件未满足的款项单独说明，避免进入当前计项。primary_path 可标记优先核查的路径，旧记录未指定时不推定优先次序。
- 用 `python -m claims_workflow.workflow.context_replay <本地录制目录>` 比较消息字符数和相邻完全相同的工具调用数。该命令仅重放上下文转换，不调用模型，字符数不能折算为实付费用。

### Codex 与 DeepSeek 分析对照

分析测试桥接 `.intake-data/four_agent_bridge.py` 与 DeepSeek 适配器共同调用 `build_analysis_request`。每轮输出独立的请求文件，包含完整 `messages`、`tools` 和 `tool_choice`，对应正式模型请求中的同名字段。每次运行创建独立交换目录和检查点，避免读取旧动作。

给 Codex 子智能体的说明仅用于交互：按 `request-NN.json` 中的消息和工具定义处理本轮，在同一目录写 `action-NN.json`，内容包含一个工具的 `name` 和 `arguments`，然后等待下一轮。追问答复通过总控恢复检查点后进入下一轮请求。保持业务任务、示例、结论要求和工具范围由共享请求提供。

可用 `python -B .intake-data/four_agent_bridge.py --request-only` 从最近一次四智能体测试事项导出首轮请求，核对后即可退出，整个过程不调用模型。

### 检索复核与证据充分性

默认的复合检索工具链（MAS_RETRIEVAL=compound）继续使用 search、inspect、select。未新增查询语言、自动改写或模型生成代码。旧的单独初检接口不执行模型复核，不能将初检命中当作已确认的充分证据。

- 案例按锁定库版本批量跑切块 BM25。词面判断与向量补位仍决定自动建议。另将综合名单和每争点分榜前二的切块开放复核，稀疏排名优先展示待核读候选，允许直接读回原来被词面规则滤掉的事件。此排名为同一库的切块排名，不是案例适用概率。最终最多交付五案。
- 合同复核目录保留已召回却缺规则支持的正文，默认不参与配额填充。经过核读和引文核验后才可改变角色。保持附件过滤和专用同号优先。智能体对直接性的判断独立于原始查询命中，不伪造查询证据。
- select 的 assessments 按 issue 给出 status、reason 和 refs。sufficient 至少引用一项同争点已核读且最终保留的直接条款或可比事件；partial 解释尚缺条件；missing 说明本次缺少可用依据。未评估的自动候选为 unchecked，已核读而未评价充分性为 unassessed。补查及改变决定后需重评。没有明确充分性判断时以部分结果交接，分析端只接收状态、理由和原有证据目录。
- 排障从 SearchResult.detail_refs 对应的检索明细进入 candidate_ref。案例 case-candidates.retrieval_trace 按批次记录分榜、案内准入、词面门槛、BM25 位次和语义通道状态。合同 clause-candidates.ranks、filtering、outcomes 分别记录查询排名、同号过滤和筛选配额结果。review_refs 对应 retrieval-review 的 steps 最后一项 quality 中有 sufficiency、displaced 和 decision_mismatches。调用详情与引用保留在任务范围内，避免回传整份审计记录。
- 论文方法只作为试验依据。ACORD（ACL 2025）支持分级条款评估，GRASP（EMNLP 2026 Findings）启发按需阅读，Sufficient Context（ICLR 2025）启发把材料不足与阅读失败区分。这里使用现有工具和结构化核验，未复现论文中的训练过程。需要分别测试原查询基线、稀疏名单、落选复核与充分性判断的增益和成本。
