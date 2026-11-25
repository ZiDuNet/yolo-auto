# 自动化流水线（Workflow + 质量闸门）设计方案

> 状态：**设计稿 v0.1**（2026-11-25），仅设计，未实现。
> 目标读者：后端 / 前端 / 算法。
> 关联文档：[功能集成全清单](./integration-backlog.md)、[架构图](./architecture_diagram.md)。

---

## 0. TL;DR

- 目标形态：**一个"任务" = 触发器 + 流水线 + 质量策略**，跑起来自动完成 采集 → 标注 → 复核 → 数据集 → 训练 → 评估 → 发布。
- 流水线是 **DAG workflow**，节点有**强类型端口**，编辑支持"步骤模式"和"拖拽画布"双模式，同一份 spec。
- 重复出现的 VLM / Agent 都是**节点实例**，每个实例独立配置模型、提示词版本、阈值、抽样率、预算。
- 提示词进**注册表 + 版本钉死**，节点只存引用与变量，避免"改一处坏三条线"。
- 质量靠**固定评分卡 + 硬约束 + 异质验证 + 盲审 + 灰度回滚**，不靠模型自证。
- Agent 只做**有界修复与搜索**，产出候选配置；发布永远过闸门，初期保留人签。
- 图内**禁止成环**，周期执行交给触发器；v1 不做 24×7 常驻流。
- 分期：P0 评估地基 → P1 执行骨架 → P2 有界 Agent → P3 发布闭环。

---

## 1. 背景与问题

当前系统是"按钮式工作台"：上传、检测、审核、导出、训练、验证各自独立，能力齐全但缺三样东西：

1. **编排**：没有"这件事整体怎么跑"的载体，用户要手工串步骤，无法定时/事件驱动。
2. **质量**：没有黄金集、评分卡、发布闸门，模型好坏靠人看，自动产出不可信。
3. **血缘**：图 → 标注 → 数据集 → 训练 → 模型之间没有可回溯的链路，"这个模型怎么来的"答不上来。

用户诉求是：接入报警列表或视频流，VLM 自动判断、自动标注、自动训练，持续循环；只创建一个任务，全自动跑。

结论：**技术可行，缺的是编排层和质量层，约占整体 API 面的 30%**。单点能力（检测、导入、训练、导出、任务、SSE）已经具备，应复用而非重写。

---

## 2. 定位与非目标

### 2.1 定位

面向视觉数据生产的**领域 workflow 平台**：不是通用自动化工具，而是把"数据进来 → 标签可信 → 模型变好 → 安全上线"这条链路产品化。

与同类产品的差异：

| | 强项 | 缺什么 |
|---|---|---|
| n8n | 通用集成、连接器多 | 无类型端口、无质量闸门、不懂模型 |
| ComfyUI | 媒体图、生态大 | 无调度、无人审、无发布、无血缘 |
| Temporal / Argo | 持久化执行可靠 | 无画布、业务人员不可用 |
| **本方案** | 领域节点 + 强类型 + 质量闸门 + 血缘 | 连接器少（也不需要多） |

### 2.2 非目标（v1 明确不做）

- 不做通用 RPA，不做几百个第三方连接器。
- 不做"自然语言直接生成 DAG"（不可验证、不可归因）。
- 不支持任意 Python 代码节点（安全 + 复现问题）。
- 图内不允许成环；循环用触发器或节点内部循环表达。
- 不做 24×7 常驻流消费者；流 = 带游标的定时/事件触发批处理。
- 不做无人值守的全自动发布（初期必须人签或严格条件下灰度）。

---

## 3. 概念模型

| 概念 | 说明 |
|---|---|
| `PipelineTemplate` | 流水线模板，含 `nodes/edges/ui`，有版本号 |
| `PipelineVersion` | 模板的不可变版本；运行永远 pin 具体版本 |
| `Trigger` | 手动 / Webhook / 定时 / 数据集版本变化 |
| `PipelineRun` | 一次运行实例，绑定模板版本、参数、预算 |
| `NodeRun` | 运行中的单个节点实例，记录输入/输出/指标/错误/重试 |
| `Artifact` | 不可变产物（图片集、标签集、数据集、模型、报告） |
| `PromptTemplate` | 提示词模板，含变量声明、输出契约，多版本 |
| `DatasetVersion` | 数据集快照，只读 manifest，有 hash |
| `ModelVersion` | 模型版本，`candidate / production / archived` |
| `EvalRun` | 一次评估，产出评分卡与逐类指标 |
| `QualityPolicy` | 质量策略：评估集、硬约束、抽样率、发布规则 |
| `PromptBinding` | 节点对提示词的引用：`id + version + variables` |

关系：

```mermaid
flowchart LR
  T[Trigger] --> R[PipelineRun]
  P[PipelineTemplate] --> PV[PipelineVersion] --> R
  R --> NR[NodeRun]
  NR --> A[Artifact]
  NR --> PB[PromptBinding] --> PT[PromptTemplate]
  A --> DV[DatasetVersion] --> TJ[Training Job] --> MV[ModelVersion]
  MV --> ER[EvalRun] --> QP[QualityPolicy]
  QP -->|promote / rollback| MV
```

---

## 4. 节点体系

### 4.1 端口类型（强约束）

端口类型少而稳，靠类型做连线校验，避免"运行时才炸"。

| 类型 | 载荷 | 典型产出 | 典型消费 |
|---|---|---|---|
| `ImageSet` | 图片/帧引用 + 来源游标 + 元数据 | 上传、取帧、导入、版本读取 | 检测、过滤、标注 |
| `LabelSet` | 框/关键点/mask + 类别 + 审核状态 | 检测、复核、人工修正、导入 | 质检、组装、导出 |
| `DatasetRef` | 不可变 manifest + hash + 类别表 | 数据集组装/版本 | 训练、评估、导出 |
| `ModelRef` | 权重路径 + 任务类型 + 指标 + 输入规格 | 训练、导入外部模型、转换 | 推理、评估、发布 |
| `Metrics` | 评分卡 + 逐类指标 + 样本引用 | 评估、对比 | 分支、闸门、报告 |
| `Artifact` | 任意文件引用 + sha256 + kind | 导出、报告、工具产物 | 下载、通知、审计 |

规则：

- 一个端口只接受一种类型，禁止隐式转换；需要转换时用显式 `transform.*` 节点。
- 端口悬停显示类型 + 样例（`ImageSet · 128 张 · 2026-11-25`）。
- 节点输出必须带 `schemaVersion`，下游按契约解析。

### 4.2 节点清单

标记：`复用` = 现有 service/route 包一层；`扩展` = 现有能力需补参数；`新增` = 需要新实现。

| 分组 | 节点 | 状态 | 说明 |
|---|---|---|---|
| 输入 | `source.upload` | 复用 | 现有图片上传 |
| 输入 | `source.dataset_import` | 复用 | `dataset_import` 全格式，支持新建项目 |
| 输入 | `source.dataset_version` | 新增 | 读取已冻结版本 |
| 输入 | `source.alarm_webhook` | 新增 | 报警事件接入，含签名与幂等 |
| 输入 | `source.scheduled_capture` | 复用+扩展 | 基于 `/videos/rtsp/capture`，加游标与去重 |
| 输入 | `source.video_keyframes` | 复用 | 现有抽帧（interval/scene/motion） |
| 感知 | `label.vlm_detect` | 复用 | Jev / 本地 VLM / Locate / SAM3 |
| 感知 | `label.sam_refine` | 复用 | SAM2 / SAM3 mask |
| 感知 | `label.yolo_prelabel` | 复用 | 现有 YOLO 预标注 |
| 感知 | `label.tiled_infer` | 扩展 | 多实例分块（已有 Jev tiling） |
| 质检 | `filter.dedupe` | 新增 | 感知哈希 + 同源帧隔离 |
| 质检 | `filter.quality` | 新增 | 模糊/曝光/尺寸/压缩损伤 |
| 质检 | `filter.boxes` | 扩展 | 置信度/面积/类别白名单/NMS |
| 质检 | `transform.class_map` | 新增 | 同义词归一、类别映射 |
| 标注 | `label.convert_task` | 新增 | detect/segment/pose/obb/classify/reid |
| 标注 | `review.vlm_skeptic` | 新增 | 框级复核："这框真是 X 吗" |
| 标注 | `review.vlm_missed` | 新增 | 漏检复查："还有没有漏" |
| 标注 | `review.vlm_empty` | 新增 | 空图/无目标判定 |
| 标注 | `review.human_gate` | 新增 | 阻塞式人工复核闸门 |
| 标注 | `label.geometry_fix` | 新增 | 越界裁剪、极小框合并、mask 修边 |
| 数据 | `data.assemble` | 新增 | 切分、去重、复制到数据集目录 |
| 数据 | `data.version_commit` | 新增 | 生成不可变 `DatasetVersion` |
| 数据 | `data.sample` | 新增 | 难例/不确定性/类别均衡采样 |
| 数据 | `data.augment` | 新增 | 增广（训练前离线或在线） |
| 训练 | `train.yolo` | 复用 | 现有 trainer，支持 detect/seg/pose/obb/classify/reid |
| 训练 | `train.dfine` | 复用 | 现有插件式 D-FINE |
| 训练 | `train.resume` | 复用 | 断点续训 |
| 评估 | `eval.run` | 新增 | 黄金集/近期集/负样本集评分卡 |
| 评估 | `eval.compare` | 新增 | 候选 vs 生产，逐类 diff |
| 发布 | `gate.quality` | 新增 | 硬约束一票否决 |
| 发布 | `deploy.canary` | 新增 | 灰度与自动回滚 |
| 发布 | `deploy.promote` | 新增 | 候选 → 生产 |
| 导出 | `export.dataset` | 复用 | YOLO/COCO/VOC/CreateML/LabelMe |
| 导出 | `export.model` | 复用 | ONNX/OpenVINO/TensorRT/RKNN |
| 控制 | `control.branch` | 新增 | 表达式分支，true/false 两口 |
| 控制 | `control.map` | 新增 | 逐项展开子图，受限并发 |
| 控制 | `control.join` | 新增 | 全部/任一/超时汇合 |
| 控制 | `control.delay` | 新增 | 延迟/等到低峰窗口 |
| 控制 | `control.approval` | 新增 | 人工审批（非标注类） |
| 控制 | `notify.*` | 新增 | Webhook / 邮件 / 企业 IM |
| 控制 | `pipeline.subflow` | 新增 | 折叠后的子流程节点 |
| Agent | `agent.repair` | 新增 | 单图/单批修复：换提示词、补检、重试 |
| Agent | `agent.optimize` | 新增 | 中观调参：阈值、采样、增广、提示词 |
| Agent | `agent.analyze` | 新增 | 错误聚类与归因报告 |

节点实现原则：**节点是对既有 service 的适配器**，不是第二套业务实现。手工按钮与流水线走同一条代码路径，否则两套逻辑必然漂移。

### 4.3 节点配置通用结构

```json
{
  "id": "rev_clothes",
  "type": "review.vlm_skeptic",
  "title": "框级复核-反光衣",
  "enabled": true,
  "config": {
    "provider": "jev",
    "model": "jev-latest",
    "prompt": { "id": "box_skeptic", "version": 3 },
    "variables": { "classes": "clothes, reflection", "strictness": "high" },
    "sampleRate": 0.2,
    "minAgreement": 0.85,
    "batchSize": 4,
    "budgetUsd": 2.0,
    "outputContract": "verdict.v1",
    "retry": { "maxAttempts": 2, "backoff": "exponential", "retryOn": ["timeout", "5xx", "429"] }
  }
}
```

约定：

- `id` 在模板内唯一；`title` 必须可编辑，避免多个同类型节点无法区分。
- `config` 只放"这个实例的差异"，公共默认值走节点类型定义。
- 所有外部调用类节点必须有 `retry`、`budgetUsd`（或 `budgetTokens`）、`timeoutSec`。
- 所有产出类节点必须声明 `outputContract`。

### 4.4 提示词：注册表 + 版本引用

现状：提示词由前端按请求传入（`prompt_template` 表单字段），没有持久化版本，无法复现，也无法审计。改造方向：

**表结构**

| 表 | 关键字段 |
|---|---|
| `prompt_templates` | `id, name, kind(detect/review/judge/agent), locale, created_by` |
| `prompt_versions` | `id, template_id, version, body, variables(json), output_schema(json), model_family, derived_from, created_at` |

**规则**

1. 节点只存 `{id, version}`，不存正文；流水线 JSON 保持小、diff 干净。
2. 版本**钉死**；想改就走"派生新版本"，`derived_from` 记录来源。禁止静默跟随最新。
3. 提示词正文必须包含输出契约；注册表里保存 `output_schema`，供校验与解析复用。
4. 变量声明带类型与示例，UI 生成表单与示例，不让用户猜占位含义。
5. 内置默认提示词由 `services/prompt_defaults.py` 迁入注册表（首次启动 seed），保留"恢复默认"能力。

**变量约定（示例）**

| 变量 | 类型 | 示例 | 说明 |
|---|---|---|---|
| `{classes}` | string | `clothes, reflection` | 目标类别，逗号分隔 |
| `{image}` | image | — | 图片本身，由通道决定如何编码 |
| `{width}` / `{height}` | int | `1920` / `1080` | 原图像素尺寸 |
| `{task}` | enum | `detect` | 当前任务类型 |
| `{existingBoxes}` | json | `[{"id":1,"cls":"clothes","box":[10,20,110,220]}]` | 已有框，供复核使用 |
| `{context}` | string | `夜间工地入口` | 场景说明，可选 |
| `{strictness}` | enum | `low / normal / high` | 复核严格度 |

**VLM 节点必备的三块 UI**

1. 变量面板：类型、示例、说明。
2. 渲染预览：用真实样例渲染后的完整提示词。
3. 结果预览：原始返回 + 解析结果 + 解析是否成功（三段并排）。

### 4.5 Agent 节点

Agent 不是"自由发挥的模型"，而是"目标 + 权限 + 预算 + 评分卡"约束下的搜索器。

```json
{
  "id": "fix_reflection",
  "type": "agent.optimize",
  "title": "reflection 修复",
  "config": {
    "goal": { "metric": "mAP50-95", "class": "reflection", "min": 0.6, "notWorse": ["falseAlarm", "clothes"] },
    "knobs": {
      "promptVersion": [3, 4, 5],
      "confidence": [0.3, 0.6],
      "sampleRate": [0.1, 0.5],
      "augment": ["off", "light"]
    },
    "forbidden": ["evalSet", "gateThreshold", "productionPointer"],
    "maxAttempts": 10,
    "budgetUsd": 20,
    "maxMinutes": 90,
    "stopAfterNoGain": 3,
    "verifier": "eval.golden+v1",
    "output": "candidate_config"
  }
}
```

权限边界（强约束，后端校验而非仅 UI）：

- 可写：节点自身配置、候选配置、候选模型。
- 只读：评估集、评分卡、闸门阈值、生产指针、历史版本。
- 不可写：评估代码、评估集内容、审计日志。

### 4.6 同一类型多实例

同一类型在图中出现多次是常态，例如：

| 位置 | 类型 | 目的 | 差异参数 |
|---|---|---|---|
| ③ | `label.vlm_detect` | 首标 | 全量、检测提示词 |
| ④ | `review.vlm_skeptic` | 框级复核 | 抽样 20%、严格模式 |
| ⑤ | `review.vlm_missed` | 漏检复查 | 只跑低置信图 |
| ⑦ | `review.vlm_empty` | 空图判定 | 空图率告警线 |
| ⑨ | `audit.sample` | 发布前抽检 | 5% 随机 |

UI 必须支持：自定义标题、备注、颜色标签、按标题搜索定位。运行记录里以 `title + type` 展示，不显示裸 UUID。

---

## 5. 编排与编辑

### 5.1 Spec 格式

执行定义与画布坐标分离，`ui` 不参与执行 hash（否则"整理布局"会产生假版本）。

```json
{
  "version": 3,
  "name": "反光衣夜间告警训练",
  "nodes": [
    { "id": "src", "type": "source.alarm_webhook", "config": { "token": "..." } },
    { "id": "vlm", "type": "label.vlm_detect", "config": { "prompt": { "id": "detect_clothes", "version": 3 } } }
  ],
  "edges": [
    { "from": "src", "fromPort": "images", "to": "vlm", "toPort": "images" }
  ],
  "ui": {
    "src": { "x": 80, "y": 60 },
    "vlm": { "x": 320, "y": 60 }
  }
}
```

### 5.2 双模式编辑

**步骤模式（默认，覆盖 80% 场景）**

```
① 报警 Webhook            [配置]
② 取帧 8 张               [配置]
③ VLM 标注                [配置]
④ VLM 复核
   ├─ 一致 ≥0.85 ─────────→ ⑥
   └─ 否则 → ⑤ 人工复核 ──→ ⑥
⑥ 数据集版本 (≥200 张)
⑦ 训练 → ⑧ 评估
   ├─ 通过 → ⑨ 发布
   └─ 不通过 → 告警 + 停
```

- 上下排列，`+ 添加步骤` 只列出与当前输出类型兼容的节点。
- 分支用缩进块表达，不画线；移动端可用。
- 线性/单分支场景 30 秒配完。

**画布模式（复杂图）**

- 左侧调色板拖入，或双击空白处搜索节点。
- 从端口拖线，松手只高亮兼容端口；不兼容变灰并给出原因。
- 拖线到已有边上自动插入节点（最高频操作）。
- 端口悬停显示类型与样例数据。
- `整理布局` 使用 dagre / elkjs 自动排版。
- 框选 → 折叠为子流程；支持复制、粘贴、多选、Delete、撤销/重做。

### 5.3 校验与干跑

右侧常驻"校验"面板，实时列出问题：

- **错误**（阻止保存/运行）：必填端口未连、缺提示词版本、发布前无评估、分支缺条件、训练前无数据集版本、节点配置非法、存在不可达节点。
- **警告**（允许运行）：无黄金集、未设预算、无人值守但含人工闸门、类别未覆盖黄金集、单节点预算占比过高。

**干跑（dry run）**：取 20 张样例走完整图，只出报告不落库，默认成本 < ¥1。用于挡掉配置错误。

### 5.4 版本与 diff

- 编辑已发布模板 = 新建 draft 版本；运行 pin 具体版本。
- 版本对比：并排 diff，节点新增/删除高亮，配置逐字段对比，提示词版本变化单独列出。
- 支持导出/导入 JSON，方便备份与迁移。

### 5.5 子流程

选中多个节点 → 折叠为 `pipeline.subflow`，内部图独立维护；子流程可参数化（输入映射、输出映射）。这是控制画布复杂度的唯一有效手段。

---

## 6. 执行引擎

### 6.1 编译

保存或运行时编译一次：

1. 端口类型校验
2. 拓扑排序与环路检测（有环直接拒绝）
3. 识别 `branch / map / join / gate`
4. 静态检查（必填项、预算、评估集存在性）
5. 生成 `compiled_plan` 并存库

### 6.2 状态机

统一 6 个状态，所有页面同一套词与颜色：

```mermaid
stateDiagram-v2
  [*] --> queued
  queued --> running
  running --> waiting_review
  waiting_review --> running
  running --> succeeded
  running --> failed
  running --> cancelled
  waiting_review --> cancelled
  failed --> queued: retry
```

| 状态 | 含义 | UI 颜色 |
|---|---|---|
| `queued` | 排队 | 灰 |
| `running` | 运行中 | 蓝 |
| `waiting_review` | 等人处理 | 橙 |
| `succeeded` | 成功 | 绿 |
| `failed` | 失败 | 红 |
| `cancelled` | 已取消 | 灰 |

### 6.3 重试与死信

- **节点级**：`maxAttempts / backoff / retryOn`；网络、5xx、429、超时可重试；4xx、校验失败不重试。
- **项级**：单图/单样本失败进死信，不阻塞整批；死信可在 UI 单独重跑。
- **整批失败项重跑**：只重跑失败项，不重复已成功的调用（幂等键：`run_id + node_id + input_hash`）。
- **毒样本隔离**：损坏图片、超大 base64、解码失败直接隔离并记录，不参与重试风暴。

### 6.4 断点续跑与从节点重跑

- 上游产物不可变，下游可重算；`从⑤重跑` 会复用 ①–④ 的产物，重算 ⑤ 之后节点。
- 运行记录保存 `input_hash`，命中缓存直接复用（按提示词版本 + 模型版本 + 图片 hash）。
- 进程重启后，`queued/running` 的 run 由 worker 租约恢复。

### 6.5 人工闸门

- `review.human_gate` / `control.approval` 让 run 进入 `waiting_review`，释放线程。
- 闸门有 `queue / assignee / timeoutHours / escalateTo`。
- 超时按策略升级（提醒 → 改派 → 自动拒绝或按默认规则处理），不允许静默卡死。

### 6.6 触发器

| 类型 | 说明 | 关键点 |
|---|---|---|
| 手动 | 页面"运行一次" | 可覆盖参数与预算 |
| Webhook | `POST /webhooks/alarm/{token}` | HMAC 签名、时间窗、幂等键、速率限制 |
| 定时 | cron 表达式 | 时区显式，支持低峰窗口 |
| 数据集版本 | 新版本产生时触发 | 最常用于"自动增量训练" |
| 模型发布 | 发布成功后触发 | 用于回归、通知、下游系统 |

v1 **禁止图内成环**：所谓"一直循环"由"数据集版本变化 → 触发训练"或"定时 → 触发采集"表达。

### 6.7 调度与 GPU

- 全局 GPU 信号量 + 优先级：推理 > 评估 > 训练。
- 训练节点默认进低峰窗口，可配置 `window: 02:00-06:00`。
- 单卡环境串行训练；多卡按显存与模型大小做简单装箱，不做复杂调度。
- 长任务必须可取消：取消信号沿图向下传播，子 job 一并取消。

### 6.8 预算与止损

- Run 级：`budgetUsd / maxMinutes / maxImages`。
- 节点级：`budgetUsd / maxCalls / sampleRate`。
- 超限行为：先降级（抽样/跳过可选节点），再停止并告警，不静默烧钱。
- UI 显示：本节点估算成本、今日累计、预算余量；运行详情中成本异常节点标黄。

### 6.9 队列实现建议

现状：`jobs.py` 用 daemon thread + 进程内注册表；训练另有 `training_queue.py` 的子进程队列。单机可用，但多 worker / 重启恢复会丢状态。

建议：

- 新增 `pipeline_runs / pipeline_node_runs` 作为持久化队列，worker 用 `SELECT ... FOR UPDATE SKIP LOCKED` 租约领取。
- 保留现有 `jobs` 表与 SSE API 不变（UI 无感），流水线 run 与 job 一一关联。
- 不引入 Celery/Redis：Postgres 租约足够，部署复杂度最低。

---

## 7. 质量体系（核心）

### 7.1 三层 loop 与授权

| 层 | 范围 | 决定者 | 自动化程度 |
|---|---|---|---|
| 微观 | 单图/单批：重试、换提示词、补检、重判 | Agent | 可全自动，产物只影响该批 |
| 中观 | 数据集版本：采样、阈值、提示词候选、增广 | Agent + 评分卡 | 自动化，产出候选配置 |
| 宏观 | 发布：训练、评估、晋升、灰度 | 固定闸门 + 人签 | 初期人签，稳定后按类放开 |

### 7.2 评估集（三套，缺一不可）

| 集合 | 规模建议 | 用途 | 权限 |
|---|---|---|---|
| 黄金集 | 每类 200–500 张，人工精标 | 发布硬指标 | 只读 + hash 锁定 |
| 近期集 | 最近 30 天人工确认样本 | 反映当前分布 | 只读，按周滚动 |
| 负样本/难例集 | 无目标图、模糊、遮挡、夜间反光 | 误报与鲁棒性 | 只读 |

要求：

- 训练/评估无泄漏：感知哈希查重 + 同源视频帧隔离（同一视频的帧不能跨集）。
- 评估集每次使用记录 hash；hash 变化视为新评估基线，不可与历史直接比较。
- 黄金集修改必须留审计（谁、何时、改了哪张），且不参与训练采样。

### 7.3 评分卡与硬约束

示例阈值（可按项目配置，但**硬约束不可被 Agent 修改**）：

| 项 | 硬约束 | 说明 |
|---|---|---|
| 逐类 mAP50-95 | 不低于生产模型 -0.5pt | 防止"总量涨、某类崩" |
| 总体 mAP50-95 | 不低于生产模型 | 允许小幅波动需显式配置 |
| 负样本误报率 | 不高于生产模型 | 反光/遮挡场景关键 |
| 空图误判率 | ≤ 阈值 | 防止把空图标成有目标 |
| 数据泄漏 | = 0 | hash / 同源检查 |
| 盲审通过率 | ≥ 95% | 自动接受样本抽样人审 |
| 成本 / 延迟 | 在预算内 | 业务约束 |

评分卡输出：`pass / fail + 综合分 + 逐类明细 + 每个指标的证据样本链接`。任一硬约束失败即 `fail`，不做加权折中。

### 7.4 人审与盲审

- 进人工队列的原因必须可见：VLM 不一致、低置信、空图存疑、分布漂移、随机盲审。
- 自动接受样本按 3–5% 随机盲审；盲审结果单独统计，不回流到当次训练（避免污染评估）。
- 审核界面键盘优先：`A 接受 / E 编辑 / N 判空 / R 退回重跑 / ↑↓ 切图`。

### 7.5 异质验证（为什么不能只靠自检）

同一模型检查自己的输出，只能发现格式与一致性问题，发现不了系统性漏检——它漏掉的，它也会认为"没漏"。因此验证必须异质：

- 换 provider / 换模型复核（Jev 标、本地 VLM 验，或反之）。
- 师生不一致：VLM 教师 vs 当前 YOLO 学生的差异，差异大的进人审。
- 几何/物理约束：越界、面积、长宽比、重叠率、类别共现。
- 分布监控：空图率、类别分布、置信度分布、框数分布漂移。
- 固定比例盲审。

### 7.6 发布流程

```mermaid
flowchart LR
  C[候选模型] --> E[评估: 黄金/近期/负样本]
  E --> G{质量闸门}
  G -->|fail| F[告警 + 修复建议]
  G -->|pass| H[人签 / 自动审批]
  H --> S[灰度 5%–10%]
  S --> M{监控 24h}
  M -->|异常| R[自动回滚]
  M -->|正常| P[切换生产]
```

- 闸门失败时，发布按钮**禁用并写明原因与下一步动作**，不给"点了才知道"。
- 灰度必须武装自动回滚：错误率/延迟/人工驳回率超阈值立即切回。
- 回滚演练纳入验收，不能只写在文档里。

### 7.7 防作弊与防漂移

| 风险 | 对策 |
|---|---|
| Agent 针对评估集过拟合 | 评估集只读 + hash 锁定 + 盲审 + 定期换近期集 |
| 数据泄漏抬高指标 | 感知哈希、同源帧隔离、训练集/评估集交叉检查 |
| 标签漂移 | 类别分布监控、人审抽样、黄金集回归 |
| 长尾类别被牺牲 | 逐类硬约束，禁止"平均分掩盖" |
| 成本失控 | 预算 + 最大尝试次数 + 早停 |
| 静默退化 | 灰度监控 + 自动回滚 + 发布后 7 天复评 |

### 7.8 血缘

必须能双向查询：

- 生产模型 → 训练 job → 数据集版本 → 标注来源（VLM/人工）→ 原始图片/报警事件。
- 一张误报图 → 进了哪个数据集版本 → 训练了哪些模型 → 是否已上线。

每个 `NodeRun` 记录：模板版本、节点实现版本、提示词版本、模型版本、seed、输入 hash、输出 hash。少一项，"为什么发布这个模型"就无法回答。

---

## 8. UI 形态

### 8.1 信息架构

导航：`项目 / 自动化 / 待办 / 数据集 / 模型 / 工具 / 设置`。

操作员每天只看两件事：**有什么等我处理**、**机器在跑什么**。

### 8.2 自动化列表

```
┌ 自动化 ──────────────────────────────────────────────────────────┐
│ [新建流水线▾]  模板: 报警图闭环 / 视频关键帧 / 数据集微调            │
├──────────────────────────────────────────────────────────────────┤
│ ▸ 反光衣夜间告警训练      ●运行中 3/10   上次 12:40   通过率 94%   │
│ ▸ 工地安全帽增量训练      ◐待审核 12    上次 昨天     通过率 88%   │
│ ▸ 车辆检测月度回归        ✓已发布       上次 11-20    mAP 0.71     │
└──────────────────────────────────────────────────────────────────┘
```

卡片只放四个数：状态、当前进度、上次运行、通过率。

### 8.3 任务详情（核心页）

```
┌ 反光衣夜间告警训练   [草稿]                    [试运行] [启用] [运行一次] ┐
│ 流程   运行(12)   质量   触发器   设置                                    │
├─────────┬────────────────────────────────────────────┬─────────────────┤
│ 节点     │ ①报警Webhook→②取帧→③VLM标注→④VLM复核      │ ③ VLM 标注       │
│ 输入     │                        ↓                   │ 模型   [Jev ▾]   │
│ 感知     │                   ⑤质量闸门─┬通过→⑥数据集版本│ 提示词 [v3 衣服▾]│
│ 标注     │                            └不过→⑦人工复核│ 类别 衣服/反光衣  │
│ 数据     │                                    ↓        │ 阈值  0.45       │
│ 训练     │                        ⑧训练→⑨评估→⑩发布闸门│ 预算  ¥2 / 1000张│
│ 控制     │                                            │ [单图试跑]        │
└─────────┴────────────────────────────────────────────┴─────────────────┘
```

- 三栏：调色板 / 画布 / 配置抽屉。
- 节点卡片只显示图标、名称、一行摘要、状态点、耗时。
- 顶部只保留一个主按钮：草稿=启用，启用=运行一次，运行中=取消。

### 8.4 运行详情

```
┌ run #128 · 14:02 启动 · 预算 ¥50/¥50 ─────────── [取消] [复制配置] ┐
├ 步骤时间线 ────────────┬ 节点详情: ⑤质量闸门 ───────────────────────┤
│ ① 报警  ✓ 3s          │ 输入 128 张 · 输出 121 张                    │
│ ② 取帧  ✓ 8s          │ 自动接受 96 / 送审 22 / 丢弃 3               │
│ ③ VLM   ✓ 2m10s       │ 失败项 (3) [只看失败] [重跑失败项]           │
│ ④ 复核  ✓ 44s         │ 产物: image_set_7f3a (hash 9c1e)             │
│ ⑤ 闸门  ◐ 等待人审 22 │ [从这里重跑] [查看日志]                      │
└───────────────────────┴────────────────────────────────────────────┘
```

文案必须写清重跑影响：`将重算 ⑤ 之后 4 个节点，上游复用`。

### 8.5 质量报告

```
┌ 质量报告 run #128 ─────────────────────────────── [导出 PDF] ┐
│ 通过 ✓   综合 0.82 ↑0.03     mAP50-95 0.61 ↑0.02             │
│ 硬约束: 逐类不降 ✓ | 负样本误报 1.2% ✓ | 泄漏 0 ✓ | 盲审 96% ✓ │
├ 类别        当前   候选    Δ      判定   证据                │
│ clothes     0.72   0.75   +0.03   ✓     [看 20 张误报]       │
│ reflection  0.58   0.55   -0.03   ✗     [看 32 张漏检]       │
├ 建议: reflection 未达标，禁止发布。可回到 ③ 调整提示词重试。 │
└──────────────────────────────────────────────────────────────┘
```

所有数字可点进证据样本列表。

### 8.6 审核队列

```
┌ 待办 22 ──────────────────────────────────────────────────────┐
│ 来源: [全部▾] 原因: [VLM不一致 / 低置信 / 空图存疑 / 漂移]      │
├──────────────┬────────────────────────────────────────────────┤
│ 缩略图列表    │  [ 图片 + VLM 框 + YOLO 框 叠加显示 ]           │
│ ▸ 128.jpg 冲突│  建议: 2 个框 · 缺 1 个 · 与复核不一致          │
│   129.jpg 低分│  [A 接受] [E 编辑] [N 判空] [R 退回重跑]        │
└──────────────┴────────────────────────────────────────────────┘
```

复用现有 `DetectionCanvas` + `ReviewPanel`，增加"建议来源"侧栏与快捷键。

### 8.7 版本页

模型：

```
┌ 模型版本 ──────────────────────────────────────────────────────┐
│ v14  ● 生产   mAP 0.61   误报 1.2%   11-24 发布    [回滚]      │
│ v15  ◐ 候选   mAP 0.61↑  误报 1.4%↑  闸门: reflection 未达标    │
│       [对比 v14] [灰度 5%] [晋升]←禁用，悬停显示原因             │
└────────────────────────────────────────────────────────────────┘
```

数据集：版本时间线 + 新增/删除/改标 diff + 只读锁标识。

### 8.8 待办收件箱

顶栏铃铛统一收口：人工复核、待发布、失败项、漂移告警。操作员只有一个入口。

### 8.9 前端技术选型

| 能力 | 选型 | 备注 |
|---|---|---|
| 画布 | `@xyflow/react` | 当前未安装，需新增 |
| 自动布局 | `dagre` 或 `elkjs` | 首次打开与"整理布局" |
| 表达式 | 受限语法（比较/布尔/字段访问） | 不引入完整 JS eval |
| 进度 | 复用 `useJobs` SSE + `/jobs/events` | 不新增轮询 |
| 复用组件 | `DetectionCanvas`、`ReviewPanel`、`DatasetImportModal`、`ui/*` | 保持现有视觉语言 |

移动端只做审核与审批，不做画布。

---

## 9. 数据模型草案

| 表 | 关键字段 | 说明 |
|---|---|---|
| `pipeline_templates` | `id, project_id, name, status, current_version, created_by, created_at` | 模板元信息 |
| `pipeline_versions` | `id, template_id, version, spec(json), compiled_plan(json), created_at` | 不可变版本 |
| `pipeline_triggers` | `id, template_id, kind, config(json), enabled, cursor(json)` | 触发器与游标 |
| `pipeline_runs` | `id, template_id, version_id, job_id, status, trigger, params, budget, cost, started_at, finished_at` | 运行实例 |
| `pipeline_node_runs` | `id, run_id, node_id, type, title, status, attempt, inputs(json), outputs(json), metrics(json), error, cost, started_at, finished_at` | 节点实例 |
| `prompt_templates` | `id, name, kind, locale, created_by` | 提示词模板 |
| `prompt_versions` | `id, template_id, version, body, variables(json), output_schema(json), model_family, derived_from` | 提示词版本 |
| `dataset_versions` | `id, project_id, name, manifest(json), sha256, stats(json), frozen_at, created_by` | 不可变数据集 |
| `model_versions` | `id, project_id, training_job_id, version, stage, metrics(json), artifact_id, promoted_at` | 候选/生产 |
| `eval_runs` | `id, project_id, model_version_id, dataset_version_id, scorecard(json), passed, created_at` | 评估记录 |
| `quality_policies` | `id, project_id, config(json)` | 评估集引用、硬约束、抽样率 |
| `data_sources` | `id, project_id, kind, config(json), secret_ref, enabled` | Webhook/RTSP/轮询源 |
| `webhook_events` | `id, source_id, external_id, payload(json), status, received_at` | 幂等与审计 |

索引建议：

- `pipeline_runs(status, created_at)`、`pipeline_node_runs(run_id, node_id)`。
- `dataset_versions(project_id, frozen_at)`、`model_versions(project_id, stage)`。
- `webhook_events(source_id, external_id)` 唯一，保证幂等。

迁移与兼容：

- 全部为新增表，不改现有 `detections / jobs / training_jobs` 语义。
- `pipeline_runs.job_id` 关联现有 `jobs`，前端 JobDock 直接复用。
- `model_versions.artifact_id` 关联现有 `artifacts`。

---

## 10. API 草案

| 方法 | 路径 | 说明 |
|---|---|---|
| GET/POST | `/api/v1/automation/templates` | 列表 / 新建 |
| GET/PUT | `/api/v1/automation/templates/{id}` | 详情 / 保存（产生 draft 版本） |
| POST | `/api/v1/automation/templates/{id}/validate` | 静态校验 |
| POST | `/api/v1/automation/templates/{id}/dry-run` | 干跑 20 张 |
| POST | `/api/v1/automation/templates/{id}/run` | 手动运行（可覆盖参数） |
| GET | `/api/v1/automation/runs` | 运行列表 |
| GET | `/api/v1/automation/runs/{id}` | 运行详情 + 节点列表 |
| POST | `/api/v1/automation/runs/{id}/cancel` | 取消 |
| POST | `/api/v1/automation/runs/{id}/retry` | 重试失败项 / 整条 |
| POST | `/api/v1/automation/runs/{id}/nodes/{nodeId}/rerun` | 从节点重跑 |
| GET/POST | `/api/v1/prompts/templates` | 提示词模板 |
| POST | `/api/v1/prompts/templates/{id}/versions` | 派生新版本 |
| GET/POST | `/api/v1/datasets/versions` | 数据集版本 |
| GET | `/api/v1/datasets/versions/{id}/diff` | 版本 diff |
| GET/POST | `/api/v1/models/versions` | 模型版本 |
| POST | `/api/v1/models/versions/{id}/promote` | 晋升（过闸门） |
| POST | `/api/v1/models/versions/{id}/rollback` | 回滚 |
| POST | `/api/v1/models/versions/{id}/canary` | 启动灰度 |
| GET/POST | `/api/v1/evals` | 评估记录 |
| POST | `/api/v1/webhooks/alarm/{token}` | 报警接入（签名 + 幂等） |
| GET/POST | `/api/v1/sources` | 数据源管理 |

所有响应沿用现有 `APIResponse` 包装与 camelCase 别名。

---

## 11. 与现有代码的映射

| 节点/能力 | 现有落点 | 改造方式 |
|---|---|---|
| 检测 | `api/routes/detection.py`、`services/detection_service.py`、`detection_strategy.py` | 抽出 `run_detection(...)` 纯函数，路由与节点共用 |
| 视频抽帧/自动标注 | `api/routes/video.py`、`services/video_service.py` | 抽出 `extract_keyframes(...)` / `auto_label_video(...)` |
| 数据集导入 | `api/routes/import_dataset.py`、`services/dataset_import/` | 抽出 `import_archive(...)`，支持项目/审核参数 |
| 训练 | `api/routes/train.py`、`services/trainer.py`、`services/training_queue.py` | 抽出 `create_training_job(...)`；训练节点调用同一入口 |
| 导出 | `services/export*.py`、`yolo_format.py` 等 | 直接复用，补 task 元数据 |
| 工具 | `services/tools/*`、`api/routes/tools.py` | 工具节点包一层，产物进 `artifacts` |
| 任务/SSE | `services/jobs.py`、`api/routes/jobs.py` | 保持 API；run 与 job 关联 |
| 提示词默认值 | `services/prompt_defaults.py`、`api/routes/prompts.py` | seed 进 `prompt_templates`，接口兼容旧路径 |
| 模型状态 | `useModelEvents`、`/model/events` | 不变；训练/推理节点复用 GPU 互斥 |

新增目录建议：

```
backend/app/services/pipeline/
  compiler.py        # 校验、拓扑、plan
  executor.py        # 节点调度、重试、取消
  registry.py        # 节点类型注册与端口定义
  nodes/             # 按分组拆分的节点实现
  queue.py           # DB 租约 worker
backend/app/services/quality/
  scorecard.py       # 指标计算与硬约束
  eval_sets.py       # 黄金集/近期集/负样本
  promote.py         # 晋升/回滚/灰度
```

---

## 12. 分期计划与验收

### P0 评估地基（必须先做）

范围：`dataset_versions`、`eval_runs`、`quality_policies`、黄金集管理、评分卡、闸门 API、评估报告页。

验收：
- 用现有模型产出第一份基线报告（逐类 mAP、负样本误报、空图率）。
- 两个模型可对比并给出 `pass/fail` 与逐类差异。
- 评估集 hash 校验与修改审计可用。

### P1 执行骨架

范围：4 张 pipeline 表 + 编译/执行器 + 8 个节点（导入、VLM 标注、SAM 细化、质量过滤、人工复核、数据集版本、训练、导出）+ 步骤模式与画布 + SSE + 失败项重跑 + 从节点重跑。

验收：
- 报警图 → VLM → 人审 → 数据集版本 → 训练 → 导出，一条模板真跑通。
- 中途杀进程可续跑；失败项只重跑失败项。
- 手工按钮与流水线调用同一 service（代码路径唯一）。

### P2 有界 Agent

范围：`agent.repair / agent.optimize / agent.analyze`，白名单旋钮、预算、尝试账本、diff 报告。

验收：
- 同一任务 Agent 试 10 次，账本可复现。
- 指标不劣化或有明确停止理由。
- 成本不超预算；评估集与闸门不可被修改（后端校验）。

### P3 发布闭环

范围：候选/生产双指针、灰度、自动回滚、人签页、触发器（Webhook/定时/数据集版本）、通知。

验收：
- 完成一次真实发布 + 一次自动回滚演练，均有审计记录。
- Webhook 签名、幂等、限速通过测试。

---

## 13. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 自由画布导致不可执行图 | 用户挫败 | 类型端口 + 实时校验 + 模板起步 + 干跑 |
| 提示词被随手改动 | 历史不可复现 | 版本钉死 + 派生版本 + run 记录版本 |
| Agent 过拟合评估集 | 指标虚高 | 评估集只读 + 盲审 + 定期换近期集 |
| 发布出错 | 生产事故 | 硬约束 + 灰度 + 自动回滚 + 人签 |
| 成本失控 | 账单爆炸 | run/节点双层预算 + 降级 + 告警 |
| 线程模型不可靠 | 重启丢任务 | DB 租约 worker，保留 jobs API |
| 训练与推理抢 GPU | 互相拖死 | 全局信号量 + 优先级 + 低峰窗口 |
| 数据泄漏 | 指标失真 | 感知哈希 + 同源帧隔离 |
| 空图/负样本被丢弃 | 误报升高 | 空图显式建模 + 负样本必进数据集 |

---

## 14. 未决问题

1. 黄金集由谁维护、多久更新一次？是否需要独立的"标注规范"版本？
2. 多项目共用一套模型时，`ModelVersion` 归属项目还是全局？
3. 灰度按流量比例还是按类别/场景切分？当前单机部署没有路由层，是否用"影子推理"代替真实灰度？
4. 数据集版本是否需要支持"只追加"与"可回滚"两种语义，还是统一为不可变快照？
5. Agent 的尝试账本是否需要落对象存储（体积大），还是只存摘要 + 关键产物？
6. Webhook 接入方是否支持 HMAC？若不支持，退化为 token + IP 白名单 + 限速。
7. 分类/ReID/OCR 等任务线的评估指标是否共用同一评分卡结构，还是各自扩展？

---

## 15. 一句话原则

**Workflow 是骨架，类型化端口是关节，质量闸门是灵魂，血缘是记忆。**

只做前两个，就是又一个 n8n；四个都有，才是这个平台。
