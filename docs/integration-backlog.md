# 功能集成全清单（ytlabel / ytstudio / AudioNet / VideoNet / XcFaceNet / PaddleOCR_Plate）

> 目标：把参考项目里"好用的功能"全部收进本平台，**不搬它们的架构**（Flask + 原生 JS、文件系统当数据源、多仓库脚本形态）。
> 原则：一个平台、一套数据模型、一套任务中心；能复用的复用，能比它做得好的就顺手做强。
> 工具类能力（模型转换、数据集转换、抽帧、校准集、基准测试）独立成 `/tools`，可脱离项目使用，也接受用户上传的外部模型/数据。
> 状态口径：✅ 已有可用 ｜ 🟡 部分具备 ｜ 🔧 已有但实现不如参考，需对标升级 ｜ ⬜ 缺失
> 批次：B0 地基 / B1 标注与导出闭环 / B2 训练与模型转换 / B3 四条新模态线 / B4 交付硬化
> AGPL 问题本轮不讨论（按用户要求先不管）。
> 平台级自动化（Workflow 编排 + 质量闸门）的设计稿见 [automation-workflow-design.md](./automation-workflow-design.md)，与本文档互补，当前未实现。

---

## 0. 总览

| 分组 | 条目数 | 其中缺失/需升级 |
|---|---|---|
| CORE 平台地基 | 8 | 8 |
| YL 标注工作台（ytlabel） | 39 | 34 |
| TS 训练/导出/转换（ytstudio） | 28 | 23 |
| UI 前端交互吸收 | 22 | 20 |
| TOOL 独立工具台 | 18 | 18 |
| AU 音频线（AudioNet） | 11 | 11 |
| VN 视频理解线（VideoNet） | 10 | 9 |
| FC 人脸线（XcFaceNet） | 10 | 10 |
| OC OCR/车牌线（PaddleOCR_Plate） | 12 | 12 |
| **合计** | **158** | **145** |

工作量估算（单人 + AI 辅助，含自测）：

| 批次 | 内容 | 人日 |
|---|---|---|
| B0 | 任务中心、导出器/训练器插件、数据模型扩展 | 6–8 |
| B1 | 标注交互重做、LabelMe、导出切分与校验、工具台第一批 | 14–17 |
| B2 | 断点续训、ONNX/OV/TRT/RKNN、int8、模型登记、转换工具 | 18–22 |
| B3 | 音频 / 视频理解 / 人脸 / OCR 四条线 | 35–45 |
| B4 | Docker 离线交付、文档、压测、工具补齐 | 8–10 |
| **合计** | | **81–102** |

---

## 1. CORE — 平台地基（必须先做，否则后面每条线都要重复造轮子）

| ID | 功能 | 现状 | 批次 | 落点 / 说明 |
|---|---|---|---|---|
| CORE-01 | 统一任务中心 `jobs`：type / stage / progress / result / error / cancel / resume | ⬜ | B0 | 现在训练队列、批量检测、抽帧、导出各写一套进度。新建 `jobs` 表 + `job_events` SSE，前端一个 `useJob()` |
| CORE-02 | 任务产物登记 `artifacts`：类型、storage key、size、sha256、来源 job、可复现参数 | ⬜ | B0 | 模型/数据集/报告/校准集统一挂这里，替代"前端拼 URL 下载" |
| CORE-03 | `TrainerBackend` 插件接口：`prepare_dataset / train / validate / export / cancel` | ⬜ | B0 | `trainer.py` 现在硬编码 ultralytics。YOLO 作为第一个实现，后续 D-FINE/分类/音频/视频/人脸/OCR 各自实现 |
| CORE-04 | `Exporter` 插件接口 + 可选依赖组（onnx / openvino / tensorrt / rknn） | ⬜ | B0 | 体积大的依赖拆成 `pip install .[openvino]`，不污染基础安装 |
| CORE-05 | `InferBackend` 插件：torch / onnxruntime / openvino / tensorrt / rknn 统一输入输出 | ⬜ | B2 | 导出完能直接在平台内验证，不用另开脚本 |
| CORE-06 | 数据模型扩展：`task_type` 增加 `audio_cls / video_cls / face_embed / ocr_det / ocr_rec`；样本支持音视频与文本标签 | 🟡 | B0 | `train.py` schema 已预留 `classify`，trainer 未实现；资产表目前只有图片 |
| CORE-07 | 存储抽象（本地 / S3 兼容），产物只存相对 key | 🟡 | B2 | 现在多为绝对路径，迁移和离线打包会痛 |
| CORE-08 | 模型登记 `model_info.json`：类别表、输入尺寸、归一化、输出布局、opset、指标、训练参数 | ⬜ | B2 | 导出包自带"说明书"，板端/前端都能读 |

---

## 2. YL — 标注工作台（对标 ytlabel）

### 2.1 画布交互

| ID | 功能 | 现状 | 批次 | 落点 / 说明 |
|---|---|---|---|---|
| YL-01 | 拖拽新建矩形 | ✅ | — | `DetectionCanvas` |
| YL-02 | 选中框 + 拖动移动 | 🔧 | B1 | 后端 `PUT /boxes/{id}` 已有，前端没接；只有"画新框"，不能改 |
| YL-03 | 八向把手缩放 + 方向键微调（1px / Shift 10px） | ⬜ | B1 | 需要命中测试 + 光标反馈 |
| YL-04 | 手动多边形绘制：逐点、闭合、拖顶点、删顶点 | ⬜ | B1 | 现有 mask 只来自 SAM；手工 seg 数据集目前做不了 |
| YL-05 | 十字准线 + 实时坐标 + 边缘吸附 | ⬜ | B1 | 精细标注刚需 |
| YL-06 | 双击框改类别 / 加备注 | ⬜ | B1 | 双击弹小面板，避免来回切列表 |
| YL-07 | 画布缩放 / 平移 / 适应窗口 / 1:1 | ⬜ | B1 | 大图（4K）现在只能看缩略 |
| YL-08 | 原图 / 渲染图一键对比（按住空格） | ⬜ | B1 | ytlabel 的对比开关，做成长按更顺手 |
| YL-09 | 全屏灯箱 + 滚轮缩放 | ⬜ | B1 | 复用 YL-07 的变换矩阵 |
| YL-10 | 框的复制 / 粘贴 / 反向选择 / 锁定 | ⬜ | B1 | 密集小目标提效 |

### 2.2 列表与类别

| ID | 功能 | 现状 | 批次 | 落点 / 说明 |
|---|---|---|---|---|
| YL-11 | 标注列表：显隐、删除、点击定位到画布 | 🟡 | B1 | `ResultTable` 有显隐/删除，无定位与高亮 |
| YL-12 | 按类别分组折叠 + 每类计数 | ⬜ | B1 | 几十类时是刚需 |
| YL-13 | 批量改类 / 批量删框 / 跨图批量操作 | ⬜ | B1 | |
| YL-14 | 类别管理：新建、重命名、合并、删除并迁移、调色板、排序 | ⬜ | B1 | 现在类别是从框里"推导"的，训练前改名只能改库；这是数据一致性的硬伤 |
| YL-15 | 类别预设模板（人/车/工业缺陷等） | ⬜ | B1 | 新建项目一键带入 |
| YL-16 | 图片列表：搜索、类别筛选、分页、虚拟滚动 | ✅ | — | `HistoryList` |
| YL-17 | 多选 + 批量通过/驳回 | ✅ | — | `ReviewPanel` |
| YL-18 | 检测记录批量删除 | ⬜ | B1 | 现在只有单条删除；视频有 bulk，检测没有 |
| YL-19 | 上一张 / 下一张 / 缩略图条 / 跳转第 N 张 | ⬜ | B1 | |
| YL-20 | 标注自动保存 + 草稿恢复（崩溃/刷新不丢） | 🟡 | B1 | 有显式保存，无本地草稿 |
| YL-21 | 标注质量检查：重复框 IoU、极小框、越界、疑似漏标 | ⬜ | B1 | 我们额外加的，导出前挡脏数据 |

### 2.3 快捷键

| ID | 功能 | 现状 | 批次 | 落点 / 说明 |
|---|---|---|---|---|
| YL-22 | 快捷键系统：可自定义、冲突检测、按用户持久化 | ⬜ | B1 | 统一 `useHotkeys`，不要散落 `keydown` |
| YL-23 | 默认键位：`Ctrl+S` 保存、`Ctrl+Shift+D` 清空、`↑↓/←→` 切图、`1-9` 选类、`Del` 删框、`Esc` 取消 | ⬜ | B1 | 与 ytlabel 默认对齐 |
| YL-24 | 快捷键帮助面板（`?` 呼出） | ⬜ | B1 | |

### 2.4 导入导出

| ID | 功能 | 现状 | 批次 | 落点 / 说明 |
|---|---|---|---|---|
| YL-25 | LabelMe JSON 导入（矩形 + 多边形 + group_id + 图片路径） | ⬜ | B1 | 现有 `dataset_import` 支持 COCO / VOC / YOLO / YOLO-seg / CreateML，**没有 LabelMe** |
| YL-26 | 格式互转：LabelMe ⇄ COCO ⇄ YOLO ⇄ VOC ⇄ CreateML | 🟡 | B1 | 现在只有"导入"和"导出"，没有互转管线 |
| YL-27 | 导出 train/val/test 切分：比例预设、随机种子、按类别分层 | ⬜ | B1 | `export.py` 目前整包导出，无 split |
| YL-28 | 导出 `data.yaml`（path / train / val / test / nc / names） | ⬜ | B1 | 训练直接可用 |
| YL-29 | 导出文件名前缀、重名策略、图片格式统一 | ⬜ | B1 | |
| YL-30 | 导出前校验：空标签、越界、类别不连续、图片缺失、重复图 | ⬜ | B1 | 现在导出不校验，坏数据要到训练才炸 |
| YL-31 | 导出报告：每类框数、图片数、跳过原因、类别分布图 | ⬜ | B1 | 同时写进 zip 的 `report.json` |
| YL-32 | 导出异步化（大项目不超时）+ 进度 + 取消 | ⬜ | B1 | 当前同步 HTTP，几千张必超时 |

### 2.5 视频与流

| ID | 功能 | 现状 | 批次 | 落点 / 说明 |
|---|---|---|---|---|
| YL-33 | 固定间隔抽帧 | ✅ | — | `video_service` |
| YL-34 | scene / motion / interval 三种策略 + SSIM 去重 | ✅ | — | 比 ytlabel 强，保留 |
| YL-35 | 视频整段批量自动标注：抽帧 → 检测 → 回写时间轴 → 生成视频级标注 | ⬜ | B2 | 现在抽帧和检测是两条断开的流程 |
| YL-36 | RTSP / RTMP 拉流：定时抽帧、断线重连、流健康状态 | ⬜ | B3 | ytlabel 有 RTSP，我们完全没有 |
| YL-37 | 抽帧任务：进度、取消、失败重试、断点续跑 | 🟡 | B2 | 有状态机（extracting/completed/error），无取消/重试 |
| YL-38 | 服务端渲染预览图（bbox + mask 合成大图） | ⬜ | B1 | 报告、审核、分享都用得上 |
| YL-39 | 内置数据集/产物浏览器：只读目录树、图片预览、下载 zip、删除产物 | ⬜ | B2 | 只读 + 产物级，不做 ytlabel 那种通用文件管理器 |

---

## 3. TS — 训练 / 导出 / 模型转换（对标 ytstudio）

### 3.1 训练

| ID | 功能 | 现状 | 批次 | 落点 / 说明 |
|---|---|---|---|---|
| TS-01 | YOLO 检测训练 | ✅ | — | `trainer.py` |
| TS-02 | YOLO 分割训练 | ✅ | — | |
| TS-03 | 训练队列 / 串行调度 / 状态查询 | ✅ | — | `training_queue.py` |
| TS-04 | 断点续训：`save_period=5`、`last.pt` 自动恢复、手动 resume | ⬜ | B2 | 现在中断只能重跑 |
| TS-05 | `batch=-1` 自动显存 + OOM 自动降 batch 重试 | ⬜ | B2 | 4090/4090D 之外很实用 |
| TS-06 | 增强参数暴露：mosaic / mixup / degrees / scale / fliplr / hsv | 🟡 | B2 | 有默认训练参数，UI 未暴露 |
| TS-07 | 训练曲线：loss / mAP / precision / recall / lr | 🟡 | B2 | 有验证指标，无曲线面板 |
| TS-08 | 训练失败诊断：日志尾部分类、显存/数据/依赖原因提示 | 🟡 | B2 | 现在只回传 stderr |
| TS-09 | 数据集版本快照（训练时锁 hash，可复现） | ⬜ | B2 | 配合 CORE-02 |
| TS-10 | 批量训练 + 自动选最优 mAP + 归档 | 🟡 | B2 | 有队列，无"跑 N 组参数自动选优" |
| TS-11 | ResNet 图像分类训练 | ⬜ | B2 | ytstudio 只有 README 没代码，我们按 timm/ultralytics classify 自研 |
| TS-12 | 分类推理 Top-K + 混淆矩阵 | ⬜ | B2 | |

### 3.2 导出与转换

> 硬性要求：所有 `Exporter` 必须支持两种输入 —— ① 平台训练产物（`artifact_id`）；② 用户上传的模型文件（`.pt/.pth/.onnx/.pdmodel/.pdiparams`，非平台训练也可以）。两者走同一套参数、校验、产物登记与下载，不能只认自己训练出来的模型。

| ID | 功能 | 现状 | 批次 | 落点 / 说明 |
|---|---|---|---|---|
| TS-13 | 训练完自动导 ONNX | ✅ | — | `trainer.py:319` |
| TS-14 | 按需导 ONNX | ✅ | — | `POST /train/{id}/export` |
| TS-15 | ONNX 选项：`nms=True`、opset、dynamic、simplify、固定 batch | 🔧 | B2 | 现在只有基础导出，无 NMS/静态 shape，RKNN 和板端都卡在这 |
| TS-16 | OpenVINO 导出：ultralytics 直导 + `mo` 回退 + `compress_to_fp16` 开关 | ⬜ | B2 | |
| TS-17 | TensorRT 导出：`trtexec --fp16`、min/opt/max shape、engine 登记 | ⬜ | B2 | |
| TS-18 | RKNN 两步导出：x86 端 `format=rknn`，板端 `rknn-toolkit2` | ⬜ | B2 | 4 个国产 SoC 交付的刚需 |
| TS-19 | RKNN 适配 ONNX：opset19 + onnxslim、去 end2end、输出去 NMS、固定 640 | ⬜ | B2 | 参考项目踩坑最值钱的一段 |
| TS-20 | int8 量化校准集生成：`dataset.txt`（100–200 张绝对路径）+ 抽样策略 | ⬜ | B2 | |
| TS-21 | 导出产物管理：下载、删除、重命名、复现参数、体积/耗时 | ⬜ | B2 | |
| TS-22 | 导出环境自检：onnx/onnxruntime/OV/TRT/toolkit 版本矩阵 | ⬜ | B2 | 参考锁定 ORT 1.30 / OV 2024.6 / TRT 10.16 |
| TS-23 | `model_info.json`：类别、输入尺寸、归一化（mean/std）、输出布局、预处理（letterbox/uint8 RGB NHWC） | ⬜ | B2 | 与 CORE-08 合并实现 |
| TS-24 | D-FINE 训练后端（端到端、无 NMS、Apache-2.0 可商用） | ⬜ | B3 | `TrainerBackend` 第二个实现 |
| TS-25 | D-FINE 动态 → 静态 ONNX → OpenVINO / TensorRT | ⬜ | B3 | |
| TS-26 | D-FINE 推理脚本 / benchmark / 可视化 | ⬜ | B3 | |
| TS-27 | YOLO 数据集 → COCO 转换 | ⬜ | B2 | 跨框架训练必备 |
| TS-28 | 转换 CLI + 文档（x86 与 arm 依赖清单、Dockerfile） | ⬜ | B4 | |

---

## 4. AU — 音频线（对标 AudioNet）

| ID | 功能 | 现状 | 批次 | 落点 / 说明 |
|---|---|---|---|---|
| AU-01 | 音频上传与格式归一（wav/mp3/m4a/flac → 16k mono） | ⬜ | B3 | ffmpeg 统一入口 |
| AU-02 | 音频切片：固定窗口 / 静音切分 / 按标注区间 | ⬜ | B3 | |
| AU-03 | 波形 + 梅尔频谱可视化（可框选区间） | ⬜ | B3 | 前端 wavesurfer + 后端频谱图 |
| AU-04 | 片段级分类标注（类别 / 起止 / 置信度） | ⬜ | B3 | 新 `audio_clips` 表 |
| AU-05 | AudioNet 训练：mel + CNN，epochs/lr/batch/采样率可配 | ⬜ | B3 | 参考实现是打鼾二分类，我们做成通用 N 类 |
| AU-06 | 推理：Top-K + 时间轴逐段打分 | ⬜ | B3 | |
| AU-07 | 评估：准确率、混淆矩阵、每类 P/R/F1 | ⬜ | B3 | |
| AU-08 | ONNX 导出 | ⬜ | B3 | |
| AU-09 | OpenVINO 导出 + 推理（torchaudio / rosa 两条前处理对齐） | ⬜ | B3 | 参考踩过前处理不一致的坑 |
| AU-10 | 批量推理（目录 / 列表 / 视频音轨） | ⬜ | B3 | 与 VN 共用音轨抽取 |
| AU-11 | 实时音频流（麦克风 / RTSP 音轨）分段告警 | ⬜ | B3 | 可选，放最后 |

---

## 5. VN — 视频理解线（对标 VideoNet）

| ID | 功能 | 现状 | 批次 | 落点 / 说明 |
|---|---|---|---|---|
| VN-01 | 视频上传 / 转码 / 缩略图 / 时长探测 | ✅ | — | 现有视频模块可复用 |
| VN-02 | 视频分类标注：整段标签 + 区间标签 | ⬜ | B3 | 与 YL-35 的时间轴共用 |
| VN-03 | 采样策略：uniform / random_segment / dense + 帧数 | ⬜ | B3 | 参考项目核心差异点 |
| VN-04 | VideoNet 训练（时序模型） | ⬜ | B3 | |
| VN-05 | 推理：Top-5 + 时间轴概率曲线 | ⬜ | B3 | |
| VN-06 | ONNX 导出 | ⬜ | B3 | |
| VN-07 | OpenVINO / TensorRT 导出 | ⬜ | B3 | 复用 TS-16/17 |
| VN-08 | UCF50 / UCF101 数据集转换 | ⬜ | B3 | |
| VN-09 | 时序动作检测（区间级，非整段分类） | ⬜ | B3 | 进阶，可后置 |
| VN-10 | 结果导出 CSV / JSON（区间 + 置信度） | ⬜ | B3 | |

---

## 6. FC — 人脸线（对标 XcFaceNet）

| ID | 功能 | 现状 | 批次 | 落点 / 说明 |
|---|---|---|---|---|
| FC-01 | 人脸检测 + 关键点对齐（5 点，160×160） | ⬜ | B3 | 可先用 SCRFD/RetinaFace |
| FC-02 | 人脸库：人员 / 身份 / 照片集 / 来源追踪 | ⬜ | B3 | 新 `persons` + `face_samples` |
| FC-03 | 质量过滤：模糊、遮挡、尺寸、姿态、亮度 | ⬜ | B3 | 直接决定特征质量 |
| FC-04 | 训练：ArcFace / CosFace / CE，可配 backbone | ⬜ | B3 | |
| FC-05 | LFW 验证 + ROC / EER / TAR@FAR | ⬜ | B3 | 参考项目用 LFW 评测 |
| FC-06 | 1:1 比对（两张图/两个人员） | ⬜ | B3 | |
| FC-07 | 1:N 检索（向量库：pgvector 或 FAISS） | ⬜ | B3 | |
| FC-08 | 特征向量导出 / 入库 / 重建索引 | ⬜ | B3 | |
| FC-09 | ONNX / OpenVINO / TensorRT 导出 | ⬜ | B3 | 复用导出器 |
| FC-10 | 人脸聚类（无监督分组，辅助建库与标注） | ⬜ | B3 | 我们额外加的价值点 |

---

## 7. OC — OCR / 车牌线（对标 PaddleOCR_Plate）

| ID | 功能 | 现状 | 批次 | 落点 / 说明 |
|---|---|---|---|---|
| OC-01 | 通用文字检测（DB / PP-OCRv4 det） | ⬜ | B3 | 走 pip 依赖，不 vendor 整个 PaddleOCR 源码 |
| OC-02 | 通用文字识别（SVTR_LCNet / PP-OCRv4 rec） | ⬜ | B3 | |
| OC-03 | 车牌专用检测 + 识别（单层/双层/多牌） | ⬜ | B3 | |
| OC-04 | 数据构建：CCPD2019 / CCPD2020 绿牌 / CRPD_double / CRPD_multi → det/rec 格式 | ⬜ | B3 | 参考项目的顶点统一（左上/右上/右下/左下）很关键 |
| OC-05 | 透视矫正裁剪（四点 → 矩形） | ⬜ | B3 | det 与 rec 严格共用同一套顶点 |
| OC-06 | 训练：检测蒸馏（Teacher/Student）+ 识别，串行调度 | ⬜ | B3 | 显存占用高，必须串行 |
| OC-07 | 端到端评测：图片级 / 车牌级检出率、识别准确率、norm_edit_distance | ⬜ | B3 | |
| OC-08 | 后处理规则：车牌格式校验、易混字符纠错、去重 | ⬜ | B3 | 参考项目明确"未做"，我们补上就是优势 |
| OC-09 | Paddle → ONNX → OpenVINO / TensorRT + CPU 推理 | ⬜ | B3 | 复用 TS-16/17 |
| OC-10 | OCR 标注编辑器：四点框 + 文本 + 旋转框 | ⬜ | B3 | 与 YL-04 多边形共用交互层 |
| OC-11 | 结果导出 JSON / CSV / TXT（含四点坐标与置信度） | ⬜ | B3 | |
| OC-12 | 版面分析 / 表格识别（PP-Structure） | ⬜ | B4 | 参考项目未使用，最后再看 |

---

## 8. UI — 前端交互吸收清单

> 只吸收交互与信息架构，不吸收它们的模板/样式实现。

| ID | 交互点 | 现状 | 批次 | 说明 |
|---|---|---|---|---|
| UI-01 | 三栏工作台：资源列表 / 画布 / 属性与标注列表，可折叠可拖宽 | 🔧 | B1 | 现在功能区贴合，但标注时要在列表与画布间来回 |
| UI-02 | 缩略图条 + 标注数徽标 + 状态点（未标/已标/审核中） | ⬜ | B1 | 连续标图提效最明显的一项 |
| UI-03 | 拖拽 / 粘贴 / 目录批量上传 | 🟡 | B1 | 有拖拽上传，缺粘贴与目录 |
| UI-04 | 全局任务浮窗：跨页面显示进度、耗时、取消、完成后跳转 | ⬜ | B0 | 依赖 CORE-01；训练/导出/抽帧/批量标注共用 |
| UI-05 | 批量操作工具条：选中 N 项后才浮出（改类/删除/审核/导出） | ⬜ | B1 | 现在批量入口分散在页面里 |
| UI-06 | 快捷键帮助浮层（`?`），按上下文显示可用键 | ⬜ | B1 | 与 YL-22/24 配套 |
| UI-07 | 统一 Toast / 全局遮罩 / 骨架屏 | ✅ | — | 已有，保留 |
| UI-08 | 空状态引导：说清"下一步该做什么" | 🟡 | B1 | 新用户第一次进来容易懵 |
| UI-09 | 错误边界 + 局部重试（不整页白屏） | 🟡 | B1 | 有 ErrorBoundary，缺局部重试 |
| UI-10 | SSE / 长任务断线提示 + 自动重连 + 补拉状态 | 🟡 | B1 | 模型 SSE 已做，任务 SSE 要统一 |
| UI-11 | 训练日志实时滚动 + 关键字高亮 + 日志下载 | 🟡 | B2 | 现在能看到输出，阅读体验一般 |
| UI-12 | 训练曲线面板：loss / mAP / P / R / lr，可叠加多次实验 | ⬜ | B2 | |
| UI-13 | 训练参数预设（快速 / 标准 / 高质量）+ 高级参数折叠 | ⬜ | B2 | 降低新用户门槛 |
| UI-14 | 数据集创建向导：建类别 → 上传 → 切分 → 体检 → 完成 | ⬜ | B1 | 把 YL-14/27/30 串成一条流程 |
| UI-15 | 模型测试台：上传图/视频 → 预测 → 框或 Top-5 可视化 | 🟡 | B2 | 验证页已有类似能力，需统一成"任意模型可测" |
| UI-16 | 模型 / 产物列表：大小、时间、来源、指标、下载、删除 | ⬜ | B2 | 与 CORE-02 配套 |
| UI-17 | 系统信息面板：GPU / 显存 / 磁盘 / CUDA / 依赖版本 | 🟡 | B2 | 有设备选择，缺完整自检信息 |
| UI-18 | 类别图例 + 颜色选择器 + 全局色板一致性 | ⬜ | B1 | 现在颜色是哈希生成的 |
| UI-19 | 标注统计面板：每类数量、框尺寸分布、密度热力 | ⬜ | B1 | 判断数据集是否偏科 |
| UI-20 | 暗色主题 | ✅ | — | 已有 |
| UI-21 | 窄屏 / 平板降级：工具栏收纳、画布手势缩放 | ⬜ | B3 | 现场标注常用平板 |
| UI-22 | 新功能三语覆盖（zh / en / ja） | 🟡 | 持续 | 每批交付前补齐 |

---

## 9. TOOL — 独立工具台（不依赖项目，可上传外部文件）

> 定位：`/tools` 一级入口，不挂在项目下。输入可以是"平台产物"或"用户上传"，输出统一进 `artifacts`，可下载、可被其他功能复用。
> 这是这次新增的重点：模型转换、数据集转换这类能力，用户手里的模型/数据往往不是在本平台产生的。

| ID | 工具 | 说明 | 批次 |
|---|---|---|---|
| TL-01 | 工具台框架 | 工具清单、参数表单、任务提交、产物列表、历史记录；全部走 `jobs`，可后台跑、可取消 | B0 |
| TL-02 | 模型转换器（上传任意模型） | `.pt/.pth/.onnx/.pdmodel/.pdiparams` 直传 → 选目标格式 → 转换 → 下载；支持 2GB 级文件与断点上传 | B1 |
| TL-03 | ONNX 检查 / 优化 | 输入输出 shape、opset、算子统计、动态轴固定、`onnxslim` 简化、合法性校验 | B1 |
| TL-04 | ONNX → OpenVINO / TensorRT / RKNN | 复用 TS-16/17/18/19；外部 ONNX 同样可转，int8 校准可选 | B2 |
| TL-05 | 校准集生成器 | 传 zip 图片或选数据集 → 抽样 100–200 张 → `dataset.txt`（绝对路径）+ 抽样报告 | B2 |
| TL-06 | 模型基准测试 | 同一批输入跑 ORT / OV / TRT / torch，出延迟、吞吐、显存、首帧耗时对比 | B2 |
| TL-07 | `model_info.json` 生成器 | 外部模型手填/自动推断：类别表、输入尺寸、mean/std、输出布局、letterbox 方式 | B2 |
| TL-08 | 数据集格式转换器 | LabelMe / COCO / VOC / YOLO / YOLO-seg / CreateML 互转，不建项目也能用 | B1 |
| TL-09 | 数据集切分器 | train/val/test、比例、随机种子、按类别分层，输出 zip + 清单 | B1 |
| TL-10 | 数据集体检 | 重复图（pHash）、坏图、空标签、越界框、类别不连续、分布报告 | B1 |
| TL-11 | 视频抽帧工具 | 上传视频或填 RTSP → scene/motion/interval → 预览 → 打包下载（不建项目） | B2 |
| TL-12 | 图片批处理 | 缩放、裁剪、转码、重命名、去重、EXIF 清理 | B2 |
| TL-13 | 批量推理 | 选模型（平台或上传）+ 图片目录 → 结果 JSON / 可视化 zip / 统计 | B2 |
| TL-14 | 模型对比 | 两个模型跑同一批图，出 IoU 一致率、漏检/多检、逐图 diff | B3 |
| TL-15 | 环境自检 | onnxruntime / openvino / tensorrt / rknn-toolkit2 / CUDA 版本与可用性诊断 | B2 |
| TL-16 | 训练配置生成器 | 表单 → ultralytics/D-FINE yaml + 可复制命令，供离线训练 | B2 |
| TL-17 | 增强预览 | 选一张图看 mosaic/mixup/HSV/翻转后的实际效果 | B3 |
| TL-18 | 工具产物复用 | 转换后的模型可一键"导入为平台模型"，数据集可"导入为项目数据集" | B2 |

---

## 10. 已有但不如参考实现 —— 必须对标升级（单独盯这一张表）

| 优先级 | 我们的功能 | 现在的问题 | 参考做法 | 对应条目 |
|---|---|---|---|---|
| P0 | 标注画布 | 只能拖拽画新框，不能选/移/缩放/改 | ytlabel 有完整选择-拖动-把手-双击编辑 | YL-02/03/06/07 |
| P0 | 导出 | 整包同步导出，无切分、无校验、大项目超时 | ytlabel 有 train/val/test + data.yaml + 导出前校验 | YL-27/28/30/32 |
| P0 | 类别体系 | 类别从框里推导，不能改名/合并/迁移 | ytlabel 有类别颜色与重命名 | YL-14 |
| P1 | ONNX 导出 | 无 NMS、无静态 shape、无 simplify | ytstudio 支持 `nms=True`、固定 batch、opset19 | TS-15 |
| P1 | 训练 | 不能断点续训，OOM 直接失败 | ytstudio `save_period=5`、`batch=-1` | TS-04/05 |
| P1 | 批量标注 | 只有前端进度条，刷新即丢，不能续跑 | ytlabel 有任务 ID / 当前帧 / 耗时 / 可停止 | CORE-01、YL-32 |
| P1 | 视频 | 抽帧与检测断开，无整段自动标注 | ytlabel 有 RTSP 与批量标注闭环 | YL-35/36 |
| P2 | 导出物 | 前端拼下载 URL，无登记、无复现参数 | ytstudio 有 model_info.json 与产物目录 | CORE-02/08、TS-21/23 |
| P2 | 模型转换 | 只有 ONNX，没有 OV/TRT/RKNN | ytstudio 四件套 + 板端两步法 | TS-16/17/18/19 |
| P2 | 训练可视化 | 只有数字指标，无曲线 | ytstudio 有训练曲线与自动选优 | TS-07/10 |
| P2 | 列表 | 无"点击定位到画布"、无按类分组 | ytlabel 标注列表可定位 | YL-11/12 |

---

## 11. 明确不集成（避免把人家的问题一起搬进来）

| 项 | 原因 |
|---|---|
| Flask + 原生 JS 前端 | 我们是 React + TS + FastAPI，重写成本低、维护性更好 |
| 用文件系统当数据源 | 我们已有 PostgreSQL/SQLite + 项目/审核/权限模型；文件只做存储层 |
| PyInstaller 单文件打包 | 改为 Docker 镜像 + 离线依赖包，服务器场景更合适 |
| 多仓库脚本式工程 | 统一进 `TrainerBackend` / `Exporter` 插件，一个平台一个入口 |
| `old/` 里的 RK 魔改方案 | 已被官方 ultralytics RKNN 导出取代 |
| 参考项目的免费数据集本体 | 只在文档放链接，不进仓库 |
| vendor 整个 PaddleOCR 源码 | 用 pip 依赖 + 自己的训练/导出封装 |
| 批量训练 shell 脚本 | 已有训练队列，改成队列参数化 |
| 通用文件管理器 | 只做"产物/数据集"只读浏览，不做任意路径读写 |
| 人家的 i18n / 配置分离 / 批量删除性能优化 | 我们已经更好，无需回退 |

---

## 12. 批次与验收

### B0 地基（8–10 人日）
- CORE-01/02/03/04/06、UI-04、TL-01
- 验收：新建一个"假任务"能跑通 创建 → 进度 SSE → 全局浮窗 → 产物登记 → 下载；YOLO 训练改走 `TrainerBackend` 且行为不变；`pytest` 全绿。

### B1 标注与导出闭环（14–17 人日）
- YL-02~09、YL-11~15、YL-18~32（画布交互、类别、快捷键、LabelMe、导出切分/校验/异步）、YL-38
- UI-01/02/03/05/06/08/09/10/14/18/19
- TL-02/03/08/09/10
- 验收：4K 图能缩放平移、框能选中拖动缩放、手工多边形能存能导出 seg；LabelMe 往返无损；1000 张导出带 train/val/test + data.yaml + report.json，全程可取消；外部 `.pt/.onnx` 能直接进工具台转换并下载。

### B2 训练与转换（18–22 人日）
- TS-04~10、TS-15~23、TS-27、YL-35/37/39
- UI-11/12/13/15/16/17
- TL-04/05/06/07/11/12/13/15/16/18
- 验收：训练中断后能续；一次导出同时产出 onnx(nms) / openvino / tensorrt / rknn-ready onnx + int8 校准集 + model_info.json；导出任务可取消、产物可管理；外部模型同样能走完整转换链。

### B3 四条新模态线（35–45 人日）
- AU 全部、VN 全部、FC 全部、OC 全部、TS-24~26、YL-36、UI-21、TL-14/17
- 建议顺序：AU（最简单，验证插件体系）→ VN（复用视频模块）→ FC（新增向量检索）→ OCR（依赖最重）
- 验收：每条线都能"上传 → 标注 → 训练 → 评估 → 导出 → 平台内推理"闭环，且共用 jobs / artifacts / 模型库。

### B4 交付硬化（8–10 人日）
- TS-28、OC-12、CORE-07 收尾、Docker 离线包、版本矩阵、文档与示例数据
- 验收：断网机器上 `docker load` + `compose up` 可用；四条线的模型都能在 CPU 上跑通推理。

---

## 13. 风险

| 风险 | 影响 | 对策 |
|---|---|---|
| 四条线依赖冲突（Paddle / RKNN / TRT / torch 版本） | 装不上、互相打架 | 全部走可选依赖组 + 独立 worker 进程/容器；基础镜像不装重依赖 |
| 标注画布重做回归 | 现有标注流程被破坏 | 新交互层开关灰度，旧 `view/draw` 保留一个版本 |
| 导出同步改异步 | 前端调用全变 | 先加新异步接口，旧接口保留并内部转 job |
| RKNN/TRT 无法在开发机验证 | 交付即翻车 | 只承诺"生成合规产物 + 校验脚本"，真机验证单独排期 |
| 范围过大 | 永远发不出去 | 严格按批次交付，每批可独立上线；B3 四条线可分开发版 |

---

## 14. 建议的下一步

1. 先确认这份清单的取舍（哪几条不做/后置）。
2. 从 **B0** 开工：`jobs` + `artifacts` + `TrainerBackend`/`Exporter` 三个接口 + 工具台骨架，后面所有功能都挂上去。
3. 工具台和画布交互可以并行：一条后端（任务/产物/转换），一条前端（选择-拖动-缩放/快捷键/缩略图条）。

---

## 15. 实施进度（2026-11-25）

### 已完成

| 批次 | 条目 | 交付物 |
|---|---|---|
| B0 | CORE-01 任务中心 | `jobs`/`artifacts` 表与迁移；`services/jobs.py`（线程执行、进度、取消、SSE 广播、重启清扫）；`GET /jobs`、`GET /jobs/events`、取消接口 |
| B0 | CORE-02 产物登记 | `services/artifacts.py`；上传、下载、删除、按 job/kind 查询；`/tools/upload`、`/artifacts` |
| B0 | CORE-04 导出器接口 | `services/exporters/`：base/registry + ONNX / OpenVINO / TensorRT / RKNN 适配，可选依赖缺失时给明确错误 |
| B0 | 工具台框架 | 9 个工具：`model_convert`、`onnx_inspect`、`onnx_optimize`、`model_info`、`dataset_audit`、`dataset_convert`、`dataset_split`、`labelme_import`、`video_extract`；schema 驱动表单 |
| B1 | YL-02/03/05/07/08/09 | 画布选中、拖动、八向缩放、十字准线/坐标、滚轮缩放、空格平移、适应窗口/1:1、原图对比、快捷键帮助 |
| B1 | YL-22/23/24 | 快捷键系统（Ctrl+S、Del、方向键微调、1–9 选类、PgUp/PgDn、`?`），输入框豁免 |
| B1 | YL-25 LabelMe | 矩形 + 多边形解析，接入 `IMPORT_FORMATS`；导入接口支持 `format=labelme` |
| B1 | YL-26/27/28/30/31 | 数据集互转（6 种格式）、train/val/test 分层切分、data.yaml、导出前校验、report.json |
| B1 | UI-04 任务浮窗 | 右下角全局 JobDock：SSE 实时进度、取消、完成后 30 秒保留、产物下载 |
| B2 | TS-04/05/06/07 | 断点续训（resume/savePeriod/resumeJobId）、batch=-1、OOM 自动减半重试、增强参数校验、逐 epoch metricsHistory |
| B2 | TS-15~19 | ONNX 选项（nms/opset/simplify/dynamic/静态 batch）、OpenVINO、TensorRT、RKNN 适配包（含板端脚本与说明） |
| B2 | TS-23 | `model_info.json` 生成 |
| B2 | YL-35/37 | 视频整段自动标注 job（抽帧 → 检测 → 落库 → 时间轴）、失败帧统计、可取消 |
| B2 | YL-36（子集） | RTSP/RTMP/HTTP(S) 探测与定时抓帧（最多 300 帧），协议白名单 + 超时 |
| B2 | TL-11 | `video_extract` 工具：interval/scene/motion、SSIM 去重、frames.zip + report + 预览图 |
| B2 | 训练接入统一任务 | 训练创建/重训自动写 `jobs` 行，训练进度同步到 JobDock |
| 稳定性 | 调用链重试强化（参考 `qwen3-vl-annotation`） | VLM：顶层 JSON 数组 / ```json / `<json>` / 散文切片四级解析，解析失败自动换严格提示词重试一次；OpenAI-compatible、Jev TypeSafe/OpenRouter、ModelScope Locate 均对 429/5xx/超时做指数退避重试（`*_MAX_RETRIES`，默认 2 次）；VLM 结果带 `attempts` / `empty_reason` |
| 稳定性 | 空图 / 无目标闭环 | `Detection.is_empty` + `empty_reason`；`POST /detections/{id}/empty` 标记无目标（清框、review=accepted）；`GET /detections?empty=true|false` 过滤；历史列表空图徽标/筛选；0 框结果页「重试 / 标记无目标 / 删除此图」 |
| 稳定性 | 失败重试与批量删除 | `POST /detections/delete-bulk`；批量标注单张失败不再中断整批，失败项单独收集并可一键重试；`POST /jobs/{id}/retry` 通用任务重试（含视频自动标注/工具任务），JobDock 增加重试按钮 |
| 稳定性 | 导出排除空图 | `export-batch` / `export-all` 支持 `excludeEmpty`；默认仍允许空图作为 YOLO 负样本 |
| B1 | 画布手工多边形 | `DetectionCanvas` 新增 `polygon` 模式：实时预览、顶点单击、首点/双击/Enter 闭合、Backspace 撤销、Esc 取消、拖动顶点、Alt+点击删顶点；`POST /detections/{id}/boxes` 接受 `maskPolygon` 并由多边形反推 bbox（<3 点返回 400），移动/缩放时 mask 同步变换 |
| B1 | 双击改类别 | 画布双击命中框打开 `CategoryChangeDialog`；`PUT /detections/{id}/boxes/{boxId}` 改为部分更新（只传 `className` 时保留坐标与 mask） |
| B1 | 批量缩略图条 | `DetectionResult` 新增批量缩略图条：逐张缩略图、文件名、框数/空图徽标、当前选中环、`第 N / M 张`；批量进行中才显示旧的进度条，避免重复 |
| B1 | 类别重命名 / 合并 | `POST /projects/{id}/categories/rename`、`/categories/merge` 同事务更新项目类别、检测类别与所有框的 `class_name`；`CategoryManagerDialog` 显示每类框数、支持重命名与多选合并 |
| B2 | 工具台补齐 4 个推理工具 | `int8_calibration`（类别均衡抽样 + letterbox 校准集 + dataset.txt + 报告）、`model_benchmark`（首帧/warmup/均值/p50/p95/FPS/provider）、`model_compare`（两模型同图对比：匹配数、IoU 一致率、类别不一致、逐图 CSV）、`env_check`（Python/PyTorch/CUDA/ORT/OV/TRT/RKNN/ffmpeg/磁盘/数据库/产物目录，可深度探测） |
| B2 | RKNN 实机验证工具 | `rknn_validate`：探测 rknn-toolkit2 / lite2 版本与平台参数、有 lite2 时做加载+推理 smoke test、无实机时产出可复制到板端的 `validate_rknn.py` + README + `rknn_validation.json` |
| B2 | D-FINE 训练后端（插件式） | 新增 `services/trainers/`：`TrainerBackend` 契约 + 注册表 + `dfine_trainer`；导出 COCO 数据集、`dfine_config.yml`、`train.sh` / `export_onnx.sh` / `export_static_onnx.py`，打包 `dfine_bundle.zip`；依赖缺失只产出交付包不崩溃；`DFINE_TRAIN_COMMAND` / `DFINE_EXPORT_COMMAND` 可托管训练与静态 ONNX 导出 |
| B2 | 图像分类训练 | `task_type=classify`：按检测分组切分后把 bbox 裁成 `<split>/<类别>/*.jpg`（空图整图归类，避免同图跨集泄漏）、中文类别目录安全化、`*-cls.pt` 权重解析与清晰缺权重提示、top1/top5 指标与逐 epoch 曲线、ONNX 导出 + `model_info.json`；前端启用 Classify 并隐藏无关参数 |
| B2 | 训练框架切换 | `GET /train/frameworks`、`TrainRequest.framework`（ultralytics / dfine）、`/variants` 每系列带 `tasks`；D-FINE + classify / resume 返回 400；训练面板新增框架选择与 D-FINE 规格（dfine_n…x），任务类型在 D-FINE 下锁定 detect，按钮文案区分 YOLO / D-FINE |
| 代码审查 | 测试与环境清理 | 修复 `tests/test_jev_service.py` 依赖本机 provider 配置/真实 DB 的不稳定用例（固定 Jev + 本地 Locate 配置），7 个历史失败全部转绿；`ruff format app/` 清掉 5 个历史未格式化文件与 3 个 `projects.py` E501，`ruff check app/` 与 `ruff format --check app/` 均零问题 |

### 验证结果

- 后端：`pytest tests/ -q` → **256 passed, 9 skipped**（含新增多边形/类别、推理工具、训练框架用例）。
- 后端 lint：`ruff check app/` 与 `ruff format --check app/` 均为零问题（历史遗留已顺带清理）。
- 前端：`tsc --noEmit`、`eslint src`、`vitest run`（30 文件 / 43 用例）、`pnpm run build` 全部通过。
- API 验收：上传 ONNX → `onnx_inspect` → `model_convert` → 下载；LabelMe zip → 体检/转换/切分；视频 → `video_extract`；`jobs/events` SSE；取消任务；训练增强参数 400 校验；空图标记 → 批量删除；假 OpenAI 端点验证重试与严格提示词二次解析；类别 rename/merge；多边形新增 → 仅改类别仍保留 mask → 删除；`env_check` / `rknn_validate` 真实任务与产物下载；`/train/frameworks`、D-FINE 非法组合 400。以上均实测通过。
- UI 验收：`/tools` 14 个工具卡片（模型 4 / 数据集 4 / 媒体 1 / 推理 4 / 部署 1）+ 最近产物；Jev / VLM / Locate / SAM3 切换时提示词面板标题与说明随通道变化，`{categories}` 有替换示例；画布多边形模式实际绘制 → 结果表出现 `3 pts` mask；双击已标注框弹出“修改类别”；类别管理对话框显示每类框数并可重命名/合并；训练面板可切换 Ultralytics / D-FINE、Classify 已启用、D-FINE 下任务类型锁定。

### 尚未完成 / 已知限制

- B3 四条模态线：AU 音频、VN 视频分类、FC 人脸、OC OCR/车牌（需要新增依赖、数据模型与训练后端，按整线推进）。
- 画布剩余项：框复制/粘贴、框锁定、批量图片处理工具。
- 训练限制：D-FINE 仅交付配置/脚本或依赖外部 `DFINE_TRAIN_COMMAND`，暂不支持 resume；分类模型未接入验证页（该页是 YOLO 检测输出）；RKNN 无板端实机，仅做环境探测 + 生成验证脚本。
