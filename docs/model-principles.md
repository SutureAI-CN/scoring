# SutureAI 缝合训练动作事件分析系统 —— 技术原理与架构实现文档

本文档阐述本服务面向外科缝合训练视频的**基础动作事件抽取、时序归一化与异步评分服务架构**的设计原理与工程实现细节，并说明如何向下一代基于拼图的阶段分割（VLM Phase Segmentation）及校准评分模型平滑演进。

---

## 一、 系统架构总览

传统视频动作识别方案（如 3D-CNN、I3D、SlowFast）高度依赖预设分类头，在处理“第几次穿针尝试”“穿针未成功退回”“拿错器械”等包含复杂时序逻辑与细粒度语义的外科动作时泛化能力受限。

本服务采用**可插拔引擎（Pluggable `ScoringEngine`）+ 异步任务状态机**架构，当前内置的 `vlm_events` 引擎以视觉语言大模型（VLM）驱动事件抽取，经由结构化映射输出符合平台 `video-scoring-api.md`（`schemaVersion: 1`）契约的标准结果：

```text
原始缝合视频 (MP4 / WebM / MOV / MKV)
           │
           ▼
[API 层: src/suture_scoring/api/v1.py]
  POST /v1/jobs (鉴权、幂等 jobId、安全 UUID 落盘、大小与格式校验)
           │
           ▼
[持久任务队列: store.py (SQLite WAL) + worker.py (ThreadPoolExecutor)]
  状态流转: queued -> running -> succeeded | failed | cancelled
           │
           ▼
[引擎 1: engines/vlm_events.py]
  1. verify          : FFprobe 校验时长/视频流 + FFmpeg 按配置帧率直接抽帧 (默认 1 FPS)
  2. segment_steps   : 滑动时间窗 + prompts/vlm_events_zh.txt + OpenAI 兼容 VLM 推理 + 跨窗去重
  3. score_dimensions: 事件归一化为 v1 规范码 + 透明的 v0 事件启发式初步维度分
           │
           ▼
输出: ScoringResultV1 (schemaVersion=1, dimensions, events, notes, model, processingMs)
```

---

## 二、 核心工作原理

### 1. 采样率设计（可配置 FPS，消除冗余抽帧）
* 早期原型曾固定按 `5 FPS` 抽取全部帧后，在每个 10 秒窗口里又降采样回 10 帧（实际仅使用 `1 FPS`），造成 5× 的无谓解码与磁盘写入开销。
* 当前实现通过 `VLM_EXTRACTION_FPS`（默认 `1.0`，同时对齐阶段分割验收文档的 `1 FPS` 基线）由 FFmpeg 直接按目标帧率抽取关键帧；在研究需要更高瞬态分辨率时，可通过环境变量或任务 `options.fps` 灵活调高。

### 2. 时序滑动窗口与多帧上下文
1. **窗口切分**：沿解码得到的实际视频时长切分为固定时长的时间窗（`VLM_WINDOW_SECONDS`，默认 10.0 秒）。
2. **帧数上限控制**：每个窗口内最多选取 `VLM_FRAMES_PER_WINDOW`（默认 10 帧）按时间戳递增送入多模态模型，使模型可感知器械运动方向与动作因果。
3. **诚实失败语义**：
   * 若模型正常返回空数组 `[]`，代表该窗口无显著动作事件，**绝不编造**“操作推进”类假事件。
   * 若单个窗口因网络超时、限流或格式异常失败，记入失败窗口统计，在最终 `notes` 中明确告知缺失区间并按比例降低 `confidence`。
   * 若全部窗口均失败或后端配置缺失，任务显式转入 `failed` 并返回结构化 `error`（含面向用户的 `userMessage` 与 `retryable` 标记）。

### 3. 解耦的 Prompt 模板与事件归一化
* Prompt 模板存放在仓库独立的 [`prompts/vlm_events_zh.txt`](../prompts/vlm_events_zh.txt)，与 Python 代码解耦，便于版本管理与离线评估迭代。
* VLM 返回的中文事件通过 `map_raw_event_to_v1()` 统一映射为平台 `schemaVersion: 1` 规范事件：
  * 规范化 `code`（如 `wrong_tool`、`tool_corrected`、`threading_attempt`、`threading_failed`、`threading_success`、`insertion_retry`、`needle_drop`、`knot_start`、`knot_throw_1..n`、`segment_complete`、`recording_interrupted`）；
  * 保留英文 `label`/`detail`（兼容平台默认展示）并附带 `labelZh`/`detailZh`（平台中文报告优先使用）；
  * 对 `warning`/`error` 保守判定并标注正向扣分 `impact`，便于平台解释扣分来源与支持学生申诉。

### 4. 初步维度评分说明（v0 Heuristic）与演进路线
* 当前 `vlm_events` 引擎的维度分和总分由已检出事件按确定性规则推导，并在每个结果的 `notes` 中显式声明属于 **preliminary v0 event-derived heuristics**，置信度保持保守区间。
* 后续新增引擎（例如按 `vlm-phase-acceptance.md` 实现的 1 FPS + 4×4 拼图阶段分割引擎 `vlm_phase_montage`，或基于器械跟踪与 OSATS 标注训练的校准评分模型）只需继承 `ScoringEngine` 并在 `engines/registry.py` 注册，通过 `SCORING_ENGINE` 切换即可，无需改动上层 API 与平台接入代码。

---

## 三、 系统模块实现清单

| 模块路径 | 职责定位 | 核心逻辑与技术 |
|---|---|---|
| `src/suture_scoring/config.py` | 配置管理 | 全环境变量驱动（支持 `.env`），无硬编码本机路径/密钥/上游地址 |
| `src/suture_scoring/schemas.py` | 契约模型 | 严格 Pydantic v2 Schema（`ScoringResultV1`、`JobStatusResponse`、`CapabilitiesResponse`、`ErrorResponse`） |
| `src/suture_scoring/store.py` | 持久化任务状态 | 线程安全 SQLite（WAL 模式），支持幂等 `jobId`、单调进度、阶段防倒退与重启恢复 |
| `src/suture_scoring/media.py` | 媒体处理 | 安全 UUID 落盘（防路径穿越）、流式大小/SHA-256 校验、FFprobe 时长检测、FFmpeg 按配置 FPS 抽帧 |
| `src/suture_scoring/engines/base.py` | 引擎抽象层 | `ScoringEngine` 抽象基类、`ScoringError`、`PhaseSegment` 预留结构 |
| `src/suture_scoring/engines/vlm_events.py` | VLM 事件引擎 | 滑动窗口 VLM 推理、诚实失败处理、v1 事件映射与初步维度评分 |
| `src/suture_scoring/engines/registry.py` | 引擎注册表 | 支持多评分引擎按名称注册与热切换 |
| `src/suture_scoring/worker.py` | 后台调度器 | `ThreadPoolExecutor` 并发执行、取消检测与 `finally` 临时帧自动清理 |
| `src/suture_scoring/api/v1.py` | v1 正式接口 | `/v1/health`、`/v1/capabilities`、`/v1/jobs`（POST/GET/DELETE）与可选 Bearer 鉴权 |
| `src/suture_scoring/api/debug.py` | 本地调试适配层 | 仅在 `SCORING_ENABLE_DEBUG_UI=true` 时挂载 `/debug`、`/uploads` 与旧版演示接口 |
| `prompts/vlm_events_zh.txt` | 提示词模板 | 与代码解耦的中文外科事件抽取 Prompt |
| `static/index.html` | 调试前端 | 可选本地可视化回放页（默认关闭） |
