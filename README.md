# Hook-status agent

把 Chen Guanyu（HKU DASE7099, 2026）的 **CS-YOLO 安全带挂钩状态检测** 做成可调用的工地安全 agent。

CS-YOLO 只负责三类检测：`Belt_Hooked` / `Belt_UnHooked` / `UnBelt_UnHooked`。**Qwen3-VL** 只根据检测 JSON 写简报，不得改写类别、分数或框。策略层按论文图 3.7 决策树 + 高度区 + 多帧驻留后告警。

## 演示

完整走测录像（pytest、三类样例、Inspector、视频驻留）：

[`demo/hookguard_walkthrough.mp4`](demo/hookguard_walkthrough.mp4)

```bash
PYTHONPATH=src python -m hook_status_agent record-demo   # 需要本机已 `serve`
```

录制当日结果：36 tests passed；未佩戴 / 未挂钩 → ALERT；已挂钩 → SAFE；45 帧驻留 ALERT 且影子模式不派单。

## 结构

```
configs/          类别、策略、CS-YOLO yaml、训练超参（论文 640 / AdamW 0.01 / 100 epoch）
data/protocol/    标注规范 + Fig 3.7 决策树
perception/       C3k2MS + SWC + CBAM，detect_hook_status，QC（pHash / 模糊 / 分辨率）
runtime/          HookEvent、IoU 跟踪、N 帧确认
policy/           风险矩阵、高度区多边形
agent/            工具、pipeline、copilot
loop/             难例队列 hard_cases.jsonl
```

## 立刻可跑（不需要权重）

```bash
cd /root/autodl-tmp/hook-status-agent
pip install -e .
PYTHONPATH=src python -m hook_status_agent demo
PYTHONPATH=src python -m hook_status_agent agent "安全带穿了但没挂在锚点上"
PYTHONPATH=src pytest -q
```

`demo` 模拟立面高度区内一名 `Belt_UnHooked` 工人，连续多帧后发出 `notify_supervisor`。

## 数据集（dataset.zip）

完整 840 张标注集体积较大，**不放进本仓库**。克隆后把 `dataset.zip` 解到 `data/raw/dataset/`。仓库里带了三张演示静图 `demo/samples/` 和短视频 `data/raw/clips/unhooked_dwell.mp4`。

YOLO 类别 ID（按文件名 `wpd`/`wzqpd`/`zqpd` 核对，**不是**论文正文的 1/2/3 顺序）：

| id | 名称 | 含义 |
|---|---|---|
| 0 | UnBelt_UnHooked | 未佩戴 |
| 1 | Belt_UnHooked | 未正确佩戴（有安全带未挂） |
| 2 | Belt_Hooked | 正确佩戴 |

训练权重：`weights/cs-yolo-best.pt`。给审计员看的入口是本地静图审计页（当前若已启动）：http://127.0.0.1:7860

拖入或选择工地白天静图后出具 **SAFE / ALERT** 报告（对标 GitHub PPE Guard / Safety-AI 仪表盘：KPI、会话历史、Inspector 只读日志）。框来自 CS-YOLO，单帧不派单。

```bash
PYTHONPATH=src python -m hook_status_agent bootstrap   # 标签审计 + 挖难例 + UnHooked 过采样 + 演示视频
PYTHONPATH=src python -m hook_status_agent train --cfg configs/train_finetune.yaml
PYTHONPATH=src python -m hook_status_agent vlm-val --limit 8
# http://127.0.0.1:7860        上传静图
# http://127.0.0.1:7860/audit/ 验证集图库
PYTHONPATH=src python -m hook_status_agent detect photo.jpg --camera-id cam_facade_b
PYTHONPATH=src python -m hook_status_agent watch video.mp4 --camera-id cam_facade_b
```

审计说明见 [AUDIT.md](AUDIT.md)。


高度区多边形在 `examples/zones.json`（归一化 0–1 坐标）。

## Agent 工具

| 工具 | 作用 |
|---|---|
| `detect_hook_status` | CS-YOLO 出框，唯一类别来源 |
| `query_events` | 查 HookEvent 日志 |
| `explain_and_act` | 受约束 Qwen3-VL 简报（无权重时 JSON 回退），不改类别 |
| `classify_from_evidence` | 仅用于标注辅助（Fig 3.7） |

静图检测后会跑论文 §3.2.5 的 Qwen3-VL 简报层（默认 `Qwen/Qwen3-VL-4B-Instruct`）。摄像头循环里不跑 VLM。权重目录：`/root/autodl-tmp/models/Qwen3-VL-4B-Instruct`。若权重未就绪，按论文允许的 JSON-only 回退写有界简报，仍不能编造视觉细节。

`HOOK_AGENT_VLM=0` 可强制 JSON 回退。`HOOK_AGENT_VLM_API_KEY` + `HOOK_AGENT_VLM_BASE_URL` 可走兼容接口。

## 论文对应

- 三类与决策流：§3.1.2、Figure 3.7
- C3k2 双核残差、SWC、颈部 CBAM：§3.2
- 两阶段 YOLO–VLM 简报与 prompt 治理：§3.2.5–3.2.6（Qwen3-VL）
- 训练设定：§3.2.4 / §4.1.1
- QC：§3.1.1（pHash、416px、模糊）
- 时序确认：论文范围是静图；实现按 §5.2 与 Zaidi 的误报抑制补上多帧驻留
