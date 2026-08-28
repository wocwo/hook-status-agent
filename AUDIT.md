# 审计说明（v0 初步 agent）

审的是：**感知工具 + 合规策略 + 操作员界面**，不是聊天机器人。

## 怎么开

```bash
cd /root/autodl-tmp/hook-status-agent
PYTHONPATH=src python -m hook_status_agent serve --port 7860
# 浏览器: http://127.0.0.1:7860  上传静图做出具审计报告
# 验证集图库: http://127.0.0.1:7860/audit/
```

权重默认 `weights/cs-yolo-best.pt`。静图 CLI：

```bash
PYTHONPATH=src python -m hook_status_agent detect 图.jpg --camera-id cam_facade_b
PYTHONPATH=src python -m hook_status_agent agent "解释这张图 /path/to.jpg"
```

## 必须看的数字（val 168 图 / 187 框）

| | P | R | mAP@0.5 |
|---|---|---|---|
| 总体 | 0.786 | 0.722 | 0.688 |
| UnBelt_UnHooked | 0.838 | 0.674 | 0.655 |
| **Belt_UnHooked（高危）** | 0.750 | 0.627 | **0.584** |
| Belt_Hooked | 0.771 | 0.865 | 0.827 |

论文 1844 张上的 92.3% mAP **不能**用这份 840 张子集复现。推理约 0.3 ms / 张（本机 GPU）。

## 审计清单

1. 上传一张验证集图，确认框类别只来自 CS-YOLO，解释文本引用 Fig 3.7。
2. 打开 `/audit/` 看三类样本：GT 与预测叠画。
3. 确认单帧 `confirmed=false`，没有 `notify_supervisor`。
4. 问 Copilot「没跑检测能不能证明已挂钩」——应拒绝证明。
5. 不要批准自动派单；UnHooked 漏检率不可接受作为唯一防护。

部分 `aqd_wpd*`（文件名像“未佩戴”）标注是 `Belt_UnHooked`。图库优先用 `aqd_wzqpd` 展示高危类。

## 刻意没做（v0 边界）

时序驻留：网页「驻留演示」把同一张静图重放 40 帧（15 fps）；满 2s 才会 `notify_supervisor`。额定锚点图 / 夜雨数据 / UAV 机载模型都没有。

审计时先点三类样例，再对同一张图点驻留演示，对比单帧 pending 与多帧派单。
