# 姿态对比 · 原始证据索引（SUMMARY）

> 本目录是"官方高姿态 vs 能过 17cm"调查的**原始证据**（json 均来自 L40 / 4090 的训练 run 目录，未改数值）。
> 口径：slow = `rc_min_accept.py --climb-vx 0.25 --full-vx 0.25 --phase2-scale 0.6 --climb-budget 60 --full-budget 90`；
> band = 楼梯回放 200 Hz 均值 × stopline 12 项定义（4 腿 × hip/thigh/calf）。

## 1. 会爬权重：v52b 三个块（L40）

| 块 | slow（核心/8 项） | band | calf FL/FR/RL/RR | root 高于接触面 | hip FL/FR/RL/RR |
|---|---|---|---|---|---|
| `v52b_0-25` | 4/4 · 7/8 | **4/12** | −2.030/−2.265/−2.325/−2.126 | 0.241–0.282 | +0.28/−0.08/−0.10/−0.08 |
| `v52b_25-50` | 4/4 · 7/8 | **6/12** | −1.986/−2.247/−2.186/−2.028 | 0.247–0.288 | +0.27/−0.09/−0.06/−0.08 |
| `v52b_75-100` | 4/4 · 8/8（vy 擦边 +0.005） | 5–6/12 | −1.965/−2.231/−2.180/−2.026 | 0.248–0.292 | +0.26/−0.08/−0.06/−0.10 |
| 官方基准 | — | 12/12 | −1.42 ~ −1.47 | **≈0.390** | −0.18/+0.17/−0.17/+0.19 |

文件：`v52b_*/{process_audit.json, leg_posture.json, climb_stats.json}`；
原始 rc_min：`assets/weights/v52b_*/rc_min_slow.json`；200 Hz 回放可用
`climb_record_ours.py --onnx <onnx> --out <csv> --seconds 20` 重新生成。

## 2. 姿态优先线：step_diag（17 cm 判定只认 climbed + 四轮上顶）

### L40 `runs/posture-stair`（每档 50 iter，LEVELS 2/4/6）

| 块（档位） | h=0.17 climbed | 四轮上顶 | band |
|---|---|---|---|
| 0-50（0.077 m） | false | 0/4 | 10/12 |
| 50-100（0.103 m） | false | 0/4 | 9/12 |
| 100-150（0.130 m） | false | 0/4 | 10/12 |

### 4090 `runs/posture-stair-4k`（同配置，含 0.157 m 档）

| 块（档位） | h=0.17 climbed | 四轮上顶 |
|---|---|---|
| 0-50（0.077 m） | false | 0/4 |
| 50-100（0.103 m） | false | 0/4 |
| 100-150（0.130 m） | false | 0/4 |
| 150-200（0.157 m） | false | 0/4 |

共性：**root 贴 riser 前仍 0.457 m（站高）、无抬升**；`x_end` 是侧滑绕出台阶边的假信号。
文件：`posture-stair-L40/<block>/{step_diag.json, rc_min_slow.json, process_audit.json}`、
`posture-stair-4k/<block>/...`（`step_diag.json` 为**行分隔多 JSON**，每个 h 一行）。

## 3. 退火线：hipcalf-anneal 块0（L40）

| 指标 | base v52b_25-50 | anneal 块0 |
|---|---|---|
| slow | 7/8 | **7/8（保持）** |
| band | 6/12 | **4/12（−2）** |
| calf | −1.986/−2.247/−2.186/−2.028 | −2.033/−2.261/**−2.331**/−2.116 |
| le1 | 0.183 | 0.164（略好） |
| compliant | 0.672（fell=True） | 0.695（fell=False） |

结论：爬楼保住，但后腿更蹲、band 下降 → "先爬后修"不可行。
文件：`hipcalf-anneal-0-10/{rc_min_slow.json, process_audit.json, climb_stats.json}`。

## 4. 结论

**没有任何权重同时满足官方姿态带（≥10/12）与 17 cm 爬升**；详见仓库
`docs/05-姿态负结果与机制.md` 与 `docs/02-下阶段方案-分段课程与相位姿态.md`。

## 5. 复现

```bash
export MUJOCO_GL=egl
MJ=/root/gpufree-data/mujoco-venv/bin/python
$MJ mjeval/rc_min_accept.py --onnx <onnx> --out /tmp/rc_slow.json \
  --climb-vx 0.25 --full-vx 0.25 --phase2-scale 0.6 --climb-budget 60 --full-budget 90
$MJ mjeval/step_diag.py <onnx> > /tmp/step_diag.json     # 单级台阶
$MJ climb_record_ours.py --onnx <onnx> --out /tmp/climb.csv --seconds 20
```
