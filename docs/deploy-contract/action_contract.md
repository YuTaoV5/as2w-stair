# 动作合同（16 维）

## 1. 动作序（策略序 = 部署合同）

```
a[0..2]  FL (hip, thigh, calf)
a[3..5]  FR
a[6..8]  RL
a[9..11] RR
a[12..15] 四轮（FL/FR/RL/RR）
```

## 2. 目标生成（训练/导出已烘焙）

| 通道 | 目标 | 备注 |
|---|---|---|
| 腿 12 维 | `q_target = q_default + 0.25 · a_leg` | `leg_action_alpha=0.60` 已在 ONNX 图中烘焙（动作平滑），部署端不得再乘 |
| 轮 4 维 | `wheel_target = 10 · a_wheel` rad/s（velocity 伺服） | `|a_wheel| ≤ 0.7558139…`（=受 `max_wheel_surface_speed=0.65 m/s` 限制），ONNX 图内已裁剪 |
| 裁剪 | `a ∈ [−1, +1]` | `--clip-min -1`；无 tanh |

## 3. 增益/执行器（必须与训练一致）

| 项 | 值 |
|---|---|
| 腿 | 位置伺服 **kp55 / kd2** |
| 轮 | 速度伺服 **kp0 / kv2.0**；力矩限 ±15 Nm；速度指令限 ±12 rad/s（训练侧 native-wheel-servo） |
| effort 限 | hip 60 / thigh 60 / calf 90 / foot 15 Nm |
| 控制频率 | 50 Hz（策略）；轮速度指令直接下发 |

## 4. 运行开关（必须与训练一致，逐项）

```text
--native-wheel-servo
--leg-action-alpha 0.60
--max-wheel-surface-speed 0.65
--clip-min -1
```

## 5. 默认站姿（q_default，模型坐标）

| 关节 | FL | FR | RL | RR |
|---|---|---|---|---|
| hip | −0.15 | +0.15 | −0.15 | +0.15 |
| thigh | +0.60 | +0.60 | +0.60 | +0.60 |
| calf | −1.20 | −1.20 | −1.20 | −1.20 |
| foot | 0 | 0 | 0 | 0 |

- 该站姿与官方 log_ori 站姿同号（FL/RL 负、FR/RR 正）；
- 训练/回放的站立重置高度 `RESET_Z = 0.45593`。

## 6. 安全

- 任何会让机器人运动的命令：**每次**先说明动作并取得现场人员**当次**同意（AGENTS.md §1.1）；
- `Ctrl+C` 不是可靠的运动急停；物理急停 / X 键才是；
- 首次上机建议先平地步速 ≤0.15 m/s、再单级 ≤10 cm，最后才尝试 17 cm 楼梯；
- 轮速上限 0.65 m/s 为训练合同，不得在部署端放大。
