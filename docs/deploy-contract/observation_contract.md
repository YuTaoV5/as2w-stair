# 观测合同（342 维）

## 1. 帧布局（57 维/帧，6 帧历史，合计 342）

| 序号 | 名称 | 维数 | 缩放 | 说明 |
|---|---|---|---|---|
| 0–2 | `ang_vel_body` | 3 | **×0.25** | 机体角速度（IMU gyro，rad/s） |
| 3–5 | `projected_gravity` | 3 | ×1 | 重力在机体系的投影（由 IMU 四元数计算） |
| 6–8 | `command` | 3 | **×[2.0, 2.0, 0.25]** | `(vx, vy, wz)`；部署建议：楼梯上 vx≤0.25、vy≤0.12、wz≤0.18（慢速口径） |
| 9–24 | `dof_err` | 16 | ×1 | `q − q_default`（策略序：FL/FR/RL/RR 的 h,t,c，再 4 轮；轮项恒 0） |
| 25–40 | `dof_vel` | 16 | **×0.05** | 关节速度；**轮速为实测带符号值**（不是"轮位置=0"的旧口径） |
| 41–56 | `last_action` | 16 | ×1 | 上一拍策略输出（策略序） |

- **历史**：6 帧，**最新帧在前**（`obs = [frame_t, frame_{t-1}, ..., frame_{t-5}]`）；
- **导出合同**：`export_contract.json` 中 `wheel_velocity_observation = "signed measured joint velocity"`、`hist_dim=342`、
  `actor_in=76`、`actor_cmd_blind=true`、`masked_channels=18`（HIM 速度编码器看不到 command 三通道；actor 仍接收完整帧）；
- **必须**把 `export_contract.json` 复制为 `export.json` 放在 onnx 同目录，否则回放会按错误口径（轮速观测=0）得到假结果。

## 2. 关节顺序（策略序 = 部署合同）

```
FL_hip, FL_thigh, FL_calf,
FR_hip, FR_thigh, FR_calf,
RL_hip, RL_thigh, RL_calf,
RR_hip, RR_thigh, RR_calf,
FL_foot, FR_foot, RL_foot, RR_foot
```

- q_default（模型/部署合同，hip 内八）：FL_hip −0.15、FR_hip +0.15、RL_hip −0.15、RR_hip +0.15；
  thigh +0.60、calf −1.20、轮 0；
- 站立重置高度 `RESET_Z = 0.45593`（轮接触地面时 root 高度，训练/回放用）。

## 3. 频率与重置

- 策略 50 Hz（每拍 4 个 200 Hz 物理子步）；
- 观测历史在 reset 时清零、`last_action=0`；
- 无地形/高度感知（blind actor）；critic 特权观测不进入部署。

## 4. 与部署实现的对照清单

- [ ] 角速度/重力/命令/关节误差/关节速度/上拍动作 的通道顺序与上表一致
- [ ] 命令缩放 `[2.0, 2.0, 0.25]`（不是 ×1）
- [ ] 轮速度项使用**实测 dq**（非 0）
- [ ] 6 帧历史、最新帧在前
- [ ] 髋符号：模型坐标 = DDS raw（+1），不得再乘 −1（见 AGENTS.md §2）
