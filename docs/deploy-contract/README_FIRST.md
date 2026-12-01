# AS2-W 真实楼梯（4 级 17 cm）慢速策略 v52b 交付包

`policy_id`: **`as2w-stairs-realcourse-v52b-20261201`**
交付日期：2026-12-01 ｜ 训练服务器：L40 `/root/gpufree-data/as2w-strict-work` ｜ 训练 run：`runs/merge-v52b/0-25`
状态：**`sim2sim_slow_speed_candidate`**（仿真通过；**实机未测试**）

> ⚠️ **先读：本包能做什么、不能做什么**
> 1. **能上真实实测楼梯**（4 级 0.17/0.15/0.15/0.13 m，踏面 0.30 m，走廊 1.2 m）——在**慢速口径**下
>    （爬楼/坡道 0.25 m/s、楼梯后多方向命令 ×0.6）**核心四项 4/4、总体 7/8、坡道摔 0/8**。
> 2. **速度要求按用户 2026-12-01 口径：楼梯/斜坡速度要求不高**。快速口径（爬楼 0.4 / 坡道 0.5）下
>    本权重会**在下坡段摔**（4/8，核心 3/4）——**不要用快速口径评判楼梯能力**。
> 3. **唯一缺口：`climb_then_vy_p02`（+vy 侧移正向）**。实测命令 +0.12 m/s 时实际 mean_vy ≈ −0.08（方向不对），
>    **不是符号 bug，是侧移正向能力缺失**；vy 负向也只是"漂移碰巧在容差内"。**不要宣称已具备 +vy 侧移能力**。
> 4. **实机 0 次**：本权重未在真机测试；按 AGENTS.md §1.1，真机动作需现场人员**当次**明确同意。
> 5. **不是高姿态策略**：官方楼梯姿态带（hip/thigh/calf p5–p95）占用仅 4/12（块0），posture_h_mean 0.262 / min 0.118，
>    `posture_pass=false`；过程 `process_pass=false`（compliant 0.713、单轮支撑 0.147、airborne 0.016、tilt 31.0°）。

---

## 1. 一页能力 / 风险声明

| 项目 | 值 |
|---|---|
| 策略身份 | `as2w-stairs-realcourse-v52b-20261201` |
| 部署模型 | `model/policy_realcourse_v52b.onnx`，SHA256 `07ee3a39ea0749d9a7ae052e9075cb06b9ed88c192ed882ada0494cf02b5f376`（1 070 353 B，单文件无 external data） |
| 导出合同 | `model/export_contract.json`（含 `wheel_velocity_observation: signed measured joint velocity`、`hist_dim 342`、`actor_cmd_blind true`、`masked_channels 18`、`parity_max_abs_err 1.55e-6`） |
| checkpoint | `model/model_25.pt`，SHA256 `ad44e0abf2cc7cdcb6e9485deed47c4cd5168596a204beac3e6e6ee30fd40b68`（训练源，可复现 ONNX） |
| 输入 | **342 = 57×6 历史帧（新→旧）**：`ang_vel_body×0.25(3) + projected_gravity(3) + cmd×[2,2,0.25](3) + (q−q_default)(16) + dq×0.05(16, 轮速为实测带符号值) + last_action(16)`；50 Hz |
| 输出 | **16 维策略序**：`FL(h,t,c) FR RL RR` 12 腿位置目标（`q_default + 0.25·a`，kp55/kd2）+ 4 轮速度目标（`10·a` rad/s，velocity 伺服 kv2，|a|≤0.7558 ↔ 0.65 m/s 轮面速度）；无 tanh |
| 运行时 flags（必须一致） | `--native-wheel-servo --leg-action-alpha 0.60 --max-wheel-surface-speed 0.65 --clip-min -1` |
| 训练合同 | base=`v35_best_50-75`（真实楼梯 slow 7/8）；本轮加官方步态约束 d17n：leg_band 1.0(hip×3) + deep_squat 2.0 + wheel_roll 0.5 + step_freq 0.5、`--stair-mask-x-max 2.55`（约束只作用楼梯+平台）、窄命令域 ±0.35、`--support-gate-speed 0.02`、`--stall-scale -0.5`、lr 2e-7、25 iter、seed 323、mix fwd 0.80 |
| 已验证范围（仿真） | 真实楼梯走廊 slow：8 项 7/8、核心 4/4、坡道摔 0/8；fast：4/8、核心 3/4（坡道摔 3/8）。见 `evidence/` |
| 未验证 / 已知缺口 | 实机 0 次；+vy 侧移缺失；快速口径下坡摔；姿态带 4/12、posture_pass false；过程 process_pass false（单轮支撑 0.147、airborne 0.016）；无地形感知（blind actor） |
| 建议用途 | **仿真验收/接口对齐/离线回放**；实机试验前必须先按 `docs/known_failures.md` 做风险评审 |

## 2. 验收口径（重要）

| 口径 | 命令参数 | 本权重结果 |
|---|---|---|
| **慢速（主判据，用户口径）** | `--climb-vx 0.25 --full-vx 0.25 --phase2-scale 0.6 --climb-budget 60 --full-budget 90` | **7/8**，核心 4/4，坡道摔 0/8 |
| 快速（仅参考） | 默认（爬楼 0.4 / 坡道 0.5） | 4/8，核心 3/4，坡道摔 3/8 |

8 项 = `climb_up / climb_then_fwd / climb_then_back / climb_then_vy_p02 / climb_then_vy_m02 / climb_then_wz_p03 / climb_then_wz_m03 / full_course`。

## 3. 复现命令（L40 服务器，只读）

```bash
cd /root/gpufree-data/as2w-strict-work
export MUJOCO_GL=egl
MJ=/root/gpufree-data/mujoco-venv/bin/python
ONNX=<本包>/model/policy_realcourse_v52b.onnx

# 慢速主判据
$MJ mjeval/rc_min_accept.py --onnx $ONNX --out /tmp/v52b_slow.json \
  --climb-vx 0.25 --full-vx 0.25 --phase2-scale 0.6 --climb-budget 60 --full-budget 90
# 快速参考
$MJ mjeval/rc_min_accept.py --onnx $ONNX --out /tmp/v52b_fast.json
# 过程/姿态
$MJ mjeval/climb_process_audit.py $ONNX > /tmp/v52b_process.json
$MJ mjeval/leg_posture_audit.py $ONNX > /tmp/v52b_leg.json
```
⚠️ 评测必须带 `export_contract.json`（复制为 `export.json` 与 onnx 同目录）；只拷 onnx 会得到假的"不爬楼"结果。
注意：ONNX 内已烘焙 command-blind 编码器遮罩（18 通道）、leg action alpha 0.6、轮动作上限 0.7558，部署端不得再手工叠加。

## 4. 包内容

```
README_FIRST.md                    本文件
manifest.yaml                      机器可读清单（policy_id/状态/合同/证据）
SHA256SUMS.txt                     全文件校验
model/policy_realcourse_v52b.onnx  部署模型
model/export_contract.json         导出合同（与 onnx 同目录使用）
model/model_25.pt                  训练 checkpoint（复现用）
docs/observation_contract.md       342 维观测逐项定义
docs/action_contract.md            16 维动作/目标/增益/默认角
docs/entry_exit.md                 入口/命令/退出与安全
docs/known_failures.md             已知缺口与失败模式（必读）
docs/gate_criteria_and_blindspots.md 验收口径与盲区
evidence/rc_min_slow.json          慢速 8 项结果（主证据）
evidence/rc_min_fast.json          快速 8 项结果（参考）
evidence/process_audit.json        过程审计（爬升窗口）
evidence/leg_posture.json          平地腿姿态
evidence/ACCEPTANCE_SUMMARY.md     人类可读验收摘要
source/run_merge_v52b.sh           本轮训练脚本（可复现训练）
source/train_config.json           训练配置快照
```

## 5. 真机使用前置检查（未通过不得上机）

- [ ] 现场人员**当次**明确同意（AGENTS.md §1.1，预告≠同意；Ctrl+C 不是运动急停）
- [ ] map SHA256 = `f33fcae4…`（16 轴全 +1）；状态解码 sign 全 **+1**
- [ ] 部署端 obs/act 合同与本包 `docs/*` 逐项一致（342 obs / 16 act / 50 Hz）
- [ ] 运行时 flags 与训练一致：`--native-wheel-servo --leg-action-alpha 0.60 --max-wheel-surface-speed 0.65 --clip-min -1`
- [ ] ONNX SHA 校验通过；离线 obs 回放与 ONNX 输出对拍
- [ ] 现场先做**平地低速**（≤0.15 m/s）→ 单级 ≤10 cm 台阶 → 再尝试 17 cm 楼梯（按慢速口径）
