# AS2-W 轮足机器人 · 真实楼梯（17 cm）策略 · 交接仓库

> 本仓库用于**新服务器/新 agent 接手**：包含现状、路线图、下阶段方案、验收口径、官方步态基准、
> 可测试权重（ONNX + 训练 ckpt + train_config）、评测/训练脚本、经验与坑。
>
> 最后更新：2026-12-01（北京时间）｜ 来源工作区：`X:\Items\as2w-ultra`

## 1. 一句话现状

- **已交付**：`v52b_0-25` —— 真实实测楼梯（4 级 17/15/15/13 cm）**慢速口径 7/8、核心 climb 4/4、坡道摔 0/8**；
  但姿态是**深蹲解**（官方姿态带 4/12，root 比官方低 ~10–15 cm）。
- **未解决**：**"官方高姿态 + 能过 17 cm"同时成立** —— 三条路线（先爬后修 / 先姿态后爬 / 先姿态+单级课程）均失败，
  详见 [`docs/05-姿态负结果与机制.md`](docs/05-姿态负结果与机制.md)。
- **下一步**：分段多级课程 + 相位化姿态约束，详见 [`docs/02-下阶段方案-分段课程与相位姿态.md`](docs/02-下阶段方案-分段课程与相位姿态.md)。

## 2. 目录

```
README.md                              本文件（接手入口）
docs/
  00-现状与交接.md                     当前状态、能力矩阵、未完成项
  01-路线图.md                         四能力（越障/侧移/转向/上下楼梯）+ 功能叠加路线
  02-下阶段方案-分段课程与相位姿态.md   ★ 下一阶段训练方案（可直接执行）
  03-官方楼梯步态基准.md                ★ 官方运控 log_ori 的楼梯姿态/步频/流程基准（必须引用）
  04-验收口径.md                        fast/slow 验收定义、场景、判据、复现命令
  05-姿态负结果与机制.md                姿态攻坚的完整负结果与机制分析
  06-核心记忆.md                        项目核心记忆（铁律、坑、结论）
  07-经验与坑.md                        ★ 训练/评测/运维经验教训（避免重复踩坑）
  08-资产清单.md                        权重/视频/证据的 SHA256 清单
  deploy-contract/                      部署合同（观测/动作/入口/已知缺口/验收盲区）
assets/
  weights/v52b_0-25/                    交付权重（onnx + export.json + model_25.pt + train_config.json + rc_min*）
  weights/v52b_25-50/                   姿态最接近官方的会爬权重（同上）
  evidence/posture-tradeoff/            姿态对比的证据（rc_min、band 数据索引）
source/
  scripts/                              训练 launcher、环境/训练源码、评测脚本
videos/                                 关键场景视频（climb_up / full_course / 姿态对比）
```

## 3. 60 秒上手

### 3.1 仿真评测（L40 口径，必须用 L40 出的 onnx）

```bash
cd <workdir>            # 有 mjeval/ 与 mj_strict 的工作目录（见 docs/07）
export MUJOCO_GL=egl
MJ=/root/gpufree-data/mujoco-venv/bin/python

# 慢速口径（主判据，用户 2026-12-01 口径：楼梯/斜坡速度要求不高）
$MJ mjeval/rc_min_accept.py --onnx assets/weights/v52b_0-25/policy.onnx --out /tmp/rc_slow.json \
  --climb-vx 0.25 --full-vx 0.25 --phase2-scale 0.6 --climb-budget 60 --full-budget 90

# 快速口径（仅参考）
$MJ mjeval/rc_min_accept.py --onnx assets/weights/v52b_0-25/policy.onnx --out /tmp/rc_fast.json
```
期望：slow **7/8**、core 4/4、坡道摔 0/8，唯一失败 `climb_then_vy_p02`。
⚠️ 评测目录必须与 `policy.onnx` 同放 `export.json`（否则轮速观测口径错误）。

### 3.2 训练（分段课程见 docs/02）

```bash
export HIM_RSL_PATH=<...>/rsl_rl
/root/as2w/preflight/isaac-python train_flat_multicmd.py <ARGS> \
  --resume assets/weights/v52b_0-25/model_25.pt \
  --init-level <N> --out runs/<name>
```
⚠️ **resume 的 ckpt 必须与同目录 `train_config.json` 一起存在**（否则 `export_onnx.py` 会静默改变动作合同，见 docs/07 §1）。

### 3.3 导出

```bash
/root/as2w/preflight/isaac-python export_onnx.py --ckpt <run>/model_N.pt --out <run>/onnx
# 检查 <run>/onnx/export.json: max_wheel_action_abs=0.7558, leg_action_alpha=0.6
```

## 4. 硬约束（接手前必读）

1. **真机动作**：每次动作需现场人员**当次**明确同意；`Ctrl+C` 不是运动急停（物理急停/X 键才是）。
2. **髋符号**：模型坐标 = DDS raw，**全 +1**；map SHA `f33fcae4…`；不得再用 hip −1。
3. **动作合同**：342 obs（57×6）/ 16 act / 50 Hz；运行时 flags
   `--native-wheel-servo --leg-action-alpha 0.60 --max-wheel-surface-speed 0.65 --clip-min -1` 必须逐项一致。
4. **验收分层**：仿真通过 ≠ 实机保证；训练 reward 不作验收；本仓库所有权重**均未上真机**。

## 5. 引用与来源

- 官方步态基准：`01-参考项目/log_ori`（193050 free_walk 楼梯段）→ `docs/03-官方楼梯步态基准.md`
- 验收脚本：`source/scripts/rc_min_accept.py`（slow 参数化）
- 部署包：`docs/deploy-contract/`（观测/动作合同、已知缺口、盲区）
