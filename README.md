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
  SETUP.md                              ★ 新服务器环境搭建（Isaac Lab / MuJoCo / rsl_rl 版本）
  deploy-contract/                      部署合同（观测/动作/入口/已知缺口/验收盲区）
runtime/                                ★ 自带可运行的训练+评测依赖（代码、MJCF+网格、地形 XML、验收器）
assets/
  weights/v52b_0-25/                    交付权重（onnx + export.json + model_25.pt + train_config.json + rc_min*）
  weights/v52b_25-50/                   姿态最接近官方的会爬权重（同上）
  evidence/posture-tradeoff/            ★ 姿态对比原始证据（SUMMARY.md + 各 run 的 step_diag/rc_min/process/climb_stats）
source/
  scripts/                              训练 launcher、环境/训练源码、评测脚本（与 runtime/ 有重叠，保留作参考）
videos/                                 关键场景视频（climb_up / full_course / 姿态对比）
```

## 3. 60 秒上手

> 新服务器建议先按 `docs/SETUP.md` 装环境；`runtime/` 已自带评测所需的代码、MJCF+网格、地形 XML 与验收器。

### 3.1 仿真评测（L40 口径，必须用 L40 出的 onnx）

```bash
cd runtime
export MUJOCO_GL=egl
MJ=/root/gpufree-data/mujoco-venv/bin/python

# 一键自检（期望 7/8，输出 VERIFY_OK）
$MJ -c "print()" >/dev/null; MUJOCO_GL=egl PY=$MJ bash verify_slow.sh

# 慢速口径（主判据，用户 2026-12-01 口径：楼梯/斜坡速度要求不高）
$MJ mjeval/rc_min_accept.py --onnx ../assets/weights/v52b_0-25/policy.onnx --out /tmp/rc_slow.json \
  --climb-vx 0.25 --full-vx 0.25 --phase2-scale 0.6 --climb-budget 60 --full-budget 90

# 快速口径（仅参考）
$MJ mjeval/rc_min_accept.py --onnx ../assets/weights/v52b_0-25/policy.onnx --out /tmp/rc_fast.json
```
期望：slow **7/8**、core 4/4、坡道摔 0/8，唯一失败 `climb_then_vy_p02`。
⚠️ 评测目录必须与 `policy.onnx` 同放 `export.json`（否则轮速观测口径错误）。
⚠️ 验收固定在 L40；4090 上同一 onnx 可能多摔 2 个 ramp（机器级差异）。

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

## 6. 证据与补全说明（本仓库装了什么、没装什么）

### 6.1 已随仓库上传（可直接核对数值）

- **可运行依赖（`runtime/`）**：机器人 MJCF + 18 个 STL 网格、真实楼梯/60m 地形/走廊场景 XML、
  验收器（`rc_min_accept.py`）、过程/姿态审计、`step_diag`、`climb_record`/`rank_posture_band`、
  导出脚本（`export_onnx.py`）、训练环境与入口（`strict_env_flat_multicmd.py`/`train_flat_multicmd.py`）、
  `contract.py`/`cmdblind.py`；**已做可移植化**（MJCF meshdir 相对化、场景 XML 网格随包、私有评测 OUTDIR）。
- **权重本体**：每套 `policy.onnx`（部署）+ `model_*.pt`（训练 ckpt）+ **同目录 `train_config.json`**（导出合同所需）；
- **验收原始结果**：每个权重目录下的 `rc_min.json`（fast）与 `rc_min_slow.json`（slow 主判据，8 场景逐项）；
- **姿态对比证据**：`assets/evidence/posture-tradeoff/`
  - `SUMMARY.md`：三套会爬权重 + 姿态优先线（4 档高度）+ 退火块0 的结果总表；
  - `v52b_*/{process_audit,leg_posture,climb_stats}.json`：过程审计、平地腿姿、楼梯回放统计（含关节均值/边距）；
  - `posture-stair-L40/<block>/{step_diag,rc_min_slow,process_audit}.json`：姿态优先线 0.077/0.103/0.130 m 三档；
  - `posture-stair-4k/<block>/...`：4090 版四档（含 0.157 m）；
  - `hipcalf-anneal-0-10/...`：10-iter 退火块0（爬楼保住但 band 下降的原始证据）；
- **视频**：`videos/` 三条（climb_up / full_course / v52b_25-50 对比）。

> **干净环境验证**：把仓库解压到一台新机器（仅 `runtime/` + `assets/weights/`，不依赖旧工作目录），
> 运行 `cd runtime && PY=<mujoco python> bash verify_slow.sh` 得到
> `slow PASS 7/8、core 4/4、VERIFY_OK`，8 个场景 x_end 与 L40 记录逐位一致
> （2.25/6.77/5.94/6.27/6.67/6.50/6.24/5.57）。

### 6.2 未随仓库上传（体积大，可用命令再生成）

| 内容 | 大小/位置 | 再生成命令 |
|---|---|---|
| 200 Hz 回放 CSV（climb_200hz） | 每块 ~1.6 MB | `climb_record_ours.py --onnx <onnx> --out <csv> --seconds 20` |
| 8 场景视频全集 | ~6.6 MB/套 | `$MJ mjeval/rc_min_videos.py --onnx <onnx> --outdir <dir> --climb-vx 0.25 --full-vx 0.25 --phase2-scale 0.6` |
| 完整训练 run 目录（每块 model+onnx+日志+tfevents） | 每块 ~20 MB | 按 `source/scripts/run_*.sh` 与 `docs/02` 重训，或从 L40 `runs/` 取 |
| 原始 200Hz 分布/逐帧分析 | 各 run 下 | 由 CSV 重新计算 |

### 6.3 复现顺序建议（新服务器）

1. 用 `assets/weights/v52b_0-25/policy.onnx` + `export.json` 跑 slow 验收，应得 **7/8**（确认环境）；
2. 用 `assets/evidence/posture-tradeoff/SUMMARY.md` 对照各权重 band/calf/root，确认口径一致；
3. 读 `docs/02`，按 S1–S5 分段执行下阶段训练；
4. 每次训练后按 `docs/04` 出 fast/slow 与 band，按 `docs/07` 避坑。

### 6.4 关于 Release 附件

本仓库没有使用 GitHub Release/LFS：全部文件均 < 100 MB（最大 `model_*.pt` 6.9 MB），
`MANIFEST.sha256` 覆盖全部文件，可直接 `git clone` 后校验：
`sha256sum -c MANIFEST.sha256`（Windows：`Get-FileHash` 对照）。
若后续需要附带完整 `runs/`（几十 GB），建议用 Release 资产或对象存储，不要直接进 git。

## 7. 2026-12-02 补充归档（HIMLoco 资产）

本次补充**只新增目录/文件，没有改动原有结构**（旧权重、旧 runtime、旧 docs 均保留）：

| 新增 | 内容 |
|---|---|
| `assets/weights/official-posture/` | 4 套**官方姿态**权重：`v72m_b3_h7`（7 cm，0.90）、`v72m_b4_h8`（8 cm）、**`v77_b3_h90`（9.0 cm，官方姿态最高过级）**、`v87_b6`（7 cm + 30% 平地，0.72）；每套含 ckpt/onnx/export.json/rc_min fast+slow/train_config/climb_200hz/band_report |
| `assets/weights/{v35_best_50-75,v52b_75-100,v53_0-25}/` | 既有 17 cm 深蹲解的 ONNX 归档（补齐此前缺失的三套） |
| `assets/official-ref/` | **官方楼梯参考轨迹**：`factory_stair_cycle_193050`（2.1 s 爬楼周期，50 Hz，q12+轮速+pitch）与 5–50 s 全长参考；均值与官方基准 §2 一致 |
| `source/env/` | 地形库：`step_terrain_lib.py`（精确单级台阶）、`real_course_terrain_lib.py`（17 cm 真实课程） |
| `source/scripts/` | 新增 `export_onnx.py`、`climb_record_ours.py`、`band_report.py` 与 v72m/v77/v87/v89/v90 launcher |
| `runtime/himloco-20261202/` | 2026-12-02 的可运行代码快照（环境/训练/合同/导出/回放），**新增 d18d–d21**：鼻子上仰奖励、官方参考跟踪、70/30 地形混合、按地形命令采样、平地奖励缩放 |
| `runtime/mjeval/band_report.py` | 姿态带回放报告工具 |
| `docs/09-官方姿态爬楼阶段结论-20261202.md` | 官方姿态爬楼的可信阶梯（5–9 cm）与机制结论 |
| `docs/10-平地楼梯混合训练经验-20261202.md` | 30% 平地混合的奖励设计、崩溃现象与修复（平地奖励缩放、航向屏蔽、lr/块节奏、best-checkpoint 误用） |
| `docs/11-权重归档与验收-20261202.md` | 新权重索引、SHA、复现命令 |

### 7.1 关键数字（官方姿态，精确单级台阶）

| 高度 | 成功率 | band | root |
|---|---|---|---|
| 7 cm | **0.90** | 10/12 | 0.377 |
| 8 cm | 0.59 | 8/12 | 0.371 |
| **9.0 cm** | **0.57** | **9/12** | **0.370** |
| 9.5 cm | 0.42（未过级） | 9/12 | 0.370 |

- **官方姿态最高到 9.0 cm**；17 cm 真实课程仍 core 0/4；
- 平地（同一套权重，MuJoCo 6 场景）：前进 2/2、侧移 +0.4 2/2、侧移 −0.4 0/2、转向 ±0.5 4/4、零速站立 0/1。

### 7.2 引用纪律

所有楼梯姿态/奖励结论均引用 `docs/03-官方楼梯步态基准.md` §2–§4（hip −0.177/+0.173/−0.171/+0.188、
calf −1.42~−1.47、root 0.390、pitch −32.3°~+15.7°、单轮 6.4–6.9 cm、周期 0.43–0.57 s）。
