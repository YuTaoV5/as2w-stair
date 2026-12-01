# SETUP · 新服务器环境搭建（训练 + 评测）

> 目标：按本文件在新机器上装好 "训练（Isaac Lab）" 与 "评测（MuJoCo）" 两套环境，
> 然后用 `runtime/verify_slow.sh` 自检（应输出 `VERIFY_OK`）。

## 1. 版本矩阵（2026-12-01 实测可用）

| 组件 | 版本 / 来源 |
|---|---|
| OS / GPU | Linux（Ubuntu 22.04 级），L40 46 GB 或 4090 24 GB |
| Python（Isaac） | 3.12（`/root/as2w/preflight/isaac-python` 是唯一正确入口） |
| Isaac Lab | **3.0.0**（含 `isaaclab_physx`） |
| Isaac Sim | **6.2.0-rc.14** |
| torch | **2.11.0+cu130** |
| HIM rsl_rl | `HIMLoco-for-Go2W/upstream/rsl_rl`，**commit `011693738c61603c3f22f2bce755098dd36fa7eb`** |
| MuJoCo（评测） | **3.2.3** |
| onnxruntime | **1.23.2** |
| numpy | 与 mujoco/onnxruntime 兼容即可（实测 2.x） |

## 2. 评测环境（MuJoCo，CPU 即可）

```bash
python3 -m venv /root/gpufree-data/mujoco-venv
/root/gpufree-data/mujoco-venv/bin/pip install mujoco==3.2.3 onnxruntime==1.23.2 numpy pillow
# Linux 无显示时：
export MUJOCO_GL=egl
```

自检：

```bash
cd runtime
MUJOCO_GL=egl PY=/root/gpufree-data/mujoco-venv/bin/python bash verify_slow.sh
# 期望：slow PASS 7/8  core 4/4  fails=['climb_then_vy_p02'] → VERIFY_OK
```

> 该自检已在一台**干净机器**（只解压仓库、未依赖旧工作目录）实测通过；8 个场景的 x_end 与 L40 记录逐位一致。

## 3. 训练环境（Isaac Lab 3.0 + IsaacSim 6.2-rc）

1. 按 Isaac Lab 官方文档安装 Isaac Lab 3.0.0（IsaacSim 6.2.0-rc.14），创建隔离环境；
2. 用 `isaac-python` 作为入口（裸 `python` 无法 import torch/isaaclab）；
3. 安装 HIM writer 分支的 rsl_rl：

```bash
git clone <HIMLoco-for-Go2W 仓库>
cd HIMLoco-for-Go2W && git checkout 011693738c61603c3f22f2bce755098dd36fa7eb
# 让 train_flat_multicmd.py 通过 HIM_RSL_PATH 找到它
export HIM_RSL_PATH=$PWD/upstream/rsl_rl
```

4. 把 `runtime/` 拷贝/软链为工作目录（或 `cd runtime` 直接跑），确认 `train_flat_multicmd.py` 能 import：
   `python -c "import contract, cmdblind"`（用 isaac-python）。

## 4. 训练命令模板

```bash
export HIM_RSL_PATH=<...>/rsl_rl
cd runtime
/root/as2w/preflight/isaac-python train_flat_multicmd.py \
  --flat-multicmd --merge-terrain --dr-friction-resample \
  --native-wheel-servo --leg-action-alpha 0.60 --max-wheel-surface-speed 0.65 --clip-min -1 \
  --fixed-learning-rate 0.0000002 --iters 25 --envs 2048 --steps 48 --save-interval 25 \
  --cmd-min -0.35 --cmd-max 0.35 --init-level 3 --seed 337 \
  --cmd-mix-forward 0.80 --stuck-steps-limit 250 \
  --riser-practice --practice-x0 1.0 --practice-tread 0.30 --practice-height 0.17 \
  --support-rewards --support3-scale 4.0 --airborne-scale -20.0 --same-axle-scale -2.0 \
  --diagonal-scale 0.3 --support2-scale -3.0 \
  --support-gate-speed 0.02 --support-gate-track 0.30 --support-gate-progress 0.5 \
  --stair-rewards --progress-scale 8.0 --stall-scale -0.5 --contact-scale -0.5 \
  --stair-process-gate --stair-process-partial 0.5 --stair-process-bad-scale -0.5 \
  --stair-leg-band-scale 1.0 --stair-leg-band-hip-w 3.0 \
  --stair-deep-squat-scale 2.0 --stair-deep-squat-calf-floor -1.90 --stair-deep-squat-root-floor 0.34 \
  --stair-wheel-roll-scale 0.5 --stair-step-freq-scale 0.5 --stair-step-freq-min-s 0.35 \
  --stair-mask-x-max 2.55 \
  --resume ../assets/weights/v52b_0-25/model_25.pt \
  --start-iter 0 --out /tmp/smoke-v52b
```

下阶段分段课程（S1–S5）与相位化姿态约束见 `docs/02-下阶段方案-分段课程与相位姿态.md`。

## 5. 导出 ONNX（必须带 train_config.json）

```bash
cd runtime
/root/as2w/preflight/isaac-python export_onnx.py --ckpt <run>/model_N.pt --out <run>/onnx
# 检查 export.json: max_wheel_action_abs=0.7558, leg_action_alpha=0.6
```

## 6. 资产说明

- `runtime/assets/mjcf/` 的 MJCF 已把 `meshdir` 从绝对路径改为相对 `meshes`；
- `runtime/func_accept/` 的场景 XML 与服务器一致（真实楼梯 / 60 m 综合地形 / 走廊版）；
- 权重与证据在 `assets/`，与 `runtime/` 分开放，避免训练输出污染资产。

## 7. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `import isaaclab` 失败 | 用了裸 python | 用 `isaac-python`（preflight 入口） |
| `Mesh file ... not found` | MJCF 仍是绝对 meshdir | 用 `runtime/assets/mjcf`（已改相对路径） |
| 评测结果与文档差很多 | 缺 `export.json` / 用了 4090 导出 | 用 `assets/weights/*/policy.onnx` 且同目录放 `export.json`；验收固定在 L40 |
| 训练突然消失 | 平台/别家 pkill | `setsid -f nohup`；训练放 4090，L40 只评测（见 docs/07） |
| `export.json` 显示 `max_wheel_action_abs: 0.0` | ckpt 同目录缺 `train_config.json` | 拷贝 `train_config.json` 后重新导出 |
