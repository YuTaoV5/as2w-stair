# runtime/ · 自带可运行的训练与评测依赖

> 目的：新服务器**不需要**从旧工作目录里找文件；本目录是"评测/训练所需的最小代码+资产"集合。
> 布局按旧工作目录的**相对路径**组织，因此可以直接 `cd runtime && python mjeval/rc_min_accept.py ...`。

## 目录

```
runtime/
  mjeval/
    assets/mjcf/as2w_strict_cylwheel.xml   机器人 MJCF（meshdir 相对 "meshes"）
    assets/mjcf/meshes/*.STL               18 个网格（base/hip/thigh/calf/foot/JT128）
    func_accept/as2w_real_course.xml       真实实测楼梯（4 级 17/15/15/13 cm）
    func_accept/as2w_terrain60.xml         60 m 综合地形（越障/崎岖/斜坡）
    func_accept/as2w_rc_record_corridor.xml 走廊版真实楼梯（防绕行，评测用）
    func_accept/assets/meshes/*.STL        场景 XML 用的网格副本（scene 的 meshdir="assets"）
    mj_strict.py                           严格 MuJoCo 机器人（servo 合同、200 Hz 物理、50 Hz 策略）
    multicap_eval_mj.py                    场景构建器（flat/rough/obstacles/real_course）
    rc_min_accept.py                       ★ 真实楼梯验收（fast/slow 参数化）
    climb_process_audit.py                 过程审计（支撑/腾空/tilt/posture）
    leg_posture_audit.py                   平地腿姿态
    step_diag.py                           单级台阶诊断（3/5.8.5/17 cm）
    rc_min_videos.py                       8 场景视频渲染（可选）
  climb_record_ours.py                     200 Hz 爬升回放（band 计算输入）
  rank_posture_band.py                     官方姿态带占用计算（12 项）
  export_onnx.py                           ckpt → onnx（**依赖同目录 train_config.json**）
  contract.py / cmdblind.py                观测/动作合同、HIM cmd-blind 编码器
  strict_env_flat_multicmd.py              训练环境（Isaac Lab）
  train_flat_multicmd.py                   训练入口
  README.md / verify_slow.sh               本文件 + 一键自检
```

## 依赖

- **评测**：Python 3.12、`mujoco==3.2.3`、`numpy`、`onnxruntime`、`Pillow`（视频）；Linux 下需 `MUJOCO_GL=egl`。
- **训练**：Isaac Lab 3.0 / IsaacSim 6.2-rc（见 `docs/SETUP.md`）、`torch 2.11`、HIM `rsl_rl`
  （`HIMLoco-for-Go2W/upstream/rsl_rl`，与环境变量 `HIM_RSL_PATH` 对应）。

## 评测快速验证

```bash
cd runtime
export MUJOCO_GL=egl
PY=/root/gpufree-data/mujoco-venv/bin/python bash verify_slow.sh
# 期望：slow PASS 7/8  core 4/4 ... VERIFY_OK
```
或手工：

```bash
cd runtime/mjeval
export MUJOCO_GL=egl
python rc_min_accept.py \
  --onnx ../../assets/weights/v52b_0-25/policy.onnx \
  --out /tmp/rc_slow.json \
  --climb-vx 0.25 --full-vx 0.25 --phase2-scale 0.6 --climb-budget 60 --full-budget 90
```
> 本 bundle 已在**干净目录**（仅解压仓库）实测通过：`slow PASS 7/8、core 4/4`，8 个场景 x_end
> 与 L40 记录逐位一致（2.25/6.77/5.94/6.27/6.67/6.50/6.24/5.57）。

## 训练快速验证（需 Isaac 环境）

```bash
export HIM_RSL_PATH=<workdir>/upstream/HIMLoco-for-Go2W/rsl_rl
python train_flat_multicmd.py --flat-multicmd --merge-terrain <ARGS...> \
  --resume ../assets/weights/v52b_0-25/model_25.pt --out /tmp/smoke-v52b
```
⚠️ `--resume` 的 ckpt 必须与同目录 `train_config.json` 一起存在（导出合同依赖）。

## 修改点说明

- 原工作目录的 MJCF 使用**绝对** `meshdir="/root/as2w/mujoco-sim2sim-20261121/assets"`；
  本目录已改为 `meshdir="meshes"`（相对 MJCF 所在目录），便于跨机使用；
- `mjeval/rc_min_accept.py` 已包含私有 OUTDIR（`/tmp/multicap_eval_<pid>`），避免并行评测互相截断。
