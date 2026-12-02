# runtime/himloco-20261202 —— HIMLoco 训练栈快照（2026-12-02）

本目录是 **2026-12-02 当天的可运行源码快照**，与仓库根 `runtime/` 下的旧版本并存（旧版本未改动）。

| 文件 | 说明 |
|---|---|
| `strict_env_flat_multicmd.py` | 环境（含 d17–d21：楼梯姿态带 hinge、深蹲罚、root floor、pitch 带、鼻子上仰奖励、官方参考跟踪、70/30 地形混合、按地形命令采样、平地奖励缩放） |
| `train_flat_multicmd.py` | 训练入口（新增 `--stair-nose-up-*`、`--stair-ref-track-*`、`--stair-flat-mix`、`--stair-cmd-min/max`、`--flat-reward-scale`） |
| `contract.py` / `cmdblind.py` | 动作/观测合同与命令盲化 |
| `export_onnx.py` | 导出（默认 `leg_alpha 0.60`、`max_wheel_speed 0.65`、轮反馈，与部署合同一致） |
| `climb_record_ours.py` | 22 s 楼梯回放（200 Hz CSV），供 `band_report.py` 计算姿态带 |

## 新增参数速查

```
--stair-flat-mix --stair-cmd-min 0.40 --stair-cmd-max 0.55
--cmd-min -0.40 --cmd-max 0.40 --flat-reward-scale 0.25
--stair-nose-up-scale 1.0 --stair-nose-up-target -0.35 --stair-nose-up-sigma 0.25
--stair-ref-track-scale 2.0 --stair-ref-path <npz> --stair-ref-sigma 0.35
```

## 已知结论（详见 ../../docs/10-平地楼梯混合训练经验-20261202.md）

- 30% 平地会稀释楼梯梯度，**平地奖励需缩放（0.25）**；
- 楼梯 env 不应参与航向反馈（保持原爬楼控制回路），只有平地 env 用 yaw 命令；
- `best-checkpoint` 只用于保存/交付，**不能作为下一次训练起点**。
