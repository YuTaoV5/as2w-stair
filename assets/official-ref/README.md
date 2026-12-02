# 官方楼梯参考轨迹（log_ori 193050）

来源：`X:\Items\as2w-ultra\01-参考项目\log_ori\20261130-193050_official-capture/low_capture_fast.log`（500 Hz 状态）。

| 文件 | 内容 |
|---|---|
| `factory_stair_cycle_193050.npz` | **一个完整爬楼周期**：2.1 s、50 Hz、106 帧（含首帧回环）；`q12`（12 腿关节，模型顺序 FL/FR/RL/RR）+ `wheel_dq`（4 轮速）+ `pitch_deg` |
| `factory_stair_cycle_193050.json` | 元信息（窗口、均值、pitch 范围） |
| `factory_stair_ref_193050.npz` | 5–50 s 全程楼梯段（2250 帧，50 Hz），用于按需切窗口 |
| `factory_stair_ref_193050.json` | 元信息 + hip/calf 均值校验 |
| `factory_stair_ref_193050.csv` | 同上，CSV 便于外部工具读取 |

## 校验（与官方基准 §2 一致）

- hip 均值：FL −0.177 / FR +0.173 / RL −0.171 / RR +0.188；
- calf 均值：−1.42 ~ −1.47；
- pitch：−32.3° ~ +15.7°（cycle 窗口 −26.4° ~ +0.4°，即鼻子上仰爬升段）。

## 用途

训练侧 `--stair-ref-track-scale 2.0 --stair-ref-path <npz> --stair-ref-sigma 0.35` 的输入，
奖励 `exp(−mean((q−q_ref)²)/σ²)`，只在"楼梯 + 前进"生效。
实测：8 cm 成功率 0.55→0.59，9 cm 以上无显著增益（见 `docs/09-官方姿态爬楼阶段结论-20261202.md`）。
