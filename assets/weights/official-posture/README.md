# 官方姿态权重（2026-12-02）

四个权重均为 **官方姿态带**（band ≥8/12、root ≥0.37、calf 在官方 p5–p95、禁深蹲），
训练地形是**精确单级台阶**（2 级、踏面 0.30 m），不是 17 cm 真实课程。

| 目录 | 高度 | `stair_reached_1` | band | root | 用途 |
|---|---|---|---|---|---|
| `v72m_b3_h7/` | 7 cm | 0.90 | 10/12 | 0.377 | 最稳的官方姿态爬楼 |
| `v72m_b4_h8/` | 8 cm | 0.59 | 8/12 | 0.371 | 高度阶梯中间点 |
| `v77_b3_h90/` | **9.0 cm** | 0.57 | 9/12 | 0.370 | **官方姿态最高过级** |
| `v87_b6/` | 7 cm + 30% 平地 | 0.72 | 10/12 | 0.381 | 平地/楼梯混合训练最好块 |

## 目录内容

```
<name>/
  model_*.pt           训练 ckpt
  onnx/policy.onnx     ONNX（含 export.json：leg_alpha 0.60 / wheel cap 0.65）
  onnx/export.json
  rc_min_fast.json     真实课程 fast 验收
  rc_min_slow.json     真实课程 slow 验收（0.25 m/s、phase2 ×0.6）
  train_config.json    训练配置（含奖励/约束/场景）
  climb_200hz.csv      22 s 楼梯回放（200 Hz）
  band_report.txt      姿态带报告（band / root / calf / hip）
```

## 说明

- 这些权重在 **17 cm 真实课程上是 core 0/4**（预期：它们只练到 7–9 cm）；
- 9.5 cm 尝试的最好成功率 0.42，未过级，未归档；
- 评测命令见 `docs/11-权重归档与验收-20261202.md`。
