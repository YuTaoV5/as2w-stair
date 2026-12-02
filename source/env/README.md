# source/env —— 地形库（2026-12-02 补充）

| 文件 | 作用 |
|---|---|
| `step_terrain_lib.py` | 单级台阶地形（`StepCfg`）：精确高度 `step_min == step_height`、多级 riser、踏面宽度；v72–v90 的楼梯课程都用它 |
| `real_course_terrain_lib.py` | 真实楼梯课程地形（4 级 17/15/15/13 cm + 平台 + 3 m 斜坡），仅作验收/迁移实验用 |

训练与验收的其余代码见 `../scripts/`（源码快照）与 `../../runtime/himloco-20261202/`（可运行快照）。
