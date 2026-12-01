# 姿态对比证据索引

| 权重 | slow | band（stopline） | calf（FL/FR/RL/RR） | 原始数据位置（L40） |
|---|---|---|---|---|
| v52b_0-25 | 7/8 | 4/12 | −2.03/−2.27/−2.33/−2.13 | `runs/merge-v52b/0-25/`（rc_min_slow.json、process_audit.json、climb_200hz.csv） |
| v52b_25-50 | 7/8 | 6/12 | −1.99/−2.25/−2.19/−2.03 | `runs/merge-v52b/25-50/` |
| v52b_75-100 | 8/8（vy 擦边） | — | −1.97/−2.23/−2.18/−2.03 | `runs/merge-v52b/75-100/` |
| v56p（姿态优先） | 0/8 | 10/12 | −1.84/−1.16/−1.27/−1.37 | `runs/posture-stair/`（L40，块0-2） |
| hipcalf-anneal 块0 | 7/8 | 4/12 | −2.03/−2.26/−2.33/−2.12 | `runs/hipcalf-anneal/0-10/` |

口径：slow = `rc_min_accept.py --climb-vx 0.25 --full-vx 0.25 --phase2-scale 0.6`；band = stopline 定义（4 腿 × hip/thigh/calf，楼梯回放均值）。
