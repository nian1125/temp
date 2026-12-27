# v5-mainline · OPD 主流训练代码

**这是当前生产用的主流代码**（`paper` 控制器 + Pure GRPO 对照）。
消融版见 [`../v5-quality-v1/`](../v5-quality-v1/)。

## 与仓内其他快照的关系

| 目录 | controller | r̄T 来源 | 备注 |
|---|---|---|---|
| `v3paper/` | paper（**未生效**） | argmax | 论文公式版 |
| `v4real-m005/` | paper（生效） | **forced** 组级估计 | margin=-0.05 |
| **`v5-mainline/`** | **paper**（生效） | **forced** 组级估计 | margin=**+0.05**，含 `pure_grpo_guard` |
| `v5-quality-v1/` | **quality_v1** | **generate** 独立采样 | 消融，见该目录 README |

## 核心设计

OPD = GRPO + 特权教师蒸馏：

- **teacher** 看带红框标记目标区间的特权视频（`coarse_box_multi`），**student** 看干净视频
- **JSD 蒸馏**：沿 **student 生成的前缀**做 teacher-forced 前向（教师无梯度）
- **组级 adaptive controller（论文 Eq.5）**：
  ```
  λ_g = 0    if r̄T_g ≤ r̄S_g + margin   (教师无优势 → 不蒸馏)
      = 2    if r̄T_g >  r̄S_g 且该组全零   (dead group 且教师有优势 → 加倍)
      = 1    otherwise
  ```
- **dead-group rescue**：reward 分布死组时放大 JSD

## 关键参数

| 参数 | 值 |
|---|---|
| `--adaptive_controller` | `paper` |
| `--teacher_tiou_mode` | `forced`（在 student 已采样 completion 上做 teacher-forced argmax，**不生成**） |
| `--teacher_advantage_margin` | `+0.05` |
| `--controller_lambda_no_edge` / `--controller_lambda_dead` | `0.0` / `2.0` |
| `--kl_weight` | `1.0`（方法跑）/ `0.0`（纯 GRPO 对照） |
| `--dead_rescue_enabled` | `True`（方法跑）/ `False`（纯 GRPO） |
| `--num_generations` | 8 |
| `--teacher_strategy` | `coarse_box_multi` |

## 目录

```
zwz/
  trainer/opd_grpo_trainer.py    2184 行 · 核心 trainer
  trainer/pure_grpo_guard.py     纯 GRPO 守卫（防止误开蒸馏）
  train/train_opd_tvg.py         596 行 · 训练入口 + OPDArguments
  train/reward_funcs.py          reward 函数（tiou）
  data/tvg_opd_dataset.py        数据集（红蓝框渲染 / 特权视频）
scripts/
  run_opd_tvg.sh                 内层启动器（shell 参数解析 + 最终 python 命令）
  _v5_base.sh                    公共参数（kl_weight / controller / teacher_tiou_mode 等）
  train_sft_keep181.py           SFT 训练入口（造受损 base 用）
```

## 训练入口

```bash
bash scripts/run_opd_tvg.sh \
  --adaptive_controller paper \
  --teacher_tiou_mode forced \
  --teacher_advantage_margin 0.05 \
  --kl_weight 1.0 \
  --dead_rescue_enabled True
```

外层通常用 `run_timelens2_9b_train300v2.sh`（它 `source _v5_base.sh` 再调 `run_opd_tvg.sh`）。

## 纯 GRPO 对照

同 base / 同 lr / 同 steps，只改三项：

```bash
--kl_weight 0.0 --adaptive_controller off --dead_rescue_enabled False
```

`pure_grpo_guard.py` 会在启动时校验这三项，防止误开蒸馏。
