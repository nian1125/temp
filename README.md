# DTP / OPSD 训练代码存档

本仓库存放两个最佳 checkpoint 对应的训练代码快照。

## 目录对应关系

| 目录 | 对应 run | 评测 (Charades mIoU) | 说明 |
|---|---|---|---|
| `v3paper/` | `fixed-all-152-v3paper-s225` @ ckpt-100 | **55.93** 🥇 | v3 论文公式版（controller 未生效） |
| `v4real-m005/` | `v4real-m005-20260919-2029` @ ckpt-125 | **55.87** 🥈 | v4：controller 真正生效（forced 组级估计 + margin=-0.05） |

## 方法概要

OPD（On-policy Privileged Distillation）= GRPO + 特权教师蒸馏：

- teacher 看带红框标记目标区间的特权视频（`coarse_box_multi`，zoom_expand=1.5），student 看干净视频
- JSD 蒸馏 + 组级 adaptive controller（Eq.5：teacher 无优势的组 λ=0 不蒸馏，dead group 有优势 λ=2 加倍）
- v4 相对 v3 的修复：controller 的 r̄T 改用 teacher-forced 组级估计（shuffle 前聚合），skip_zero 全卡一致化防 NCCL 死锁

## 关键训练配置（两版一致）

- 基座：`TimeLens-Qwen3-VL-8B-SFT`
- 数据：`train_reviewed_152.jsonl`（152 条，Charades 来源）
- 8×H20，deepspeed zero2_offload，`num_generations=8`，`steps_per_generation=4`，lr=1e-6 constant，`max_steps=225`

## 依赖

- TimeLens 基座代码：https://github.com/JungleGym/TimeLens
- 环境（H20 + python3.12 venv）：torch 2.x / transformers / trl 0.19.1 / deepspeed 0.19.2 / decord / qwen-vl-utils / flash-attn

## 训练入口

```bash
bash scripts/run_opd_tvg_h20_v4_controller.sh   # v4real-m005
# v3paper 见 v3paper/scripts/ 与 README_V3_SNAPSHOT.md
```

各子目录内的 README（`README_V3_SNAPSHOT.md` / `README_V4.md`）有该版的详细实验记录。

## 训练数据（`data/`）

| 文件 | 条数 | 说明 |
|---|---|---|
| `data/train_reviewed_152.jsonl` | 152 | 两个最佳 ckpt 的训练集（Charades 来源，人工 reviewed） |
| `data/train_reviewed_393_charades_style.jsonl` | 393 | 扩展训练集（charades-style 标注，含 2 条 span 越界已修复） |

每行含 `video_path / query / span / duration / source`；视频本体较大未上传（来源 TimeLens-100K）。

---

## v5 快照（2026-12-27 新增）

| 目录 | controller | r̄T 来源 | 说明 |
|---|---|---|---|
| [`v5-mainline/`](v5-mainline/) | `paper` | `forced` 组级估计 | **当前主流生产代码**，margin=+0.05，含 `pure_grpo_guard` |
| [`v5-quality-v1/`](v5-quality-v1/) | **`quality_v1`** | **`generate` 独立采样** | **消融**：三档权重 + 技术失败关闭蒸馏 + hybrid 降本 |

两者 **base / lr / steps / 数据完全相同**，只差控制器与教师打分方式，
用于对照「独立 generate 打分 + quality_v1 三档权重」是否优于「forced 打分 + paper 二档」。

详见各目录 README。

---

## 评测代码（2026-12-28 新增）

| 目录 | 内容 |
|---|---|
| [`eval/`](eval/) | v5 配套评测：`batch_eval_tasklist.sh`（主脚本）+ `f_auto_eval_b.sh`（自动评测）+ `d_setup_pg_v3s20.sh`（幂等准备）+ `oneclick_quality_v1.sh`（消融一键启动）+ `eval_dataloader.py`（核心） |

详见 [`eval/README.md`](eval/README.md) —— 含 checkpoint 评测前的必需修复（补 tokenizer/processor、拆 `preprocessor_config.json`、`use_cache=True`）和 5 个已知坑。
