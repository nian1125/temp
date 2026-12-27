# v5-quality-v1 · 消融训练代码（quality_v1 控制器 + generate 教师打分）

**这是消融版**，主流代码见 [`../v5-mainline/`](../v5-mainline/)。
两者 **base / lr / steps / 数据完全相同**，只差**控制器**和**教师打分方式**。

## 相对主流的两处改动

### 1. 教师能力评估：`forced` → `generate`

| 模式 | 做法 | 问题 |
|---|---|---|
| `forced`（主流） | 在 student 已采样的 completion 上做 teacher-forced argmax | **被 student 前缀锚定**，r̄T 偏向 r̄S，测不出教师真实定位能力 |
| **`generate`**（本消融） | 教师用红蓝框视频**独立采样 8 次**，与学生**相同采样参数 + 相同 tIoU 计算**，取组平均 | 语义干净 |
| `generate` + `hybrid` | 仅对 **all-zero 组** generate，其余走 forced | 降成本 |

**JSD 蒸馏逻辑完全不变** —— 仍用学生前缀做 teacher-forced 前向。
`generate` 的 rollout **只喂控制器，不进 JSD loss**。

防 OOM：
- `--teacher_rollout_batch` 分批（prompt 约 14k token，峰值显存 ×nb）
- **OOM 自适应回退**：chunk 砍半重试，砍到 `--teacher_gen_min_chunk` 才放弃该组；
  回退后**同步缩小本组后续 chunk**（否则下一批又用回大尺寸）
- 跨卡 `gather_object` 归并 (group_key → sum, count)，保证所有卡看到同一个 r̄T

### 2. 新增 `quality_v1` 控制器（保留 `paper`）

```python
# T = 教师组平均 tIoU (generate 口径)   S = 学生组平均 tIoU
if T <= S + margin  or  T < t_min:        # 优先级 1
    weight = 0.0
elif student_all_zero and T >= t_dead:    # 优先级 2
    weight = 2.0
else:
    weight = 1.0
```

**三个阈值全部可配置**：

| 参数 | 默认 |
|---|---|
| `--quality_v1_margin` | `0.05` |
| `--quality_v1_t_min` | `0.4` |
| `--quality_v1_t_dead` | `0.6` |
| `--quality_v1_lambda_{no_edge,normal,dead}` | `0.0` / `1.0` / `2.0` |

**权重只应用一次**：走 `_lam_in` 分支，与 `dead_rescue` 是 **`elif` 互斥**，
不会和 `dead_rescue_multiplier` 重复加权。

**教师评分失败 → 关闭该组蒸馏**：
`quality_v1` **始终**创建长度 = 本地展开行数的显式全零权重；
任何缺失 / 失败 / NaN / 越界都表现为"关闭蒸馏"，**绝不退化成未加权均值**。
缺必要字段 / 维度错位**直接 raise**（不用 `min()` 静默截短）。

**合法答错 vs 技术失败分开**：`_valid` 掩码 + `score_source`（0=generate / 1=forced / 2=failed）。

## 新增日志

7 个 metric 键（写入 `_metrics`，整批权重为 0 时照常记账）：

| 键 | 含义 |
|---|---|
| `qv1_teacher_tiou` | 教师真实组平均 tIoU |
| `qv1_student_tiou` | 学生真实组平均 tIoU |
| `qv1_ability_gap` | T − S |
| `qv1_w0_frac` / `qv1_w1_frac` / `qv1_w2_frac` | 三档权重全局占比 |
| `qv1_teacher_failed_frac` | 教师评分失败（关闭蒸馏）占比 |

stdout 逐组明细（前 3 步）：
```
[QV1] step=0 组=8 有效=8 T=0.5143 S=0.4008 gap=+0.1134 | 本批 w0=0.500 w1=0.500 w2=0.000 fail=0.000
[QV1-G] g=0 T=0.7580 S=0.4841 az=0 src=0 valid=1 -> w=1.0
```

**统计口径**：按**唯一 rollout 组 ID** 跨卡 `gather_object` 归并（`gkey` 去重），
不把同组 8 个回答当 8 组；批次与累计分开；T/S/gap 在**同一有效子集**计算。

## 启动

```bash
bash run_ablation_quality_v1.sh <BASE> <LR> <SUFFIX>
# 例: bash run_ablation_quality_v1.sh /dockerdata/.../mix157c200-s5 6.7e-7 -qv1-gen-75
```

**首次 rollout 会打印 `[EFF-CFG]`** —— 读自**已实例化的 trainer / args / 调度器**
（代码路径、base、lr、scheduler 实例类型、warmup、实际 lr、9 个消融参数），
不依赖外层 shell echo。

> ⚠️ 已知：早期版本 `run_opd_tvg.sh` 硬编码 `learning_rate=1e-6` / `warmup_steps=0`，
> 外层 `V5_LR` / `V5_WARMUP` 传不进去。`quality_v2_fix.patch` 已修（显式传参 + `${V5_LR:?}` 强制）。
> **启动后务必核对 `[EFF-CFG]` 的 lr**。

## 测试

```bash
python3 verify_v2.py <path/to/ablation_quality_v1_1227_v2.zip>   # 12 分流用例 + 3 启动场景
python3 test_gating.py    # 52 项：门控回归 + 边界 + 结构
python3 test_argv.py      # 33 项：启动链 argv + entry 守卫
```

结果见 `test_results/`。**这些是隔离逻辑验证（NumPy 替身 / 模拟父类），
不是多卡训练实测。**

## 目录

```
zwz/trainer/opd_grpo_trainer.py    2620 行（主流 2184 行 + 消融）
zwz/train/train_opd_tvg.py         596 行（+9 个 OPDArguments 字段）
scripts/run_opd_tvg.sh             +9 参数三处接通 + lr_scheduler_type 可配
run_ablation_quality_v1.sh         外层启动器
quality_v2_fix.patch               第二次复核的修复（基于 v2 源码）
ablation_*.patch                   相对主流的 diff（3 个）
apply_patch.py / fix_review.py / fix_scripts.py    补丁生成脚本（可复现）
test_gating.py / test_argv.py / verify_v2.py
test_results/                      测试输出
```

## 修复历史

| 版本 | 问题 |
|---|---|
| v1 | 首版消融 |
| v2 | 补 9 参数、`_print_effective_config`、OOM 回退、hybrid 分流、组级统计 |
| **v3** | **修 v2 复核发现的 bug**：`apply_patch.py` 被重复执行导致 qv1 块/初始化/指标重复，**旧块覆盖新算的权重**（T=NaN 时 λ 被覆盖成 1）；`paper`/`off` 首次运行抛 `UnboundLocalError`；外层 LR/steps/warmup 传不进最终命令 |

v3 的 `git apply --check` 在干净 v2 上通过，重复已全部消除。

## 约束

- ✅ `paper` 控制器判定**逐字未改**；`dead_rescue` 分支**逐字未改**
- ✅ `teacher_tiou_mode` 默认仍 `argmax`、`adaptive_controller` 默认仍 `off`
- ✅ 算法参数未调：`0.05 / 0.4 / 0.6 / 0.0 / 1.0 / 2.0`
- ✅ 不传新参数 = 主流行为
