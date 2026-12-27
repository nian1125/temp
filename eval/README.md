# eval · 评测代码（v5 配套）

与 [`../v5-mainline/`](../v5-mainline/) / [`../v5-quality-v1/`](../v5-quality-v1/) 配套的评测脚本。
训练代码见那两个目录。

## 目录

```
scripts/
  batch_eval_tasklist.sh    评测主脚本：清单驱动 + 8 卡并行 + 显存/训练进程闸门
  f_auto_eval_b.sh          自动评测：等 ckpt → 等训练退出 → 拷本地盘 → 补文件 → 评 → 删副本
  d_setup_pg_v3s20.sh       幂等环境准备（纯 GRPO 对照用）
  oneclick_quality_v1.sh    quality_v1 消融一键启动（自测 → 部署 → 短跑 → 正式跑）
core/
  eval_dataloader.py        评测核心：视频解码 + 生成 + 写 jsonl
```

## 评测流程

```
batch_eval_tasklist.sh
  ├─ 训练进程闸门    pgrep train_opd_tvg.py → exit 6（保护在跑的训练）
  ├─ 显存闸门        任一卡 >20G → exit 4
  ├─ 内存闸门        可用内存 <90G → exit 3
  ├─ venv            venv-qwen35 → Temporal-ZwZ/venv → 系统 python
  ├─ cd TimeLens     固定切到共享盘代码目录
  ├─ 环境变量        min_tokens=64  total_tokens=14336  FPS=2
  └─ 逐条任务        <tag> <model_path> <dataset>
       └─ 8 worker 并行: eval_dataloader.py --index i --chunk 8
            └─ 写 {pred_path}_{index}.jsonl
```

**输出 jsonl 格式**（与 `compute_metrics.py` 兼容）：
```json
{"video.mp4>>>query>>>[gt]": {"timestamps": [[s, e]], "answers": "...", "duration": d}}
```

## f_auto_eval_b.sh · 自动评测

**用途**：某台机器训练完成后，在**同一台机器**上自动评测它的 ckpt。

```bash
# 只评 s75
STEPS="75" bash scripts/f_auto_eval_b.sh

# 倒序评 75 → 50 → 25
STEPS="75 50 25" bash scripts/f_auto_eval_b.sh

# 指定 run（关键字匹配 run 目录名）
RUN_KEY="pg-v3s20-lr67e7-75-20261228-0049" TAG_PREFIX="d2" STEPS="75 50 25" \
  bash scripts/f_auto_eval_b.sh
```

**自动做**：
1. 等 `checkpoint-<第一个 step>` 落盘（最多 `WAIT_MIN=30` 分钟）
2. **等训练进程完全退出** —— `batch_eval_tasklist.sh` 有 `pgrep train_opd_tvg.py → exit 6` 闸门，ckpt 落盘后训练可能还在收尾（写 `trainer_state` / 释放显存）
3. 再等 60s 让显存彻底释放（闸门检查 `>20G`）
4. 环境检查 + charades 视频可见性
5. 逐个 step：
   - 已评过（jsonl >1000 B）就跳过
   - **自动 rsync 共享盘 → 本地盘**（8 worker 读 ceph 只有 60MB/s，光加载就要 40 分钟）
   - 自动补 `preprocessor_config.json`（从 `processor_config.json` 的 `image_processor` 段拆出）
   - 自动设 `use_cache=True`（否则慢约 4 倍）、`eos_token_id=[248044, 248046]`
   - 校验 8 个文件齐全，不齐就跳过（不跑残缺模型）
   - 跑评测（8 worker，约 20 分钟）
   - 打印 `★ <tag> = <mIoU>`
   - 删本地副本释放空间
6. 汇总写到共享盘

**环境变量**：

| 变量 | 默认 | 说明 |
|---|---|---|
| `STEPS` | `75 50 25` | 要评的 step（倒序） |
| `RUN_KEY` | `rl-mix157c200s5-lr67e7-75-20261227-2108` | run 目录关键字 |
| `TAG_PREFIX` | `b` | 标签前缀 |
| `WAIT_MIN` | `30` | 等第一个 ckpt 的最长分钟数 |

**汇总文件**：`$SHARED/logs/f_auto_eval_<TAG_PREFIX>_<时间戳>.txt`

## checkpoint 评测前的必需修复

RL / SFT 的中途 checkpoint **不写** tokenizer / processor，评测前必须补：

```python
# 1. 从同族旧模型复制
for f in ('tokenizer.json', 'tokenizer_config.json',
          'processor_config.json', 'chat_template.jinja'):
    shutil.copy2(src / f, ckpt / f)

# 2. 从 processor_config.json 拆出 preprocessor_config.json
ip = json.loads((ckpt/'processor_config.json').read_text())['image_processor']
(ckpt/'preprocessor_config.json').write_text(json.dumps(ip, indent=2, ensure_ascii=False))

# 3. use_cache 必须 True（否则慢约 4 倍）
x = json.loads((ckpt/'config.json').read_text()); x['use_cache'] = True
(ckpt/'config.json').write_text(json.dumps(x, indent=2, ensure_ascii=False))

# 4. eos_token_id
g = json.loads((ckpt/'generation_config.json').read_text())
g['eos_token_id'] = [248044, 248046]
(ckpt/'generation_config.json').write_text(json.dumps(g, indent=2, ensure_ascii=False))
```

**缺 `preprocessor_config.json` 会报**：`OSError: Can't load image processor`

## d_setup_pg_v3s20.sh · 幂等环境准备

```bash
bash scripts/d_setup_pg_v3s20.sh              # 只检查 + 补齐
LAUNCH=1 bash scripts/d_setup_pg_v3s20.sh     # 补齐后启动
```

**先检查、有就跳过、只补缺的**：

| 检查项 | 有则 | 无则 |
|---|---|---|
| base `model.safetensors` | 跳过 rsync | 从共享盘 rsync |
| 8 个必需文件 | 报 `8/8 齐全` | 只补缺的 |
| `preprocessor_config.json` | — | 从 `processor_config.json` 拆出 |
| 启动脚本 | 跳过派生 | 从现有纯 GRPO 脚本派生 |
| `teacher_advantage_margin` | 已是 `0.05` 跳过 | `-0.05` → sed 成 `0.05` |
| `use_cache` / `eos_token_id` | 已对就跳过 | 改成正确值 |
| 有训练进程在跑 | 打印警告，**不启动** | 正常启动 |

**默认不启动**，必须显式加 `LAUNCH=1`。

## oneclick_quality_v1.sh · 消融一键启动

```bash
# 位置参数或环境变量都行
SKIP_SMOKE=1 bash scripts/oneclick_quality_v1.sh \
  /dockerdata/zhenjunchen/models/base-v3-s20 6.7e-7 -qv1-v3s20-75

# 或
BASE=... LR=... SUFFIX=... SKIP_SMOKE=1 bash scripts/oneclick_quality_v1.sh
```

**5 步**：
1. 前置检查（base / 256 视频 / 无 0 字节 / 无冲突进程 / 磁盘）
2. 解压 v3 包 + 跑三套测试（`verify_v2.py` 12 用例 / `test_gating.py` 52 项 / `test_argv.py` 33 项）
3. 备份主流（失败即退）→ 校验副本 → `install` 覆盖 → 核对无重复
4. 4 步短跑 + 核对 `[EFF-CFG]` + 打印 `[QV1]` / `[QV1-G]` / `[TGEN]`
5. 短跑通过 → 等人工确认 → `SKIP_SMOKE=1` 再跑起 75 步

> **位置参数优先**（`BASE="${1:-${BASE:-默认}}"`）—— 早期版本只读环境变量，导致位置参数被忽略。

## 已知坑

1. **不要 `^Z`（Ctrl+Z）** —— 会把前台 rsync 挂起成 `Stopped`，拷贝卡在半路。用 `Ctrl+C` 或一开始 `nohup ... &`。
2. **不要同时跑两个评测** —— 显存闸门会拒绝第二个（`拒绝启动: N 张卡显存已占 >20G`）。
3. **不要 copy 整个 TimeLens** —— 78G 里 `output/` 占 66G（训练输出，评测不需要）。`batch_eval_tasklist.sh` 自己会 `cd` 到共享盘。
4. **ckpt 必须在本地盘** —— 8 worker 读 ceph 只有 60 MB/s，光加载 18G 就要 40 分钟；拷到本地盘后 20 分钟出结果。
5. **`charades` 视频走符号链接** —— `data/TimeLens-Bench/videos/charades` → `/mnt/250T_ceph/zhenjunchen/data/TimelensBench/video_shards/charades/charades`（注意大小写 `TimelensBench`）。

## 评测参数（v5 统一）

```
dataset       charades-timelens / activitynet-timelens / qvhighlights-timelens
num_workers   8（activitynet 用 4，长视频）
min_tokens    64
total_tokens  14336
fps           2
chunk         8
耗时          约 20 分钟/ckpt（charades 3363 条）
```
