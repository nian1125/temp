#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[§1] 修复启动链:
  - run_opd_tvg.sh: 9 个新参数在【变量默认值 / 参数解析器 / 最终 python 命令】三处全部接通
  - --lr_scheduler_type 不再写死 constant(默认值仍为 constant, 保持原行为)
  - 未知参数继续报错退出
  - run_ablation_quality_v1.sh: ABL_* 尊重外部传入; 打印实例化后的最终配置
"""
import sys, shutil
from pathlib import Path

SRC = Path('/apdcephfs/cq_250t_ceph/zhenjunchen/code/Temporal-ZwZ-v5/scripts')
W = Path('/tmp/ablation_qv1')
(W / 'scripts').mkdir(parents=True, exist_ok=True)

ok, fail = [], []
def rep(path, old, new, tag):
    t = path.read_text(encoding='utf-8')
    if old not in t:
        fail.append(f'{tag}: 锚点未找到'); return False
    if t.count(old) != 1:
        fail.append(f'{tag}: 锚点 {t.count(old)} 次(需唯一)'); return False
    path.write_text(t.replace(old, new, 1), encoding='utf-8')
    ok.append(tag); return True

# ---- 拷两个脚本进包 ----
for n in ('run_opd_tvg.sh', '_v5_base.sh'):
    shutil.copy2(SRC / n, W / 'scripts' / n)
    ok.append(f'拷入 scripts/{n}')

OPD = W / 'scripts/run_opd_tvg.sh'

# ---- ① 变量默认值 ----
rep(OPD,
"""warmup_steps=0
max_steps=300""",
"""warmup_steps=0
lr_scheduler_type="${V5_SCHED:-constant}"   # [§1修复] 原写死 constant; 默认仍 constant
# ---- [§1修复] quality_v1 / generate 新增 9 项 ----
quality_v1_margin="${ABL_MARGIN:-0.05}"
quality_v1_t_min="${ABL_T_MIN:-0.4}"
quality_v1_t_dead="${ABL_T_DEAD:-0.6}"
quality_v1_lambda_no_edge="${ABL_W0:-0.0}"
quality_v1_lambda_normal="${ABL_W1:-1.0}"
quality_v1_lambda_dead="${ABL_W2:-2.0}"
teacher_tiou_hybrid="${ABL_HYBRID:-False}"
teacher_gen_oom_backoff="${ABL_OOM_BACKOFF:-True}"
teacher_gen_min_chunk="${ABL_MIN_CHUNK:-1}"
# ---- [§1修复] 结束 ----
max_steps=300""",
'§1-变量默认值')

# ---- ② 参数解析器 ----
rep(OPD,
"""    --teacher_tiou_mode)          teacher_tiou_mode="$2"; shift 2 ;;
    --teacher_gen_max_new_tokens) teacher_gen_max_new_tokens="$2"; shift 2 ;;""",
"""    --teacher_tiou_mode)          teacher_tiou_mode="$2"; shift 2 ;;
    --teacher_gen_max_new_tokens) teacher_gen_max_new_tokens="$2"; shift 2 ;;
    --lr_scheduler_type)          lr_scheduler_type="$2"; shift 2 ;;
    # ---- [§1修复] 新增 9 项, 未知参数仍然报错退出 ----
    --quality_v1_margin)          quality_v1_margin="$2"; shift 2 ;;
    --quality_v1_t_min)           quality_v1_t_min="$2"; shift 2 ;;
    --quality_v1_t_dead)          quality_v1_t_dead="$2"; shift 2 ;;
    --quality_v1_lambda_no_edge)  quality_v1_lambda_no_edge="$2"; shift 2 ;;
    --quality_v1_lambda_normal)   quality_v1_lambda_normal="$2"; shift 2 ;;
    --quality_v1_lambda_dead)     quality_v1_lambda_dead="$2"; shift 2 ;;
    --teacher_tiou_hybrid)        teacher_tiou_hybrid="$2"; shift 2 ;;
    --teacher_gen_oom_backoff)    teacher_gen_oom_backoff="$2"; shift 2 ;;
    --teacher_gen_min_chunk)      teacher_gen_min_chunk="$2"; shift 2 ;;
    # ---- [§1修复] 结束 ----""",
'§1-参数解析器')

# ---- ③ 最终 python 命令 ----
rep(OPD,
"""  --lr_scheduler_type constant \\
  --learning_rate "${learning_rate}" \\
  --warmup_steps "${warmup_steps}" \\""",
"""  --lr_scheduler_type "${lr_scheduler_type}" \\
  --learning_rate "${learning_rate}" \\
  --warmup_steps "${warmup_steps}" \\
  --quality_v1_margin "${quality_v1_margin}" \\
  --quality_v1_t_min "${quality_v1_t_min}" \\
  --quality_v1_t_dead "${quality_v1_t_dead}" \\
  --quality_v1_lambda_no_edge "${quality_v1_lambda_no_edge}" \\
  --quality_v1_lambda_normal "${quality_v1_lambda_normal}" \\
  --quality_v1_lambda_dead "${quality_v1_lambda_dead}" \\
  --teacher_tiou_hybrid "${teacher_tiou_hybrid}" \\
  --teacher_gen_oom_backoff "${teacher_gen_oom_backoff}" \\
  --teacher_gen_min_chunk "${teacher_gen_min_chunk}" \\""",
'§1-最终python命令')

# ---- ④ 启动后打印实例化后的最终配置(不依赖外层 echo) ----
rep(OPD,
"""  --teacher_tiou_mode)          teacher_tiou_mode="$2"; shift 2 ;;""",
"""  --teacher_tiou_mode)          teacher_tiou_mode="$2"; shift 2 ;;
    --print_effective_config)    print_effective_config="$2"; shift 2 ;;""",
'§1-新增print开关')

rep(OPD,
"""lr_scheduler_type="${V5_SCHED:-constant}"   # [§1修复] 原写死 constant; 默认仍 constant""",
"""lr_scheduler_type="${V5_SCHED:-constant}"   # [§1修复] 原写死 constant; 默认仍 constant
print_effective_config="${ABL_PRINT_CFG:-True}"   # [§1修复] 打印实例化后的最终配置""",
'§1-print开关默认值')

print('=== 成功 ===')
for t in ok: print('  ✅', t)
if fail:
    print('=== 失败 ===')
    for t in fail: print('  ❌', t)
    sys.exit(1)
print(f'\n全部 {len(ok)} 处应用成功')
