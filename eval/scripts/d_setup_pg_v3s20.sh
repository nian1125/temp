#!/usr/bin/env bash
# =============================================================================
# d 机器 · 纯 GRPO 对照(base v3 s20) —— 幂等: 先检查, 有就跳过, 只补缺的
#
# 用法:
#   bash /mnt/250T_ceph/zhenjunchen/code/Temporal-ZwZ-v5/scripts/d_setup_pg_v3s20.sh          # 只检查+补齐
#   LAUNCH=1 bash .../d_setup_pg_v3s20.sh                                                    # 补齐后启动
# =============================================================================
set -uo pipefail

SH=/mnt/250T_ceph/zhenjunchen
LOC=/dockerdata/zhenjunchen/code/Temporal-ZwZ-v5
BASE=/dockerdata/zhenjunchen/models/base-v3-s20
SRC_BASE=$SH/models/sft-mix157-c200-lr25e7/checkpoint-20
SCRIPT=$LOC/scripts/run_pg_v3s20.sh
LOGDIR=$SH/logs

say(){ echo "[$(date '+%F %T')] $*"; }
die(){ say "FATAL: $*"; exit 1; }

say "==================== d 纯 GRPO 幂等准备 ===================="

# ---------- 1. base ----------
say "---- 1. base v3 s20 ----"
NEED=(
  model.safetensors config.json generation_config.json
  tokenizer.json tokenizer_config.json processor_config.json
  preprocessor_config.json chat_template.jinja
)
if [ -s "$BASE/model.safetensors" ]; then
  say "  · base 已存在, 跳过 rsync"
else
  say "  · base 缺失 → rsync"
  mkdir -p "$BASE"
  rsync -a --exclude 'optimizer.pt' --exclude 'global_step*' --exclude 'rng_state*' \
    "$SRC_BASE"/ "$BASE"/ || die "rsync base 失败"
fi

MISSING=()
for f in "${NEED[@]}"; do
  [ -s "$BASE/$f" ] || MISSING+=("$f")
done
if [ ${#MISSING[@]} -eq 0 ]; then
  say "  ✅ 8/8 文件齐全"
else
  say "  · 缺 ${#MISSING[@]} 个: ${MISSING[*]}"
  # preprocessor_config.json 可从 processor_config.json 拆出来
  if [[ " ${MISSING[*]} " == *" preprocessor_config.json "* ]] && [ -s "$BASE/processor_config.json" ]; then
    python3 - "$BASE" <<'PY'
import json, sys
from pathlib import Path
c = Path(sys.argv[1])
ip = json.loads((c / 'processor_config.json').read_text()).get('image_processor')
if ip:
    (c / 'preprocessor_config.json').write_text(json.dumps(ip, indent=2, ensure_ascii=False))
    print('    ✅ preprocessor_config.json 已拆出')
PY
  fi
  # 其余从共享盘补
  for f in "${MISSING[@]}"; do
    [ "$f" = "preprocessor_config.json" ] && continue
    [ -s "$SRC_BASE/$f" ] && cp -v "$SRC_BASE/$f" "$BASE/" && say "    ✅ 补 $f"
  done
  # 复检
  MISSING=()
  for f in "${NEED[@]}"; do [ -s "$BASE/$f" ] || MISSING+=("$f"); done
  [ ${#MISSING[@]} -eq 0 ] || die "还是缺: ${MISSING[*]}"
  say "  ✅ 补齐后 8/8"
fi
du -sh "$BASE" | sed 's/^/  大小: /'

# config 检查(use_cache / eos)
python3 - "$BASE" <<'PY'
import json, sys
from pathlib import Path
c = Path(sys.argv[1])
x = json.loads((c / 'config.json').read_text())
g = json.loads((c / 'generation_config.json').read_text())
uc, eos = x.get('use_cache'), g.get('eos_token_id')
print(f'  use_cache={uc}  eos={eos}')
if uc is not True:
    x['use_cache'] = True
    (c / 'config.json').write_text(json.dumps(x, indent=2, ensure_ascii=False))
    print('    ✅ use_cache 改为 True')
if eos != [248044, 248046]:
    g['eos_token_id'] = [248044, 248046]
    (c / 'generation_config.json').write_text(json.dumps(g, indent=2, ensure_ascii=False))
    print('    ✅ eos_token_id 改为 [248044, 248046]')
PY

# ---------- 2. 脚本 ----------
say "---- 2. 启动脚本 ----"
if [ -s "$SCRIPT" ]; then
  say "  · $SCRIPT 已存在, 跳过派生"
else
  if [ -f "$LOC/scripts/run_pg_mix157c200s5.sh" ]; then
    cp "$LOC/scripts/run_pg_mix157c200s5.sh" "$SCRIPT"
    say "  ✅ 从 run_pg_mix157c200s5.sh 派生"
  elif [ -f "$LOC/scripts/run_timelens2_9b_puregrpo_train300v2.sh" ]; then
    cp "$LOC/scripts/run_timelens2_9b_puregrpo_train300v2.sh" "$SCRIPT"
    sed -i 's|^  --name_suffix |  --learning_rate "${V5_LR:-6.7e-7}" \\\n  --name_suffix |' "$SCRIPT"
    say "  ✅ 从 puregrpo 主脚本派生 + 注入 lr"
  else
    die "找不到纯 GRPO 脚本"
  fi
fi

# margin 统一 +0.05(幂等: 已是 0.05 就跳过)
if grep -q -- '--teacher_advantage_margin -0.05' "$SCRIPT" 2>/dev/null; then
  sed -i 's|--teacher_advantage_margin -0.05|--teacher_advantage_margin 0.05|' "$SCRIPT"
  say "  ✅ margin -0.05 → 0.05"
elif grep -q -- '--teacher_advantage_margin 0.05' "$SCRIPT" 2>/dev/null; then
  say "  · margin 已是 0.05, 跳过"
else
  say "  ⚠️ 脚本里没找到 teacher_advantage_margin, 需人工确认"
fi

say "  关键行:"
grep -nE 'learning_rate|name_suffix|teacher_advantage_margin' "$SCRIPT" | sed 's/^/    /'
bash -n "$SCRIPT" || die "脚本语法错"
say "  ✅ bash -n OK"

# ---------- 3. 环境 ----------
say "---- 3. 环境 ----"
NV=$(ls /dockerdata/zhenjunchen/data/PICK_train300v2/videos 2>/dev/null | wc -l)
NZ=$(find /dockerdata/zhenjunchen/data/PICK_train300v2/videos -size 0 2>/dev/null | wc -l)
say "  视频 $NV 个, 0 字节 $NZ 个"
[ "$NV" -eq 256 ] || say "  ⚠️ 视频数不是 256"
[ "$NZ" -eq 0 ]   || say "  ⚠️ 有 0 字节视频"
ln -sfn /dockerdata/zhenjunchen/data/PICK_train300v2 /dockerdata/zhenjunchen/PICK_train300v2 2>/dev/null
du -sh /dockerdata/zhenjunchen/teacher_cache* 2>/dev/null | sed 's/^/  /'
[ -d /dockerdata/zhenjunchen/venv-qwen35 ] || die "venv 不存在"
say "  ✅ venv"

if pgrep -f 'train_opd_tvg.py' >/dev/null 2>&1; then
  say "  ⚠️ 已有训练进程在跑:"
  pgrep -af '[t]rain_opd_tvg' | head -3 | sed 's/^/    /'
  [ "${LAUNCH:-0}" = "1" ] && die "有训练在跑, 不启动"
fi
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | head -3 | sed 's/^/  GPU /'
df -h /dockerdata | tail -1 | sed 's/^/  /'

# ---------- 4. 启动 ----------
if [ "${LAUNCH:-0}" != "1" ]; then
  say "==================== 检查完成(未启动) ===================="
  say "确认无误后: LAUNCH=1 bash $0"
  exit 0
fi

say "---- 4. 启动 ----"
source /dockerdata/zhenjunchen/restore_env.sh
LOG=$LOGDIR/pg_v3s20_lr67e7_$(date +%H%M%S).log
nohup env PYTHONUNBUFFERED=1 OPD_SAVE_FROM_STEP=0 \
  OPD_NUM_WORKERS=0 OPD_MAX_VIDEO_LEN=240 \
  T300V2_ANNO=$SH/data/PICK_train300v2/h20_local/v5_train.jsonl \
  T300V2_REF=$SH/data/PICK_train300v2/h20_local/v5_ref.jsonl \
  TL2_MODEL_PATH="$BASE" \
  V5_LR=6.7e-7 \
  V5_MAX_STEPS=75 V5_SAVE_STEPS=25 \
  V5_NAME_SUFFIX="-pg-v3s20-lr67e7-75" \
  bash "$SCRIPT" > "$LOG" 2>&1 < /dev/null &

say "  PID=$!"
say "  日志=$LOG"
say "  (5 分钟后核对, 或看下面的提示)"
say "==================== 启动完成 ===================="
say "核对命令:"
cat <<EOF
LOG=\$(ls -t $LOGDIR/pg_v3s20_lr67e7_*.log | head -1)
grep -aE 'FATAL|Traceback|检测到已有训练进程|No such file|Unknown option' "\$LOG"
grep -o -- "'--model_name_or_path', '[^']*'" "\$LOG" | head -1
grep -o -- "'--learning_rate', '[^']*'" "\$LOG" | head -1
grep -o -- "'--kl_weight', '[^']*'" "\$LOG" | head -1
grep -o -- "'--adaptive_controller', '[^']*'" "\$LOG" | head -1
grep -o -- "'--dead_rescue_enabled', '[^']*'" "\$LOG" | head -1
grep -o -- "'--teacher_advantage_margin', '[^']*'" "\$LOG" | head -1
tr '\\r' '\\n' < "\$LOG" | grep -aoE "[0-9]+/75 \\[[^]]*\\]" | tail -1
EOF
