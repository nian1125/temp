#!/usr/bin/env bash
# =============================================================================
# f 机器 · 自动评测 b 的方法跑 ckpt(75 → 50 → 25)
#
# 用法:
#   bash /mnt/250T_ceph/zhenjunchen/code/Temporal-ZwZ-v5/scripts/f_auto_eval_b.sh
#
# 自动做:
#   1. 等 b 的 ckpt-75 落盘(最多等 30 分钟)
#   2. 逐个: 共享盘 → 本地盘(自动 copy) → 补 preprocessor/use_cache/eos
#           → 评测 → 读结果 → 删本地副本
#   3. 汇总写到共享盘
#
# 可选环境变量:
#   STEPS="75 50 25"     要评的 step(倒序)
#   RUN_KEY=...          run 目录关键字(默认 rl-mix157c200s5-lr67e7-75-20261227-2108)
#   TAG_PREFIX=b         标签前缀
#   WAIT_MIN=30          等 ckpt-75 的最长分钟数
# =============================================================================
set -uo pipefail

SH=/mnt/250T_ceph/zhenjunchen
O=$SH/code/Temporal-ZwZ-v5/output/opd-grpo
TL=$SH/code/TimeLens
DBG=$SH/code/Temporal-ZwZ/debug
TMP=/dockerdata/zhenjunchen/models/eval_tmp

RUN_KEY="${RUN_KEY:-rl-mix157c200s5-lr67e7-75-20261227-2108}"
TAG_PREFIX="${TAG_PREFIX:-b}"
STEPS="${STEPS:-75 50 25}"
WAIT_MIN="${WAIT_MIN:-30}"
SUMMARY=$SH/logs/f_auto_eval_${TAG_PREFIX}_$(date +%Y%m%d_%H%M%S).txt

say(){ echo "[$(date '+%F %T')] $*" | tee -a "$SUMMARY"; }
die(){ say "FATAL: $*"; exit 1; }

say "==================== f 自动评测 ${TAG_PREFIX} ===================="
say "run 关键字 : $RUN_KEY"
say "steps      : $STEPS"
say "汇总       : $SUMMARY"

RUN_DIR=$(ls -d $O/*${RUN_KEY} 2>/dev/null | head -1)
[ -n "$RUN_DIR" ] || die "找不到 run 目录: $O/*${RUN_KEY}"
say "run 目录   : $(basename "$RUN_DIR")"

# ---------- 1. 等第一个 step 落盘 ----------
FIRST=$(echo "$STEPS" | awk '{print $1}')
say "---- 1. 等 ckpt-$FIRST 落盘(最多 ${WAIT_MIN} 分钟) ----"
for i in $(seq 1 $((WAIT_MIN * 3))); do
  if [ -s "$RUN_DIR/checkpoint-$FIRST/model.safetensors" ]; then
    say "  ✅ ckpt-$FIRST 已就绪"
    break
  fi
  # 训练是否还在跑
  if ! pgrep -f 'train_opd_tvg.py' >/dev/null 2>&1; then
    if [ ! -s "$RUN_DIR/checkpoint-$FIRST/model.safetensors" ]; then
      say "  ⚠️ 训练已结束但 ckpt-$FIRST 不存在, 继续等 60s 确认"
      sleep 60
      [ -s "$RUN_DIR/checkpoint-$FIRST/model.safetensors" ] || die "ckpt-$FIRST 始终没出现"
      break
    fi
  fi
  [ $((i % 6)) -eq 1 ] && say "  等待中... (${i}/$((WAIT_MIN*3)))"
  sleep 20
done
[ -s "$RUN_DIR/checkpoint-$FIRST/model.safetensors" ] || die "超时: ckpt-$FIRST 没落盘"

# ---------- 1b. 等训练进程完全退出 ----------
# batch_eval_tasklist.sh 有"训练进程保护"闸门(pgrep train_opd_tvg.py → exit 6),
# ckpt 落盘后训练可能还在收尾(写 trainer_state / 释放显存), 必须等它彻底退出。
say "---- 1b. 等训练进程完全退出 ----"
for i in $(seq 1 90); do
if ! pgrep -f 'train_opd_tvg.py' >/dev/null 2>&1; then
  say "  ✅ 训练进程已退出"
  break
fi
[ $((i % 6)) -eq 1 ] && say "  训练还在收尾... (${i}/90)"
sleep 20
done
if pgrep -f 'train_opd_tvg.py' >/dev/null 2>&1; then
say "  ⚠️ 30 分钟后训练进程仍在, 强行继续(评测可能被闸门拒绝)"
fi
# 再等 60s 让显存彻底释放(闸门检查 >20G)
say "  等显存释放 60s ..."
sleep 60
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | head -3 | sed 's/^/  GPU /'

# ---------- 2. 环境 ----------
say "---- 2. 环境 ----"
mkdir -p "$TMP"
export PATH=/dockerdata/zhenjunchen/venv-qwen35/bin:$PATH
python3 -c "import transformers; print('  transformers', transformers.__version__)" 2>/dev/null \
  || say "  ⚠️ transformers 导入失败(脚本会自己 source venv)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | head -3 | sed 's/^/  GPU /'
df -h /dockerdata | tail -1 | sed 's/^/  /'

# charades 视频可见性
CH=$TL/data/TimeLens-Bench/videos/charades
NV=$(ls "$CH" 2>/dev/null | wc -l)
say "  charades 视频: $NV 个"
[ "$NV" -gt 100 ] || say "  ⚠️ 视频数异常少, 评测可能失败"

# ---------- 3. 串行评测 ----------
say "---- 3. 串行评测 ----"
for S in $STEPS; do
  TAG="${TAG_PREFIX}_s${S}"
  SRC="$RUN_DIR/checkpoint-$S"

  if [ ! -s "$SRC/model.safetensors" ]; then
    say "  · $TAG 跳过(ckpt 不存在)"
    continue
  fi

  # 已完成就跳过
  DONE_LOG=$(find "$TL/logs/eval_$TAG" -name 'charades-timelens.log' 2>/dev/null | head -1)
  if [ -n "$DONE_LOG" ]; then
    J="${DONE_LOG%.log}.jsonl"
    if [ -s "$J" ] && [ "$(stat -c%s "$J")" -gt 1000 ]; then
      say "  · $TAG 已完成, 跳过"
      continue
    fi
  fi

  L=$TMP/$TAG
  rm -rf "$L"; mkdir -p "$L"
  say "  > $TAG  拷 ckpt-$S ($(du -sh "$SRC" 2>/dev/null | cut -f1)) ..."
  rsync -a "$SRC"/ "$L"/ || { say "  ❌ $TAG rsync 失败"; rm -rf "$L"; continue; }

  # 补 preprocessor_config.json / use_cache / eos
  python3 - "$L" <<'PY'
import json, sys
from pathlib import Path
c = Path(sys.argv[1])
pc = c / 'processor_config.json'
if pc.is_file() and not (c / 'preprocessor_config.json').exists():
    ip = json.loads(pc.read_text()).get('image_processor')
    if ip:
        (c / 'preprocessor_config.json').write_text(json.dumps(ip, indent=2, ensure_ascii=False))
x = json.loads((c / 'config.json').read_text())
if x.get('use_cache') is not True:
    x['use_cache'] = True
    (c / 'config.json').write_text(json.dumps(x, indent=2, ensure_ascii=False))
g = json.loads((c / 'generation_config.json').read_text())
g['eos_token_id'] = [248044, 248046]
(c / 'generation_config.json').write_text(json.dumps(g, indent=2, ensure_ascii=False))
PY

  MISS=0
  for f in model.safetensors config.json preprocessor_config.json processor_config.json \
           tokenizer.json tokenizer_config.json chat_template.jinja generation_config.json; do
    [ -s "$L/$f" ] || { say "    ❌ 缺 $f"; MISS=1; }
  done
  if [ "$MISS" = "1" ]; then say "  ❌ $TAG 文件不全, 跳过"; rm -rf "$L"; continue; fi

  echo "$TAG $L charades" > "$DBG/tasks_$TAG.txt"
  say "  > $TAG  评测中(约 20 分钟) ..."
  ( cd "$TL" && TASKS="$DBG/tasks_$TAG.txt" PRED_ROOT="logs/eval_$TAG" NUM_WORKERS=8 \
      bash "$DBG/batch_eval_tasklist.sh" ) > "$SH/logs/tasklist_$TAG.log" 2>&1
  RC=$?
  say "  < $TAG  退出码 $RC"

  python3 - "$TL" "$TAG" <<'PY' | tee -a "$SUMMARY"
import glob, re, os, sys
tl, tag = sys.argv[1], sys.argv[2]
hit = False
for c in glob.glob(f'{tl}/logs/eval_{tag}/*/charades-timelens/*/charades-timelens.log'):
    j = c[:-4] + '.jsonl'
    if not (os.path.exists(j) and os.path.getsize(j) > 1000):
        continue
    m = re.search(r'mIOU:\s*([\d.]+)', open(c, errors='ignore').read())
    if m:
        print(f'    ★ {tag} = {float(m.group(1)):.2f}')
        hit = True
        break
if not hit:
    print(f'    ❌ {tag} 无有效结果')
PY
  rm -rf "$L"
done

# ---------- 4. 汇总 ----------
say "---- 4. 汇总 ----"
python3 - "$TL" "$TAG_PREFIX" <<'PY' | tee -a "$SUMMARY"
import glob, re, os, sys
tl, prefix = sys.argv[1], sys.argv[2]
rows = []
for d in sorted(glob.glob(f'{tl}/logs/eval_{prefix}_s*')):
    tag = os.path.basename(d).replace('eval_', '')
    for c in glob.glob(f'{d}/*/charades-timelens/*/charades-timelens.log'):
        j = c[:-4] + '.jsonl'
        if not (os.path.exists(j) and os.path.getsize(j) > 1000):
            continue
        m = re.search(r'mIOU:\s*([\d.]+)', open(c, errors='ignore').read())
        if m:
            s = int(re.search(r'_s(\d+)', tag).group(1))
            rows.append((s, tag, float(m.group(1))))
        break
for s, tag, v in sorted(rows, reverse=True):
    print(f'  {tag:<14} {v:.2f}')
if not rows:
    print('  (无结果)')
PY
say "==================== 结束 ===================="
say "汇总文件: $SUMMARY"
