#!/usr/bin/env bash
# 消融实验: quality_v1 控制器 + teacher_tiou_mode=generate
#
# 用法:
#   bash run_ablation_quality_v1.sh BASE [LR] [SUFFIX]
#   bash run_ablation_quality_v1.sh /dockerdata/zhenjunchen/models/mix157c200-s5 6.7e-7 -ablation-qv1-75
#
# 本脚本会:
#   1) 从主流 run_timelens2_9b_train300v2.sh 派生一个消融版启动脚本(不改主流)
#   2) 注入 quality_v1 / generate 相关参数
#   3) 启动训练
set -uo pipefail

BASE="${1:?Pass an explicit BASE checkpoint directory}"
LR="${2:-${V5_LR:-6.7e-7}}"
SUFFIX="${3:--ablation-qv1-gen-75}"

LOC=/dockerdata/zhenjunchen/code/Temporal-ZwZ-v5
SHARED=/mnt/250T_ceph/zhenjunchen
SRC_SH=$SHARED/code/Temporal-ZwZ-v5/scripts/run_timelens2_9b_train300v2.sh
ABL_SH=$LOC/scripts/run_ablation_qv1_gen.sh

source /dockerdata/zhenjunchen/restore_env.sh

# ---------- 前置检查 ----------
[ -f "$SRC_SH" ] || { echo "FATAL: 找不到主流启动脚本 $SRC_SH"; exit 1; }

if [ ! -d /dockerdata/zhenjunchen/data/PICK_train300v2/videos ]; then
  echo "FATAL: 视频不在本地盘(走 ceph 步速会从 200s 恶化到 2593s)"
  echo "  mkdir -p /dockerdata/zhenjunchen/data/PICK_train300v2/videos"
  echo "  sed 's|/apdcephfs/cq_250t_ceph|/mnt/250T_ceph|' \\"
  echo "    $SHARED/data/PICK_train300v2/video_sources_devpath.txt \\"
  echo "    | xargs -I{} cp -n {} /dockerdata/zhenjunchen/data/PICK_train300v2/videos/"
  exit 1
fi
ln -sfn /dockerdata/zhenjunchen/data/PICK_train300v2 /dockerdata/zhenjunchen/PICK_train300v2
NV=$(ls /dockerdata/zhenjunchen/data/PICK_train300v2/videos | wc -l)
[ "$NV" -eq 256 ] || { echo "FATAL: 视频数 $NV != 256"; exit 1; }

# [§1d修复] 允许完整分片模型: 单文件 或 safetensors 索引 + 全部 shard
if [ -f "$BASE/model.safetensors" ]; then
  :
elif [ -f "$BASE/model.safetensors.index.json" ]; then
  MISSING=$(python3 - "$BASE" <<'PYEOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
idx = json.loads((d/"model.safetensors.index.json").read_text())
if not idx.get("weight_map"): raise SystemExit("FATAL: empty weight_map")
miss = [f for f in set(idx.get("weight_map", {}).values()) if not (d/f).is_file()]
print("\n".join(miss))
PYEOF
) || exit 1
  if [ -n "$MISSING" ]; then
    echo "FATAL: 分片模型缺文件:"; echo "$MISSING" | head -5; exit 1
  fi
  echo "  ✅ 分片模型完整($(ls $BASE/model-*.safetensors 2>/dev/null | wc -l) 个 shard)"
else
  echo "FATAL: base 不在本地盘或没有权重: $BASE"; exit 1
fi
pgrep -f 'train_opd_tvg.py' >/dev/null && { echo "FATAL: 已有训练进程在跑"; exit 1; }

# ---------- 派生消融启动脚本 ----------
cp "$SRC_SH" "$ABL_SH" || exit 1

# margin 改 +0.05(和主流 b/d 两次 RL 对齐)
sed -i 's|--teacher_advantage_margin -0.05|--teacher_advantage_margin 0.05|' "$ABL_SH" || exit 1

# ⚠️ 注意: _v5_base.sh(被 source)里已经有这些参数:
#     --kl_weight 1.0 / --dead_rescue_enabled True / --adaptive_controller paper
#     --teacher_tiou_mode forced
#   这里在 v5_run 的参数块【末尾】再次传入同名参数, HfArgumentParser 取最后一个值,
#   因此下面注入的值会覆盖 base 的值。启动后务必从日志核对最终生效值(见末尾核对命令)。

# 在 --name_suffix 前注入消融参数
python3 - "$ABL_SH" <<'PYEOF'
import sys
from pathlib import Path
p = Path(sys.argv[1]); t = p.read_text(encoding='utf-8')
anchor = '  --name_suffix "${V5_NAME_SUFFIX:--timelens2-9b-train300v2}" \\'
if anchor not in t:
    print('FATAL: 找不到 --name_suffix 锚点'); sys.exit(1)
inject = """  --learning_rate "${V5_LR:?missing V5_LR}" \\
  --warmup_steps "${V5_WARMUP:?missing V5_WARMUP}" \\
  --lr_scheduler_type "${V5_SCHED:?missing V5_SCHED}" \\
  --max_steps "${V5_MAX_STEPS:?missing V5_MAX_STEPS}" \\
  --save_steps "${V5_SAVE_STEPS:?missing V5_SAVE_STEPS}" \\
  --teacher_tiou_mode "${ABL_TIOU_MODE:-generate}" \\
  --teacher_rollout_mode sample \\
  --teacher_rollout_batch "${ABL_ROLL_BATCH:-2}" \\
  --teacher_gen_max_new_tokens 48 \\
  --teacher_gen_oom_backoff "${ABL_OOM_BACKOFF:-True}" \\
  --teacher_gen_min_chunk "${ABL_MIN_CHUNK:-1}" \\
  --teacher_tiou_hybrid "${ABL_HYBRID:-False}" \\
  --adaptive_controller "${ABL_CTRL:-quality_v1}" \\
  --quality_v1_margin "${ABL_MARGIN:-0.05}" \\
  --quality_v1_t_min "${ABL_T_MIN:-0.4}" \\
  --quality_v1_t_dead "${ABL_T_DEAD:-0.6}" \\
  --quality_v1_lambda_no_edge "${ABL_W0:-0.0}" \\
  --quality_v1_lambda_normal "${ABL_W1:-1.0}" \\
  --quality_v1_lambda_dead "${ABL_W2:-2.0}" \\
  --kl_weight "${ABL_KL:-1.0}" \\
  --dead_rescue_enabled False \\
"""
t = t.replace(anchor, inject + anchor, 1)
p.write_text(t, encoding='utf-8')
print('✅ 已注入消融参数')
PYEOF
[ $? -eq 0 ] || exit 1
bash -n "$ABL_SH" && echo "✅ bash -n OK" || { echo "FATAL: 派生脚本语法错误"; exit 1; }

echo
echo "注入的参数:"
grep -nE 'teacher_tiou_mode|teacher_rollout_batch|teacher_tiou_hybrid|adaptive_controller|quality_v1_|kl_weight|dead_rescue_enabled|teacher_advantage_margin' "$ABL_SH" | cut -c1-110
echo

# ---------- 启动 ----------
LOG="$SHARED/logs/ablation_qv1_$(date +%Y%m%d_%H%M%S).log"

nohup env PYTHONUNBUFFERED=1 OPD_SAVE_FROM_STEP=0 \
  OPD_NUM_WORKERS=0 OPD_MAX_VIDEO_LEN=240 \
  T300V2_ANNO=$SHARED/data/PICK_train300v2/h20_local/v5_train.jsonl \
  T300V2_REF=$SHARED/data/PICK_train300v2/h20_local/v5_ref.jsonl \
  TL2_MODEL_PATH="$BASE" \
  V5_LR="$LR" V5_SCHED="${V5_SCHED:-constant}" V5_WARMUP="${V5_WARMUP:-0}" \
  V5_MAX_STEPS="${V5_MAX_STEPS:-75}" V5_SAVE_STEPS="${V5_SAVE_STEPS:-25}" \
  V5_NAME_SUFFIX="$SUFFIX" \
  ABL_TIOU_MODE="${ABL_TIOU_MODE:-generate}" \
  ABL_HYBRID="${ABL_HYBRID:-False}" \
  ABL_CTRL="${ABL_CTRL:-quality_v1}" \
  ABL_ROLL_BATCH="${ABL_ROLL_BATCH:-2}" \
  ABL_MARGIN="${ABL_MARGIN:-0.05}" \
  ABL_T_MIN="${ABL_T_MIN:-0.4}" \
  ABL_T_DEAD="${ABL_T_DEAD:-0.6}" \
  ABL_KL="${ABL_KL:-1.0}" \
  ABL_W0="${ABL_W0:-0.0}" ABL_W1="${ABL_W1:-1.0}" ABL_W2="${ABL_W2:-2.0}" \
  ABL_OOM_BACKOFF="${ABL_OOM_BACKOFF:-True}" \
  ABL_MIN_CHUNK="${ABL_MIN_CHUNK:-1}" \
  bash "$ABL_SH" > "$LOG" 2>&1 < /dev/null &

echo "PID=$!"
echo "日志=$LOG"
echo
echo "════ 30 秒后核对 ════"
cat <<EOF
grep -aE '预检:|实际参与训练|FATAL|Traceback|检测到已有训练进程' $LOG
grep -o -- "'--teacher_tiou_mode', '[^']*'\\|'--adaptive_controller', '[^']*'\\|'--quality_v1_t_min', '[^']*'\\|'--teacher_tiou_hybrid', '[^']*'\\|'--kl_weight', '[^']*'\\|'--dead_rescue_enabled', '[^']*'" $LOG | sort -u
tr '\\r' '\\n' < $LOG | grep -aoE "[0-9]+/75 \\[[^]]*\\]" | tail -1
EOF
echo
echo "════ 运行中看控制器 ════"
cat <<EOF
grep -a '\\[QV1\\]'   $LOG | tail -20     # 三档权重占比 + T/S/gap
grep -a '\\[QV1-G\\]' $LOG | head -30     # 逐组判定明细(前 3 步)
grep -a '\\[TGEN'    $LOG | tail -10     # generate / hybrid / OOM 回退
EOF
echo
echo "════ 回滚 ════"
echo "  rm -f $ABL_SH   # 派生脚本删掉即可, 主流脚本未被修改"
