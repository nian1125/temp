#!/usr/bin/env bash
# =============================================================================
# quality_v1 消融 · 一键启动(先 4 步短跑验证, 通过后自动起 75 步正式跑)
#
# 用法(a 机器上, 一条命令):
#   bash /mnt/250T_ceph/zhenjunchen/code/Temporal-ZwZ-v5/scripts/oneclick_quality_v1.sh
#
# 可覆盖的环境变量:
#   BASE      base checkpoint 目录(默认 mix157c200-s5)
#   LR        学习率(默认 6.7e-7)
#   SUFFIX    输出名后缀(默认 -qv1-gen-75)
#   SKIP_SMOKE=1  跳过短跑直接正式跑(不推荐)
#   ABL_HYBRID    True=只对全零组 generate(慢的时候用)
#   ABL_ROLL_BATCH  generate 分批大小(默认 2, 显存紧就设 1)
#
# 日志全部写到共享盘, 便于远程核对。
# =============================================================================
set -uo pipefail

SH=/mnt/250T_ceph/zhenjunchen
LOC=/dockerdata/zhenjunchen/code/Temporal-ZwZ-v5
SRC=$SH/候选数据/ablation_quality_v1_1227_v3.zip
WORK=/tmp/ablation_quality_v1
# 位置参数优先, 其次环境变量, 最后默认值
BASE="${1:-${BASE:-/dockerdata/zhenjunchen/models/mix157c200-s5}}"
LR="${2:-${LR:-6.7e-7}}"
SUFFIX="${3:-${SUFFIX:--qv1-gen-75}}"
TS=$(date +%Y%m%d_%H%M%S)
LOG=$SH/logs/oneclick_qv1_$TS.log
SMOKE_LOG=$SH/logs/oneclick_qv1_smoke_$TS.log

say(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die(){ say "FATAL: $*"; exit 1; }

say "==================== quality_v1 一键启动 ===================="
say "BASE=$BASE  LR=$LR  SUFFIX=$SUFFIX"
say "日志: $LOG"

# ---------- 1. 前置检查 ----------
say "---- 1. 前置检查 ----"
[ -d "$LOC" ] || die "代码目录不存在: $LOC"
[ -f "$SRC" ] || die "消融包不存在: $SRC"
[ -f "$BASE/model.safetensors" ] || [ -f "$BASE/model.safetensors.index.json" ] \
  || die "base 权重不在本地盘: $BASE"

NV=$(ls /dockerdata/zhenjunchen/data/PICK_train300v2/videos 2>/dev/null | wc -l)
[ "$NV" -eq 256 ] || die "视频数 $NV != 256 (必须拷到本地盘, 否则步速从 200s 恶化到 2593s)"
NZ=$(find /dockerdata/zhenjunchen/data/PICK_train300v2/videos -size 0 2>/dev/null | wc -l)
[ "$NZ" -eq 0 ] || die "有 $NZ 个 0 字节视频"
ln -sfn /dockerdata/zhenjunchen/data/PICK_train300v2 /dockerdata/zhenjunchen/PICK_train300v2

pgrep -f 'train_opd_tvg.py' >/dev/null && die "已有训练进程在跑"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | head -3 | tee -a "$LOG"
df -h /dockerdata | tail -1 | tee -a "$LOG"
say "  ✅ 前置检查通过 (视频 $NV 个, 无 0 字节)"

# ---------- 2. 解压 + 包内自测 ----------
say "---- 2. 解压 + 包内自测 ----"
rm -rf "$WORK"; mkdir -p "$WORK"
unzip -q -o "$SRC" -d /tmp || die "解压失败"
[ -d "$WORK" ] || die "解压后目录不对: $WORK"

cd "$WORK" || die "进不了 $WORK"
say "  跑 verify_v2.py ..."
python3 verify_v2.py "$SH/候选数据/ablation_quality_v1_1227_v2.zip" > /tmp/_v2.txt 2>&1
grep -q 'PASS: 12 mocked controller cases' /tmp/_v2.txt \
  || { tail -20 /tmp/_v2.txt | tee -a "$LOG"; die "verify_v2.py 未通过"; }
say "  ✅ verify_v2.py 12 用例 + 3 启动场景 PASS"
say "  跑 test_gating.py / test_argv.py ..."
python3 test_gating.py > /tmp/_g.txt 2>&1 || { tail -20 /tmp/_g.txt | tee -a "$LOG"; die "test_gating 未通过"; }
python3 test_argv.py   > /tmp/_a.txt 2>&1 || { tail -20 /tmp/_a.txt | tee -a "$LOG"; die "test_argv 未通过"; }
say "  ✅ $(grep -o '结果: [0-9]* 通过 / [0-9]* 失败' /tmp/_g.txt | tail -1)"
say "  ✅ $(grep -o '最终结果: [0-9]* 通过 / [0-9]* 失败' /tmp/_a.txt | tail -1)"

# ---------- 3. 部署(备份 → 校验 → install) ----------
say "---- 3. 部署 ----"
for f in zwz/trainer/opd_grpo_trainer.py zwz/train/train_opd_tvg.py scripts/run_opd_tvg.sh; do
  [ -f "$LOC/$f" ] || die "主流文件不存在 $LOC/$f"
  if [ ! -f "$LOC/$f.mainline" ]; then
    cp "$LOC/$f" "$LOC/$f.mainline" || die "备份失败 $f"
    [ -s "$LOC/$f.mainline" ] || die "备份为空 $f"
    say "  ✅ 已备份 $f"
  else
    say "  · 备份已存在 $f.mainline"
  fi
done
python3 -m py_compile "$WORK/zwz/trainer/opd_grpo_trainer.py" || die "副本 trainer 语法错"
python3 -m py_compile "$WORK/zwz/train/train_opd_tvg.py"      || die "副本 entry 语法错"
bash -n "$WORK/scripts/run_opd_tvg.sh"                        || die "副本 run_opd_tvg.sh 语法错"

install -m 644 "$WORK/zwz/trainer/opd_grpo_trainer.py" "$LOC/zwz/trainer/opd_grpo_trainer.py" || die "install trainer 失败"
install -m 644 "$WORK/zwz/train/train_opd_tvg.py"      "$LOC/zwz/train/train_opd_tvg.py"      || die "install entry 失败"
install -m 755 "$WORK/scripts/run_opd_tvg.sh"          "$LOC/scripts/run_opd_tvg.sh"          || die "install run_opd_tvg 失败"
install -m 755 "$WORK/run_ablation_quality_v1.sh"      "$LOC/scripts/run_ablation_quality_v1.sh" || die "install 启动脚本失败"

# 部署后核对
python3 -m py_compile "$LOC/zwz/trainer/opd_grpo_trainer.py" "$LOC/zwz/train/train_opd_tvg.py" \
  || die "部署后语法错"
for k in 'self.quality_v1_margin = float' 'self._qv1_stats = {'; do
  n=$(grep -c "$k" "$LOC/zwz/trainer/opd_grpo_trainer.py")
  [ "$n" -eq 1 ] || die "重复未消除: $k = $n 次"
done
say "  ✅ 部署完成, 无重复, 语法 OK"

# ---------- 4. 4 步短跑 ----------
if [ "${SKIP_SMOKE:-0}" != "1" ]; then
  say "---- 4. 4 步短跑(不续训, 通过后另起正式任务) ----"
  cd "$LOC/scripts" || die "进不了 $LOC/scripts"
  V5_MAX_STEPS=4 V5_SAVE_STEPS=4 \
    bash ./run_ablation_quality_v1.sh "$BASE" "$LR" "-qv1-smoke-$TS" \
    > "$SMOKE_LOG" 2>&1
  RC=$?
  say "  短跑退出码 $RC, 日志 $SMOKE_LOG"

  # 核对 [EFF-CFG]
  say "  ---- 核对 [EFF-CFG] ----"
  grep -a '\[EFF-CFG\]' "$SMOKE_LOG" | tee -a "$LOG"
  for pair in "learning_rate.*$LR" "lr_scheduler_type.*constant" "warmup_steps.*0" \
              "max_steps.*4" "teacher_tiou_mode.*generate" "adaptive_controller.*quality_v1" \
              "kl_weight.*1" "dead_rescue_enabled.*False"; do
    grep -aqE "\[EFF-CFG\].*$pair" "$SMOKE_LOG" || say "  ⚠️ [EFF-CFG] 未匹配: $pair"
  done

  # 核对组级统计
  say "  ---- 核对组级统计 ----"
  grep -a '\[QV1\]' "$SMOKE_LOG" | tail -5 | tee -a "$LOG"
  grep -a '\[QV1-G\]' "$SMOKE_LOG" | head -10 | tee -a "$LOG"
  grep -a '\[TGEN' "$SMOKE_LOG" | tail -8 | tee -a "$LOG"

  if [ $RC -ne 0 ]; then
    say "  ❌ 短跑失败, 不启动正式跑"
    tail -30 "$SMOKE_LOG" | tee -a "$LOG"
    exit 1
  fi
  # 训练是否真跑起来
  if ! tr '\r' '\n' < "$SMOKE_LOG" | grep -aqE '[0-9]+/4 \['; then
    say "  ❌ 短跑没有训练进度条, 不启动正式跑"
    tail -30 "$SMOKE_LOG" | tee -a "$LOG"
    exit 1
  fi
  say "  ✅ 短跑通过"
  say "  ⚠️ 请人工确认: 每组实际采样数=8(不是 16/32), failed 对应 λ=0, JSD 正常"
  say "  ⚠️ 确认无误后设 SKIP_SMOKE=1 重跑本脚本起正式任务(不要接着短跑续训)"
  say "==================== 短跑完成, 等待人工确认 ===================="
  exit 0
fi

# ---------- 5. 正式跑 ----------
say "---- 5. 正式跑 75 步 ----"
cd "$LOC/scripts" || die "进不了 $LOC/scripts"
V5_MAX_STEPS="${V5_MAX_STEPS:-75}" V5_SAVE_STEPS="${V5_SAVE_STEPS:-25}" \
  bash ./run_ablation_quality_v1.sh "$BASE" "$LR" "$SUFFIX" \
  >> "$LOG" 2>&1
RC=$?
say "  正式跑退出码 $RC"
tr '\r' '\n' < "$LOG" | grep -aoE "[0-9]+/75 \[[^]]*\]" | tail -1 | tee -a "$LOG"
say "==================== 结束 ===================="
exit $RC
