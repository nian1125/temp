#!/bin/bash
# 通用串行测评: 按给定清单依次跑 ckpt, 自动跳过已完成的
#
# 清单格式(每行一个, 空格分隔):
#   <tag> <model_path> <dataset>          # dataset: charades / activitynet / qvhighlights
# 以 # 开头的行忽略。
#
# 用法:
#   TASKS=/path/to/tasks.txt nohup bash batch_eval_tasklist.sh > <log> 2>&1 &
#
# 环境变量:
#   PRED_ROOT   输出根目录 (默认 logs/eval_tasklist)
#   NUM_WORKERS dataloader 进程数 (默认 8; ANet 建议 4)
#   MIN_FREE_GB 内存闸门 (默认 90)
#   SKIP_GPU_CHECK=1  跳过显存闸门

# 尊重外部传入(红蓝框测评用), 没传就是空
export coarse_box="${coarse_box:-}"
export redblue="${redblue:-}"
export redblue_manifest="${redblue_manifest:-}"
export prompt_file="${prompt_file:-}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTHONUTF8=1
export LC_ALL=C.UTF-8
export LANG=C.UTF-8

TASKS="${TASKS:?必须设置 TASKS=<清单文件>}"
PRED_ROOT="${PRED_ROOT:-logs/eval_tasklist}"
NUM_WORKERS="${NUM_WORKERS:-8}"
MIN_FREE_GB="${MIN_FREE_GB:-90}"

echo "[$(date '+%F %T')] GPU: $(nvidia-smi -L 2>/dev/null | wc -l) 张 | 内存可用 $(free -g | awk '/^Mem:/{print $7}')G"
echo "  清单: $TASKS  输出: $PRED_ROOT  num_workers=$NUM_WORKERS"

# ---------- 训练进程保护 ----------
if pgrep -f "train_opd_tvg.py" > /dev/null 2>&1; then
    echo "[$(date '+%F %T')] 拒绝启动: 有训练进程 train_opd_tvg.py 在跑"
    pgrep -af "train_opd_tvg.py" | head -3
    exit 6
fi

# ---------- 显存 / 内存闸门 ----------
if [ -z "${SKIP_GPU_CHECK:-}" ]; then
    BUSY=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | awk '$1>20000{c++}END{print c+0}')
    if [ "${BUSY:-0}" -gt 0 ]; then
        echo "[$(date '+%F %T')] 拒绝启动: ${BUSY} 张卡显存已占 >20G"
        nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null | head -8
        exit 4
    fi
    echo "  显存闸门通过"
fi
FREE_GB=$(free -g | awk '/^Mem:/{print $7}')
if [ "${FREE_GB:-0}" -lt "$MIN_FREE_GB" ]; then
    echo "  可用内存 ${FREE_GB}G < ${MIN_FREE_GB}G, 拒绝启动."; exit 3
fi

# ---------- venv ----------
if [ -f /dockerdata/zhenjunchen/venv-qwen35/bin/activate ]; then
    source /dockerdata/zhenjunchen/venv-qwen35/bin/activate
    echo "  venv: venv-qwen35"
elif [ -f /mnt/250T_ceph/zhenjunchen/code/Temporal-ZwZ/venv/bin/activate ]; then
    source /mnt/250T_ceph/zhenjunchen/code/Temporal-ZwZ/venv/bin/activate
    echo "  venv: Temporal-ZwZ/venv (没找到 venv-qwen35)"
else
    echo "  ⚠️ 没找到 venv, 用系统 python"
fi
python3 -c "import transformers; print('  transformers', transformers.__version__)" 2>/dev/null

cd /mnt/250T_ceph/zhenjunchen/code/TimeLens || exit 1
export PYTHONPATH="./:$PYTHONPATH"
export min_tokens=64 total_tokens=14336 FPS=2

FAIL=0; DONE=0; SKIP=0
while read -r TAG MPATH DS; do
    [ -z "$TAG" ] && continue
    case "$TAG" in \#*) continue ;; esac
    if [ -z "$MPATH" ] || [ -z "$DS" ]; then
        echo "  ⚠️ 清单行格式不对: $TAG $MPATH $DS"; continue
    fi
    if [ ! -f "$MPATH/config.json" ]; then
        echo "[$(date '+%F %T')] 跳过 $TAG (无 config.json: $MPATH)"; continue
    fi

    # ANet 长视频调小 workers
    if [ "$DS" = "activitynet" ]; then export num_workers=4; else export num_workers="$NUM_WORKERS"; fi

    PP="${PRED_ROOT}/${TAG}/${DS}-timelens"
    DONE_LOG=$(find "$PP" -name "${DS}-timelens.log" 2>/dev/null | head -1)
    DONE_JSONL=$(find "$PP" -name "${DS}-timelens.jsonl" -size +1k 2>/dev/null | head -1)
    if [ -n "$DONE_LOG" ] && [ -n "$DONE_JSONL" ]; then
        echo "[$(date '+%F %T')] 跳过 $TAG/$DS (已有 $(wc -l < "$DONE_JSONL") 条)"
        SKIP=$((SKIP+1)); continue
    fi

    echo "=============================================="
    echo "  [$(date '+%F %T')] $TAG -> $DS  (num_workers=$num_workers)"
    echo "  模型: $MPATH"
    echo "=============================================="
    export model_path="$MPATH"
    # train152/train393/tl2train/timelens-100k 的 key 不带 -timelens 后缀
    case "$DS" in
        train152|train393|tl2train|timelens-100k) export datasets="$DS" ;;
        *) export datasets="${DS}-timelens" ;;
    esac
    export pred_path="$PP"
    bash scripts/eval_timelens_bench.sh

    J=$(find "$PP" -name "${DS}-timelens.jsonl" -size +1k 2>/dev/null | head -1)
    if [ -z "$J" ]; then
        echo "[$(date '+%F %T')] ❌ $TAG/$DS 无有效结果"; FAIL=$((FAIL+1))
    else
        M=$(find "$PP" -name "${DS}-timelens.log" 2>/dev/null | head -1)
        IOU=$(grep -a "^mIOU" "$M" 2>/dev/null | awk '{printf "%.2f",$2}')
        echo "[$(date '+%F %T')] ✅ $TAG/$DS: $(wc -l < "$J") 条  mIoU ${IOU:-?}"
        DONE=$((DONE+1))
    fi
    echo "  内存可用 $(free -g | awk '/^Mem:/{print $7}')G"
    sleep 20
done < "$TASKS"

echo "===== 全部完成 =====  新跑 ${DONE}  跳过 ${SKIP}  失败 ${FAIL}"
[ "$FAIL" -gt 0 ] && exit 5
exit 0
