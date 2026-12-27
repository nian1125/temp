#!/usr/bin/env bash
# ============================================================================
# v5 公共启动逻辑。各实验脚本 source 本文件, 只覆盖自己那一个变量。
#
# 【v5 的共同基线改动 —— 基于 v4real 三变体实测曲线】
#
#   v4real (Charades mIoU):
#     step      75     100    125    150    175    200    225
#     m005    55.06  55.73  55.87  54.89  54.13  54.48  52.66
#     m100    55.53  55.28  54.86  54.72  55.22  53.38  52.20
#     m010    55.41  55.09  55.08  54.96  54.72  54.54  55.16
#
#   统计结论:
#     - margin 这一维能解释的峰值差异 = 0.46
#     - 同变体内相邻 step 的 |波动| 中位数 = 0.38, 最大 1.84
#       → 0.46 与噪声同量级, 三个 margin 在统计上【无法区分】
#     - 3 个变体里 2 个峰值低于 v1 基线 55.62 (m100 -0.09, m010 -0.21)
#       → controller 的 margin 调参已榨干, 不是瓶颈
#     - step75-125 均值 55.32  vs  step175-225 均值 54.05
#       → step 这一维造成 1.27 的差异, 是 margin 的 2.8 倍
#
#   所以 v5 的基线改两处(所有实验共享, 不作为变量):
#     [S1] max_steps 225 → 125, save_steps 25 → 10
#          225 步 = 5.92 epoch, 峰值全在 75~125 (2~3.3 epoch), 之后稳定掉 1~3 分。
#          继续训练是在破坏模型。save_steps=10 让 60~125 区间被密集采样 ——
#          v4real 每 25 步一采, 真实峰值很可能落在采样点之间。
#          ⚠️ 诚实提示: 这一项主要是"把峰值测准", 不等于"模型变好"。
#             在 test 上挑 best-of-N 本身有选择偏差, 论文口径应切 val 选点。
#     [S2] --max_grad_norm 5.0
#          v3/v4 实测 grad_norm 常年 6.8~10.5, 而裁剪阈值是 HF 默认 1.0
#          → 每步被裁 7~10 倍, 有效 lr≈1e-7。这解释了为什么所有变体都挤在
#          55.0~55.9 这个窄带里: 模型几乎没动, 只是方向略有不同。
#          放宽到 5.0 让 loss 权重(kl/grpo)和 controller 真正能影响步长。
#
# 用法: 各实验脚本里
#     source "$(dirname "$0")/_v5_base.sh"
#     v5_run --reward_funcs tiou_pow --name_suffix "-v5a-pow"
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
ANNO="${V5_ANNO:-/mnt/250T_ceph/zhenjunchen/code/Temporal-ZwZ/output/2d_sets/train_reviewed_152.jsonl}"

V5_MAX_STEPS="${V5_MAX_STEPS:-125}"
V5_SAVE_STEPS="${V5_SAVE_STEPS:-10}"
V5_GRAD_CLIP="${V5_GRAD_CLIP:-5.0}"

v5_preflight() {
  if pgrep -f "train_opd_tvg.py" >/dev/null 2>&1; then
    echo "[ERROR] 检测到已有训练进程在运行:"; pgrep -af "train_opd_tvg.py"; exit 1
  fi

  echo ">>> 代码版本自检 (v5)"
  python3 - "$PROJECT_ROOT" << 'PYEOF'
import os, sys
root = sys.argv[1]
ds = open(os.path.join(root, "zwz/data/tvg_opd_dataset.py"), encoding="utf-8").read()
tr = open(os.path.join(root, "zwz/trainer/opd_grpo_trainer.py"), encoding="utf-8").read()
checks = [
    ("v5 文本特权通道 text_hint",        "TEXT_HINT_TEMPLATE" in ds),
    ("v5 粗窗口不可逆(_coarse_window)",  "_coarse_window" in ds),
    ("v4 teacher-forced 组级估计",       "_teacher_forced_group_tiou" in tr),
    ("v4 skip 全卡一致化(防NCCL死锁)",   "torch.distributed.all_reduce(_flag" in tr),
    ("controller Eq6 归一化",            "jsd_loss = (per_sample_jsd * lam_s).mean()" in tr),
]
print(f"  代码目录: {root}")
bad = False
for n, ok in checks:
    print(f"  [{'OK ' if ok else 'BAD'}] {n}"); bad |= (not ok)
if bad:
    print("FATAL: 代码不完整, 检查 PROJECT_ROOT 是否指向 Temporal-ZwZ-v5"); sys.exit(1)
print("  ✅ v5 代码校验通过")
PYEOF

  echo ">>> 数据预检 + epoch 换算: ${ANNO}"
  python3 - "$ANNO" "$V5_MAX_STEPS" << 'PYEOF'
import json, os, sys, collections
anno, msteps = sys.argv[1], int(sys.argv[2])
rows=[]; missing=badspan=0
with open(anno) as f:
    for line in f:
        if not line.strip(): continue
        d=json.loads(line); rows.append(d)
        vp=d['video_path']
        if not vp.startswith('/'):
            vp=os.path.join('/dockerdata/zhenjunchen/train_videos', vp)
        if not os.path.exists(vp):
            missing+=1
            if missing<=5: print("  MISS:", vp)
        sp=d.get('span',[])
        if not sp or sp[0][0]>=sp[0][1] or sp[0][1]>d.get('duration',1e9)+0.01: badspan+=1
total=len(rows)
c=collections.Counter(d['video_path'] for d in rows)
blue=sum(1 for d in rows if c[d['video_path']]>1)
print(f"预检: {total}条, 视频缺失={missing}, span异常={badspan}, 蓝框可用={blue}/{total}")
G,nproc,spg,bpd,gbs = 8,8,4,2,32
gen_bs=bpd*nproc*spg; uniq=gen_bs//G; ga=gbs//(bpd*nproc); spb=spg//ga
spe=(total/uniq)*spb
print(f"1 epoch = {total/uniq:.1f} blocks = {spe:.1f} opt steps")
print(f"max_steps={msteps} → {msteps/spe:.2f} epoch  (v4real 的 225 步 = {225/spe:.2f} epoch, 已实测过拟合)")
if missing>0 or badspan>0:
    print("FATAL: 数据预检未通过"); sys.exit(1)
print("预检通过 ✅")
PYEOF

  source "${V5_VENV:-/dockerdata/zhenjunchen/venv}/bin/activate"
  export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export PYTHONHASHSEED=0
  export NCCL_IB_GID_INDEX=3 NCCL_IB_SL=3 NCCL_CHECK_DISABLE=1
  export NCCL_P2P_DISABLE=0 NCCL_IB_DISABLE=0 NCCL_LL_THRESHOLD=16384
  export NCCL_IB_CUDA_SUPPORT=1 NCCL_SOCKET_IFNAME=bond1
  export NCCL_IB_HCA=mlx5_bond_1,mlx5_bond_5,mlx5_bond_3,mlx5_bond_7,mlx5_bond_4,mlx5_bond_8,mlx5_bond_2,mlx5_bond_6
  export NCCL_COLLNET_ENABLE=0 NCCL_NET_GDR_LEVEL=2 NCCL_IB_QPS_PER_CONNECTION=4
  export NCCL_IB_TC=160 NCCL_PXN_DISABLE=1 GLOO_SOCKET_IFNAME=bond1 NCCL_DEBUG=INFO
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
}

# v5_run <额外参数...>  —— 其余全部沿用 v4real 的配置
v5_run() {
  bash "${SCRIPT_DIR}/run_opd_tvg.sh" \
    --model_path "${V5_MODEL_PATH:-/dockerdata/zhenjunchen/models/TimeLens-Qwen3-VL-8B-SFT}" \
    --anno_path "${ANNO}" \
    --video_dir "/dockerdata/zhenjunchen/train_videos" \
    --num_devices 8 \
    --kl_weight 1.0 \
    --grpo_weight 1.0 \
    --global_batch_size 32 \
    --batch_per_device 2 \
    --steps_per_generation 4 \
    --loss_type grpo \
    --num_generations 8 \
    --max_steps "${V5_MAX_STEPS}" \
    --save_steps "${V5_SAVE_STEPS}" \
    --zoom_expand 1.5 \
    --blue_zoom_expand 1.0 \
    --teacher_update_strategy drifting \
    --dead_rescue_enabled True \
    --dead_rescue_mode fixed \
    --dead_group_criterion all_zero \
    --dead_reward_std_eps 1e-6 \
    --adaptive_controller paper \
    --controller_lambda_no_edge 0.0 \
    --controller_lambda_dead 2.0 \
    --controller_skip_zero True \
    --teacher_tiou_mode forced \
    --total_tokens 14336 \
    --max_grad_norm "${V5_GRAD_CLIP}" \
    --deepspeed "${PROJECT_ROOT}/scripts/zero2_offload_full.json" \
    --report_to "none" \
    "$@"
}
