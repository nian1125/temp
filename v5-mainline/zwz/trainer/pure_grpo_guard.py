"""纯 GRPO 基线运行时校验 (只在 OPD_PURE_GRPO=1 时安装, 不改动方法代码)。

目的: 保证基线"真的是纯 GRPO"——教师链路整条不执行、JSD 恒为 0、GRPO 损失正常。
任何一项不满足立即抛错终止, 避免跑完几小时才发现基线不干净。

校验项:
  [安装时] kl_weight_start/end == 0、adaptive_controller == off、dead_rescue 关闭
  [rollout] 输入样本不含任何 teacher_* 字段(特权视频/教师 token 都没构造)
  [loss]   loss 输入不含 teacher_* 字段; loss 有限; metrics 里 jsd* 恒为 0
  [结束]   把校验事实写到 <output_dir>/pure_grpo_guard.json
"""
import json
import os
from pathlib import Path

import torch

TEACHER_FIELD_PREFIX = "teacher_"
# 纯 GRPO 下只允许这三个【无特权内容】的字段:
#   teacher_valid=False / teacher_failed=True  : 数据集为兼容下游保留的标记
#   teacher_tiou_gen                           : 训练器在没有 teacher_input_ids 时
#       逐样本直接记 0 并跳过(不做任何前向), 因此必须是全 0 占位符 → 校验里强制要求全 0,
#       非 0 说明教师前向真的跑了。
# 任何承载特权内容的字段(teacher_input_ids / teacher_pixel_values_videos /
# teacher_attention_mask / teacher_mm_token_type_ids 等) 一律不允许。
ALLOWED_TEACHER_FIELDS = ("teacher_valid", "teacher_failed", "teacher_tiou_gen")
ZERO_REQUIRED_FIELDS = ("teacher_tiou_gen",)


class PureGrpoGuard:
    def __init__(self, trainer):
        if os.environ.get("OPD_PURE_GRPO", "0") != "1":
            raise RuntimeError("[PURE-GRPO-GUARD] 只应在 OPD_PURE_GRPO=1 时安装")
        self.trainer = trainer
        self.checks = []
        self.batches = 0
        self.rollouts = 0
        self.first_batch = None
        self._closed = False
        self._originals = {}

    # ---------------- 断言 ----------------
    def check(self, name, ok, detail=""):
        self.checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        if not ok:
            raise RuntimeError(f"[PURE-GRPO-GUARD] {name} 失败: {detail}")
        print(f"[PURE-GRPO-GUARD] OK {name} ({detail})", flush=True)

    def _teacher_fields(self, sample):
        return sorted(k for k in sample if k.startswith(TEACHER_FIELD_PREFIX)
                      and k not in ALLOWED_TEACHER_FIELDS)

    def _zero_required_fields(self, sample, where):
        """放行的占位字段必须确实为空/全 0, 否则说明教师链路真的执行了。"""
        for field in ZERO_REQUIRED_FIELDS:
            if field not in sample:
                continue
            value = sample[field]
            if isinstance(value, torch.Tensor):
                ok = bool((value.abs() <= 1e-8).all())
                detail = f"max|{field}|={float(value.abs().max()) if value.numel() else 0.0}"
            else:
                ok = not bool(value)
                detail = f"{field}={value!r}"
            self.check(f"{where}_{field}_is_zero_placeholder", ok, detail)

    def _jsd_metrics(self):
        metrics = getattr(self.trainer, "_metrics", None)
        found = {}
        if isinstance(metrics, dict):
            for split, bucket in metrics.items():
                if not isinstance(bucket, dict):
                    continue
                for key, values in bucket.items():
                    if "jsd" in key.lower():
                        try:
                            found[f"{split}/{key}"] = float(max(values)) if len(values) else 0.0
                        except (TypeError, ValueError):
                            continue
        return found

    # ---------------- 安装 ----------------
    def install(self):
        t = self.trainer
        self.check("kl_weight_start==0", float(getattr(t, "kl_weight_start", 0.0)) == 0.0,
                   getattr(t, "kl_weight_start", None))
        self.check("kl_weight_end==0", float(getattr(t, "kl_weight_end", 0.0)) == 0.0,
                   getattr(t, "kl_weight_end", None))
        self.check("adaptive_controller==off", getattr(t, "adaptive_controller", "off") == "off",
                   getattr(t, "adaptive_controller", None))
        self.check("dead_rescue_disabled", not bool(getattr(t, "dead_rescue_enabled", False)),
                   getattr(t, "dead_rescue_enabled", None))

        self._originals["gen"] = t._generate_and_score_completions
        self._originals["loss"] = t._compute_loss

        def rollout_wrapper(inputs):
            bad = self._teacher_fields(inputs[0]) if inputs else []
            self.check("rollout_inputs_have_no_teacher_fields", not bad, bad or "none")
            if inputs:
                self._zero_required_fields(inputs[0], "rollout")
            self.rollouts += 1
            return self._originals["gen"](inputs)

        def loss_wrapper(model, inputs):
            bad = self._teacher_fields(inputs)
            self.check("loss_inputs_have_no_teacher_fields", not bad, bad or "none")
            self._zero_required_fields(inputs, "loss")
            loss = self._originals["loss"](model, inputs)
            self.check("loss_is_finite", bool(torch.isfinite(loss).all()), float(loss.detach()))
            jsd = self._jsd_metrics()
            nonzero = {k: v for k, v in jsd.items() if abs(v) > 1e-8}
            self.check("jsd_metrics_are_zero", not nonzero, jsd or "no jsd metric recorded")
            adv = inputs.get("advantages", None)
            if isinstance(adv, torch.Tensor):
                self.check("advantages_are_finite", bool(torch.isfinite(adv).all()),
                           f"mean|adv|={float(adv.abs().mean()):.6f}")
            self.batches += 1
            if self.first_batch is None:
                self.first_batch = {
                    "loss": float(loss.detach()),
                    "jsd_metrics": jsd,
                    "input_keys": sorted(k for k in inputs if not k.startswith("_")),
                    "advantages_mean_abs": float(adv.abs().mean()) if isinstance(adv, torch.Tensor) else None,
                }
            if self.batches <= 3 or self.batches % 50 == 0:
                print(f"[PURE-GRPO-GUARD] verified batch {self.batches}: "
                      f"loss={float(loss.detach()):.6f} teacher_fields=none jsd=0", flush=True)
            return loss

        t._generate_and_score_completions = rollout_wrapper
        t._compute_loss = loss_wrapper
        print("[PURE-GRPO-GUARD] installed; 任何教师字段或非零 JSD 都会立即终止训练", flush=True)
        return self

    # ---------------- 收尾 ----------------
    def close(self):
        if self._closed:
            return
        self._closed = True
        for name, fn in self._originals.items():
            setattr(self.trainer, "_generate_and_score_completions" if name == "gen" else "_compute_loss", fn)
        report = {
            "pure_grpo": True,
            "rollouts_verified": self.rollouts,
            "batches_verified": self.batches,
            "checks": self.checks,
            "first_batch": self.first_batch,
        }
        try:
            # 只有主进程写共享文件名, 其余 rank 写带 rank 的文件(否则 8 个 rank 会把同一个
            # JSON 写坏/互相覆盖)
            is_main = bool(getattr(getattr(self.trainer, "accelerator", None), "is_main_process", True))
            name = "pure_grpo_guard.json" if is_main else f"pure_grpo_guard_rank{os.environ.get('RANK', 'unknown')}.json"
            out = Path(self.trainer.args.output_dir) / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            print(f"[PURE-GRPO-GUARD] report -> {out}", flush=True)
        except Exception as e:  # 报告写不进去不应影响训练结果
            print(f"[PURE-GRPO-GUARD] report not written: {e}", flush=True)


def install_pure_grpo_guard(trainer):
    return PureGrpoGuard(trainer).install()
