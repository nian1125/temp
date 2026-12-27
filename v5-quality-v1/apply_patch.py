#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
消融补丁: quality_v1 控制器 + teacher_tiou_mode=generate/hybrid
作用于 /tmp/ablation_qv1/zwz/ 下的副本, 不改动主流代码。
"""
import re, sys
from pathlib import Path

W = Path('/tmp/ablation_qv1')
TR = W / 'zwz/trainer/opd_grpo_trainer.py'
EN = W / 'zwz/train/train_opd_tvg.py'

ok, fail = [], []
def rep(path, old, new, tag):
    t = path.read_text(encoding='utf-8')
    if old not in t:
        fail.append(f'{tag}: 锚点未找到')
        return False
    if t.count(old) != 1:
        fail.append(f'{tag}: 锚点出现 {t.count(old)} 次(需唯一)')
        return False
    path.write_text(t.replace(old, new, 1), encoding='utf-8')
    ok.append(tag)
    return True

# =========================================================================
# 1) trainer 构造函数: 新增参数
# =========================================================================
rep(TR,
"""        controller_skip_zero: bool = True,
        teacher_rollout_mode: str = "sample",""",
"""        controller_skip_zero: bool = True,
        # ---- [消融 quality_v1] 新增参数 (默认值 = 用户指定值) ----
        quality_v1_margin: float = 0.05,
        quality_v1_t_min: float = 0.4,
        quality_v1_t_dead: float = 0.6,
        quality_v1_lambda_no_edge: float = 0.0,
        quality_v1_lambda_dead: float = 2.0,
        quality_v1_lambda_normal: float = 1.0,
        teacher_tiou_hybrid: bool = False,
        teacher_gen_oom_backoff: bool = True,
        teacher_gen_min_chunk: int = 1,
        # ---- [消融 quality_v1] 结束 ----
        teacher_rollout_mode: str = "sample",""",
'1-trainer-args')

# =========================================================================
# 2) trainer __init__: 保存参数
# =========================================================================
rep(TR,
"""        self._ctrl_warned = False
        self._last_teacher_group_tiou = {}""",
"""        self._ctrl_warned = False
        self._last_teacher_group_tiou = {}

        # ================= [消融 quality_v1] =================
        # 三个阈值全部可配置:
        #   margin : T <= S + margin            -> weight = lambda_no_edge (0.0)
        #   t_min  : T <  t_min                 -> weight = lambda_no_edge (0.0)
        #   t_dead : all_zero 且 T >= t_dead    -> weight = lambda_dead   (2.0)
        #   否则                                -> weight = lambda_normal (1.0)
        self.quality_v1_margin = float(quality_v1_margin)
        self.quality_v1_t_min = float(quality_v1_t_min)
        self.quality_v1_t_dead = float(quality_v1_t_dead)
        self.quality_v1_lambda_no_edge = float(quality_v1_lambda_no_edge)
        self.quality_v1_lambda_dead = float(quality_v1_lambda_dead)
        self.quality_v1_lambda_normal = float(quality_v1_lambda_normal)
        # hybrid: 仅对 all-zero 组用 generate, 其余组用 forced(便宜)
        self.teacher_tiou_hybrid = bool(teacher_tiou_hybrid)
        self.teacher_gen_oom_backoff = bool(teacher_gen_oom_backoff)
        self.teacher_gen_min_chunk = max(1, int(teacher_gen_min_chunk))
        # 记录本轮 teacher 评分失败的 group -> 这些组关闭蒸馏
        self._teacher_tiou_failed_gkeys = set()
        self._qv1_warned = False
        self._qv1_stats = {"w0": 0, "w1": 0, "w2": 0, "n": 0,
                           "T_sum": 0.0, "S_sum": 0.0, "cnt": 0, "failed": 0}
        # ================= [消融 quality_v1] 结束 =================""",
'2-trainer-store')

# =========================================================================
# 3) metrics: 新增日志键
# =========================================================================
rep(TR,
'''            "teacher_rollout_tiou",       # [新] teacher 独立 rollout 的 r̄^T
        ]:''',
'''            "teacher_rollout_tiou",       # [新] teacher 独立 rollout 的 r̄^T
            # ---- [消融 quality_v1] ----
            "qv1_teacher_tiou",           # 教师真实组平均 tIoU (generate 口径)
            "qv1_student_tiou",           # 学生真实组平均 tIoU
            "qv1_ability_gap",            # T - S 能力差值
            "qv1_w0_frac",                # weight=0  全局占比
            "qv1_w1_frac",                # weight=1  全局占比
            "qv1_w2_frac",                # weight=2  全局占比
            "qv1_teacher_failed_frac",    # 教师评分失败 -> 关闭蒸馏的组占比
            # ---- [消融 quality_v1] 结束 ----
        ]:''',
'3-metrics-init')

rep(TR,
'''        "ctrl_lambda_mean", "ctrl_lambda_zero_frac", "ctrl_lambda_dead_frac",''',
'''        "ctrl_lambda_mean", "ctrl_lambda_zero_frac", "ctrl_lambda_dead_frac",
        # ---- [消融 quality_v1] ----
        "qv1_teacher_tiou", "qv1_student_tiou", "qv1_ability_gap",
        "qv1_w0_frac", "qv1_w1_frac", "qv1_w2_frac", "qv1_teacher_failed_frac",
        # ---- [消融 quality_v1] 结束 ----''',
'4-metrics-keys')

# =========================================================================
# 4) _teacher_generate_tiou: 支持 only_gkeys + OOM 自适应回退
# =========================================================================
rep(TR,
"""    def _teacher_generate_tiou(self, inputs):""",
"""    def _teacher_generate_tiou(self, inputs, only_gkeys=None):""",
'5-gen-sig')

rep(TR,
"""                for d in inputs:
                    if not bool(d.get("teacher_valid", not d.get("teacher_failed", False))):
                        continue
                    gkey = self._group_key(d)
                    if gkey in seen:
                        continue          # 同 group 在本卡的重复条目只算一次
                    seen.add(gkey)""",
"""                for d in inputs:
                    if not bool(d.get("teacher_valid", not d.get("teacher_failed", False))):
                        continue
                    gkey = self._group_key(d)
                    if gkey in seen:
                        continue          # 同 group 在本卡的重复条目只算一次
                    # [消融 hybrid] 只对指定 group 做 generate, 其余留给 forced
                    if only_gkeys is not None and gkey not in only_gkeys:
                        continue
                    seen.add(gkey)""",
'6-gen-only-gkeys')

rep(TR,
"""                    chunk = self.teacher_rollout_batch or n_roll
                    remaining = n_roll
                    while remaining > 0:
                        nb = min(chunk, remaining)
                        # [v4修复] 手工复制 batch 行, 不用 num_return_sequences
                        # (原因见 _repeat_visual_kwargs 的 docstring)
                        out = mod.generate(
                            input_ids=t_ids.repeat(nb, 1),
                            attention_mask=t_mask.repeat(nb, 1),
                            max_new_tokens=self.teacher_gen_max_new_tokens,
                            pad_token_id=tok.pad_token_id,
                            eos_token_id=tok.eos_token_id,
                            **self._repeat_visual_kwargs(kw, nb), **gen_extra,
                        )
                        for r in range(out.size(0)):
                            text = tok.decode(out[r, t_ids.size(1):], skip_special_tokens=True)
                            ts = extract_time(text)
                            tot += iou(ts[-1], gt) if ts else 0.0
                            cnt += 1
                        del out
                        remaining -= nb
                    local[gkey] = [tot, cnt]""",
"""                    chunk = self.teacher_rollout_batch or n_roll
                    remaining = n_roll
                    while remaining > 0:
                        nb = min(chunk, remaining)
                        # [v4修复] 手工复制 batch 行, 不用 num_return_sequences
                        # (原因见 _repeat_visual_kwargs 的 docstring)
                        # [消融] OOM 自适应回退: 显存不够就把 chunk 砍半重试,
                        # 砍到 teacher_gen_min_chunk 仍失败才放弃该 group。
                        _oom_retries = 0
                        while True:
                            try:
                                out = mod.generate(
                                    input_ids=t_ids.repeat(nb, 1),
                                    attention_mask=t_mask.repeat(nb, 1),
                                    max_new_tokens=self.teacher_gen_max_new_tokens,
                                    pad_token_id=tok.pad_token_id,
                                    eos_token_id=tok.eos_token_id,
                                    **self._repeat_visual_kwargs(kw, nb), **gen_extra,
                                )
                                break
                            except torch.cuda.OutOfMemoryError:
                                if not self.teacher_gen_oom_backoff or nb <= self.teacher_gen_min_chunk:
                                    raise
                                _oom_retries += 1
                                torch.cuda.empty_cache()
                                nb = max(self.teacher_gen_min_chunk, nb // 2)
                                if self.accelerator.is_main_process:
                                    print(f"[TGEN] OOM -> chunk 降到 {nb} 重试 "
                                          f"(第 {_oom_retries} 次, group={gkey[:2]})", flush=True)
                        for r in range(out.size(0)):
                            text = tok.decode(out[r, t_ids.size(1):], skip_special_tokens=True)
                            ts = extract_time(text)
                            tot += iou(ts[-1], gt) if ts else 0.0
                            cnt += 1
                        del out
                        remaining -= nb
                    local[gkey] = [tot, cnt]""",
'7-gen-oom-backoff')

# =========================================================================
# 5) _generate_and_score_completions: gt_spans 条件 + hybrid + 失败掩码
# =========================================================================
rep(TR,
"""            or self.adaptive_controller == "paper"
            or self.teacher_tiou_mode in ("generate", "forced")
        ):""",
"""            or self.adaptive_controller in ("paper", "quality_v1")
            or self.teacher_tiou_mode in ("generate", "forced")
        ):""",
'8-gtspans-cond')

rep(TR,
"""        _need_teacher_tiou = (
            self.teacher_tiou_mode in ("generate", "forced")
            or self.adaptive_controller == "paper"
        )
        if _need_teacher_tiou and gt_spans is not None:
            if self.teacher_tiou_mode == "generate":
                _tt = self._teacher_generate_tiou(inputs)
            else:
                _tt = self._teacher_forced_group_tiou(
                    inputs, result["completion_ids"], result["completion_mask"]
                )
            if _tt is not None:
                _tt_t = torch.tensor(_tt, dtype=torch.float32)
                _rf = max(1, result["advantages"].shape[0] // len(inputs))
                result["teacher_tiou_gen"] = _tt_t.repeat_interleave(_rf, dim=0)""",
"""        _need_teacher_tiou = (
            self.teacher_tiou_mode in ("generate", "forced")
            or self.adaptive_controller in ("paper", "quality_v1")
        )
        # [消融] 本轮 teacher 评分失败的 group 集合(每次 rollout 重置)
        self._teacher_tiou_failed_gkeys = set()
        if _need_teacher_tiou and gt_spans is not None:
            _use_gen = (self.teacher_tiou_mode == "generate")
            if _use_gen and self.teacher_tiou_hybrid:
                # ---- [消融 hybrid] 仅 all-zero 组走 generate, 其余走 forced ----
                _az = result.get("group_all_zero", None)
                _az_keys, _all_keys = set(), set()
                for _i, _d in enumerate(inputs):
                    _gk = self._group_key(_d)
                    _all_keys.add(_gk)
                    if _az is not None:
                        try:
                            if bool(_az.reshape(-1)[_i].item()):
                                _az_keys.add(_gk)
                        except Exception:
                            pass
                if self.accelerator.is_main_process:
                    print(f"[TGEN-HYBRID] generate 组 {len(_az_keys)}/{len(_all_keys)} "
                          f"(其余走 forced)", flush=True)
                _tt_gen = self._teacher_generate_tiou(inputs, only_gkeys=_az_keys)
                _tt_forced = self._teacher_forced_group_tiou(
                    inputs, result["completion_ids"], result["completion_mask"]
                )
                if _tt_gen is None:
                    # generate 整体失败 -> 全部回退 forced, 并标记 all-zero 组评分失败
                    self._teacher_tiou_failed_gkeys |= _az_keys
                    _tt = _tt_forced
                else:
                    _gen_map = dict(self._last_teacher_group_tiou or {})
                    _tt = []
                    for _i, _d in enumerate(inputs):
                        _gk = self._group_key(_d)
                        if _gk in _gen_map:
                            _tt.append(_gen_map[_gk])
                        else:
                            _tt.append(_tt_forced[_i] if _tt_forced is not None else 0.0)
            elif _use_gen:
                _tt = self._teacher_generate_tiou(inputs)
                if _tt is None:
                    # [消融] 教师评分失败 -> 记录失败的 group, 这些组关闭蒸馏
                    for _d in inputs:
                        self._teacher_tiou_failed_gkeys.add(self._group_key(_d))
                    _tt = self._teacher_forced_group_tiou(
                        inputs, result["completion_ids"], result["completion_mask"]
                    )
                    if self.accelerator.is_main_process:
                        print("[TGEN] generate 失败 -> 回退 forced, 但这些组关闭蒸馏", flush=True)
            else:
                _tt = self._teacher_forced_group_tiou(
                    inputs, result["completion_ids"], result["completion_mask"]
                )
            if _tt is not None:
                _tt_t = torch.tensor(_tt, dtype=torch.float32)
                _rf = max(1, result["advantages"].shape[0] // len(inputs))
                result["teacher_tiou_gen"] = _tt_t.repeat_interleave(_rf, dim=0)
            # [消融] 教师评分失败掩码(展开到 completion 级, 随 shuffle/split 对齐)
            if self._teacher_tiou_failed_gkeys:
                _fm = torch.tensor(
                    [1.0 if self._group_key(_d) in self._teacher_tiou_failed_gkeys else 0.0
                     for _d in inputs], dtype=torch.float32
                )
                _rf2 = max(1, result["advantages"].shape[0] // len(inputs))
                result["teacher_tiou_failed"] = _fm.repeat_interleave(_rf2, dim=0)""",
'9-tiou-dispatch')

# =========================================================================
# 6) quality_v1 控制器
# =========================================================================
rep(TR,
"""        if self.adaptive_controller == "paper":
            _rt = result.get("teacher_tiou_gen", None)""",
"""        # ==============================================================
        # [消融] quality_v1 控制器
        #   T = 教师组平均 tIoU (generate 口径, 真实独立采样)
        #   S = 学生组平均 tIoU
        #   if T <= S + margin  or  T < t_min:      weight = 0.0
        #   elif all_zero and T >= t_dead:           weight = 2.0
        #   else:                                    weight = 1.0
        # 三个阈值均可配置。权重只应用一次(走 _lam_in 分支, 与 dead_rescue 互斥)。
        # 教师评分失败的组 -> weight = 0 (关闭蒸馏)。
        # ==============================================================
        if self.adaptive_controller == "quality_v1":
            _rt = result.get("teacher_tiou_gen", None)
            _rs = result.get("group_reward_mean", None)
            _az = result.get("group_all_zero", None)
            _tf = result.get("teacher_tiou_failed", None)
            if _rt is not None and _rs is not None:
                _rs = _rs.detach().float().cpu()
                _rt = _rt.detach().float().cpu()
                _n = min(_rt.numel(), _rs.numel())
                _rt, _rs = _rt[:_n], _rs[:_n]
                _azb = (_az.detach().bool().cpu()[:_n] if _az is not None
                        else torch.zeros(_n, dtype=torch.bool))
                _tfb = (_tf.detach().float().cpu()[:_n] > 0.5 if _tf is not None
                        else torch.zeros(_n, dtype=torch.bool))

                _m = self.quality_v1_margin
                _tmin = self.quality_v1_t_min
                _tdead = self.quality_v1_t_dead
                _w0 = self.quality_v1_lambda_no_edge
                _w1 = self.quality_v1_lambda_normal
                _w2 = self.quality_v1_lambda_dead

                # 优先级 1: 教师无优势 或 教师本身太弱 -> 不蒸馏
                _no_edge = (_rt <= _rs + _m) | (_rt < _tmin)
                lam = torch.full((_n,), _w1, dtype=torch.float32)
                lam[_no_edge] = _w0
                # 优先级 2: 学生全零 且 教师足够强 -> 加倍
                _dead = (~_no_edge) & _azb & (_rt >= _tdead)
                lam[_dead] = _w2
                # 教师评分失败 -> 关闭该组蒸馏(最高优先级, 覆盖上面所有判定)
                lam[_tfb] = _w0
                result["lambda_adapt"] = lam

                # ---- 全局统计(跨卡 all-gather 后算占比) ----
                _st = self._qv1_stats
                _st["w0"] += int((lam == _w0).sum().item())
                _st["w1"] += int((lam == _w1).sum().item())
                _st["w2"] += int((lam == _w2).sum().item())
                _st["n"] += int(lam.numel())
                _st["failed"] += int(_tfb.sum().item())
                _st["T_sum"] += float(_rt.sum().item())
                _st["S_sum"] += float(_rs.sum().item())
                _st["cnt"] += int(_n)
                if self.accelerator.is_main_process:
                    _tot = max(1, _st["n"])
                    print(f"[QV1] step={getattr(self.state,'global_step',-1)} "
                          f"T={_rt.mean().item():.4f} S={_rs.mean().item():.4f} "
                          f"gap={(float(_st['T_sum'])-float(_st['S_sum']))/max(1,_st['cnt']):+.4f} "
                          f"w0={_st['w0']/_tot:.3f} w1={_st['w1']/_tot:.3f} w2={_st['w2']/_tot:.3f} "
                          f"failed={_st['failed']/_tot:.3f} "
                          f"(margin={_m} t_min={_tmin} t_dead={_tdead})", flush=True)
                # 逐组明细(便于核对判定)
                if self.accelerator.is_main_process and getattr(self.state, "global_step", -1) < 3:
                    for _i in range(min(8, _n)):
                        print(f"[QV1-G] i={_i} T={_rt[_i].item():.4f} S={_rs[_i].item():.4f} "
                              f"az={int(_azb[_i].item())} tfail={int(_tfb[_i].item())} "
                              f"-> w={lam[_i].item()}", flush=True)
            elif self.accelerator.is_main_process and not self._qv1_warned:
                self._qv1_warned = True
                print(f"[QV1] 警告: controller=quality_v1 但缺少统计 "
                      f"(teacher_tiou_gen={_rt is not None}, group_reward_mean={_rs is not None}) "
                      f"-> 本次退化为 λ≡1", flush=True)

        if self.adaptive_controller == "paper":
            _rt = result.get("teacher_tiou_gen", None)""",
'10-quality-v1')

# =========================================================================
# 7) _compute_loss_impl: _lam_in 也要认 quality_v1
# =========================================================================
rep(TR,
"""        _lam_in = inputs.get("lambda_adapt", None) if self.adaptive_controller == "paper" else None""",
"""        # [消融] quality_v1 与 paper 共用同一条 λ 通路:
        # 该分支与下面的 dead_rescue 是 elif 互斥关系, 因此权重只会被应用一次,
        # 不会和 rescue 的 dead_rescue_multiplier 重复加权。
        _lam_in = (inputs.get("lambda_adapt", None)
                   if self.adaptive_controller in ("paper", "quality_v1") else None)""",
'11-lam-in')

rep(TR,
"""                    dead_rescue_triggered = bool((lam_s == self.controller_lambda_dead).any().item())
                    negative_teacher_downweighted = bool(
                        (lam_s == self.controller_lambda_no_edge).any().item()
                    )""",
"""                    if self.adaptive_controller == "quality_v1":
                        # [消融] quality_v1 的三档权重
                        dead_rescue_triggered = bool(
                            (lam_s == self.quality_v1_lambda_dead).any().item())
                        negative_teacher_downweighted = bool(
                            (lam_s == self.quality_v1_lambda_no_edge).any().item())
                        # 记录 qv1 逐样本权重供日志核对
                        self._qv1_last_lam = lam_s.detach().cpu()
                    else:
                        dead_rescue_triggered = bool((lam_s == self.controller_lambda_dead).any().item())
                        negative_teacher_downweighted = bool(
                            (lam_s == self.controller_lambda_no_edge).any().item()
                        )""",
'12-lam-apply')

# =========================================================================
# 8) 训练脚本: 新增 args + 透传
# =========================================================================
rep(EN,
"""    controller_skip_zero: bool = field(""",
"""    # ================= [消融 quality_v1] 新增参数 =================
    quality_v1_margin: float = field(
        default=0.05,
        metadata={"help": "[quality_v1] T <= S + margin -> weight=0.0"},
    )
    quality_v1_t_min: float = field(
        default=0.4,
        metadata={"help": "[quality_v1] T < t_min -> weight=0.0 (教师本身太弱, 不蒸馏)"},
    )
    quality_v1_t_dead: float = field(
        default=0.6,
        metadata={"help": "[quality_v1] 学生全零 且 T >= t_dead -> weight=2.0"},
    )
    quality_v1_lambda_no_edge: float = field(
        default=0.0,
        metadata={"help": "[quality_v1] 无优势/教师太弱/评分失败 时的权重"},
    )
    quality_v1_lambda_dead: float = field(
        default=2.0,
        metadata={"help": "[quality_v1] 学生全零且教师够强 时的权重"},
    )
    quality_v1_lambda_normal: float = field(
        default=1.0,
        metadata={"help": "[quality_v1] 其余情况的权重"},
    )
    teacher_tiou_hybrid: bool = field(
        default=False,
        metadata={"help": "[消融] teacher_tiou_mode=generate 时, 仅对 all-zero 组用 generate, "
                          "其余组用 forced(便宜), 降低计算成本"},
    )
    teacher_gen_oom_backoff: bool = field(
        default=True,
        metadata={"help": "[消融] generate OOM 时自动把 chunk 砍半重试"},
    )
    teacher_gen_min_chunk: int = field(
        default=1,
        metadata={"help": "[消融] OOM 回退的最小 chunk(砍到这个值仍失败则放弃该组)"},
    )
    # ================= [消融 quality_v1] 结束 =================

    controller_skip_zero: bool = field(""",
'13-entry-args')

rep(EN,
"""        controller_skip_zero=opd_args.controller_skip_zero,""",
"""        controller_skip_zero=opd_args.controller_skip_zero,
        # ---- [消融 quality_v1] 透传 ----
        quality_v1_margin=opd_args.quality_v1_margin,
        quality_v1_t_min=opd_args.quality_v1_t_min,
        quality_v1_t_dead=opd_args.quality_v1_t_dead,
        quality_v1_lambda_no_edge=opd_args.quality_v1_lambda_no_edge,
        quality_v1_lambda_dead=opd_args.quality_v1_lambda_dead,
        quality_v1_lambda_normal=opd_args.quality_v1_lambda_normal,
        teacher_tiou_hybrid=opd_args.teacher_tiou_hybrid,
        teacher_gen_oom_backoff=opd_args.teacher_gen_oom_backoff,
        teacher_gen_min_chunk=opd_args.teacher_gen_min_chunk,
        # ---- [消融 quality_v1] 结束 ----""",
'14-entry-pass')

print('=== 成功 ===')
for t in ok: print('  ✅', t)
if fail:
    print('=== 失败 ===')
    for t in fail: print('  ❌', t)
    sys.exit(1)
print(f'\n全部 {len(ok)} 处改动应用成功')
