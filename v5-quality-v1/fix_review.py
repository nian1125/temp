#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
按 PICK_quality_v1_review (1).md 逐项修复。
约束: 保留 paper 控制器与 Pure GRPO 行为; 不调整算法参数(0.05/0.4/0.6/0/1/2)。
作用于 /tmp/ablation_qv1/zwz/ 副本。
"""
import sys
from pathlib import Path

W = Path('/tmp/ablation_qv1')
TR = W / 'zwz/trainer/opd_grpo_trainer.py'

ok, fail = [], []
def rep(old, new, tag, path=TR):
    t = path.read_text(encoding='utf-8')
    if old not in t:
        fail.append(f'{tag}: 锚点未找到'); return False
    if t.count(old) != 1:
        fail.append(f'{tag}: 锚点出现 {t.count(old)} 次(需唯一)'); return False
    path.write_text(t.replace(old, new, 1), encoding='utf-8')
    ok.append(tag); return True

# =========================================================================
# [§3] generate 与 forced 共享 _last_teacher_group_tiou -> hybrid 读到 forced 结果
#   修: generate 写独立字段 _last_teacher_gen_map; hybrid 按对齐的
#       group_all_zero 掩码选择(不按"是否在 map 里"); 记录 score_source
# =========================================================================
rep("""        gmean = {k: (s / c if c else 0.0) for k, (s, c) in merged.items()}
        self._last_teacher_group_tiou = gmean
        return [gmean.get(self._group_key(d), 0.0) for d in inputs]

    def log(self, logs, *args, **kwargs):""",
"""        gmean = {k: (s / c if c else 0.0) for k, (s, c) in merged.items()}
        # [§3修复] generate 用独立字段, 不再覆盖 forced 的 _last_teacher_group_tiou
        self._last_teacher_gen_map = gmean
        self._last_teacher_gen_counts = {k: c for k, (_, c) in merged.items()}
        return [gmean.get(self._group_key(d), 0.0) for d in inputs]

    def log(self, logs, *args, **kwargs):""",
'§3-generate-独立字段')

rep("""        self._teacher_tiou_failed_gkeys = set()
        self._qv1_warned = False""",
"""        self._teacher_tiou_failed_gkeys = set()
        self._last_teacher_gen_map = {}
        self._last_teacher_gen_counts = {}
        self._qv1_warned = False""",
'§3-初始化独立字段')

# =========================================================================
# [§2c] OOM 回退后要同步缩小本组后续 chunk
# =========================================================================
rep("""                                _oom_retries += 1
                                torch.cuda.empty_cache()
                                nb = max(self.teacher_gen_min_chunk, nb // 2)
                                if self.accelerator.is_main_process:
                                    print(f"[TGEN] OOM -> chunk 降到 {nb} 重试 "
                                          f"(第 {_oom_retries} 次, group={gkey[:2]})", flush=True)""",
"""                                _oom_retries += 1
                                torch.cuda.empty_cache()
                                nb = max(self.teacher_gen_min_chunk, nb // 2)
                                # [§2c修复] 同步缩小本组后续 chunk, 否则下一批又用回大尺寸
                                chunk = nb
                                if self.accelerator.is_main_process:
                                    print(f"[TGEN] OOM -> chunk 降到 {nb} 重试 "
                                          f"(第 {_oom_retries} 次, group={gkey[:2]}, "
                                          f"后续批次同步用 {chunk})", flush=True)""",
'§2c-OOM-同步缩小chunk')

# =========================================================================
# [§3] hybrid 分流: 按对齐的 group_all_zero 掩码选择, 记录 score_source
# =========================================================================
rep("""            _use_gen = (self.teacher_tiou_mode == "generate")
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
"""            _use_gen = (self.teacher_tiou_mode == "generate")
            _rf = max(1, result["advantages"].shape[0] // len(inputs))
            # [§3修复] 每行打分来源: generate / forced / failed
            _src = ["failed"] * len(inputs)
            _tt = None

            if _use_gen and self.teacher_tiou_hybrid:
                # ---- [§3修复] hybrid: 按【已展开且对齐】的 group_all_zero 掩码选择 ----
                _az = result.get("group_all_zero", None)
                if _az is None:
                    raise RuntimeError("[QV1] hybrid 需要 group_all_zero, 但结果里缺失")
                _azf = _az.detach().bool().cpu().reshape(-1)
                if _azf.numel() != result["advantages"].shape[0]:
                    raise RuntimeError(
                        f"[QV1] group_all_zero 行数 {_azf.numel()} != 展开行数 "
                        f"{result['advantages'].shape[0]}")
                # 逐 prompt(=group) 的全零标记: 取每组第一条
                _az_prompt = _azf.reshape(len(inputs), _rf)[:, 0].tolist()
                _az_keys = {self._group_key(_d) for _i, _d in enumerate(inputs) if _az_prompt[_i]}
                if self.accelerator.is_main_process:
                    print(f"[TGEN-HYBRID] generate 组 {len(_az_keys)}/{len(inputs)} "
                          f"(其余走 forced)", flush=True)
                # 所有 rank 都参与集合通信, 即使本卡没有全零组
                _tt_gen = self._teacher_generate_tiou(inputs, only_gkeys=_az_keys)
                _tt_forced = self._teacher_forced_group_tiou(
                    inputs, result["completion_ids"], result["completion_mask"]
                )
                _gen_map = dict(self._last_teacher_gen_map or {})
                _tt = []
                for _i, _d in enumerate(inputs):
                    _gk = self._group_key(_d)
                    if _az_prompt[_i]:
                        # 本组应当走 generate
                        if _tt_gen is not None and _gk in _gen_map:
                            _tt.append(_gen_map[_gk]); _src[_i] = "generate"
                        else:
                            # [§2修复] 该组 generate 失败 -> 关闭蒸馏, 不拿 forced 顶替 T
                            self._teacher_tiou_failed_gkeys.add(_gk)
                            _tt.append(0.0); _src[_i] = "failed"
                    else:
                        if _tt_forced is not None:
                            _tt.append(_tt_forced[_i]); _src[_i] = "forced"
                        else:
                            self._teacher_tiou_failed_gkeys.add(_gk)
                            _tt.append(0.0); _src[_i] = "failed"
            elif _use_gen:
                _tt_gen = self._teacher_generate_tiou(inputs)
                if _tt_gen is None:
                    # [§2修复] 纯 generate 失败: 不再跑 forced 顶替 T, 全部关闭蒸馏
                    for _d in inputs:
                        self._teacher_tiou_failed_gkeys.add(self._group_key(_d))
                    _tt = [0.0] * len(inputs)
                    if self.accelerator.is_main_process:
                        print("[TGEN] generate 失败 -> 全部组关闭蒸馏(不再用 forced 顶替 T)",
                              flush=True)
                else:
                    _tt = list(_tt_gen)
                    _src = ["generate"] * len(inputs)
            else:
                _tt_forced = self._teacher_forced_group_tiou(
                    inputs, result["completion_ids"], result["completion_mask"]
                )
                if _tt_forced is None:
                    for _d in inputs:
                        self._teacher_tiou_failed_gkeys.add(self._group_key(_d))
                    _tt = [0.0] * len(inputs)
                else:
                    _tt = list(_tt_forced)
                    _src = ["forced"] * len(inputs)

            _tt_t = torch.tensor(_tt, dtype=torch.float32)
            result["teacher_tiou_gen"] = _tt_t.repeat_interleave(_rf, dim=0)
            # [§3修复] score_source 随 shuffle/split 对齐(0=generate 1=forced 2=failed)
            _SRC_CODE = {"generate": 0.0, "forced": 1.0, "failed": 2.0}
            result["teacher_score_source"] = torch.tensor(
                [_SRC_CODE[s] for s in _src], dtype=torch.float32
            ).repeat_interleave(_rf, dim=0)
            # 教师评分失败掩码(展开到 completion 级)
            _fm = torch.tensor(
                [1.0 if self._group_key(_d) in self._teacher_tiou_failed_gkeys else 0.0
                 for _d in inputs], dtype=torch.float32
            )
            result["teacher_tiou_failed"] = _fm.repeat_interleave(_rf, dim=0)""",
'§3-hybrid-按掩码分流')

# =========================================================================
# [§2] quality_v1: 始终创建显式全零权重; 仅有效行写 1/2; 故障固定 0;
#      缺字段/维度错位直接暴露(不用 min 静默截短); NaN 视为无效
# =========================================================================
rep("""        if self.adaptive_controller == "quality_v1":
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
""",
"""        if self.adaptive_controller == "quality_v1":
            _n_rows = int(result["advantages"].shape[0])
            # [§2修复] 始终创建显式全零权重: 任何缺失/失败都表现为"关闭蒸馏",
            # 绝不退化成"没有 lambda_adapt -> 按未加权均值蒸馏"。
            lam = torch.zeros(_n_rows, dtype=torch.float32)
            result["lambda_adapt"] = lam

            _rt = result.get("teacher_tiou_gen", None)
            _rs = result.get("group_reward_mean", None)
            _az = result.get("group_all_zero", None)
            _tf = result.get("teacher_tiou_failed", None)
            _sc = result.get("teacher_score_source", None)

            # [§2修复] 缺必要字段直接暴露, 不用静默退化
            if _rt is None or _rs is None:
                raise RuntimeError(
                    "[QV1] quality_v1 缺少必要字段: "
                    f"teacher_tiou_gen={_rt is not None}, group_reward_mean={_rs is not None}. "
                    "无法判定教师能力, 中止以免按未加权均值蒸馏。")
            if _az is None:
                raise RuntimeError("[QV1] quality_v1 缺少 group_all_zero")

            _rt = _rt.detach().float().cpu().reshape(-1)
            _rs = _rs.detach().float().cpu().reshape(-1)
            _azb = _az.detach().bool().cpu().reshape(-1)
            _tfb = (_tf.detach().float().cpu().reshape(-1) > 0.5
                    if _tf is not None else torch.zeros(_n_rows, dtype=torch.bool))

            # [§2修复] 维度错位直接暴露, 不用 min() 静默截短
            for _nm, _t in (("teacher_tiou_gen", _rt), ("group_reward_mean", _rs),
                            ("group_all_zero", _azb), ("teacher_tiou_failed", _tfb)):
                if _t.numel() != _n_rows:
                    raise RuntimeError(
                        f"[QV1] {_nm} 行数 {_t.numel()} != 展开行数 {_n_rows}; "
                        "维度错位, 中止以免权重与样本错配。")

            _m = self.quality_v1_margin
            _tmin = self.quality_v1_t_min
            _tdead = self.quality_v1_t_dead
            _w0 = self.quality_v1_lambda_no_edge
            _w1 = self.quality_v1_lambda_normal
            _w2 = self.quality_v1_lambda_dead

            # [§2修复] 有效性: 有限 + 在 [0,1] + 未失败 + 来源不是 failed
            _finite = torch.isfinite(_rt) & torch.isfinite(_rs)
            _inrange = (_rt >= 0.0) & (_rt <= 1.0) & (_rs >= 0.0) & (_rs <= 1.0)
            _notfail = ~_tfb
            _src_ok = torch.ones(_n_rows, dtype=torch.bool)
            if _sc is not None:
                _scf = _sc.detach().float().cpu().reshape(-1)
                if _scf.numel() == _n_rows:
                    _src_ok = _scf < 1.5          # 0=generate 1=forced 2=failed
            _valid = _finite & _inrange & _notfail & _src_ok

            # 优先级 1: 教师无优势 或 教师本身太弱 -> 不蒸馏
            _no_edge = (_rt <= _rs + _m) | (_rt < _tmin)
            _w = torch.full((_n_rows,), _w1, dtype=torch.float32)
            _w[_no_edge] = _w0
            # 优先级 2: 学生全零 且 教师足够强 -> 加倍
            _dead = (~_no_edge) & _azb & (_rt >= _tdead)
            _w[_dead] = _w2
            # [§2修复] 无效行固定 0(关闭蒸馏), 不用"模型答错"和"技术失败"混为一类
            lam = torch.where(_valid, _w, torch.zeros_like(_w))
            result["lambda_adapt"] = lam
            result["qv1_valid"] = _valid
            result["qv1_score_source"] = (_sc.detach().float().cpu().reshape(-1)
                                          if _sc is not None else torch.full((_n_rows,), -1.0))
""",
'§2-显式全零权重')

# =========================================================================
# [§4a] 日志: 按唯一 rollout 组 ID 跨卡统计; 批次与累计分开;
#        T/S/gap 在同一有效子集; 写入 qv1_* 指标
# =========================================================================
rep("""                # ---- 全局统计(跨卡 all-gather 后算占比) ----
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
                      f"-> 本次退化为 λ≡1", flush=True)""",
"""                # ---- [§4a修复] 按【唯一 rollout 组 ID】跨卡统计 ----
                # 组 = prompt(不是 completion): 本地 len(inputs) 个组, 跨卡按 gkey 去重。
                _gstat = {}
                for _i, _d in enumerate(inputs):
                    _gk = self._group_key(_d)
                    if _gk in _gstat:
                        continue          # 同组在本卡的重复条目只算一次
                    _lo = _i * _rf
                    _T_i = float(_rt[_lo].item())
                    _S_i = float(_rs[_lo].item())
                    _v_i = bool(_valid[_lo].item())
                    _gstat[_gk] = {
                        "T": _T_i, "S": _S_i, "valid": _v_i,
                        "w": float(lam[_lo].item()),
                        "az": bool(_azb[_lo].item()),
                        "src": (float(result["qv1_score_source"][_lo].item())
                                if "qv1_score_source" in result else -1.0),
                    }
                _shards = gather_object([_gstat])
                _merged = {}
                for _sh in _shards:
                    for _k, _v in _sh.items():
                        _merged.setdefault(_k, _v)      # 同组跨卡只保留一份
                _ngrp = max(1, len(_merged))
                _vals = [v for v in _merged.values() if v["valid"]]
                _nv = len(_vals)
                _bw0 = sum(1 for v in _merged.values() if v["w"] == _w0)
                _bw1 = sum(1 for v in _merged.values() if v["w"] == _w1)
                _bw2 = sum(1 for v in _merged.values() if v["w"] == _w2)
                _bfail = sum(1 for v in _merged.values() if not v["valid"])
                # T/S/gap 在【同一有效子集】上算
                _bT = (sum(v["T"] for v in _vals) / _nv) if _nv else float("nan")
                _bS = (sum(v["S"] for v in _vals) / _nv) if _nv else float("nan")
                _bgap = (_bT - _bS) if _nv else float("nan")

                # 累计值(与当前批次分开)
                _st = self._qv1_stats
                _st["w0"] += _bw0; _st["w1"] += _bw1; _st["w2"] += _bw2
                _st["n"] += len(_merged); _st["failed"] += _bfail
                _st["T_sum"] += sum(v["T"] for v in _vals)
                _st["S_sum"] += sum(v["S"] for v in _vals)
                _st["cnt"] += _nv
                _ctot = max(1, _st["n"])

                # [§4a修复] 写入 qv1_* 指标(此前只注册未写入); 整批权重为 0 时照常记账
                _md = "train" if self.model.training else "eval"
                for _k, _v in (("qv1_teacher_tiou", _bT), ("qv1_student_tiou", _bS),
                               ("qv1_ability_gap", _bgap),
                               ("qv1_w0_frac", _bw0 / _ngrp), ("qv1_w1_frac", _bw1 / _ngrp),
                               ("qv1_w2_frac", _bw2 / _ngrp),
                               ("qv1_teacher_failed_frac", _bfail / _ngrp)):
                    self._metrics[_md][_k].append(
                        0.0 if (_v != _v) else float(_v))     # NaN -> 0.0 记账

                if self.accelerator.is_main_process:
                    print(f"[QV1] step={getattr(self.state,'global_step',-1)} "
                          f"组={len(_merged)} 有效={_nv} "
                          f"T={_bT:.4f} S={_bS:.4f} gap={_bgap:+.4f} | "
                          f"本批 w0={_bw0/_ngrp:.3f} w1={_bw1/_ngrp:.3f} w2={_bw2/_ngrp:.3f} "
                          f"fail={_bfail/_ngrp:.3f} | "
                          f"累计 w0={_st['w0']/_ctot:.3f} w1={_st['w1']/_ctot:.3f} "
                          f"w2={_st['w2']/_ctot:.3f} fail={_st['failed']/_ctot:.3f} "
                          f"(margin={_m} t_min={_tmin} t_dead={_tdead})", flush=True)
                # 逐组明细(便于核对判定; 前 3 步)
                if self.accelerator.is_main_process and getattr(self.state, "global_step", -1) < 3:
                    for _gi, (_gk, _v) in enumerate(list(_merged.items())[:8]):
                        print(f"[QV1-G] g={_gi} T={_v['T']:.4f} S={_v['S']:.4f} "
                              f"az={int(_v['az'])} src={int(_v['src'])} "
                              f"valid={int(_v['valid'])} -> w={_v['w']}", flush=True)
            elif self.accelerator.is_main_process and not self._qv1_warned:
                self._qv1_warned = True
                print(f"[QV1] 警告: controller=quality_v1 但缺少统计 "
                      f"(teacher_tiou_gen={_rt is not None}, group_reward_mean={_rs is not None})",
                      flush=True)""",
'§4a-组级统计+写入指标')

# =========================================================================
# [§4b] JSONL: is_dead 取 group_all_zero; jsd_weight 取最终实际权重
# =========================================================================
rep("""                        for i in range(per_sample_jsd.size(0)):
                            _is_dead = bool(dead_mask[i].item()) if (
                                dead_mask is not None and i < dead_mask.numel()) else False
                            _row = {
                                "step": self.state.global_step,
                                "block_id": block_id,
                                "update_idx": update_idx_in_block,
                                "sample_idx": i,
                                "per_sample_jsd": per_sample_jsd[i].item(),
                                # 逐样本真实权重(原来写的是整批均值, B>1 时不可用)
                                "jsd_weight": (self.dead_rescue_multiplier if _is_dead else 1.0)
                                              if dead_mask is not None else 1.0,
                                "jsd_weight_batch_mean": sample_weight_mean,
                                "is_dead": _is_dead,
                                "lambda_adapt": (float(_lam_in.reshape(-1)[i].item())
                                                 if (_lam_in is not None
                                                     and i < _lam_in.numel()) else None),""",
"""                        # [§4b修复] quality_v1 下旧 dead_mask 不可用于判断新控制器:
                        #   is_dead    -> 取 group_all_zero
                        #   jsd_weight -> 取最终实际权重(lambda_adapt)
                        _gaz = inputs.get("group_all_zero", None)
                        _qsrc = inputs.get("qv1_score_source", None)
                        _qval = inputs.get("qv1_valid", None)
                        for i in range(per_sample_jsd.size(0)):
                            _is_dead = bool(dead_mask[i].item()) if (
                                dead_mask is not None and i < dead_mask.numel()) else False
                            _is_az = (bool(_gaz.reshape(-1)[i].item())
                                      if (_gaz is not None and i < _gaz.numel()) else None)
                            if _lam_in is not None and i < _lam_in.numel():
                                _w_actual = float(_lam_in.reshape(-1)[i].item())
                            elif dead_mask is not None and i < dead_mask.numel():
                                _w_actual = (self.dead_rescue_multiplier if _is_dead else 1.0)
                            else:
                                _w_actual = 1.0
                            _row = {
                                "step": self.state.global_step,
                                "block_id": block_id,
                                "update_idx": update_idx_in_block,
                                "sample_idx": i,
                                "per_sample_jsd": per_sample_jsd[i].item(),
                                # [§4b修复] 逐样本最终实际权重
                                "jsd_weight": _w_actual,
                                "jsd_weight_batch_mean": sample_weight_mean,
                                # [§4b修复] 旧 rescue 的死组标记(quality_v1 下恒 false, 仅供参考)
                                "is_dead_legacy_rescue": _is_dead,
                                # [§4b修复] 新控制器口径的全零组标记
                                "is_dead": _is_az,
                                "group_all_zero": _is_az,
                                "score_source": (int(_qsrc.reshape(-1)[i].item())
                                                 if (_qsrc is not None and i < _qsrc.numel())
                                                 else None),
                                "qv1_valid": (bool(_qval.reshape(-1)[i].item())
                                              if (_qval is not None and i < _qval.numel())
                                              else None),
                                "lambda_adapt": (float(_lam_in.reshape(-1)[i].item())
                                                 if (_lam_in is not None
                                                     and i < _lam_in.numel()) else None),""",
'§4b-JSONL口径')

# =========================================================================
# [§4c] 每组实际采样数: 记录并校验, 跨卡合并后不应超过 n_roll
# =========================================================================
rep("""        # 跨进程归并: 保证同一 group 在所有卡上拿到相同的 r̄_g^T
        from accelerate.utils import gather_object
        shards = gather_object([local])
        merged = {}
        for sh in shards:
            for k, (s, c) in sh.items():
                acc = merged.setdefault(k, [0.0, 0])
                acc[0] += s
                acc[1] += c
        gmean = {k: (s / c if c else 0.0) for k, (s, c) in merged.items()}
        # [§3修复] generate 用独立字段, 不再覆盖 forced 的 _last_teacher_group_tiou
        self._last_teacher_gen_map = gmean
        self._last_teacher_gen_counts = {k: c for k, (_, c) in merged.items()}""",
"""        # 跨进程归并: 保证同一 group 在所有卡上拿到相同的 r̄_g^T
        from accelerate.utils import gather_object
        shards = gather_object([local])
        merged = {}
        for sh in shards:
            for k, (s, c) in sh.items():
                acc = merged.setdefault(k, [0.0, 0])
                acc[0] += s
                acc[1] += c
        # [§4c修复] 校验每组实际采样数: 跨卡合并后不应超过 n_roll
        _bad = {k: c for k, (_, c) in merged.items() if c > n_roll}
        if _bad and self.accelerator.is_main_process:
            print(f"[TGEN] ⚠️ 有 {len(_bad)} 个组采样数 > n_roll={n_roll}: "
                  f"{list(_bad.items())[:3]} —— 检查跨卡去重", flush=True)
        gmean = {k: (s / c if c else 0.0) for k, (s, c) in merged.items()}
        # [§3修复] generate 用独立字段, 不再覆盖 forced 的 _last_teacher_group_tiou
        self._last_teacher_gen_map = gmean
        self._last_teacher_gen_counts = {k: c for k, (_, c) in merged.items()}""",
'§4c-采样数校验')

print('=== 成功 ===')
for t in ok: print('  ✅', t)
if fail:
    print('=== 失败 ===')
    for t in fail: print('  ❌', t)
    sys.exit(1)
print(f'\n全部 {len(ok)} 处修复应用成功')
