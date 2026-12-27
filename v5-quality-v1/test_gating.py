#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
quality_v1 门控回归测试(隔离逻辑, 无 GPU / 无模型前向)。

做法: 从 opd_grpo_trainer.py 抽取【真实】的 quality_v1 门控块, 用一个纯 Python
的最小 torch 垫片执行, 以固定分数代替模型前向。这是逻辑验证, 非训练实测。

覆盖 PICK_quality_v1_review (1).md:
  §3 隔离复现表(5 行)
  §5.2 边界: T=S+0.05 / T=0.40 / 全零 T=0.60 / 单组失败 / 缺字段 / 维度错位
"""
import math, re, sys, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / 'zwz/trainer/opd_grpo_trainer.py'

# =========================================================================
# 最小 torch 垫片(只实现门控块用到的算子)
# =========================================================================
class T:
    """1-D tensor, 纯 Python。"""
    __slots__ = ('v', 'is_bool')
    def __init__(self, v, is_bool=False):
        self.v = list(v); self.is_bool = is_bool
    # --- chainable no-ops ---
    def detach(self): return self
    def float(self):  return T([float(x) for x in self.v])
    def cpu(self):    return self
    def bool(self):   return T([bool(x) for x in self.v], True)
    def reshape(self, *s): return self
    def numel(self):  return len(self.v)
    @property
    def shape(self):  return (len(self.v),)
    def item(self):   return self.v[0] if len(self.v) == 1 else self.v
    def tolist(self): return list(self.v)
    def clone(self):  return T(list(self.v), self.is_bool)
    def sum(self):    return sum(self.v)
    def __len__(self): return len(self.v)
    def __iter__(self): return iter(self.v)
    def __repr__(self): return f"T({self.v})"
    # --- elementwise ---
    def _bin(self, o, f):
        if isinstance(o, T):
            return T([f(a, b) for a, b in zip(self.v, o.v)], self.is_bool and o.is_bool)
        return T([f(a, o) for a in self.v], self.is_bool)
    def __add__(self, o): return self._bin(o, lambda a, b: a + b)
    def __radd__(self, o): return self._bin(o, lambda a, b: b + a)
    def __sub__(self, o): return self._bin(o, lambda a, b: a - b)
    def __rsub__(self, o): return self._bin(o, lambda a, b: b - a)
    def __lt__(self, o):  return self._bin(o, lambda a, b: a < b)
    def __le__(self, o):  return self._bin(o, lambda a, b: a <= b)
    def __gt__(self, o):  return self._bin(o, lambda a, b: a > b)
    def __ge__(self, o):  return self._bin(o, lambda a, b: a >= b)
    def __eq__(self, o):  return self._bin(o, lambda a, b: a == b)
    def __ne__(self, o):  return self._bin(o, lambda a, b: a != b)
    def __and__(self, o): return self._bin(o, lambda a, b: bool(a) and bool(b))
    def __or__(self, o):  return self._bin(o, lambda a, b: bool(a) or bool(b))
    def __invert__(self): return T([not bool(x) for x in self.v], True)
    # --- mask assignment ---
    def __setitem__(self, mask, val):
        if isinstance(mask, T):
            for i, m in enumerate(mask.v):
                if m: self.v[i] = val
        else:
            self.v[mask] = val
    def __getitem__(self, k):
        if isinstance(k, T):
            return T([x for x, m in zip(self.v, k.v) if m], self.is_bool)
        if isinstance(k, slice):
            return T(self.v[k], self.is_bool)
        return self.v[k]

def _zeros(n, dtype=None):  return T([0.0] * n)
def _ones(n, dtype=None):   return T([1.0] * n)
def _full(shape, fill, dtype=None):
    n = shape[0] if isinstance(shape, tuple) else shape
    return T([fill] * n)
def _zeros_like(t):         return T([0.0] * len(t.v))
def _isfinite(t):           return T([math.isfinite(x) for x in t.v], True)
def _where(cond, a, b):
    return T([x if c else y for c, x, y in zip(cond.v, a.v, b.v)])

class _TorchShim:
    zeros, ones, full, zeros_like, isfinite, where = (
        staticmethod(_zeros), staticmethod(_ones), staticmethod(_full),
        staticmethod(_zeros_like), staticmethod(_isfinite), staticmethod(_where))
    float32 = 'float32'; bool_ = 'bool'; bool = 'bool'
    float = 'float32'; int64 = 'int64'; long = 'int64'

# =========================================================================
# 抽取真实门控块
# =========================================================================
def extract_gating_block():
    src = SRC.read_text(encoding='utf-8')
    s = src.index('        if self.adaptive_controller == "quality_v1":')
    e = src.index('result["qv1_score_source"] = (_sc.detach()')
    e = src.index('\n', src.index('if _sc is not None else torch.full', e)) + 1
    block = src[s:e]
    # 去掉外层 if(self.adaptive_controller == ...) 那一行, 保留其 body
    lines = block.splitlines()
    import textwrap as _tw
    body = _tw.dedent('\n'.join(lines[1:]))
    return body, block

# =========================================================================
# 执行器
# =========================================================================
class _Self:
    def __init__(self, margin=0.05, t_min=0.4, t_dead=0.6, w0=0.0, w1=1.0, w2=2.0):
        self.quality_v1_margin = margin
        self.quality_v1_t_min = t_min
        self.quality_v1_t_dead = t_dead
        self.quality_v1_lambda_no_edge = w0
        self.quality_v1_lambda_normal = w1
        self.quality_v1_lambda_dead = w2
        self.adaptive_controller = "quality_v1"

def run_gate(T_, S_, all_zero, failed=None, src=None, n_rows=None, self_=None):
    """跑真实门控块。T_/S_/all_zero 为长度 n_rows 的 list。返回 (lam, valid)。"""
    body, _ = extract_gating_block()
    n = n_rows if n_rows is not None else len(T_)
    result = {"advantages": T([0.0] * n)}
    result["teacher_tiou_gen"] = T(T_)
    result["group_reward_mean"] = T(S_)
    result["group_all_zero"] = T(all_zero, True)
    if failed is not None:
        result["teacher_tiou_failed"] = T(failed)
    if src is not None:
        result["teacher_score_source"] = T(src)
    ns = {"torch": _TorchShim, "self": self_ or _Self(), "result": result,
          "_n_rows": n, "_rf": 1}
    exec(compile(body, '<gating>', 'exec'), ns)
    return ns["lam"].tolist(), result.get("qv1_valid", T([])).tolist(), result

# =========================================================================
# 测试用例
# =========================================================================
PASS, FAIL = [], []
def check(name, got, want):
    okv = (got == want)
    (PASS if okv else FAIL).append((name, got, want))
    print(f'  {"✅" if okv else "❌"} {name}')
    if not okv:
        print(f'      期望 {want}  实际 {got}')

print('=' * 78)
print('§3 隔离复现表(用真实门控块)')
print('=' * 78)

# | 全零 S=0, Tgen=0.80, Tforced=0.10, 纯 generate | λ=2 | λ=2 |
lam, _, _ = run_gate([0.80], [0.0], [True], src=[0.0])
check('全零 S=0 T=0.80 纯generate → λ=2', lam, [2.0])

# | 普通组 S=0.55, Tforced=0.70, hybrid | λ=1 | λ=1 |
lam, _, _ = run_gate([0.70], [0.55], [False], src=[1.0])
check('普通组 S=0.55 T=0.70 → λ=1', lam, [1.0])

# | 纯 generate, T=NaN, S=0 | λ=0 或明确报错 | λ=1(旧) |
lam, valid, _ = run_gate([float('nan')], [0.0], [True], src=[0.0])
check('T=NaN S=0 → λ=0(旧版是 1)', lam, [0.0])
check('T=NaN → valid=False', valid, [False])

# | generate 与 forced 都返回 None | 权重显式全零 | 旧版没有 lambda_adapt |
res = {"advantages": T([0.0] * 2)}
try:
    body, _ = extract_gating_block()
    ns = {"torch": _TorchShim, "self": _Self(), "result": res, "_n_rows": 2, "_rf": 1}
    exec(compile(body, '<gating>', 'exec'), ns)
    check('缺字段 → 应 raise(旧版静默退化)', 'no-raise', 'raise')
except RuntimeError as ex:
    check('缺字段 → raise(旧版静默退化)', 'raise', 'raise')
    print(f'      报错信息: {str(ex)[:80]}')

# hybrid 覆盖 bug: 全零组 Tgen=0.80 但被 forced 的 0.10 覆盖 -> 修后应 λ=2
# (hybrid 分流在 _generate_and_score_completions, 这里验证门控只看 T)
lam, _, _ = run_gate([0.80], [0.0], [True], src=[0.0])
check('hybrid 全零组用 generate 的 T=0.80 → λ=2(旧版误用 forced 0.10 得 0)',
      lam, [2.0])

print()
print('=' * 78)
print('§5.2 边界回归')
print('=' * 78)

lam, _, _ = run_gate([0.55], [0.50], [False])   # T = S + 0.05
check('T = S + 0.05 (边界, T<=S+margin) → λ=0', lam, [0.0])

lam, _, _ = run_gate([0.551], [0.50], [False])  # T 略大于 S+margin
check('T = S + 0.051 (> margin) → λ=1', lam, [1.0])

lam, _, _ = run_gate([0.40], [0.10], [False])   # T = t_min
check('T = 0.40 = t_min (不小于) → λ=1', lam, [1.0])

lam, _, _ = run_gate([0.399], [0.10], [False])  # T < t_min
check('T = 0.399 < t_min → λ=0', lam, [0.0])

lam, _, _ = run_gate([0.60], [0.10], [True])    # 全零 T = t_dead
check('全零 T = 0.60 = t_dead → λ=2', lam, [2.0])

lam, _, _ = run_gate([0.599], [0.10], [True])   # 全零 T < t_dead
check('全零 T = 0.599 < t_dead → λ=1', lam, [1.0])

lam, _, _ = run_gate([0.90], [0.10], [False])   # 非全零, T 很高
check('非全零 T=0.90 → λ=1(不加倍)', lam, [1.0])

print()
print('=' * 78)
print('§2 单组失败 / 有效性')
print('=' * 78)

# 单组失败: 另一组正常
lam, valid, _ = run_gate([0.80, 0.70], [0.0, 0.55], [True, False],
                         failed=[1.0, 0.0], src=[2.0, 0.0])
check('组0失败 + 组1正常 → [0, 1]', lam, [0.0, 1.0])
check('组0失败 valid=False', valid, [False, True])

# score_source = failed(2.0) 即使 failed 掩码没设
lam, valid, _ = run_gate([0.80], [0.0], [True], src=[2.0])
check('score_source=failed(2.0) → λ=0', lam, [0.0])
check('score_source=failed → valid=False', valid, [False])

# T 越界
lam, _, _ = run_gate([1.5], [0.0], [True])
check('T=1.5 越界 → λ=0', lam, [0.0])
lam, _, _ = run_gate([0.8], [-0.1], [True])
check('S=-0.1 越界 → λ=0', lam, [0.0])

# 整批全 0 也照常产出
lam, _, _ = run_gate([0.1, 0.2], [0.9, 0.9], [False, False])
check('整批 λ=0 仍显式产出', lam, [0.0, 0.0])

print()
print('=' * 78)
print('§2 维度错位必须报错(不用 min 静默截短)')
print('=' * 78)
res = {"advantages": T([0.0] * 3),
       "teacher_tiou_gen": T([0.8, 0.7]),          # 只有 2 行
       "group_reward_mean": T([0.1, 0.2, 0.3]),
       "group_all_zero": T([True, False, False], True)}
try:
    body, _ = extract_gating_block()
    ns = {"torch": _TorchShim, "self": _Self(), "result": res, "_n_rows": 3, "_rf": 1}
    exec(compile(body, '<gating>', 'exec'), ns)
    check('维度错位 → raise(旧版 min 截短)', 'no-raise', 'raise')
except RuntimeError as ex:
    check('维度错位 → raise(旧版 min 截短)', 'raise', 'raise')
    print(f'      报错信息: {str(ex)[:90]}')

# 缺 group_all_zero
res2 = {"advantages": T([0.0] * 1),
        "teacher_tiou_gen": T([0.8]),
        "group_reward_mean": T([0.1])}
try:
    body, _ = extract_gating_block()
    ns = {"torch": _TorchShim, "self": _Self(), "result": res2, "_n_rows": 1, "_rf": 1}
    exec(compile(body, '<gating>', 'exec'), ns)
    check('缺 group_all_zero → raise', 'no-raise', 'raise')
except RuntimeError as ex:
    check('缺 group_all_zero → raise', 'raise', 'raise')
    print(f'      报错信息: {str(ex)[:90]}')

print()
print('=' * 78)
print('§2 权重只应用一次 / 与 rescue 互斥')
print('=' * 78)
src = SRC.read_text(encoding='utf-8')
check('lambda_adapt 分支与 dead_rescue 是 elif 互斥',
      'elif self.dead_rescue_enabled and dead_mask is not None and not use_gate:' in src, True)
check('_lam_in 认 quality_v1',
      'if self.adaptive_controller in ("paper", "quality_v1") else None' in src, True)
check('qv1 走 lam_s 乘一次后取均值',
      'jsd_loss = (per_sample_jsd * lam_s).mean()' in src, True)

print()
print('=' * 78)
print('§3 hybrid 分流')
print('=' * 78)
check('generate 用独立字段 _last_teacher_gen_map',
      'self._last_teacher_gen_map = gmean' in src, True)
check('hybrid 不再读共享字段 _last_teacher_group_tiou',
      '_gen_map = dict(self._last_teacher_gen_map or {})' in src, True)
check('hybrid 按 group_all_zero 掩码选择(不按 in-map)',
      'if _az_prompt[_i]:' in src, True)
check('hybrid 记录 score_source',
      'result["teacher_score_source"]' in src, True)
check('纯 generate 失败不再用 forced 顶替',
      '不再用 forced 顶替 T' in src, True)

print()
print('=' * 78)
print('§2c OOM chunk 同步缩小')
print('=' * 78)
check('OOM 后同步缩小本组后续 chunk', 'chunk = nb' in src, True)

print()
print('=' * 78)
print('§4a 日志口径')
print('=' * 78)
check('按唯一 rollout 组 ID 跨卡统计', 'gather_object([_gstat])' in src or '_go([_gstat])' in src, True)
check('同组在本卡去重', 'if _gk in _gstat:' in src, True)
check('T/S/gap 在同一有效子集', '_vals = [v for v in _merged.values() if v["valid"]]' in src, True)
check('批次与累计分开', '本批 w0=' in src and '累计 w0=' in src, True)
check('qv1_* 指标实际写入 _metrics', 'self._metrics[_md][_k].append(' in src, True)
check('整批权重 0 时照常记账', 'NaN -> 0.0 记账' in src, True)

print()
print('=' * 78)
print('§4b JSONL 口径')
print('=' * 78)
check('is_dead 取 group_all_zero', '"group_all_zero": _is_az' in src, True)
check('jsd_weight 取最终实际权重', '_w_actual = float(_lam_in.reshape(-1)[i].item())' in src, True)
check('旧 rescue 标记改名留档', '"is_dead_legacy_rescue": _is_dead' in src, True)
check('写入 score_source', '"score_source": (int(_qsrc' in src, True)

print()
print('=' * 78)
print('§4c 每组采样数校验')
print('=' * 78)
check('跨卡合并后校验采样数 <= n_roll', '采样数 > n_roll' in src, True)

print()
print('=' * 78)
print('§1c 实例化配置打印')
print('=' * 78)
check('_print_effective_config 方法存在', 'def _print_effective_config(self):' in src, True)
check('首次 rollout 调用', 'self._print_effective_config()' in src, True)
check('打印实际 lr', '当前实际 lr' in src, True)
check('打印源码路径', 'trainer 文件' in src, True)

print()
print('=' * 78)
print('回归: paper / Pure GRPO 行为不变')
print('=' * 78)
check('paper 判定逐字未改',
      'no_edge = _rt <= _rs + self.teacher_advantage_margin' in src, True)
check('dead_rescue 分支未改',
      'rescue_weight = dead_mask * (self.dead_rescue_multiplier - base_weight)' in src, True)
check('teacher_tiou_mode 默认 argmax', 'teacher_tiou_mode: str = "argmax"' in src, True)
check('adaptive_controller 默认 off', 'adaptive_controller: str = "off"' in src, True)
check('算法参数未调 0.05/0.4/0.6',
      all(s in src for s in ('quality_v1_margin: float = 0.05',
                             'quality_v1_t_min: float = 0.4',
                             'quality_v1_t_dead: float = 0.6')), True)
check('三档权重未调 0/1/2',
      all(s in src for s in ('quality_v1_lambda_no_edge: float = 0.0',
                             'quality_v1_lambda_normal: float = 1.0',
                             'quality_v1_lambda_dead: float = 2.0')), True)

# =========================================================================
print()
print('=' * 78)
print(f'结果: {len(PASS)} 通过 / {len(FAIL)} 失败')
print('=' * 78)
if FAIL:
    print('\n失败项:')
    for n, g, w in FAIL:
        print(f'  ❌ {n}\n      期望 {w}  实际 {g}')
    sys.exit(1)
print('\n全部通过')
