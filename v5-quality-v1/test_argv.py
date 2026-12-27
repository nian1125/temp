#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[§5.1] 启动链 argv 静态验证 —— 不启动训练。

验证:
  1. run_opd_tvg.sh 的 shell 参数解析器接受 9 个新参数
  2. 未知参数仍然报错退出(不静默忽略)
  3. 9 个参数在【变量默认值 / 参数解析器 / 最终 python 命令】三处全部接通
  4. --lr_scheduler_type 不再写死
  5. 派生脚本能生成完整 argv(不触发 deepspeed)
"""
import re, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPD = HERE / 'scripts/run_opd_tvg.sh'

NINE = ['quality_v1_margin', 'quality_v1_t_min', 'quality_v1_t_dead',
        'quality_v1_lambda_no_edge', 'quality_v1_lambda_normal', 'quality_v1_lambda_dead',
        'teacher_tiou_hybrid', 'teacher_gen_oom_backoff', 'teacher_gen_min_chunk']

PASS, FAIL = [], []
def check(name, got, want=True):
    okv = (got == want)
    (PASS if okv else FAIL).append((name, got, want))
    print(f'  {"✅" if okv else "❌"} {name}')
    if not okv:
        print(f'      期望 {want}  实际 {got}')

t = OPD.read_text(encoding='utf-8')

print('=' * 78)
print('§1 9 个新参数三处接通')
print('=' * 78)
for n in NINE:
    d = (f'{n}="${{' in t)
    p = (f'--{n})' in t)
    c = (f'--{n} "${{{n}}}"' in t)
    check(f'{n}  默认值/解析器/python 三处', (d, p, c), (True, True, True))

print()
print('=' * 78)
print('§1 未知参数仍然报错退出')
print('=' * 78)
check('存在 Unknown option 分支', 'Unknown option' in t, True)
check('未知参数 exit 1', re.search(r'Unknown option.*\n\s*exit 1', t) is not None, True)

print()
print('=' * 78)
print('§1 lr_scheduler_type 不再写死')
print('=' * 78)
hard = [l.strip() for l in t.splitlines() if re.search(r'--lr_scheduler_type\s+constant\s*\\?\s*$', l)]
check('python 命令未写死 constant', hard, [])
check('有可配变量', 'lr_scheduler_type="${V5_SCHED:-constant}"' in t, True)
check('解析器接受 --lr_scheduler_type', '--lr_scheduler_type)' in t, True)
check('默认值仍是 constant(保持原行为)',
      'lr_scheduler_type="${V5_SCHED:-constant}"' in t, True)

print()
print('=' * 78)
print('§5.1 解析器隔离执行(真实 case 块)')
print('=' * 78)

# 抽取 while/case 解析块, 在子 shell 里跑, 验证 9 项能被接受且未知项报错
lines = t.splitlines()
try:
    i0 = next(i for i, l in enumerate(lines) if re.match(r'\s*while\s+\[\[\s*\$#', l) or
              re.match(r'\s*while\s+\[\s+\$\#', l))
except StopIteration:
    i0 = None

if i0 is None:
    # 退而求其次: 找 case 块
    i0 = next(i for i, l in enumerate(lines) if l.strip().startswith('case '))
i1 = next(i for i in range(i0, len(lines)) if lines[i].strip() == 'esac')
# 关键: 必须带上 while 的 done, 否则 bash 报 unexpected end of file
i2 = next(i for i in range(i1, len(lines)) if lines[i].strip() == 'done')

parser_block = '\n'.join(lines[i0:i2 + 1])
Path('/tmp/_parser_block.sh').write_text(parser_block, encoding='utf-8')

def run_parser(args):
    """在子 shell 里执行真实解析块, 返回 (rc, stdout)。"""
    script = f'''
set -u
shift 0
{parser_block}
echo "PARSED_OK"
'''
    # 解析块用 $1/$2, 需要 while [[ $# -gt 0 ]]
    full = f'''
set -u
{parser_block}
echo "PARSED_OK"
'''
    # bash -c SCRIPT NAME arg1 arg2... -> NAME 是 $0, arg1 才是 $1
    r = subprocess.run(['bash', '-c', full, 'bash'] + args,
                       capture_output=True, text=True, timeout=30)
    return r.returncode, (r.stdout + r.stderr)

# 9 项全部传入 -> 应 PARSED_OK
args9 = []
for n in NINE:
    args9 += [f'--{n}', '0.5' if 'margin' in n or 't_' in n else ('True' if 'hybrid' in n or 'backoff' in n else '1')]
rc, out = run_parser(args9)
check('9 项全部传入 → 解析成功', 'PARSED_OK' in out and 'Unknown option' not in out, True)
if 'Unknown option' in out:
    print(f'      输出: {out.strip()[:200]}')

# 未知参数 -> 应报错退出
rc, out = run_parser(['--definitely_not_a_real_option', '1'])
check('未知参数 → 报错退出', ('Unknown option' in out) and (rc != 0), True)
if 'Unknown option' not in out:
    print(f'      rc={rc} 输出: {out.strip()[:200]}')

# 已知旧参数仍可用
rc, out = run_parser(['--learning_rate', '6.7e-7', '--warmup_steps', '5'])
check('旧参数仍可用(learning_rate/warmup_steps)',
      'PARSED_OK' in out and 'Unknown option' not in out, True)

print()
print('=' * 78)
print('§1d README / 启动脚本')
print('=' * 78)
launch = HERE / 'run_ablation_quality_v1.sh'
if launch.is_file():
    lt = launch.read_text(encoding='utf-8')
    # 只算真正写死的(值不是 "${VAR:-default}" 形式)
    ABL_PARAMS = {'ABL_TIOU_MODE', 'ABL_HYBRID', 'ABL_CTRL', 'ABL_ROLL_BATCH',
                  'ABL_MARGIN', 'ABL_T_MIN', 'ABL_T_DEAD', 'ABL_KL',
                  'ABL_W0', 'ABL_W1', 'ABL_W2', 'ABL_OOM_BACKOFF', 'ABL_MIN_CHUNK'}
    hardcoded = []
    for m in re.findall(r'\bABL_[A-Z_]+=\S+', lt):
        name = m.split('=', 1)[0]
        val = m.split('=', 1)[1]
        if name in ABL_PARAMS and not val.startswith('"$'):
            hardcoded.append(m)
    check('ABL_* 不写死(用 ${VAR:-default})', hardcoded, [])
    if hardcoded:
        print(f'      写死的: {hardcoded[:5]}')
    check('尊重外部传入 ABL_HYBRID', 'ABL_HYBRID="${ABL_HYBRID:-' in lt, True)
else:
    check('run_ablation_quality_v1.sh 存在', False, True)

print()
print('=' * 78)
print('bash -n 语法')
print('=' * 78)
for f in sorted((HERE / 'scripts').glob('*.sh')) + ([launch] if launch.is_file() else []):
    r = subprocess.run(['bash', '-n', str(f)], capture_output=True, text=True)
    check(f'bash -n {f.name}', r.returncode == 0, True)
    if r.returncode != 0:
        print(f'      {r.stderr.strip()[:150]}')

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

# =========================================================================
print()
print('=' * 78)
print('entry 文件守卫(dataclass 声明 / 透传各 1 次, 无重复 kwarg)')
print('=' * 78)
_en = HERE / 'zwz/train/train_opd_tvg.py'
if _en.is_file():
    import py_compile as _pc
    try:
        _pc.compile(str(_en), doraise=True)
        check('train_opd_tvg.py 语法', True, True)
    except Exception as _e:
        check('train_opd_tvg.py 语法', str(_e)[:80], True)
    _t = _en.read_text(encoding='utf-8')
    for _n in NINE:
        _d = _t.count(f'    {_n}: ')
        _p = _t.count(f'{_n}=opd_args.{_n}')
        check(f'{_n} 声明/透传各 1 次', (_d, _p), (1, 1))
else:
    check('train_opd_tvg.py 存在', False, True)

print()
print('=' * 78)
print(f'最终结果: {len(PASS)} 通过 / {len(FAIL)} 失败')
print('=' * 78)
if FAIL:
    print('\n失败项:')
    for n, g, w in FAIL:
        print(f'  ❌ {n}\n      期望 {w}  实际 {g}')
    sys.exit(1)
print('\n全部通过')
