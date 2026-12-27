#!/usr/bin/env python3
"""Isolated controller and argv regression for the reviewed v2 snapshot.
Requires Python 3.10+, NumPy, bash, git. No models, training, or GPU access.
Run: python verify_v2.py '/path/to/ablation_quality_v1_1227_v2(1).zip'
"""
from pathlib import Path
import zipfile,re,os,sys,ast,textwrap,collections,subprocess,hashlib,json,math,tempfile
if len(sys.argv)!=2 or not __debug__:
 raise SystemExit("Use: python verify_v2.py path/to/original-v2.zip (without -O)")
p=Path(sys.argv[1])
if hashlib.sha256(p.read_bytes()).hexdigest()!='7cd7dc81b62711d954acf7037f2a35535799bbc40aef6a631191c3635ca7cce5':
 raise SystemExit("Expected the exact original v2 archive. Do not use repacked or live sources.")
if os.environ.get("OPD_PURE_GRPO") is not None: os.environ.pop("OPD_PURE_GRPO")
trainer="zwz/trainer/opd_grpo_trainer.py"
outer="run_ablation_quality_v1.sh"
with zipfile.ZipFile(p) as z:
 def rd(fname):return z.read("ablation_quality_v1/"+fname).decode("utf-8-sig")
 t=rd(trainer);sh=rd(outer);bas=rd("scripts/_v5_base.sh");run=rd("scripts/run_opd_tvg.sh")
# Missing in the 12/27 archive. Only the variables and v5_run call from the 12/26 template.
s26='export V5_MODEL_PATH="${TL2_MODEL_PATH:-/dockerdata/zhenjunchen/models/TimeLens2-9B-SFT}"\nexport V5_ANNO="${T300V2_ANNO:-/mnt/250T_ceph/zhenjunchen/data/PICK_train300v2/h20_local/v5_train.jsonl}"\nexport DTP_REF="${T300V2_REF:-/mnt/250T_ceph/zhenjunchen/data/PICK_train300v2/h20_local/v5_ref.jsonl}"\nexport OPD_MAX_VIDEO_LEN="${OPD_MAX_VIDEO_LEN:-300}"\nexport V5_MAX_STEPS="${V5_MAX_STEPS:-225}"\nexport V5_SAVE_STEPS="${V5_SAVE_STEPS:-25}"\nexport V5_GRAD_CLIP="${V5_GRAD_CLIP:-1.0}"\nexport DISABLE_FA2="${DISABLE_FA2:-False}"\n\nsource "$(cd "$(dirname "$0")" && pwd)/_v5_base.sh"\n\nv5_preflight\n\nv5_run \\\n  --reward_funcs tiou \\\n  --teacher_strategy coarse_box_multi \\\n  --teacher_advantage_margin -0.05 \\\n  --teacher_prompt_file "${PROJECT_ROOT}/configs/prompt_student_same.txt" \\\n  --name_suffix "${V5_NAME_SUFFIX:--timelens2-9b-train300v2}" \\\n  --ref_anno_path "${DTP_REF}" \\\n  --deepspeed "${DS_JSON}"\n\necho "timelens2-9b-train300v2 完成: $(date)"\n'
fix=Path(__file__).with_name("quality_v2_fix.patch").read_bytes()
if hashlib.sha256(fix).hexdigest()!='680d383995cd9fb05b6766da60b536f883efee45845725b16040e93ac625a47e':
 raise SystemExit("The patch checksum does not match the reviewed version.")
with tempfile.TemporaryDirectory() as work:
 for name,body in [(trainer,t),(outer,sh)]:
  f=Path(work)/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(body,encoding="utf-8")
 for options in [["--check"],[]]:
  subprocess.run(["git","apply",*options,"-"],input=fix,check=True,cwd=work,env={"PATH":os.environ["PATH"], "GIT_CEILING_DIRECTORIES":str(Path(work).parent)})
 newt=(Path(work)/trainer).read_text(encoding="utf-8")
 newsh=(Path(work)/outer).read_text(encoding="utf-8")
 compile(newt,trainer,"exec")
 subprocess.run(["bash","--norc","-n",outer],cwd=work,check=True)
print("PASS: applied patch to clean v2 source in a temporary directory, syntax checked.")

import types, io, contextlib
import numpy as np
from types import SimpleNamespace as NS
class V(np.ndarray):
 def __new__(cls,val,dtype=None): return np.array(val,dtype=dtype).view(cls)
 def detach(self):return self
 def cpu(self):return self
 def bool(self):return self.astype(bool)
 def float(self):return self.astype(np.float32)
 def numel(self):return int(self.size)
 def repeat_interleave(self,n,dim):return np.repeat(self,n,axis=dim).view(V)
def cv(fn):return lambda *a,**kw:fn(*a,**kw).view(V)
torch=NS(tensor=V,bool=np.bool_,float32=np.float32,zeros=cv(np.zeros),ones=cv(np.ones),zeros_like=cv(np.zeros_like),ones_like=cv(np.ones_like),where=cv(np.where),full=cv(np.full),isfinite=np.isfinite)
TEACHER_VISION_KEYS=()
fakeacc=types.ModuleType('accelerate.utils')
fakeacc.gather_object=lambda x:x
sys.modules['accelerate.utils']=fakeacc
class MockParent:
 def _generate_and_score_completions(self,inputs):
  return self.parent_result
def gate_cls(t):
 tree=ast.parse(t)
 components=next(c for c in tree.body if isinstance(c,ast.ClassDef) and c.name=='OPDGRPOTrainer')
 body=[c for c in components.body if isinstance(c,ast.FunctionDef) and c.name in ('_generate_and_score_completions','_group_key')]
 assert len(body)==2
 components.body=body;components.bases=[ast.Name(id='MockParent',ctx=ast.Load())]
 tree.body=[components];ast.fix_missing_locations(tree)
 env=dict(globals())
 import __future__
 exec(compile(tree,'actual_controller.py','exec',flags=__future__.annotations.compiler_flag),env)
 return env['OPDGRPOTrainer']
def check(tr,ctrl='quality_v1',teacher=(.8,),forced=(.1,),student=(0.,),hybrid=False,G=8,invalid=False,main=True,used=8,noids=False):
 obj=tr()
 obj.num_generations=8;obj.teacher_rollout_n=0;obj.teacher_rollout_mode="sample";obj.kl_weight_start=0. if ctrl=="off" else 1.;obj.kl_weight_end=obj.kl_weight_start;obj.teacher_quality_gate=False;obj.controller_skip_zero=True
 obj.dead_rescue_enabled=False;obj.dead_rescue_mode='fixed';obj.adaptive_controller=ctrl
 obj.teacher_tiou_mode='generate' if ctrl!='off' else 'argmax'
 obj.teacher_tiou_hybrid=hybrid;obj._qv1_warned=False;obj._ctrl_warned=False
 obj.teacher_advantage_margin=.05;obj.controller_lambda_dead=2.;obj.controller_lambda_no_edge=0.
 obj._qv1_stats=dict(w0=0,w1=0,w2=0,n=0,T_sum=0.,S_sum=0.,cnt=0,failed=0)
 obj.quality_v1_margin=.05;obj.quality_v1_t_min=.4;obj.quality_v1_t_dead=.6
 obj.quality_v1_lambda_no_edge=0.;obj.quality_v1_lambda_normal=1.;obj.quality_v1_lambda_dead=2.
 obj.accelerator=NS(is_main_process=main);obj.state=NS(global_step=0);obj.model=NS(training=True)
 obj._metrics={'train':collections.defaultdict(list)};obj._print_effective_config=lambda:None
 obj._last_teacher_gen_map={};obj._last_teacher_group_tiou={}
 inputs=[dict(anno=dict(video_path='v',query=str(k),span=[[1,3]]),teacher_valid=not invalid,teacher_input_ids=None if noids else [1])for k in range(len(student))for i in range(G)]
 arr=V(np.repeat(student,G),dtype=np.float32)
 obj.parent_result=dict(advantages=V([0.]*len(inputs)),completion_ids=None,completion_mask=None,group_reward_mean=arr,group_all_zero=arr==0.)
 def score(xs,only_gkeys=None):
  if teacher is None:return None
  obj._last_teacher_gen_map={obj._group_key(d):teacher[i//G]for i,d in enumerate(xs) if (only_gkeys is None or obj._group_key(d)in only_gkeys)and d['teacher_valid']}
  obj._last_teacher_gen_counts={k:used for k in obj._last_teacher_gen_map}
  return [obj._last_teacher_gen_map.get(obj._group_key(d),0.)for d in xs]
 def other(xs,*_):
  if forced is None:return None
  obj._last_teacher_group_tiou={obj._group_key(d):forced[i//G] for i,d in enumerate(xs)}
  return [obj._last_teacher_group_tiou[obj._group_key(d)]for d in xs]
 obj._teacher_generate_tiou=score;obj._teacher_forced_group_tiou=other
 try:
  stream=io.StringIO()
  with contextlib.redirect_stdout(stream):o=obj._generate_and_score_completions(inputs)
  return dict(lam=o['lambda_adapt'][::G].tolist() if 'lambda_adapt' in o else None,valid=o['qv1_valid'][::G].tolist() if 'qv1_valid' in o else None,n=obj._qv1_stats['n'],status='警告' in stream.getvalue(),lines=stream.getvalue().count('[QV1] step='),log_w0=obj._metrics['train'].get('qv1_w0_frac',None))
 except Exception as x:
  return type(x).__name__+': '+str(x)
cases={
 'normal':{},
 'hybrid':dict(teacher=(.8,.9),forced=(.1,.7),student=(0.,.55),hybrid=True),
 'T_nan':dict(teacher=(np.nan,)),
 'T_out-of-range':dict(teacher=(1.2,)),
 'S_nan':dict(student=(np.nan,)),
 'gen_failed':dict(teacher=None),
 'missing_teacher':dict(invalid=True),
 'noids':dict(noids=True),
 'duplicate_count':dict(used=16),
 'paper':dict(ctrl='paper'),
 'off':dict(ctrl='off'),
 'boundaries':dict(student=(.35,.3,0.,0.),teacher=(.4,.4,.59,.6)),
}
def runprobe(t):
 kls=gate_cls(t)
 for name,cmp in cases.items():
  print(name,check(kls,**cmp))

import tempfile
def lines(s,l,h):
 return '\n'.join(s.splitlines()[l-1:h])+'\n'
def probe_argv(sh=sh,run=run,bas=bas,method=s26,quiet=False):
 with tempfile.TemporaryDirectory() as temp:
  dr=Path(temp); sd=dr/'scripts';sd.mkdir()
  # Only toy directory, no access to training files, skip the preflight & substitute the final launcher.
  safe=run.replace('mkdir -p "\u0024{output_dir}" "\u0024{teacher_cache_dir}"',':')
  assert 'mkdir -p' not in safe
  assert '\n'+'$'+'{LAUNCH_CMD} '+chr(92) in safe
  safe=safe.replace('\n'+'$'+'{LAUNCH_CMD} '+chr(92),'\n'+"printf 'OPD:%s\\n' "+chr(92))
  (sd/'run_opd_tvg.sh').write_text(safe)
  proj=s26[s26.index('export V5_MODEL_PATH='):s26.index('\nv5_preflight\n')]+'DS_JSON=unused\n'+s26[s26.index('\nv5_run '+chr(92)):]
  (sd/'_v5_base.sh').write_text(lines(bas,41,48)+bas[bas.index('v5_run() {'):])
  target=sd/'main.sh'
  target.write_text(proj.replace('--teacher_advantage_margin -0.05','--teacher_advantage_margin 0.05'))
  builder=sh.split("<<'PYEOF'\n")[-1].split("\nPYEOF")[0]
  assert builder.startswith('import sys\nfrom pathlib') and ('p.write_text' in builder)
  subprocess.run([sys.executable,'-I','-B','-',str(target)],text=True,input=builder,cwd=temp,capture_output=True,check=True)
  envs=sh[sh.index('nohup env ')+len('nohup env '):sh.index('  bash "$ABL_SH" >')]
  assert 'nohup' not in envs and '$(date' not in envs and 'source' not in envs
  shell='set -eu\nBASE=MODEL\nLR="$1"\nSUFFIX=tmp\nSHARED=/unused\nABL_SH="$2"\nenv '+envs+'  bash "$ABL_SH"'
  for lr,ov in [('8e-7',{}),('6.7e-7',{'V5_WARMUP':'0','V5_SCHED':'constant','V5_MAX_STEPS':'4','ABL_HYBRID':'True','ABL_W2':'1.5','ABL_OOM_BACKOFF':'False','ABL_MIN_CHUNK':'2'}),('6.7e-7',{})]:
   q=subprocess.run(['bash','--norc','-c',shell,'test',lr,str(target)],env={'PATH':'/bin:/usr/bin','OPD_RUN_TAG':'test',**ov},text=True,capture_output=True,cwd=temp,timeout=4)
   if q.returncode:raise RuntimeError((q.returncode,q.stderr[:300],q.stdout[-120:]))
   vals=[l[4:] for l in q.stdout.splitlines()if l.startswith("OPD:")]
   assert len(vals)>40 and not len(vals)%2 and all(i.startswith('--')for i in vals[::2]),vals[:6]
   argv=dict(zip(vals[::2],vals[1::2]));assert len(argv)==len(vals)/2
   if quiet:
    want={'--learning_rate':lr,'--warmup_steps':'0','--lr_scheduler_type':'constant','--max_steps':'4' if ov else '75','--model_name_or_path':'MODEL','--teacher_tiou_mode':'generate','--adaptive_controller':'quality_v1','--teacher_tiou_hybrid':'True' if ov else 'False','--quality_v1_lambda_dead':'1.5' if ov else '2.0','--teacher_gen_min_chunk':'2' if ov else '1','--teacher_gen_oom_backoff':'False' if ov else 'True','--dead_rescue_enabled':'False'}
    for key,value in want.items():assert argv[key]==value,(key,value,argv[key])
   else:
    assert argv['--learning_rate']=='1e-6' and argv['--max_steps']=='75'
   print(lr, 'overrides' if ov else 'default', {k[2:]:argv.get(k) for k in ['--learning_rate','--lr_scheduler_type','--warmup_steps','--max_steps','--teacher_tiou_mode','--teacher_tiou_hybrid','--adaptive_controller','--quality_v1_lambda_dead','--teacher_gen_oom_backoff','--teacher_gen_min_chunk','--dead_rescue_enabled','--model_name_or_path']})


print("Before patch: full dispatched method, with synthetic scores")
orig=gate_cls(t)
for name in ['normal','T_nan','paper','off']:
 r=check(orig,**cases[name]);print(name,r)
 if name=='normal':assert r['n']==9
 elif name=='T_nan':assert r['lam']==[1.] and r['valid']==[False]
 else:assert str(r).startswith("UnboundLocalError")
print("After patch: full dispatched method, with synthetic scores")
kls=gate_cls(newt)
expected={'normal':[2.], 'hybrid':[2.,1.], 'paper':[2.], 'off':None, 'boundaries':[0.,1.,1.,2.]}
for name,params in cases.items():
 r=check(kls,**params)
 assert isinstance(r,dict),(name,r)
 assert r['lam']==expected.get(name,[0.]) and not r['status'],(name,r)
 if name in ['paper','off']:
  assert r['n']==0 and r['lines']==0 and r['valid'] is None,(name,r)
 else:
  assert r['n']==len(r['lam']) and r['lines']==1,(name,r)
  assert r['valid']==[name in expected]*r['n'],(name,r)
  assert r['log_w0']==[r['lam'].count(0.)/r['n']],(name,r)
 print("PASS",name,r["lam"],"n=",r["n"])
print("Before patch: command replay (no preflight/model/training)")
probe_argv()
print("After patch: command replay")
probe_argv(sh=newsh,quiet=True)
print("PASS: 12 mocked controller cases and 3 repaired CLI scenarios. This is not a distributed training test.")
