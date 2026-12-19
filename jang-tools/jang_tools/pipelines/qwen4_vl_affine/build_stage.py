"""Single GPU owner after capture: full Hessians -> affine -> JANGH. Stops on any failure."""
import pathlib
import argparse,fcntl,json,os,subprocess,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
from campaign_resources import require_unheld
require_unheld()
ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--reuse-reference',action='store_true');a=ap.parse_args();name=a.source.name
lock=(ROOT/'logs'/f'build-{name}.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
status=ROOT/'logs'/f'build-{name}.json';commands=ROOT/'logs'/f'commands-{name}.jsonl';started=time.time();py=str(ROOT/'.venv/bin/python');cap=ROOT/'capture'/name/'full';work=ROOT/'work'/name;work.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,PYTHONPATH=str(ROOT/'tooling'),OPENBLAS_NUM_THREADS='4',VECLIB_MAXIMUM_THREADS='4')
def state(s,**k):
 d={'status':s,'model':name,'timestamp':time.time(),'pid':os.getpid(),**k};status.write_text(json.dumps(d,indent=2));print(json.dumps(d),flush=True)
def run(stage,args,extra_env=None):
 state(stage,command=args)
 with commands.open('a')as f:f.write(json.dumps({'time':time.time(),'stage':stage,'command':args})+'\n')
 guarded=[py,str(ROOT/'resource_runner.py'),'--label',stage+'-'+name,'--',*args]
 with (ROOT/'logs'/f'{stage}-{name}.log').open('w')as f:p=subprocess.run(guarded,stdout=f,stderr=subprocess.STDOUT,env=dict(env,**(extra_env or {})))
 if p.returncode:raise RuntimeError(f'{stage} exit {p.returncode}; inspect logs/{stage}-{name}.log')
try:
 state('WAITING_COMPLETE_SECOND_MOMENT_CAPTURE')
 train={json.loads(l)['id']for l in (ROOT/'corpus/train.jsonl').read_text().splitlines()}
 while True:
  if (cap/'moments.json').exists()and(cap/'generations.jsonl').exists():
   d=json.loads(pathlib.Path(cap/'moments.json').read_text());got={json.loads(l)['id']for l in(cap/'generations.jsonl').read_text().splitlines()}
   if got==train and not d['missing_modules'] and d['processed_tokens']<=700000:break
  if time.time()-started>24*3600:raise TimeoutError('Capture wait exceeded 24 hours')
  time.sleep(30)
 time.sleep(5)
 cfg=json.loads(pathlib.Path(a.source/'config.json').read_text());moe=cfg['model_type'].endswith('moe');profile='JANG_4M'if moe else 'JANG_4D';hdir=work/'hessians';plan=work/'affine-plan.json';baseline=work/'affine-rtn-baseline';affine=ROOT/'bundles'/f'{name}-{profile}';h2=ROOT/'bundles'/f'{name}-JANGH2';(ROOT/'bundles').mkdir(exist_ok=True)
 # Establish the native BF16 oracle before spending hours converting a source the target runtime cannot load.
 binary=ROOT/'runtime-bin/RunBench';receipt=ROOT/'runtime-bin/identity.json';evaluation=ROOT/'evaluation'/name;evaluation.mkdir(parents=True,exist_ok=True)
 while not binary.exists()or not receipt.exists():time.sleep(10)
 run('source-hash-audit',[py,str(ROOT/'audit_hashes.py'),str(a.source),'--source','--out',str(evaluation/'source-hashes.json')])
 native_env={'BENCH_HOLO4':'1','BENCH_MODEL':str(a.source),'HOLO4_ROOT':str(ROOT),'HOLO4_CORPUS':str(ROOT/'corpus/eval.jsonl'),'HOLO4_REFERENCE':str(evaluation/'bf16-reference'),'HOLO4_METRICS':str(evaluation/'BF16.jsonl'),'HOLO4_MODE':'reference','HOLO4_STEPS':'32'}
 import hashlib
 if a.reuse_reference:
  old=json.loads(pathlib.Path(evaluation/'reference-identity.json').read_text())
  if old['runtime']!=json.loads(pathlib.Path(receipt).read_text())or old['corpus_sha256']!=hashlib.sha256((ROOT/'corpus/eval.jsonl').read_bytes()).hexdigest():raise RuntimeError('Cannot reuse reference: binary/corpus identity mismatch')
  expected={json.loads(l)['id']for l in(ROOT/'corpus/eval.jsonl').read_text().splitlines()};got={json.loads(l)['id']for l in(evaluation/'BF16.jsonl').read_text().splitlines()}
  if expected!=got or not all((evaluation/'bf16-reference'/(i+'.safetensors')).exists()for i in expected):raise RuntimeError('Cannot reuse incomplete native reference')
  state('REUSED_EXACT_NATIVE_BF16_REFERENCE',reference_identity=old)
 else:run('bf16-native-reference',[str(binary)],native_env)
 identity={'runtime':json.loads(pathlib.Path(receipt).read_text()),'source':str(a.source),'corpus_sha256':hashlib.sha256((ROOT/'corpus/eval.jsonl').read_bytes()).hexdigest(),'rows':len((evaluation/'BF16.jsonl').read_text().splitlines())}
 if identity['rows']!=84:raise RuntimeError('Incomplete native BF16 reference')
 (evaluation/'reference-identity.json').write_text(json.dumps(identity,indent=2))
 from hessian_checkpoints import completed_prefix
 hdir.mkdir(exist_ok=True);prefix,committed=completed_prefix(hdir,cfg['text_config']['num_hidden_layers'],moe)
 state('VALIDATED_EXISTING_HESSIAN_CHECKPOINTS',completed_layer_prefix=prefix,committed_groups=committed)
 if prefix<cfg['text_config']['num_hidden_layers']:
  run('hessian-capture',[py,str(ROOT/'capture_hessians.py'),'--source',str(a.source),'--out',str(hdir),'--layers-per-pass','4'if moe else'2','--start-layer',str(prefix)])
 # Conditioning/sample receipts are mandatory; insufficient rank evidence cannot silently become GPTQ.
 reports=[json.loads(pathlib.Path(p).read_text())for p in hdir.glob('pass-*.json')]
 end,group_count=completed_prefix(hdir,cfg['text_config']['num_hidden_layers'],moe)
 if end!=cfg['text_config']['num_hidden_layers']:raise RuntimeError('Incomplete full-H layer coverage')
 bad={k:v for d in reports for k,v in d['groups'].items()if v['sample_width_ratio']<8}
 if bad:raise RuntimeError(f'Insufficient Hessian sample/width ratio (<8): {list(bad)[:8]}; inspect full reports')
 run('allocation',[py,str(ROOT/'make_plan.py'),'--source',str(a.source),'--moments',str(cap/'moments.json'),'--out',str(plan)])
 run('baseline-build',[py,'-m','jang_tools.qwen36_build',str(a.source),str(plan),str(baseline)])
 run('affine-gptq',[py,str(ROOT/'finish_quant.py'),'--source',str(a.source),'--baseline',str(baseline),'--plan',str(plan),'--hessians',str(hdir),'--out',str(affine),'--profile',profile])
 run('jangh-gptq',[py,str(ROOT/'finish_quant.py'),'--source',str(a.source),'--baseline',str(affine),'--plan',str(plan),'--hessians',str(hdir),'--out',str(h2),'--profile','JANGH2'])
 state('BUNDLES_PREPARED_REQUIRES_STATIC_AND_NATIVE_QUALITY_GATES',bundles=[str(affine),str(h2)],metrics='KL/top1/dNLL and native runtime generation pending')
except Exception as e:
 state('FAILED_REQUIRES_INSPECTION',error=str(e),traceback=traceback.format_exc());raise
