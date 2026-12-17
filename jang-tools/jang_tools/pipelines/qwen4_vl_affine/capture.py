"""Strict second-moment capture on the pinned source. This is not full GPTQ Hessian capture."""
from campaign_resources import require_unheld, guarded_command
require_unheld()
import argparse,collections,hashlib,importlib,json,time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors.numpy import save_file
ROOT=Path(__file__).resolve().parent

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--source',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--limit',type=int,default=0); a=ap.parse_args()
 from mlx_vlm import load,generate
 mx.set_memory_limit(56*2**30)
 from mlx_vlm.prompt_utils import apply_chat_template
 recs=[json.loads(l) for l in (ROOT/'corpus/train.jsonl').read_text().splitlines()]
 if a.limit:recs=recs[:a.limit]
 a.out.mkdir(parents=True,exist_ok=True)
 model,proc=load(str(a.source)); sums={}; counts={}; patched=[]; classes=[nn.Linear]
 for modname in ['mlx_vlm.models.switch_layers','mlx_lm.models.switch_layers']:
  try: cls=getattr(importlib.import_module(modname),'SwitchLinear')
  except (ImportError,AttributeError): continue
  if cls not in classes:classes.append(cls)
 targets={id(m):p for p,m in model.named_modules() if isinstance(m,tuple(classes))}
 expected=set(targets.values())
 for cls in classes:
  orig=cls.__call__
  def call(self,x,*args,_orig=orig,**kw):
   path=targets.get(id(self))
   if path is not None:
    xf=x.reshape(-1,x.shape[-1]); ss=(xf.astype(mx.float32)**2).sum(axis=0); mx.eval(ss)
    v=np.asarray(ss).astype(np.float64)
    if not np.isfinite(v).all():raise RuntimeError(f'Nonfinite activation: {path}')
    sums[path]=sums.get(path,0)+v; counts[path]=counts.get(path,0)+int(xf.shape[0])
   return _orig(self,x,*args,**kw)
  patched.append((cls,orig)); cls.__call__=call
 total=0; domains=collections.Counter(); t0=time.time()
 try:
  with (a.out/'generations.jsonl').open('w') as log:
   for i,r in enumerate(recs):
    image=str(ROOT/r['image']) if r.get('image') else None
    prompt=apply_chat_template(proc,model.config,r['messages'],num_images=int(image is not None),enable_thinking=r['enable_thinking'],**({'tools':r['tools']} if r.get('tools') else {}))
    if len(proc.tokenizer.encode(prompt))>2048:raise RuntimeError(f'Text prompt exceeds cap: {r["id"]}')
    result=generate(model,proc,prompt,image=[image] if image else None,max_tokens=128 if r['enable_thinking'] else 96,verbose=False,max_pixels=1024*1024)
    total+=result.total_tokens; domains[r['domain']]+=result.total_tokens
    if total>700000:raise RuntimeError('Campaign token cap exceeded; revise corpus before continuing')
    log.write(json.dumps({'id':r['id'],'domain':r['domain'],'enable_thinking':r['enable_thinking'],'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'prompt_tail':prompt[-100:],'prompt_tokens':result.prompt_tokens,'generation_tokens':result.generation_tokens,'text':result.text,'elapsed':time.time()-t0})+'\n');log.flush()
    if (i+1)%8==0:print(f'{i+1}/{len(recs)} records; {total} tokens; {len(sums)}/{len(expected)} modules; {time.time()-t0:.1f}s',flush=True)
 finally:
  for cls,orig in reversed(patched):cls.__call__=orig
  if sums:
   save_file({p+'.second_moment':(v/counts[p]).astype(np.float32) for p,v in sums.items()},str(a.out/'moments.safetensors'))
   meta={'source':str(a.source),'records':len(recs),'processed_tokens':total,'tokens_by_domain':dict(domains),'stats':{p:{'count':counts[p],'trace':float((v/counts[p]).sum()),'in_features':len(v)} for p,v in sums.items()},'missing_modules':sorted(expected-set(sums)),'method':'per-channel second moment, NOT full Hessian'}
   (a.out/'moments.json').write_text(json.dumps(meta,indent=2))
 missing=expected-set(sums)
 if missing:raise RuntimeError(f'Missing {len(missing)} capture modules: {sorted(missing)[:10]}')
 print('Capture complete; bundle conversion and runtime qualification still pending',flush=True)
if __name__=='__main__':main()
