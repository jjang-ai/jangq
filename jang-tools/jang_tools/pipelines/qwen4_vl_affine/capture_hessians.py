"""Full X^T X capture, grouped by layer to bound RAM. No diagonal substitutes."""
import pathlib
import argparse,importlib,json,os,re,time,resource,gc
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_vlm import load,generate
from mlx_vlm.prompt_utils import apply_chat_template
ROOT=Path(__file__).resolve().parent
from campaign_resources import require_unheld
from hessian_storage import write_covariances

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--layers-per-pass',type=int,required=True);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--start-layer',type=int,default=0);ap.add_argument('--max-passes',type=int,default=0);a=ap.parse_args()
 require_unheld(permit_bounded_probe=0<a.limit<=8 and a.max_passes==1 and a.layers_per_pass<=2)
 cfg=json.loads(pathlib.Path(a.source/'config.json').read_text());moe=cfg['model_type'].endswith('moe')
 # Host covariances are outside MLX's budget. Keep explicit system headroom.
 if not moe and a.layers_per_pass>2:raise RuntimeError('Dense capture is limited to2 layers/pass after the host-panic incident')
 mx.set_memory_limit((64 if moe else 56)*2**30);a.out.mkdir(parents=True,exist_ok=True)
 n=cfg['text_config']['num_hidden_layers']
 if not 0<=a.start_layer<n:raise ValueError('Invalid start layer')
 records=[json.loads(l) for l in (ROOT/'corpus/train.jsonl').read_text().splitlines()]
 if a.limit: records=records[:a.limit]
 # Replay captured continuations as prefixes, so later passes don't regenerate divergent samples.
 cp=ROOT/'capture'/a.source.name/'full/generations.jsonl'
 if not cp.exists():raise RuntimeError('Complete first-pass capture required before Hessian replay')
 gens={r['id']:r for r in map(json.loads,cp.read_text().splitlines())}
 if any(r['id'] not in gens for r in records):raise RuntimeError('First-pass continuation coverage incomplete')
 classes=[nn.Linear]
 for name in ['mlx_vlm.models.switch_layers','mlx_lm.models.switch_layers']:
  try:c=getattr(importlib.import_module(name),'SwitchLinear')
  except (ImportError,AttributeError):continue
  if c not in classes:classes.append(c)
 t0=time.time();passes=0
 product='cpu-f64' if moe else 'gpu-f32-row2048-batch2048-validated-f64-sum'
 validated_widths=set();product_checks=[]
 for lo in range(a.start_layer,n,a.layers_per_pass):
  hi=min(lo+a.layers_per_pass,n);finish=a.out/f'pass-{lo:03d}-{hi:03d}.json'
  if finish.exists():continue
  if a.max_passes and passes>=a.max_passes:break
  model,proc=load(str(a.source));named=list(model.named_modules())
  targets={}; groups={}; seen_groups=set()
  for path,mod in named:
   match=re.search(r'\.layers\.(\d+)\.',path)
   if not match or not isinstance(mod,tuple(classes)):continue
   L=int(match.group(1))
   if not lo<=L<hi:continue
   leaf=path.rsplit('.',1)[-1]; group=None
   if '.linear_attn.'in path and leaf=='in_proj_qkv':group='gdn_in'
   elif '.linear_attn.'in path and leaf=='out_proj':group='gdn_out_in'
   elif '.self_attn.'in path and leaf=='q_proj':group='attn_in'
   elif '.self_attn.'in path and leaf=='o_proj':group='o_in'
   elif '.mlp.switch_mlp.'in path and leaf=='gate_proj':group='ffn_in'
   elif '.mlp.switch_mlp.'in path and leaf=='down_proj':group='down_in'
   elif not moe and '.mlp.'in path and leaf=='gate_proj':group='ffn_in'
   elif not moe and '.mlp.'in path and leaf=='down_proj':group='down_in'
   elif '.mlp.shared_expert.'in path and leaf=='down_proj':group='shared_down_in'
   if group and (L,group) not in seen_groups:
    seen_groups.add((L,group));targets[id(mod)]=(L,group);groups[(L,group)]=path
  if len(targets)!=(hi-lo)*(5 if moe else 4):raise RuntimeError(f'Incomplete target map: {len(targets)} groups for {hi-lo} layers')
  acc={};counts={};patched=[];buffers={};queued_rows={};flushed_counts={}
  def flush_gpu(key):
   chunks=buffers.pop(key,[])
   if not chunks:return
   xcpu=np.concatenate(chunks,axis=0);del chunks
   selected=mx.array(xcpu);mx.eval(selected);width=xcpu.shape[-1]
   if key not in acc:acc[key]=np.zeros((width,width),dtype=np.float64)
   before=flushed_counts.get(key,0);begin=time.time()
   for row in range(0,width,2048):
    gram=selected[:,row:row+2048].T@selected;mx.eval(gram)
    acc[key][row:row+2048,:]+=np.asarray(gram).astype(np.float64)
   gpu_seconds=time.time()-begin
   if width not in validated_widths:
    if before!=0:raise RuntimeError('Validation must use the first actual batch')
    v=xcpu.astype(np.float64);begin=time.time();oracle=v.T@v;cpu_seconds=time.time()-begin;error=0.0;energy=0.0
    for row in range(0,width,512):
     delta=oracle[row:row+512]-acc[key][row:row+512]
     error+=float(np.sum(delta*delta));energy+=float(np.sum(oracle[row:row+512]**2))
    relative=float(np.sqrt(error/max(energy,1e-300)))
    diag_relative=float(np.max(np.abs(np.diag(oracle)-np.diag(acc[key]))/np.maximum(np.abs(np.diag(oracle)),1e-30)))
    check={'width':width,'rows':len(v),'relative_Frobenius_error_vs_CPU64':relative,'max_relative_diagonal_error':diag_relative,'GPU_product_seconds':gpu_seconds,'CPU64_product_seconds':cpu_seconds}
    product_checks.append(check);print('COVARIANCE_PRODUCT_CHECK',check,flush=True)
    if not np.isfinite(relative)or relative>5e-5 or diag_relative>5e-5:raise RuntimeError(f'GPU covariance precision check failed: {check}')
    validated_widths.add(width);del oracle,v
   flushed_counts[key]=before+len(xcpu);queued_rows[key]=0
  for cls in classes:
   orig=cls.__call__
   def call(self,x,*args,_orig=orig,**kw):
    key=targets.get(id(self))
    if key is not None:
     xf=x.reshape(-1,x.shape[-1]);mx.eval(xf)
     # Bounded deterministic sample of actual rows; whole covariance matrix.
     rows=int(xf.shape[0]); take=mx.array(np.linspace(0,rows-1,512).astype(np.int32)) if rows>512 else None
     selected=mx.take(xf,take,axis=0) if take is not None else xf
     selected=selected.astype(mx.float32);mx.eval(selected)
     v=np.array(np.asarray(selected),dtype=np.float64 if product=='cpu-f64'else np.float32,copy=True)
     if not np.isfinite(v).all():raise RuntimeError(f'Nonfinite input {key}')
     width=v.shape[-1]
     if product=='cpu-f64':
      if key not in acc:acc[key]=np.zeros((width,width),dtype=np.float64)
      acc[key]+=v.T@v;counts[key]=counts.get(key,0)+len(v)
     else:
      # Pool CPU-owned exact F32 inputs; every sampled row contributes once.
      buffers.setdefault(key,[]).append(v);queued_rows[key]=queued_rows.get(key,0)+len(v);counts[key]=counts.get(key,0)+len(v)
      if queued_rows[key]>=2048:flush_gpu(key)
    return _orig(self,x,*args,**kw)
   patched.append((cls,orig));cls.__call__=call
  try:
   for i,r in enumerate(records):
    image=str(ROOT/r['image'])if'image'in r else None
    p=apply_chat_template(proc,model.config,r['messages'],num_images=int(image is not None),enable_thinking=r['enable_thinking'],**({'tools':r['tools']}if'tools'in r else {}))+gens[r['id']]['text']
    generate(model,proc,p,image=[image]if image else None,max_tokens=1,verbose=False,max_pixels=1024*1024)
    if (i+1)%16==0:print(f'layers {lo}:{hi} {i+1}/{len(records)}; {len(acc)}/{len(targets)} groups; {time.time()-t0:.1f}s; peakRSSbytes={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss} MetalActive={mx.get_active_memory()} MetalPeak={mx.get_peak_memory()}',flush=True)
  finally:
   for cls,orig in reversed(patched):cls.__call__=orig
  if product!='cpu-f64':
   for key in list(buffers):flush_gpu(key)
   if counts!=flushed_counts:raise RuntimeError('Pooled covariance dropped or duplicated sampled rows')
  if set(acc)!=set(groups):raise RuntimeError('Missing Hessian groups')
  # Do not keep the55GB source model resident during CPU post-processing/I/O.
  # `named` and the final loop variable also retain modules; release all owners.
  mx.synchronize();named.clear();del named,mod,model,proc
  gc.collect();mx.clear_cache();mx.synchronize()
  active=int(mx.get_active_memory());print(f'SOURCE_RELEASED_BEFORE_POSTPROCESS MetalActive={active}',flush=True)
  if active>2*2**30:raise RuntimeError('Source model allocations retained; refuse overlapping covariance serialization')
  report=write_covariances(acc,counts,groups,a.out/f'hess_L{lo}-{hi-1}.safetensors',product!='cpu-f64')
  finish.write_text(json.dumps({'method':'full X^T X, float64 accumulation, max512 uniformly sampled rows/call; continuation-prefix replay','product_method':product,'product_checks':product_checks,'groups':report,'records':len(records),'peakRSSbytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'MetalPeak':mx.get_peak_memory()},indent=2))
  del acc;gc.collect();mx.clear_cache();passes+=1
if __name__=='__main__':main()
