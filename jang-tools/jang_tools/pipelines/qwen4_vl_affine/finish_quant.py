"""Source-derived GPTQ affine/JANGH conversion; writes a fresh aligned bundle."""
import pathlib
import argparse,collections,gc,json,os,re,shutil,sys,time
import faulthandler;faulthandler.enable()
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'tooling'))
from campaign_resources import require_unheld
require_unheld()
import mlx.core as mx
import numpy as np
from safetensors import safe_open
from jang_tools.kolibri1.convert import affine_gptq
from jang_tools.jangh_gptq_chunked import gptq_encode,hweighted,_hinv_upper
from jang_tools.format.aligned_safetensors import rewrite_aligned_safetensors,verify_safetensors_alignment
from jangtq2.format import h32,h32_both,pack_bitstream,cubic_params,codebook
from jangtq2.encode import dequant,encode
GROUP={'in_proj_qkv':'gdn_in','in_proj_z':'gdn_in','in_proj_a':'gdn_in','in_proj_b':'gdn_in','out_proj':'gdn_out_in','q_proj':'attn_in','k_proj':'attn_in','v_proj':'attn_in','o_proj':'o_in','gate_proj':'ffn_in','up_proj':'ffn_in','down_proj':'down_in'}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--baseline',type=Path,required=True);ap.add_argument('--plan',type=Path,required=True);ap.add_argument('--hessians',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--profile',choices=['JANG_4M','JANG_4D','JANGH2'],required=True);ap.add_argument('--limit',type=int,default=0);a=ap.parse_args()
 mx.set_memory_limit(56*2**30)
 if a.out.exists():raise RuntimeError('Output exists; refuse overwrite')
 output=a.out;staging=output.with_name('.'+output.name+'.building')
 if staging.exists():raise RuntimeError(f'Incomplete staging exists; inspect before retry: {staging}')
 cfg=json.loads(pathlib.Path(a.baseline/'config.json').read_text());sidx=json.loads(pathlib.Path(a.source/'model.safetensors.index.json').read_text())['weight_map'];bidx=json.loads(pathlib.Path(a.baseline/'model.safetensors.index.json').read_text())['weight_map'];plan=json.loads(pathlib.Path(a.plan).read_text());mods={m['path']:m for m in plan['modules']};moe=cfg['model_type'].endswith('moe');q=dict(cfg['quantization']);final={}
 if cfg.get('awq'):raise RuntimeError('This converter requires unfurled source convention; AWQ fold not supported')
 for fn in set(bidx.values()):final.update(mx.load(str(a.baseline/fn)))
 # Sanitizing BF16 deviation norms (+1), then subtracting 1 loses source bits.
 # Restore every compatible unquantized parameter directly from source bytes.
 # Packed weights/scales have different dtypes or keys and remain quantized.
 restore=collections.defaultdict(list);passthrough={};layout_changes={}
 for k,v in final.items():
  sk=k.replace('language_model.model.','model.language_model.').replace('language_model.lm_head','lm_head').replace('vision_tower.','model.visual.')
  if sk in sidx and v.dtype not in [mx.uint32,mx.uint8]:restore[sidx[sk]].append((k,sk))
 for fn,keys in restore.items():
  raw=mx.load(str(a.source/fn))
  for k,sk in keys:
   v=raw[sk]
   if v.shape==final[k].shape and v.dtype==final[k].dtype:
    final[k]=v;passthrough[k]=sk
   else:
    layout_changes[k]={'source_key':sk,'source_shape':list(v.shape),'stored_shape':list(final[k].shape),'source_dtype':str(v.dtype),'stored_dtype':str(final[k].dtype)}
    if final[k].ndim==1 and k.endswith('.weight'):raise RuntimeError(f'Unrestored 1-D source parameter: {k}')
  mx.eval([final[k]for k,sk in keys]);del raw
 print(f'Source-exact unquantized parameters: {len(passthrough)}; layout-transformed parameters: {len(layout_changes)}',flush=True)
 hfiles={}
 for p in a.hessians.glob('hess_L*.safetensors'):
  lo,hi=map(int,re.search(r'L(\d+)-(\d+)',p.name).groups())
  for L in range(lo,hi+1):hfiles[L]=p
 report={};hc={};t0=time.time();work=[m for m in plan['modules'] if '.layers.'in m['path'] and not m['path'].startswith('vision_tower') and m['bits']<8]
 if a.profile=='JANGH2':work=[m for m in plan['modules'] if not m['path'].startswith('vision_tower') and '.layers.'in m['path'] and ('.mlp.switch_mlp.'in m['path'] if moe else '.mlp.'in m['path'])]
 if a.limit:work=work[:a.limit]
 for m in work:
  path=m['path'];leaf=path.rsplit('.',1)[-1];L=int(re.search(r'\.layers\.(\d+)\.',path).group(1));group=GROUP.get(leaf)
  if '.shared_expert.'in path and leaf=='down_proj':group='shared_down_in'
  if not group:raise RuntimeError(f'No Hessian mapping: {path}')
  if (L,group)not in hc:
   hc.clear()
   with safe_open(hfiles[L],framework='numpy') as f:hc[(L,group)]=mx.array(f.get_tensor(f'layers.{L}.{group}.H'))
  H=hc[(L,group)];key=m['source_key'];W=mx.load(str(a.source/sidx[key]))[key].astype(mx.float32)
  if m['fused_half']:
   mid=W.shape[1]//2;W=W[:,:mid,:]if m['fused_half']=='gate' else W[:,mid:,:]
  if W.ndim==2:W=W[None]
  mx.eval(W,H)
  if W.shape[-1]!=H.shape[-1]:raise RuntimeError(f'H width mismatch: {path}')
  use_h=a.profile=='JANGH2' and ('.mlp.switch_mlp.'in path if moe else '.mlp.'in path)
  bits=2 if use_h else m['bits'];parts=[];scales=[];biases=[];errors=[]
  if use_h:
   Hr=h32_both(H[None]);perm=mx.argsort(-mx.diagonal(Hr[0]));inv=mx.argsort(perm);Hp=Hr[:,perm][:,:,perm];U=_hinv_upper(Hp,.01)
   for e in range(0,W.shape[0],4):
    wr=h32(W[e:e+4]);wp=wr[...,perm];codes,s=gptq_encode(wp,Hp,bits,U=U)
    dq=dequant(codes,s,bits);den=mx.maximum(mx.sum(hweighted(wp,Hp)),1e-20);err=float(mx.sum(hweighted(dq-wp,Hp))/den)
    rc,rs=encode(wp,bits);rd=dequant(rc,rs,bits);rerr=float(mx.sum(hweighted(rd-wp,Hp))/den)
    if not np.isfinite(err) or not np.isfinite(rerr):raise RuntimeError(f'Nonfinite quant error {path}')
    if err>rerr:codes,s=rc,rs
    errors.append({'GPTQ_H_weighted_relative_error':err,'RTN_H_weighted_relative_error':rerr,'selected':'RTN'if err>rerr else 'GPTQ'})
    packed=pack_bitstream(mx.array(np.asarray(codes[...,inv]).astype(np.uint8)),bits);mx.eval(packed,s);parts.append(packed);scales.append(s.astype(mx.float16));mx.clear_cache()
   final[path+'.tq2_packed']=mx.concatenate(parts,0);final[path+'.tq2_scales']=mx.concatenate(scales,0)
   for suffix in ['weight','scales','biases']:final.pop(path+'.'+suffix,None)
   q[path]={'mode':'jangtq2','bits':bits,'rotation':'hadamard32'}
   report[path]={'method':'best-of GPTQ act-order/RTN under full H; Hadamard32 odd-cubic','bits':bits,'H_weighted_relative_error':errors}
  else:
   gs=q[path]['group_size']
   for e in range(0,W.shape[0],4):
    w=W[e:e+4];packed,s,b=affine_gptq(w,H[None],bits,gs)
    # Keep the better whole-bank candidate on the calibration H; record any RTN fallback.
    rt,rs,rb=mx.quantize(w.astype(mx.bfloat16),bits=bits,group_size=gs)
    dg=mx.dequantize(packed,s,b,bits=bits,group_size=gs).astype(mx.float32);dr=mx.dequantize(rt,rs,rb,bits=bits,group_size=gs).astype(mx.float32)
    eg=float(mx.sum(hweighted(dg-w,H[None])));er=float(mx.sum(hweighted(dr-w,H[None])))
    if eg>er:packed,s,b=rt,rs,rb
    mx.eval(packed,s,b);parts.append(packed);scales.append(s);biases.append(b);errors.append({'gptq_H_error':eg,'rtn_H_error':er,'selected':'RTN'if eg>er else 'GPTQ'});mx.clear_cache()
   for suffix,items in [('weight',parts),('scales',scales),('biases',biases)]:
    value=mx.concatenate(items,0);final[path+'.'+suffix]=value[0]if m['numel']==int(W.shape[-1]*W.shape[-2]) else value
   report[path]={'method':'best-of GPTQ/RTN under full calibration H','bits':bits,'banks':errors}
  mx.eval(list(final[k] for k in final if k.startswith(path+'.')))
  print(path,report[path],f'{time.time()-t0:.1f}s',flush=True)
  del W;gc.collect();mx.clear_cache()
 a.out=staging;a.out.mkdir();cur={};size=0;shards=[];wm={}
 def flush():
  nonlocal cur,size
  if not cur:return
  fn=f'model-{len(shards)+1:05d}-of-XXXXX.safetensors';mx.save_safetensors(str(a.out/fn),cur);rewrite_aligned_safetensors(a.out/fn);shards.append(fn);wm.update({k:fn for k in cur});cur={};size=0
 for k,v in sorted(final.items()):
  cur[k]=v;size+=v.nbytes
  if size>=2*2**30:flush()
 flush()
 for fn in shards:
  new=fn.replace('XXXXX',f'{len(shards):05d}');(a.out/fn).rename(a.out/new)
 wm={k:v.replace('XXXXX',f'{len(shards):05d}')for k,v in wm.items()};total=sum((a.out/f).stat().st_size for f in set(wm.values()))
 for fn in set(wm.values()):
  if verify_safetensors_alignment(a.out/fn)[1]:raise RuntimeError('Unaligned bundle')
 (a.out/'model.safetensors.index.json').write_text(json.dumps({'metadata':{'total_size':total,'format':'mlx'},'weight_map':wm},indent=1))
 cfg['quantization']=q;cfg['quantization_config']=q;cfg['text_config']['mtp_num_hidden_layers']=0
 cfg['norm_convention']='qwen3_5_language_mlx_plus_one';cfg['text_config']['norm_convention']='qwen3_5_language_mlx_plus_one'
 if a.profile=='JANGH2':cfg['jangtq']={'version':2,'packing':'lsb-bitstream','scale_dtype':'float16','rotation':'hadamard32','codebook_family':'odd-cubic','codebooks':{str(b):{'alpha':cubic_params(b)[0],'beta':cubic_params(b)[1],'levels':[float(x)for x in codebook(b)]}for b in [2,3,4]}}
 (a.out/'config.json').write_text(json.dumps(cfg,indent=2))
 for p in a.source.iterdir():
  if p.is_file() and p.suffix not in ['.safetensors'] and p.name not in ['config.json','model.safetensors.index.json'] and not p.name.startswith('.'):shutil.copy2(p,a.out/p.name)
 inherited={}
 if (a.baseline/'quantization_report.json').exists():
  parent=json.loads(pathlib.Path(a.baseline/'quantization_report.json').read_text())
  inherited={k:v for k,v in {**parent.get('inherited_methods',{}),**parent.get('method_report',{})}.items()if k not in report}
 (a.out/'quantization_report.json').write_text(json.dumps({'profile':a.profile,'source':str(a.source),'method_report':report,'inherited_methods':inherited,'source_exact_passthrough':passthrough,'layout_transformed_passthrough':layout_changes,'baseline':str(a.baseline),'bytes':total,'status':'UNQUALIFIED'},indent=2))
 os.replace(staging,output);a.out=output
 print(f'Prepared unqualified {a.out}: {total} bytes',flush=True)
if __name__=='__main__':main()
