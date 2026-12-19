"""Attach measured local qualification to reviewed bundles; never rewrite tensors."""
import argparse,json,pathlib,sys,datetime,hashlib,subprocess
r=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(r/'tooling'))
from jang_tools.mtp_head_guard import measure_lm_head
from jang_tools.capabilities import verify_directory
p=argparse.ArgumentParser();p.add_argument('--source',type=pathlib.Path,required=True);a=p.parse_args();ev=r/'evaluation'/a.source.name
review=json.loads(pathlib.Path(ev/'semantic-review.json').read_text());numeric=json.loads(pathlib.Path(ev/'numeric-validation.json').read_text());assert review['status']=='NATIVE_BOUNDED_REVIEW_COMPLETE_WITH_LIMITATIONS'and numeric['status']=='PASS_IDENTITY_FINITE_COVERAGE'
runtime=json.loads(pathlib.Path(r/'runtime-bin/identity.json').read_text());assert runtime==numeric['reference_identity']['runtime']
job=json.loads(pathlib.Path(r/'logs'/f'build-{a.source.name}.json').read_text());receipts={}
for b in map(pathlib.Path,job['bundles']):
 assert b.name in review['models'];jang=json.loads(pathlib.Path(b/'jang_config.json').read_text());q=jang['quantization_summary'];score=numeric['results'][b.name]['overall'];before=json.loads(pathlib.Path(ev/(b.name+'-hashes.json')).read_text())
 head=measure_lm_head(b)
 qualification={'status':'NATIVE_BOUNDED_REVIEW_COMPLETE_WITH_LIMITATIONS','production_cleared':False,'numeric_scope':'84 held-out cases, full-vocabulary KL on fixed BF16 continuations through EOS or up to32 positions; top1 is source agreement, not task accuracy','numeric':score,'runtime_commit':runtime['runtime_commit'],'native_binary_sha256':runtime['files']['RunBench'],'eval_corpus_sha256':numeric['reference_identity']['corpus_sha256'],'semantic_review_sha256':hashlib.sha256((ev/'semantic-review.json').read_bytes()).hexdigest(),'reviewed_checks':review['models'][b.name],'limitations':review['limits'],'speculative':'Official source contains no MTP tensors; no target-specific speculative drafter qualified','completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
 jang['validation_status']='Native bounded numeric/VL/agentic review complete WITH LIMITATIONS; not production-cleared';jang['validation']=qualification
 (b/'jang_config.json').write_text(json.dumps(jang,indent=2));(b/'qualification.json').write_text(json.dumps(qualification,indent=2))
 card=(b/'README.md').read_text();marker='Validation status:'
 if marker in card:card=card.split(marker,1)[0]
 card+=f'''Validation status: **Native bounded review complete, with limitations.**

| Native fidelity vs pinned BF16 | Measured value |
|---|---:|
| Held-out cases / positions | 84 / {score['positions']} |
| KL(BF16 to quant) | {score['kl_bf16_to_quant']:.8f} |
| Top-1 source-token agreement | {score['top1_agreement']:.4%} |
| dNLL | {score['dnll']:.8f} |
| Whole-model effective bpw | {q['effective_bpw']:.4f} |

The native production loader completed the numeric comparison and bounded connected VL, reasoning-on/off, and filesystem-verified agentic/terminal checks. See `qualification.json` for exact scope, runtime identity and retained behavior limitations. These internal fidelity measurements are not benchmark task accuracy.

GUI localization follows the source's normalized 0–1000 coordinate convention; see [H localization documentation](https://hub.hcompany.ai/models-api/element-localization). Raw-pixel/format and tool-selection requests can still be missed, as documented in the review. Source sampling defaults are preserved; the separately labeled localization recipe used an explicit per-request greedy setting.

Production clearance: **no**. API/UI/cache/video/lifecycle and speculative acceleration are outside the measured scope. No upload is performed by this campaign.
'''
 (b/'README.md').write_text(card)
 ok,msg=verify_directory(b)
 if not ok:raise RuntimeError(msg)
 final=ev/(b.name+'-final-hashes.json')
 subprocess.run([str(r/'.venv/bin/python'),str(r/'audit_hashes.py'),str(b),'--out',str(final)],check=True,stdout=subprocess.DEVNULL)
 after=json.loads(pathlib.Path(final).read_text())
 for fn,v in before['files'].items():
  if fn.endswith('.safetensors'):assert after['files'][fn]['sha256']==v['sha256'],f'Unexpected weight mutation: {fn}'
 receipts[b.name]={'head':head,'final_hash_receipt':str(final),'qualification':str(b/'qualification.json'),'tensor_bytes_unchanged':True}
(ev/'finalization.json').write_text(json.dumps(receipts,indent=2));print(json.dumps(receipts,indent=2))
