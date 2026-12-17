"""Replace a bounded GUI slice with authored OCR/table and chart reasoning images."""
import hashlib,json,random
from collections import Counter
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'corpus'
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',22)
summary=json.loads((OUT/'summary.json').read_text())
for split,n in [('train',64),('eval',8)]:
 recs=[json.loads(l) for l in (OUT/f'{split}.jsonl').read_text().splitlines()]; positions=[i for i,r in enumerate(recs) if r['domain']=='vl_gui'][:n]
 for j,pos in enumerate(positions):
  rng=random.Random(20261125+j+(10000 if split=='eval' else 0)); values=[rng.randint(12,96) for _ in range(5)]
  im=Image.new('RGB',(800,600),'white'); d=ImageDraw.Draw(im); names=['Alpha','Bravo','Cedar','Delta','Echo']; chart=j%2==0
  title=f'Project metrics / {split} / case {j}'
  d.text((32,24),title,font=font,fill='black')
  if chart:
   for k,(name,val) in enumerate(zip(names,values)):
    x=70+k*140; d.rectangle((x,500-val*4,x+75,500),fill=(30+25*k,90,170));d.text((x,510),name,font=font,fill='black');d.text((x,470-val*4),str(val),font=font,fill='black')
   prompt='Read the chart. Identify the largest and smallest categories, compute their difference, and give all five values.'
  else:
   d.text((40,100),'Team                  Completed           Pending',font=font,fill='black')
   for k,(name,val) in enumerate(zip(names,values)):
    y=170+k*65; d.line((30,y-10,760,y-10),fill='gray');d.text((40,y),name,font=font,fill='black');d.text((310,y),str(val),font=font,fill='black');d.text((580,y),str(100-val),font=font,fill='black')
   prompt='Transcribe the table exactly. Then compute total completed work and identify the team with the most pending work.'
  p=OUT/'images'/f'authored-{split}-{j}.png'; im.save(p);h=hashlib.sha256(p.read_bytes()).hexdigest()
  r={'domain':'vl_chart' if chart else 'vl_document','source':'campaign-authored-v1','enable_thinking':bool((j//2)%2),'image':str(p.relative_to(ROOT)),'image_sha256':h,'messages':[{'role':'user','content':prompt}],'reference':dict(zip(names,values))}
  r['id']=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest(); recs[pos]=r
 (OUT/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in recs)); summary[split]=dict(Counter(r['domain'] for r in recs))
summary['limitations']=['GUI source is a web screenshot training subset; desktop/mobile coverage remains limited.','Short authored text prompts require generated continuations for activation diversity.','Exact tokenizer/visual token counts and cap applied during runtime preflight.']; (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
a=[json.loads(l) for l in (OUT/'train.jsonl').read_text().splitlines()];b=[json.loads(l) for l in (OUT/'eval.jsonl').read_text().splitlines()]
assert not ({r['image_sha256'] for r in a if 'image_sha256' in r}&{r['image_sha256'] for r in b if 'image_sha256' in r})
print(json.dumps(summary,indent=2))
