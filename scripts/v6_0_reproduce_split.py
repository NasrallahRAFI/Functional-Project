"""Independent, read-only split reproduction for one frozen V6 attempt."""
from __future__ import annotations
import csv, hashlib, io, json
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(r'D:\Work\ML Course Project')
parser=argparse.ArgumentParser()
parser.add_argument('attempt_id')
A=ROOT/'local'/'study-v6-0'/'attempts'/parser.parse_args().attempt_id
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def rows(path):
 with path.open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def reproduce(data, fractions, seed):
 names=list(fractions)
 strata=sorted({f"{r['label']}::{r['category']}" for r in data})
 ix={s:i for i,s in enumerate(strata)}
 vectors={}
 for r in data:
  g=r['group_id']; vectors.setdefault(g,np.zeros(len(strata),dtype=np.float64))[ix[f"{r['label']}::{r['category']}"]]+=1
 groups=list(vectors); total=np.sum(list(vectors.values()),axis=0)
 targets=np.array([fractions[n] for n in names])[:,None]*total[None,:]; scales=np.maximum(targets,1.0)
 rng=np.random.default_rng(seed); best=None; best_cost=float('inf')
 for _ in range(64):
  tie=rng.random(len(groups)); order=sorted(range(len(groups)),key=lambda i:(-float(vectors[groups[i]].sum()),tie[i],groups[i]))
  counts=np.zeros_like(targets); assignment={}
  for idx in order:
   key=groups[idx]; vec=vectors[key]; choices=[]
   for part in range(len(names)):
    trial=counts.copy(); trial[part]+=vec
    cost=float(np.sum(((trial-targets)/scales)**2))
    cost+=sum(0.0001 for other in range(len(names)) if other!=part and counts[other].sum()==0)
    choices.append((cost,part))
   _,part=min(choices); assignment[key]=names[part]; counts[part]+=vec
  improved=True
  while improved:
   improved=False; base=float(np.sum(((counts-targets)/scales)**2))
   for key in sorted(groups):
    src=names.index(assignment[key]); vec=vectors[key]
    if any(counts[src,j]-vec[j]<=0 for j,s in enumerate(strata) if s.startswith('1::')):continue
    for dst in range(len(names)):
     if dst==src:continue
     trial=counts.copy(); trial[src]-=vec; trial[dst]+=vec
     cost=float(np.sum(((trial-targets)/scales)**2))
     if cost+1e-12<base:
      assignment[key]=names[dst];counts=trial;improved=True;base=cost;break
    if improved:break
  required={r['label'] for r in data}
  if any({r['label'] for r in data if assignment[r['group_id']]==part}!=required for part in ('train','val')):continue
  cost=float(np.sum(((counts-targets)/scales)**2))
  if cost<best_cost:best,best_cost=assignment,cost
 if best is None:raise RuntimeError('no valid assignment reproduced')
 return best
p0=json.loads((A/'p0_registration.json').read_text(encoding='utf-8'))
contract=json.loads((A/'contract_snapshot.json').read_text(encoding='utf-8'))
frozen=json.loads((A/'FROZEN.json').read_text(encoding='utf-8'))
source=rows(A/'retained_sample_index.csv')
assignment=reproduce(source,contract['split_fractions'],int(contract['seed']))
fields=list(source[0])+['split']
report={'attempt_id':p0['attempt_id'],'split_id':p0['split_id'],'verifier_script_sha256':sha(Path(__file__)),'preparation_implementation_sha256':p0['implementation_sha256'],'retained_index_sha256':sha(A/'retained_sample_index.csv'),'independent_reproduction':'PASS','manifests':{},'checks':{}}
for part in ('train','val','test'):
 expected=[{**r,'split':assignment[r['group_id']]} for r in source if assignment[r['group_id']]==part]
 buf=io.StringIO(newline='');writer=csv.DictWriter(buf,fieldnames=fields,lineterminator='\n',extrasaction='ignore');writer.writeheader();writer.writerows(expected)
 expected_bytes=buf.getvalue().encode('utf-8'); actual=(A/f'{part}.csv').read_bytes()
 digest=hashlib.sha256(actual).hexdigest()
 if actual!=expected_bytes or digest!=frozen['manifest_sha256'][part]:raise RuntimeError(f'{part} manifest differs from independent reproduction')
 rs=rows(A/f'{part}.csv'); report['manifests'][part]={'rows':len(rs),'sha256':digest,'labels':{l:sum(r['label']==l for r in rs) for l in ('0','1')},'groups':len({r['group_id'] for r in rs})}
allrows={part:rows(A/f'{part}.csv') for part in ('train','val','test')}
locations=defaultdict(set);hash_locations=defaultdict(set)
for part,rs in allrows.items():
 for r in rs:locations[r['group_id']].add(part);hash_locations[r['window_sha256']].add(part)
report['checks']={'all_split_manifests_byte_identical_to_reproduction':True,'all_labels_present_train_val_test':all({r['label'] for r in allrows[p]}=={'0','1'} for p in allrows),'cross_split_groups':sum(len(x)>1 for x in locations.values()),'cross_split_exact_windows':sum(len(x)>1 for x in hash_locations.values()),'all_rows_from_direct_source_id':all(r['source_id']=='cnn-project-r001' for part in allrows for r in allrows[part]),'test_audio_opened_after_freeze':frozen['test_audio_opened_after_freeze']}
if not report['checks']['all_labels_present_train_val_test'] or report['checks']['cross_split_groups'] or report['checks']['cross_split_exact_windows'] or not report['checks']['all_rows_from_direct_source_id'] or report['checks']['test_audio_opened_after_freeze']:raise RuntimeError('split gate check failed')
(A/'split_reproduction_report.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2))
