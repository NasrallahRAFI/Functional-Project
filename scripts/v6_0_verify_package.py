"""Independent local verification of a V6.0 P5 package; reads no raw source audio."""
from __future__ import annotations
import argparse,csv,hashlib,json,math
from collections import Counter,defaultdict
from importlib.metadata import version
from pathlib import Path,PurePosixPath
import numpy as np

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read_csv(p):
 with p.open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def canonical_hash(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def mel_db(x,cfg):
 import librosa
 f=cfg['frontend']; power=librosa.feature.melspectrogram(y=np.asarray(x,dtype=np.float32),sr=cfg['sample_rate'],n_fft=f['n_fft'],hop_length=f['hop_length'],win_length=f['win_length'],window=f['window'],center=f['center'],power=f['power'],n_mels=f['n_mels'],fmin=f['fmin'],fmax=f['fmax'],htk=True,norm='slaney',dtype=np.float32)
 return librosa.power_to_db(power,ref=f['db_reference'],amin=f['amin'],top_db=None).astype(np.float32)
parser=argparse.ArgumentParser();parser.add_argument('attempt_id');args=parser.parse_args()
repo=Path(r'D:\Work\ML Course Project'); a=repo/'local'/'study-v6-0'/'attempts'/args.attempt_id; pkg=a/'training_package'
p0=json.loads((a/'p0_registration.json').read_text(encoding='utf-8')); cfg=json.loads((a/'contract_snapshot.json').read_text(encoding='utf-8')); freeze=json.loads((a/'FROZEN.json').read_text(encoding='utf-8')); manifest=json.loads((pkg/'manifest.json').read_text(encoding='utf-8'))
assert p0['only_raw_data_root']==r'C:\Users\Nasrallah\Desktop\CNN Project'
assert freeze['test_audio_opened_after_freeze'] is False and freeze['test_feature_cache_created'] is False
pkg_hash={k:v for k,v in manifest.items() if k!='package_sha256'}
assert canonical_hash(pkg_hash)==manifest['package_sha256']
entries={x['path']:x for x in manifest['files']}
assert len(entries)==len(manifest['files'])
for rel,item in entries.items():
 p=pkg/PurePosixPath(rel)
 assert p.is_file() and p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],rel
 assert p.suffix.lower() not in {'.wav','.f32','.flac','.mp3'} or p.name in {'train_features.f32','val_features.f32'},rel
 assert 'test' not in rel.lower(),rel
assert manifest['test_audio_in_package'] is False and manifest['source_audio_in_package'] is False
train=read_csv(pkg/'train.csv'); val=read_csv(pkg/'val.csv'); split_train=read_csv(a/'train.csv'); split_val=read_csv(a/'val.csv'); test=read_csv(a/'test.csv')
assert len(train)==len(split_train) and len(val)==len(split_val)
for bundled,source,cache in ((train,split_train,'train_features.f32'),(val,split_val,'val_features.f32')):
 for i,(b,s) in enumerate(zip(bundled,source)):
  assert all(b[k]==s[k] for k in s), (cache,i)
  assert b['feature_cache_file']==cache and int(b['feature_cache_offset'])==i
  assert b['source_id']=='cnn-project-r001'
  assert b['lineage_source_id'] in {'musan-r001','neaptide-r001'}
assert {r['label'] for r in train}=={'0','1'} and {r['label'] for r in val}=={'0','1'} and {r['label'] for r in test}=={'0','1'}
locations=defaultdict(set)
for name,rows in (('train',split_train),('val',split_val),('test',test)):
 for r in rows: locations[r['group_id']].add(name)
assert not any(len(v)>1 for v in locations.values())
assert {x['path'] for x in manifest['files']}=={'train.csv','val.csv','train_features.f32','val_features.f32','normalizer.npz','class_weights.json','frontend.json'}
counts=Counter(int(r['label']) for r in train); total=len(train)
weights=json.loads((pkg/'class_weights.json').read_text(encoding='utf-8'))
expected_weights={str(c):total/(2*n) for c,n in sorted(counts.items())}
assert weights['weights']==expected_weights and weights['label_counts']=={str(k):v for k,v in counts.items()}
ids_hash=hashlib.sha256('\n'.join(r['clip_id'] for r in split_train).encode()).hexdigest()
assert weights['training_membership_sha256']==ids_hash
with np.load(pkg/'normalizer.npz',allow_pickle=False) as z:
 mean=z['mean']; std=z['std']; norm_ids=str(z['training_membership_sha256']); cells=int(z['feature_cells_per_band'])
assert mean.shape==(64,) and std.shape==(64,) and np.isfinite(mean).all() and np.isfinite(std).all() and np.all(std>0)
assert norm_ids==ids_hash and cells==len(train)*28
report={'attempt_id':args.attempt_id,'package_sha256':manifest['package_sha256'],'package_manifest_verified':True,'package_files':len(entries),'train_rows':len(train),'val_rows':len(val),'test_rows_sealed_outside_package':len(test),'train_label_counts':dict(counts),'val_label_counts':dict(Counter(int(r['label']) for r in val)),'test_label_counts':dict(Counter(int(r['label']) for r in test)),'train_only_class_weights_verified':True,'training_membership_hash':ids_hash,'normalizer_shape':[len(mean)],'normalizer_training_membership_verified':True,'normalizer_cells_per_band':cells,'cache_shapes':{'train':[len(train),1,64,28],'val':[len(val),1,64,28]},'cache_finite':{},'cache_train_normalized_moments':{},'sample_recomputations':{},'group_leakage_groups':sum(len(v)>1 for v in locations.values()),'test_audio_opened_or_cached':False,'direct_raw_source_ids':sorted({r['source_id'] for r in train+val+test}),'installed_dependencies':{k:version(k) for k in cfg['dependencies'] if k!='python'},'python':__import__('platform').python_version()}
for filename,nrows in (('train_features.f32',len(train)),('val_features.f32',len(val))):
 arr=np.memmap(pkg/filename,dtype='<f4',mode='r',shape=(nrows,1,64,28)); finite=True; sums=np.zeros(64,dtype=np.float64); sums2=np.zeros(64,dtype=np.float64); cells_check=0
 for lo in range(0,nrows,64):
  block=np.asarray(arr[lo:lo+64,0],dtype=np.float64); finite=finite and bool(np.isfinite(block).all()); sums+=block.sum(axis=(0,2)); sums2+=(block*block).sum(axis=(0,2)); cells_check+=block.shape[0]*block.shape[2]
 report['cache_finite'][filename]=finite; assert finite
 if filename=='train_features.f32':
  m=sums/cells_check; sd=np.sqrt(np.maximum(sums2/cells_check-m*m,0)); report['cache_train_normalized_moments']={'mean_abs_max':float(np.max(np.abs(m))),'std_abs_error_max':float(np.max(np.abs(sd-1.0)))}
  assert np.max(np.abs(m))<2e-4 and np.max(np.abs(sd-1.0))<2e-4
 del arr
# Recompute deterministic samples from the registered Desktop-derived standardized cache to verify tensor order/frontend.
for split_name,rows,feature_name in (('train',split_train,'train_features.f32'),('val',split_val,'val_features.f32')):
 pick=sorted({0,len(rows)//2,len(rows)-1}); arr=np.memmap(pkg/feature_name,dtype='<f4',mode='r',shape=(len(rows),1,64,28)); results=[]
 for ix in pick:
  r=rows[ix]; wave_path=repo/'local'/'study-v6-0'/PurePosixPath(r['standardized_relpath']); wave=np.memmap(wave_path,dtype='<f4',mode='r',shape=(int(r['standardized_samples']),)); start=int(r['start_sample_16k']); actual=(np.asarray(arr[ix,0],dtype=np.float32)); expected=(mel_db(wave[start:start+7936],cfg)-mean[:,None])/std[:,None]
  err=float(np.max(np.abs(actual-expected))); assert actual.shape==(64,28) and np.allclose(actual,expected,rtol=1e-5,atol=1e-5),(split_name,ix,err); results.append({'row':ix,'max_abs_error':err})
 report['sample_recomputations'][split_name]=results; del arr
out=a/'package_independent_verification.json'; out.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n',encoding='utf-8'); print(json.dumps(report,indent=2))
