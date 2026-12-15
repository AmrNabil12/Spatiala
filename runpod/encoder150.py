"""Test150 encoder-only procedural benchmark, adapted from the validated Test144 runner."""
import argparse, hashlib, json, shutil, sys, time, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
SHAPE=(1,4101,1024)
GRID=64

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()

def verify_inputs(m):
 for name,want in m['files'].items():
  p=(ROOT/name).resolve()
  if ROOT not in p.parents or not p.is_file() or sha(p)!=want:raise RuntimeError('Input integrity failure: '+name)

def patch_rgb(path):
 return np.array(Image.open(path).convert('RGB').resize((1024,1024),Image.Resampling.LANCZOS),np.float32)/255

def rgb_distance(a,b):
 return np.abs(a-b).mean(2).reshape(64,16,64,16).mean((1,3))

def spatial(z):
 if z.shape!=SHAPE or not np.isfinite(z).all():raise RuntimeError('Unexpected conditioning layout')
 p=z[0,5:].reshape(64,64,1024);return p/np.maximum(np.linalg.norm(p,axis=2,keepdims=True),1e-12)

def feature_distance(a,b):
 exact=np.clip(1-np.sum(a*b,axis=2),0,2);local=exact.copy()
 for dy in [-1,0,1]:
  for dx in [-1,0,1]:
   if dx==dy==0:continue
   y0,y1=max(0,-dy),min(GRID,GRID-dy);x0,x1=max(0,-dx),min(GRID,GRID-dx)
   dst=np.s_[y0:y1,x0:x1];src=np.s_[y0+dy:y1+dy,x0+dx:x1+dx];v=np.clip(1-np.sum(a[dst]*b[src],axis=2),0,2);local[dst]=np.minimum(local[dst],v)
 return exact,local

def foldscores(maps,weights,candidates,mode):
 yy,xx=np.mgrid[:64,:64];folds=(xx//2+2*(yy//2))%4
 no=[i for i,c in enumerate(candidates) if c['floor_fraction'] is None];yes=[i for i,c in enumerate(candidates) if c['floor_fraction'] is not None];assert candidates[0]['warp']==0 and candidates[0]['floor_fraction'] is None
 rows=[]
 for k in range(4):
  train=(folds!=k)*weights;held=(folds==k)*weights
  if min(train.sum(),held.sum())<=0:raise RuntimeError('Insufficient ROI in spatial fold')
  x=maps[mode] if mode!='combined' else None
  if x is None:
   # Scale each modality by unchanged candidate's training-only error.
   x=0.5*(maps['rgb']/max(1e-8,float(np.sum(maps['rgb'][0]*train)/train.sum()))+maps['dino_exact']/max(1e-8,float(np.sum(maps['dino_exact'][0]*train)/train.sum())))
  tr=np.sum(x*train[None],axis=(1,2))/train.sum();te=np.sum(x*held[None],axis=(1,2))/held.sum();n=no[int(np.argmin(tr[no]))];y=yes[int(np.argmin(tr[yes]))];gain=0.0 if float(te[n])<=1e-12 else 1-float(te[y])/float(te[n])
  rows.append({'fold':k,'no_floor':candidates[n]['id'],'floor':candidates[y]['id'],'fraction':candidates[y]['floor_fraction'],'train_no':float(tr[n]),'train_yes':float(tr[y]),'heldout_no':float(te[n]),'heldout_yes':float(te[y]),'gain':gain,'weights':float(held.sum())})
 return {'folds':rows,'decision':'floor_favored_exploratory' if all(r['gain']>=.1 for r in rows) else 'abstain','warning':'Spatial feature folds share global encoder context; not statistically independent. No correction authorization.'}

def archive(out):
 dst=out.with_suffix('.zip')
 if dst.exists():raise RuntimeError('Output archive already exists')
 with zipfile.ZipFile(dst,'x',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(out.rglob('*')):
   if p.is_file():z.write(p,str(p.relative_to(out)))
 print('Results archive:',dst,flush=True)

def main(argv=None):
 ap=argparse.ArgumentParser();ap.add_argument('--offline',action='store_true');ap.add_argument('--cache-dir',type=Path);ap.add_argument('--device',choices=['cuda','cpu'],default='cuda');ap.add_argument('--out',type=Path,required=True);ap.add_argument('--verify-only',action='store_true');a=ap.parse_args(argv);m=json.loads((ROOT/'manifest.json').read_text());verify_inputs(m)
 if a.verify_only:print('Verified',len(m['files']),'input files');return
 out=a.out.resolve()
 if out.exists() or out.with_suffix('.zip').exists():raise RuntimeError('Choose a new results directory; do not overwrite evidence')
 out.mkdir(parents=True)
 report={'protocol':m['protocol'],'input_manifest_sha256':sha(ROOT/'manifest.json'),'state':'STARTED','parity':{},'scores':{}}
 def save(): (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
 try:
  import torch, transformers
  from huggingface_hub import snapshot_download
  from transformers import DINOv3ViTModel
  import torch.nn.functional as F
  if transformers.__version__!=m['transformers']:raise RuntimeError('Expected Transformers '+m['transformers']+', found '+transformers.__version__)
  if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable in this Python environment')
  report.update(torch_version=str(torch.__version__),transformers_version=transformers.__version__,device=a.device,gpu=torch.cuda.get_device_name(0) if a.device=='cuda' else None,tf32_matmul=torch.backends.cuda.matmul.allow_tf32)
  # Auth is read from the user's local HF login; no secret is passed through this script or manifest.
  snapshot=Path(snapshot_download(repo_id=m['model'],revision=m['revision'],allow_patterns=['config.json','model.safetensors','model.safetensors.index.json','model-*.safetensors'],local_files_only=a.offline, token=False if a.offline else None, cache_dir=a.cache_dir))
  if snapshot.name!=m['revision']:raise RuntimeError('Unexpected checkpoint revision')
  files=[p for p in snapshot.glob('*.safetensors') if p.is_file()]
  if not files:raise RuntimeError('No safetensors weights found in pinned snapshot')
  report.update(model=m['model'],revision=m['revision'],checkpoint_files={p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in [snapshot/'config.json',*files]})
  if report['checkpoint_files']!={'config.json': {'bytes': 745, 'sha256': '135ecd23e34a70b6fbed8b083fdecb319b7e3a54e3d849258bbe4ddcf1783bb5'}, 'model.safetensors': {'bytes': 1212559808, 'sha256': 'dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179'}}:raise RuntimeError('Checkpoint bytes differ from Test144')
  model=DINOv3ViTModel.from_pretrained(str(snapshot),local_files_only=True).eval().to(a.device)
  if model.config.patch_size!=16 or model.config.hidden_size!=1024 or getattr(model.config,'num_register_tokens',None)!=4:raise RuntimeError('Unexpected encoder spatial/prefix layout')
  report.update(model_dtype=str(model.embeddings.patch_embeddings.weight.dtype),attention_backend=getattr(model.config,'_attn_implementation',None));save()
  @torch.no_grad()
  def encode(path,size=1024):
   # Exact source procedure: PIL Lanczos, RGB/255, CHW float32, ImageNet normalize,
   # cast to patch-embedding dtype, manual layer loop and final non-affine layer norm.
   im=Image.open(path).resize((size,size),Image.Resampling.LANCZOS).convert('RGB');arr=np.array(im).astype(np.float32)/255
   x=torch.from_numpy(arr).permute(2,0,1).float().unsqueeze(0).to(a.device);mean=x.new_tensor([.485,.456,.406]).view(1,3,1,1);std=x.new_tensor([.229,.224,.225]).view(1,3,1,1);x=((x-mean)/std).to(model.embeddings.patch_embeddings.weight.dtype)
   hidden=model.embeddings(x,bool_masked_pos=None);pos=model.rope_embeddings(x)
   for layer in model.layer:hidden=layer(hidden,position_embeddings=pos)
   return F.layer_norm(hidden,hidden.shape[-1:]).float().cpu().numpy()
  encoded={}
  for item in m['historical']:
   torch.manual_seed(42);encode(ROOT/item['image'],512);z=encode(ROOT/item['image']);spatial(z)
   with np.load(ROOT/item['reference'],allow_pickle=False) as ref:old=ref['cond'];assert old.shape==SHAPE and not np.count_nonzero(ref['neg_cond'])
   delta=z-old;rms=np.sqrt(np.mean(delta**2,axis=2));row={'exact':bool(np.array_equal(z,old)),'global_rms':float(np.sqrt(np.mean(delta**2))),'max_token_rms':float(rms.max()),'p95_token_rms':float(np.quantile(rms,.95)),'max_abs':float(np.max(np.abs(delta)))}
   row['passed']=row['global_rms']<=.002 and row['max_token_rms']<=.02
   report['parity'][item['name']]=row;encoded[item['name']]=z;print('Replay',item['name'],row,flush=True);save()
  # Strict diagnostic gate; conservative provisional bounds, not previously calibrated.
  if not all(r['passed'] for r in report['parity'].values()):
   report['state']='ABSTAIN_REPLAY_MISMATCH';save();archive(out);return
  report['state']='ENCODER_PARITY_PASSED';save()
  for case in m['cases']:
   target=ROOT/case['target_image'];t=spatial(encode(target));rgb=patch_rgb(target);weights=np.load(ROOT/case['roi'],allow_pickle=False);maps={k:[] for k in ['rgb','dino_exact','dino_local']};t0=time.monotonic()
   for c in case['candidates']:
    path=ROOT/c['image'];z=encode(path);exact,local=feature_distance(t,spatial(z));maps['rgb'].append(rgb_distance(rgb,patch_rgb(path)));maps['dino_exact'].append(exact);maps['dino_local'].append(local);print(case['name'],c['id'],'encoded',flush=True)
   maps={k:np.stack(v).astype(np.float32) for k,v in maps.items()};np.savez_compressed(out/(case['name']+'-distances.npz'),roi=weights,**maps)
   report['scores'][case['name']]={k:foldscores(maps,weights,case['candidates'],k) for k in [*maps,'combined']};report['scores'][case['name']]['seconds']=time.monotonic()-t0;save()
  report['state']='COMPLETED_DIAGNOSTIC_ONLY';save();archive(out)
 except Exception as exc:
  # Do not place possible authentication error bodies / secrets in result artifacts.
  report['state']='FAILED';report['error_type']=type(exc).__name__;save();raise
if __name__=='__main__':main()
