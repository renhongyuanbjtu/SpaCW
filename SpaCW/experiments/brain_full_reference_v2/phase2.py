"""Full-reference simulation. No split metrics, no validation data used for tuning."""
import os, sys, random, hashlib, json, tempfile, subprocess, time, shutil
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import torch
import v3_brain_models as bm
import run_cw_position_probability as prob
import run_cw_xenium as cw
import neighbor_tables as nb
import neighbor_arm
import experiment as old

here=Path(__file__).resolve().parent
project=here.parents[1]
base=Path('/data3/rhy/xenium_mouse_brain_tiny/brain_full_reference_v2')
root=base/'phase2'
rfile=project/'baseline/SRTsim/spatial_contrast_srtsim.R'
rbin=project/'.spatial_contrast_r_env/bin/Rscript'
geo=base.parent/'v3_results_aligned_fix/brain_preanalysis/geometry.json'
stages=['pretrain','spatial','neighbor','C0']
steps=[124200,93150,15525,15525]
methods=['C0','SRTsim-Fixed','SRTsim-ExcludeSelf']
draws=list(range(2300001,2300033))
seed=42
def sha(f):
 h=hashlib.sha256()
 with Path(f).open('rb') as fp:
  for b in iter(lambda:fp.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(f):return json.loads(f.read_text())
def atomic(f,fn):
 f.parent.mkdir(exist_ok=True,parents=True)
 t=f.with_name(f.name+'.tmp')
 with t.open('wb') as fp:
  fn(fp);fp.flush();os.fsync(fp.fileno())
 t.replace(f)
def record(f,x):atomic(f,lambda fp:fp.write(json.dumps(x,indent=2,sort_keys=True).encode()))
def lock(f,x):
 if f.exists():
  if read(f)!=x:raise RuntimeError(f'Existing protocol differs: {f}. Use original version.')
 else:record(f,x)
def save(f,x):atomic(f,lambda fp:torch.save(x,fp))
def load(f):return torch.load(f,map_location='cpu',weights_only=True)
def log(*args):print(time.strftime('%F %T'),*args,flush=True)
def setup(device):
 global sig
 assert __debug__
 root.mkdir(exist_ok=True)
 manifest=read(base/'phase1_complete.json')
 for f,h in manifest['sha256'].items():
  if Path(f).suffix in ('.csv','.npz'):assert sha(f)==h,f
 a=pd.read_csv(base/'inputs/layout.csv',dtype={'cell_id':str,'block':str}).set_index('cell_id',verify_integrity=True)
 z=np.load(base/'inputs/counts.npz',allow_pickle=False)
 x=z['raw']; genes=z['genes'];labels=sorted(a.cell_type.unique())
 assert np.array_equal(z['ids'],a.index) and x.shape==(35784,248) and len(a)==len(x)
 assert len(labels)==30 and len(set(genes))==248 and a.cell_type.value_counts().min()>=100
 assert x.dtype.kind in 'iu' and x.min()>=0 and np.isfinite(a[['x','y']]).all().all()
 for k in (20,50):
  g=pd.read_csv(base/f'svg/top{k}.csv').gene.tolist()
  assert len(set(g))==k and set(g)<=set(genes)
 version=subprocess.check_output([rbin,'--vanilla','-e','cat(as.character(packageVersion("SRTsim")))'],text=True).strip()
 assert version=='0.99.7',version
 code=[here/'phase2.py',here/'phase2.sh',rfile,geo,base/'phase1_complete.json']
 code+=[Path(m.__file__) for m in [bm,prob,prob.continuation,cw,prob.spatial,neighbor_arm,nb,old,bm.r]]
 spec=dict(files={str(f):sha(f) for f in code},stages=stages,steps=steps,seed=seed,draws=draws,
           methods=methods,torch=str(torch.__version__),np=np.__version__,R=version,ddim=200,ell_um=84.91247243179487,
           cap_um=254.7374172953846,shrinkage=.05,labels=labels,genes=genes.tolist())
 lock(root/'protocol.json',spec);sig=sha(root/'protocol.json')
 a['section']='brain_tiny'
 data=NS(train=a,target=a,raw=x,genes=genes,labels=labels,geometry=read(geo))
 ctx=bm.cw_context(data,device,64,fit=dict(bm.CW_CONFIG,steps=steps[0]))
 xy=a[['x','y']].to_numpy();lab=ctx.train_layout.cluster
 assert np.array_equal(lab,ctx.target_layout.cluster)
 refs=np.empty((len(a),16),int);dist=np.empty_like(refs,float)
 audit=[]
 for c,ix in enumerate(ctx.groups):
  d,j=cKDTree(xy[ix]).query(xy[ix],k=17)
  assert np.all(d[:,1]>0) and np.array_equal(j[:,0],np.arange(len(ix)))
  refs[ix]=ix[j[:,1:]];dist[ix]=d[:,1:]
  pr=ctx.priors[c]
  cond=np.linalg.cond(pr.root)**2
  assert len(pr.active)>1 and np.isfinite(cond)
  audit.append(dict(label=labels[c],n=len(ix),active=len(pr.active),condition=cond,
                    no_RNA_neighbor=int((d[:,1]>spec['cap_um']).sum())))
 assert (refs!=np.arange(len(a))[:,None]).all() and (lab[refs]==lab[:,None]).all()
 pd.DataFrame(audit).to_csv(root/'types.csv',index=False)
 expr,state=nb.expression_state(x,ctx.groups)
 p=NS(ctx=ctx,data=data,device=ctx.device,xy=xy,expr=expr,state=state,groups=lab,
      ell=spec['ell_um'],cap=spec['cap_um'],refs=refs,dist=dist,banks=nb.fold_banks(a))
 p.inputs=lambda *args:old.Experiment.inputs(p,*args)
 p.pools={};p.patches={}
 blocks=a.block.to_numpy()
 for f,(rows,ids,ds) in enumerate(p.banks):
  ok=np.isfinite(ds)
  assert not np.isin(ids[ok],rows).any()
  assert np.all((lab[ids]==lab[rows,None])|~ok)
  if f<5:continue
  assert not np.isin(blocks[ids[ok]],blocks[rows]).any()
  for c in range(len(labels)):
   q=np.flatnonzero(lab[rows]==c)
   p.pools[c,f]=q
   b=blocks[rows[q]]
   p.patches[c,f]=[q[b==v] for v,n in zip(*np.unique(b,return_counts=True)) if n>=16]
 p.sampler=prob.continuation.TrainBatches(ctx)
 log('Validated',x.shape,len(labels),'types, layout radius',ctx.train_layout.radius,'um, SRTsim',version)
 return p
def make(p,i,prev):
 torch.manual_seed(seed)
 if i<2:return bm.setup_training(p.ctx,stages[i],prev)
 net=neighbor_arm.Arm(prev,'B',248).to(p.device) if i==2 else prev
 return net,torch.optim.AdamW(net.parameters(),lr=.0003 if i==2 else .00005)

def last_batch(p,step):
 # Cycle all four modes for every type, even when the number of types is even.
 rng=np.random.default_rng([8620,seed,step])
 n=len(p.ctx.groups);c=(step-1)%n
 mode=((step-1)+(step-1)//n)%4
 anchor=rng.choice(p.ctx.groups[c])
 f=next(f for f in range(5,10) if np.isin(anchor,p.banks[f][0]))
 def local(q,a,num):
  rows=p.banks[f][0][q]
  d=((p.xy[rows]-p.xy[a])**2).sum(1)
  return q[np.lexsort((rows,d))[:num]]
 candidates=[j for j in range(5,10) if len(p.patches[c,j])>=2]
 if mode==3 and candidates:
  f=rng.choice(candidates); patches=p.patches[c,f]
  sel=np.concatenate([local(patches[j],p.banks[f][0][rng.choice(patches[j])],32)
                      for j in rng.choice(len(patches),2,replace=False)])
 else:
  q=p.pools[c,f]
  sel=rng.choice(q,min(64,len(q)),replace=False) if mode==0 else local(q,anchor,64)
 rows,ids,d=p.banks[f]
 ix=rows[sel]; pr=p.ctx.priors[c]
 assert len(ix) and (p.groups[ix]==c).all()
 g=p.sampler.active[c]
 extra_inputs=p.inputs(ids[sel],d[sel],p.xy[ix],pr.active)
 z,_=pr.encode(p.data.raw[ix],np.random.default_rng([seed,step,11]))
 h=torch.as_tensor(pr.transform(z,'CW'),dtype=torch.float32,device=p.device)
 t=torch.randint(1,1001,(len(ix) if mode==0 else 1,),device=p.device,
          generator=cw.torch_rng(p.device,seed,step,12)).float().expand(len(ix))/1000
 eps=torch.randn(h.shape,device=p.device,generator=cw.torch_rng(p.device,seed,step,13))
 a,b=[u[:,None] for u in cw.noise_coeff(t)]
 return ix,c,g,extra_inputs,a*h+b*eps,t,a*eps-b*h
def update(p,i,net,opt,j):
 net.train()
 if i<2:return bm.train_step(p.ctx,p.sampler,stages[i],j,net,opt)['loss']
 if i==2:return old.Experiment.step(p,net,opt,j,.2)
 opt.zero_grad(set_to_none=True)
 ix,c,g,local,ht,t,v=last_batch(p,j+1)
 extra,hint=net.read(local,g)
 feat=prob.spatial.feature_tensors(p.ctx.train_layout,ix,p.device)
 pred=net(ht,t,c,g,(*feat,extra))
 truth=torch.as_tensor(p.expr[ix][:,p.ctx.priors[c].active],device=p.device)
 loss=(pred-v).square().mean()+.2*(hint-truth).square().mean()
 loss.backward()
 torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
 opt.step()
 return loss.detach().item()
def checkpoint(path,i,j,net,opt):
 save(path,dict(sig=sig,stage=i,step=j,model=net.state_dict(),opt=opt.state_dict(),
                cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(p_device) if (p_device:=next(net.parameters()).device).type=='cuda' else None,
                rng=random.getstate()))
def restore(path,i,net,opt):
 x=load(path)
 assert x['sig']==sig and x['stage']==i and 0<x['step']<=steps[i]
 net.load_state_dict(x['model']);opt.load_state_dict(x['opt'])
 torch.set_rng_state(x['cpu']);random.setstate(x['rng'])
 if x['cuda'] is not None:torch.cuda.set_rng_state(x['cuda'],next(net.parameters()).device)
 return x['step']
def training(p):
 prev=None
 for i,name in enumerate(stages):
  folder=root/'training'/name
  path=folder/'resume.pt';done=folder/'done.json';final=folder/'weights.pt'
  net,opt=make(p,i,prev)
  if done.exists():
   assert read(done)==dict(sig=sig,step=steps[i],sha=sha(final))
   net.load_state_dict(load(final));prev=net;continue
  j=restore(path,i,net,opt) if path.exists() else 0
  log(name,'starting at',j,'of',steps[i])
  while j<steps[i]:
   loss=update(p,i,net,opt,j)
   assert np.isfinite(loss)
   j+=1
   if j%500==0 or j==steps[i] or j==1:
    checkpoint(path,i,j,net,opt)
    log(name,f'{j}/{steps[i]} ({100*j/steps[i]:.2f}%) loss={loss:.5f}')
  save(final,net.state_dict())
  record(done,dict(sig=sig,step=j,sha=sha(final)))
  prev=net
 return net.eval()
@torch.inference_mode()
def draw(p,net,c,draw_id,n=None,reverse=200):
 rows=p.ctx.groups[c][:n];pr=p.ctx.priors[c];g=p.sampler.active[c]
 noise=np.random.default_rng([912,draw_id,c]).standard_normal((len(rows),len(g)),dtype=np.float32)
 chunks=[]
 for i in range(0,len(rows),64):
  ix=rows[i:i+64]
  extra,_=net.read(p.inputs(p.refs[ix],p.dist[ix],p.xy[ix],pr.active),g)
  feat=prob.spatial.feature_tensors(p.ctx.target_layout,ix,p.device)
  h=cw.ddim(net,torch.as_tensor(noise[i:i+64],device=p.device),c,g,reverse,(*feat,extra))
  assert torch.isfinite(h).all()
  chunks.append(pr.decode(pr.restore(h.cpu().double().numpy(),'CW')))
 return np.concatenate(chunks)
def valid(x,n,g=248):
 assert x.shape==(n,g) and x.dtype.kind in 'iu' and x.min()>=0 and x.max()<=2147483647
def binary(f,a,dtype):
 buf=np.ascontiguousarray(a,dtype=dtype).tobytes()
 if not f.exists():atomic(f,lambda fp:fp.write(buf))
 assert f.read_bytes()==buf
def srt(p,c,folder,probe=False):
 rows=p.ctx.groups[c]
 if probe:rows=rows[:128]
 n=len(rows);xy=p.xy[rows];x=p.data.raw[rows]
 if probe:
  frac=(x>0).mean(0);x=x[:,np.flatnonzero((frac>.1)&(frac<.9))[:12]]
 g=x.shape[1]; assert g>=2
 j=cKDTree(xy).query(xy,k=4)[1]
 assert (j[:,0]==np.arange(n)).all() and not (j[:,1:]==np.arange(n)[:,None]).any()
 seeds=draws[:2] if probe else draws
 for method,near in zip(methods[1:],[j[:,:3],j[:,1:]]):
  sub=folder/method;sub.mkdir(parents=True,exist_ok=True)
  binary(sub/'train.bin',x,'<i4');binary(sub/'xy.bin',xy,'<f8');binary(sub/'neighbors.bin',near+1,'<i4')
  fit=sub/'fit.rds'
  if method==methods[2]:
   ref=folder/methods[1]/'fit.rds'
   if not fit.exists():atomic(fit,lambda fp:fp.write(ref.read_bytes()))
   assert sha(fit)==sha(ref)
  if not all((sub/f'{d}.bin').exists() for d in seeds):
   subprocess.run([rbin,'--vanilla',rfile,sub,str(g),str(n),str(n),'3',*map(str,seeds)],check=True)
  for d in seeds:
   y=np.fromfile(sub/f'{d}.bin','<i4').reshape(n,g)
   valid(y,n,g)
 assert sha(folder/methods[1]/'fit.rds')==sha(folder/methods[2]/'fit.rds')
def proof(p):
 log('Preflight',p.device)
 with tempfile.TemporaryDirectory(dir=root) as tmp:
  temp=Path(tmp)
  prev=None
  for i in range(4):
   net,opt=make(p,i,prev)
   loss=update(p,i,net,opt,0)
   assert np.isfinite(loss)
   f=temp/'test.pt'; checkpoint(f,i,1,net,opt)
   l=update(p,i,net,opt,1)
   gold={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
   net,opt=make(p,i,prev)
   assert restore(f,i,net,opt)==1
   l2=update(p,i,net,opt,1)
   assert np.isfinite(l2) and abs(l2-l)<1e-5
   for k,v in net.state_dict().items():torch.testing.assert_close(v.cpu(),gold[k],atol=1e-6,rtol=1e-5)
   prev=net
   log(stages[i],'restart passed')
  for j in range(120):last_batch(p,j+1)
  net.eval()
  for c in range(len(p.ctx.groups)):valid(draw(p,net,c,draws[0],2,2),2)
  v=draw(p,net,0,draws[0],2)
  valid(v,2);np.testing.assert_array_equal(v,draw(p,net,0,draws[0],2))
  log('C0 30-type and 200-step replay passed')
  c=np.argmax([len(a) for a in p.ctx.groups])
  for sub in ['a','b']:srt(p,c,temp/sub,True)
  for name in methods[1:]:
   for d in draws[:2]:
    assert sha(temp/'a'/name/f'{d}.bin')==sha(temp/'b'/name/f'{d}.bin')
 record(root/f'preflight_{p.device.type}.json',dict(sig=sig,device=str(p.device)))
 log('Preflight passed',p.device)

def verify(f,meta,key):
 assert meta['key']==key and meta['sha256']==sha(f),f
def generate(p,net):
 key=sig+sha(root/'training/C0/weights.pt')
 for j,d in enumerate(draws):
  folder=root/'parts'/str(d)
  for c,rows in enumerate(p.ctx.groups):
   f=folder/f'{c}.npy';done=f.with_suffix('.json')
   token=f'{key}/{d}/{c}'
   if done.exists():verify(f,read(done),token);continue
   y=draw(p,net,c,d);valid(y,len(rows))
   atomic(f,lambda fp:np.save(fp,y.astype(np.int32)))
   record(done,dict(key=token,sha256=sha(f)))
   if (c+1)%5==0:log('C0 draw',j+1,'type',c+1,'/ 30')
  log(f'C0 draws {j+1}/32 ({100*(j+1)/32:.1f}%)')
def external(p):
 for c,ix in enumerate(p.ctx.groups):
  folder=root/'srt'/str(c);done=folder/'done.json'
  if not done.exists():srt(p,c,folder)
  spec=dict(sig=sig,c=c,files={str(f.relative_to(folder)):sha(f) for name in methods[1:]
                            for f in [folder/name/k for k in ['fit.rds',*[f'{d}.bin' for d in draws]]]})
  lock(done,spec)
  log(f'SRTsim paired types {c+1}/30 ({100*(c+1)/30:.1f}%)')
def shortlist(p):
 # Descriptive examples selected after simulation, never used to fit or tune.
 names=pd.read_csv(base/'svg/top20.csv').gene.tolist()
 idx=pd.Index(p.data.genes).get_indexer(names)
 assert min(idx)>=0
 z=p.data.raw[:,idx].astype(float)
 z-=z.mean(0)
 scores=pd.DataFrame(dict(gene=names))
 for name in methods:
  y=np.stack([np.load(root/'predictions'/name/f'{d}.npz',allow_pickle=False)['counts'][:,idx] for d in draws])
  for k in [1,8,32]:
   means=y.reshape(-1,k,*z.shape).mean(1)
   means-=means.mean(1,keepdims=True)
   den=np.sqrt((means**2).sum(1)*(z**2).sum(0))
   with np.errstate(invalid='ignore',divide='ignore'):
    score=(means*z).sum(1)/den
   scores[f'{name}_{k}']=score.mean(0)
  del y
 for k in [1,8,32]:
  scores[f'gain_{k}']=scores[f'C0_{k}']-scores[f'SRTsim-Fixed_{k}']
 ok=(scores[['gain_1','gain_8','gain_32']]>0).all(axis=1)
 scores['example']=False
 chosen=scores[ok].sort_values(['gain_32','gene'],ascending=[False,True]).head(3)
 scores.loc[chosen.index,'example']=True
 scores.to_csv(root/'top20_screen.csv',index=False)
 log('Descriptive examples only',chosen.gene.tolist())
 return sha(root/'top20_screen.csv')
def assemble(p):
 key=sig+sha(root/'training/C0/weights.pt')
 ids=p.data.train.index.to_numpy(str);genes=np.asarray(p.data.genes,str)
 meta={}; audit=[]
 for name in methods:
  seen=set()
  for d in draws:
   y=np.full(p.data.raw.shape,-1,np.int32)
   for c,ix in enumerate(p.ctx.groups):
    if name=='C0':
     f=root/'parts'/str(d)/f'{c}.npy'
     verify(f,read(f.with_suffix('.json')),f'{key}/{d}/{c}')
     v=np.load(f,allow_pickle=False)
    else:
     folder=root/'srt'/str(c);f=folder/name/f'{d}.bin'
     assert sha(f)==read(folder/'done.json')['files'][f'{name}/{d}.bin']
     v=np.fromfile(f,'<i4').reshape(len(ix),248)
    valid(v,len(ix));y[ix]=v
   valid(y,len(ids))
   digest=hashlib.sha256(y.tobytes()).hexdigest()
   assert digest not in seen and not np.array_equal(y,p.data.raw)
   seen.add(digest)
   f=root/'predictions'/name/f'{d}.npz'
   if not f.exists():atomic(f,lambda fp:np.savez_compressed(fp,counts=y,ids=ids,genes=genes,seed=d,method=name,protocol=sig))
   with np.load(f,allow_pickle=False) as a:
    for k,v in dict(counts=y,ids=ids,genes=genes,seed=d,method=name,protocol=sig).items():np.testing.assert_array_equal(a[k],v)
   meta[str(f.relative_to(root))]=sha(f)
   audit.append(dict(method=name,draw=d,total=int(y.sum()),zero=float(np.mean(y==0))))
  log(name,'32 unique matrices verified')
 assert len(meta)==96
 pd.DataFrame(audit).to_csv(root/'count_audit.csv',index=False)
 screen=shortlist(p)
 record(root/'phase2_complete.json',dict(protocol=sig,files=meta,shape=list(p.data.raw.shape),screen=screen,evaluation='pending Phase 3'))
 log('Phase 2 complete. Phase 3 evaluation pending.')
if __name__=='__main__':
 mode=sys.argv[1]
 assert mode in ['check','run']
 device='cpu' if mode=='check' else 'cuda:0'
 if mode=='run':
  assert torch.cuda.is_available(),'No visible GPU'
  prob.reading.configure_torch()
  log(torch.cuda.get_device_name(0))
 random.seed(seed);torch.manual_seed(seed)
 p=setup(device)
 proof(p)
 if mode=='run':
  net=training(p)
  generate(p,net)
  del net,p.sampler
  torch.cuda.empty_cache()
  external(p)
  assemble(p)

