"""Fixed held-out mouse brain; existing train-only A_continue, no test RNA until scoring."""
import argparse
import copy
import hashlib
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import v3_brain_models as bm
import v3_brain_fig2 as fig
from v3_common import freeze
import run_cw_position_probability as prob
import neighbor_tables as nb
from neighbor_arm import Arm
from neighbor_metrics import corr, score, evaluate

r=bm.r
ROOT=Path('/data3/rhy/xenium_mouse_brain_tiny')
OLD=ROOT/'v3_results_aligned_fix/brain_benchmark'
SOURCE=OLD.parent/'brain_preanalysis'
OUT=ROOT/'neighbor_rna_v1'
STEPS=5000
DRAWS=(43,44,45)
LAMBDAS=(0.05,0.2)

def fingerprint(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()

class Experiment:
    def __init__(self,device):
        self.data=data=bm.brain_inputs(SOURCE)
        self.ctx=ctx=bm.cw_context(data,device,64)
        assert len(data.train)==5762 and len(data.genes)==248
        self.spec=spec=r.meta(OLD/'experiment_manifest.json')
        assert spec['brain_sha256']==r.digest(SOURCE/'results_complete.json')
        assert spec['brain_protocol_sha256']==r.digest(SOURCE/'protocol.json')
        assert spec['fit']==bm.CW_CONFIG and spec['train_cells']==len(data.train)
        assert spec['spatial_steps']==bm.SPATIAL_STEPS and spec['train_seed']==42
        assert spec['test_cells']==len(data.target) and spec['labels']==data.labels
        bm.checked_manifest(OLD/'spatial','training_complete.json')
        checkpoint=OLD/'spatial/latest.pth'
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert state['config']==r.digest(OLD/'experiment_manifest.json')+':spatial'
        assert state['step']==bm.SPATIAL_STEPS
        base,_=bm.setup_training(ctx,'pretrain')
        self.base,_=bm.setup_training(ctx,'spatial',base)
        self.base.load_state_dict(state['model'],strict=True)
        self.panel=pd.Index(data.genes).get_indexer((HERE/'top20.txt').read_text().splitlines())
        assert len(np.unique(self.panel))==20 and self.panel.min()>=0
        self.banks=nb.fold_banks(data.train)
        self.xy=data.train[['x','y']].to_numpy()
        self.groups=ctx.train_layout.cluster
        self.means=np.stack([data.raw[ix].mean(0) for ix in ctx.groups])
        self.expr,self.state=nb.expression_state(data.raw,ctx.groups)
        self.targets={}
        self.graph={}
        for split in ('validation','test'):
            other=copy.copy(data)
            other.target=data.layouts[split]
            self.targets[split]=other
            self.graph[split]=nb.find(data.train,other.target,np.arange(len(data.train)))
        self.val_truth=fig.truth(self.targets['validation'])
        self.val_layout=bm.cw_context(self.targets['validation'],device,64).target_layout
        assert len(self.val_truth)==spec['validation_cells']
        candidates=[]
        for ell in (ctx.train_layout.radius,2*ctx.train_layout.radius,4*ctx.train_layout.radius):
            for cap in (3*ell,6*ell):
                pred=self.knn('validation',ell,cap)
                val=score(corr(self.val_truth[:,self.panel],pred[:,self.panel]))
                candidates.append((val,float(ell),float(cap)))
        _,self.ell,self.cap=max(candidates,key=lambda x:x[0])
        self.rscript=spec['r_env']['srt']
        libs=spec['r_env'].get('libraries')
        if libs:
            os.environ['R_LIBS_USER']=libs
        version=r.versions(SimpleNamespace(external=[bm.m.SRT],rscript=self.rscript))[bm.m.SRT]
        assert version=='0.99.7'
        scripts=[Path(__file__),HERE/'neighbor_arm.py',HERE/'neighbor_metrics.py',HERE/'neighbor_tables.py',HERE/'top20.txt',
                 HERE/'pairs.csv',Path(bm.__file__),Path(fig.__file__),Path(prob.spatial.__file__),
                 Path(prob.__file__),Path(r.__file__),r.SRT_ENTRY]
        freeze(OUT/'protocol.json',dict(train_source=str(SOURCE),train_manifest=r.digest(OLD/'experiment_manifest.json'),
              checkpoint=r.digest(checkpoint),steps=STEPS,lr=0.0003,seeds=list(DRAWS),lambdas=list(LAMBDAS),ell=self.ell,
              cap=self.cap,k=nb.K,srt_k=3,srt_version=version,device_type=ctx.device.type,
              torch_version=str(torch.__version__),top20=(HERE/'top20.txt').read_text().splitlines(),
              folds=[fingerprint(rows,ids,d) for rows,ids,d in self.banks],
              validation_bandwidth_grid=[list(row) for row in candidates]),scripts)
        self.sig=r.digest(OUT/'protocol.json')
        for split,(ids,d) in self.graph.items():
            target=self.targets[split].target
            r.save(OUT/(split+'_neighbors.npz'),target=target.index.to_numpy(dtype=str),
                   train_ids=data.train.index.to_numpy(dtype=str),indices=ids,distances=d)
        print(f"Train {len(data.train)} | val {len(self.val_truth)} | test {len(data.target)} | ell={self.ell:.1f} cap={self.cap:.1f} um",flush=True)

    def knn(self,split,ell,cap):
        return nb.interpolation(self.data.raw,*self.graph[split],ell,cap,
            pd.Categorical(self.targets[split].target.cell_type,categories=self.data.labels).codes,self.means)

    def inputs(self,ids,d,xy,genes):
        valid=d<=self.cap
        offsets=(self.xy[ids]-xy[:,None,:])/self.ell
        arrays=(self.expr[ids][:,:,genes],self.state[ids],
                np.where(valid[:,:,None],offsets,0),np.where(valid,d/self.ell,0))
        return tuple(torch.as_tensor(a,dtype=torch.float32,device=self.ctx.device) for a in arrays)+(
                torch.as_tensor(valid,device=self.ctx.device),)

    def new(self,arm):
        torch.manual_seed(438)
        model=Arm(copy.deepcopy(self.base),arm,len(self.data.genes)).to(self.ctx.device)
        return model,torch.optim.AdamW(model.parameters(),lr=0.0003)

    def step(self,model,opt,step,lam):
        ctx=self.ctx
        torch.manual_seed(871000+step)
        rng=np.random.default_rng([7361,step])
        bank=self.banks[(5 if step%2 else 0)+int(rng.integers(5))]
        rows,ids,d=bank
        chosen=int(rng.choice(rows))
        c=int(self.groups[chosen])
        candidates=np.flatnonzero(self.groups[rows]==c)
        sel=rng.choice(candidates,size=ctx.fit['batch_size'])
        ix=rows[sel]
        prior=ctx.priors[c]
        g=prior.active
        active=torch.as_tensor(g,device=ctx.device)
        z,_=prior.encode(self.data.raw[ix],rng)
        h=torch.as_tensor(prior.transform(z,'CW'),dtype=torch.float32,device=ctx.device)
        gen=prob.spatial.torch_rng(ctx.device,42,step,719)
        t=torch.randint(1,1001,(len(ix),),device=ctx.device,generator=gen).float()/1000
        noise=torch.randn(h.shape,device=ctx.device,generator=gen)
        alpha,sigma=[v[:,None] for v in prob.spatial.noise_coeff(t)]
        local=None if model.arm=='A' else self.inputs(ids[sel],d[sel],self.xy[ix],g)
        extra,pred=model.read(local,active)
        feat=prob.spatial.feature_tensors(ctx.train_layout,ix,ctx.device)
        opt.zero_grad(set_to_none=True)
        v=model(alpha*h+sigma*noise,t,c,active,(*feat,extra))
        loss=(v-(alpha*noise-sigma*h)).square().mean()
        if pred is not None:
            target=torch.as_tensor(self.expr[ix][:,g],device=ctx.device)
            loss=loss+lam*(pred-target).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        return float(loss.detach())

    def fit(self,arm,lam):
        folder=OUT/f'{arm}_{lam:g}'
        folder.mkdir(exist_ok=True)
        path=folder/'latest.pth'
        token=f'{self.sig}/{folder.name}'
        model,opt=self.new(arm)
        trace,seconds=prob.model_restore(path,model,opt,token) if path.exists() else ([],0.)
        started=perf_counter()
        assert len(trace)<=STEPS
        model.train()
        for step in range(len(trace),STEPS):
            trace.append(self.step(model,opt,step,lam))
            if len(trace)%100==0:
                if len(trace)==STEPS//2:
                    prob.spatial.atomic_save(model.state_dict(),folder/'midpoint.pth')
                prob.model_checkpoint(path,model,opt,trace,token,seconds+perf_counter()-started)
                print(f'{folder.name} {len(trace)}/{STEPS} ({100*len(trace)/STEPS:.0f}%) loss={trace[-1]:.4f}',flush=True)
        r.record(folder/'fit_complete.json',dict(configuration=token,steps=len(trace),
              checkpoint_sha256=r.digest(path),midpoint_sha256=r.digest(folder/'midpoint.pth'),
              parameters=sum(p.numel() for p in model.parameters()),
              training_seconds=seconds+perf_counter()-started))
        return model.eval(),folder

    @torch.no_grad()
    def draw(self,model,folder,split,seed):
        data=self.targets[split]
        layout=self.ctx.target_layout if split=='test' else self.val_layout
        name=f'{model.arm}_{split}'
        path=folder/f'{name}_{seed}.npz'
        if not path.exists():
            y=np.full((len(data.target),len(data.genes)),-1,np.int32)
            ids,d=self.graph[split]
            xy=data.target[['x','y']].to_numpy()
            for c,prior in enumerate(self.ctx.priors):
                rows=np.flatnonzero(layout.cluster==c)
                g=prior.active
                active=torch.as_tensor(g,device=self.ctx.device)
                rng=np.random.default_rng([912,seed,c])
                noise=rng.standard_normal((len(rows),len(g)),dtype=np.float32)
                for start in range(0,len(rows),64):
                    ix=rows[start:start+64]
                    local=None if model.arm=='A' else self.inputs(ids[ix],d[ix],xy[ix],g)
                    extra,_=model.read(local,active)
                    feat=prob.spatial.feature_tensors(layout,ix,self.ctx.device)
                    h=torch.as_tensor(noise[start:start+len(ix)],device=self.ctx.device)
                    h=prob.spatial.ddim(model,h,c,active,200,(*feat,extra))
                    y[ix]=prior.decode(prior.restore(h.cpu().double().numpy(),'CW'))
            bm.save_prediction(folder,data,name,seed,y,self.sig)
            print(f'Generated {name} seed {seed}',flush=True)
        return bm.prediction(folder,data,name,seed,self.sig)

    def check(self):
        # Full-batch, same-device optimizer + RNG replay. Also test exact fallback at initialization.
        model,opt=self.new('D')
        ctx=self.ctx
        c=0
        g=ctx.priors[c].active
        active=torch.as_tensor(g,device=ctx.device)
        rows,ids,d=self.banks[0]
        ix=np.flatnonzero(self.groups[rows]==c)[:3]
        targets=rows[ix]
        local=self.inputs(ids[ix],d[ix],self.xy[targets],g)
        extra,_=model.read(local,active)
        assert not extra.any()
        model.eval()
        feat=prob.spatial.feature_tensors(ctx.train_layout,targets,ctx.device)
        h=torch.zeros((len(ix),len(g)),device=ctx.device)
        t=torch.full((len(ix),),0.5,device=ctx.device)
        with torch.no_grad():
            torch.testing.assert_close(model(h,t,c,active,(*feat,extra)),model.base(h,t,c,active,feat),atol=2e-5,rtol=2e-5)
        model.train()
        with TemporaryDirectory(dir=OUT) as tmp:
            path=Path(tmp)/'restart.pth'
            one=self.step(model,opt,0,.05)
            prob.model_checkpoint(path,model,opt,[one],self.sig,0.)
            two=self.step(model,opt,1,.05)
            other,opt2=self.new('D')
            trace,_=prob.model_restore(path,other,opt2,self.sig)
            other.train()
            assert trace==[one] and self.step(other,opt2,1,.05)==two
            prob.prior.assert_state(model.state_dict(),other.state_dict())
            prob.prior.assert_state(opt.state_dict(),opt2.state_dict())
        print('Preflight passed | train-only checkpoint, disjoint donors, zero-init identity, exact restart',flush=True)

    def strata(self):
        def diagnostics(ids,d):
            w=nb.distance_weights(d,self.ell,self.cap)
            v=self.expr[ids][:,:,self.panel]
            m=(v*w[:,:,None]).sum(1)
            var=(w[:,:,None]*(v-m[:,None])**2).sum(1).mean(1)
            return d[:,0],var,w.any(1)
        train=[diagnostics(ids,d) for rows,ids,d in self.banks]
        ds,vs,ok=[np.concatenate(col) for col in zip(*train)]
        distance_cut=np.median(ds[ok])
        variance_cut=np.median(vs[ok])
        ds,vs,ok=diagnostics(*self.graph['test'])
        r.record(OUT/'strata_thresholds.json',dict(distance_um=float(distance_cut),variance=float(variance_cut)))
        return dict(pooled=np.arange(len(ds)),near=np.flatnonzero(ds<=distance_cut),far=np.flatnonzero(ds>distance_cut),
                    agree=np.flatnonzero(ok&(vs<=variance_cut)),disagree=np.flatnonzero(ok&(vs>variance_cut)),
                    no_local=np.flatnonzero(~ok),srt_three_inside_cap=np.flatnonzero(self.graph['test'][1][:,2]<=self.cap))

    def run(self):
        trials=[]
        preds={}
        for lam in LAMBDAS:
            last,folder=self.fit('B',lam)
            for step in (STEPS//2,STEPS):
                current=last
                if step!=STEPS:
                    current=copy.deepcopy(last)
                    current.load_state_dict(torch.load(folder/'midpoint.pth',map_location='cpu',weights_only=True))
                stage=folder/f'step_{step}'
                stage.mkdir(exist_ok=True)
                p=self.draw(current,stage,'validation',42)
                rr=corr(self.val_truth[:,self.panel],p[:,self.panel])
                valid=self.val_truth[:,self.panel].var(0)>0
                trials.append(dict(lam=lam,step=step,val_pcc=float(score(rr[valid]))))
        best=max(trials,key=lambda row:row['val_pcc'])
        lam,step=best['lam'],best['step']
        r.record(OUT/'validation_choice.json',dict(candidates=trials,selected=best))
        for arm in 'ABCD':
            model,folder=self.fit(arm,0 if arm=='A' else lam)
            if step!=STEPS:
                model.load_state_dict(torch.load(folder/'midpoint.pth',map_location='cpu',weights_only=True))
            stage=folder/f'step_{step}'
            stage.mkdir(exist_ok=True)
            for seed in DRAWS:
                preds[arm,seed]=self.draw(model,stage,'test',seed)
        # SRTsim default k=3 from the same train-only donor pool; no self matches.
        srt=OUT/'external'
        srt.mkdir(exist_ok=True)
        bm.external_draws(self.data,SimpleNamespace(srt_rscript=self.rscript),srt,self.sig,bm.m.SRT)
        for seed in DRAWS:
            preds['SRTsim',seed]=bm.prediction(srt,self.data,bm.m.SRT,seed,self.sig)
        preds['KNN',0]=self.knn('test',self.ell,self.cap)
        # First and only test ground-truth access.
        x=fig.truth(self.data)
        evaluate(x,preds,self.data.target,self.data.genes,self.panel,pd.read_csv(HERE/'pairs.csv'),
                 self.strata(),OUT,DRAWS)
        names=['scores.csv','tradeoffs.csv','coexpression_summary.csv','coexpression.csv','per_gene.csv','paired_bootstrap.csv','validation_choice.json','protocol.json']
        r.record(OUT/'results_complete.json',{n:r.digest(OUT/n) for n in names})

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['check','run'])
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    prob.reading.configure_torch()
    experiment=Experiment(os.environ.get('DEVICE','cuda:1'))
    if args.mode=='run' and (OUT/'results_complete.json').exists():
        bm.checked_manifest(OUT,'results_complete.json')
        print('Results already complete',flush=True)
    else:
        experiment.check()
        if args.mode=='run':
            experiment.run()
            print('Results complete:',OUT,flush=True)

