"""Train a CW generator with a spatially conditional probability of a positive count."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit, ndtr, ndtri
from scipy.stats import wasserstein_distance
from torch import nn

import run_a_target_rescue as rescue
from run_cw_xenium import EPS, covariance_transforms

pos = rescue.pos
reading, prior, spatial, region, strength = pos.reading, pos.prior, pos.spatial, pos.region, pos.strength
continuation = prior.continuation
A, B, REFERENCE = pos.CANDIDATE, "B_position_probability", pos.CONTROL
DRAWS = tuple(prior.DRAWS)
FOLDS, HEAD_EPOCHS, HEAD_BATCH = 4, 35, 256
HEAD_LR, PENALTY, MIN_LABELS, MIN_BLOCKS = .003, .01, 10, 4
LAMBDAS, P_MIN = (0., .5, 1.), 1e-5
SHRINKAGE, SAVE_EVERY = .05, 100
PARENT_HIGH_BIAS, PARENT_DIRECTIONS = -7.440468166784849, 76
req, save, read = spatial.require, rescue.save, strength.read_arrays


def block_folds(layout, rows, count, seed):
    blocks, inverse = np.unique(layout.block[rows], return_inverse=True)
    req(len(blocks) >= count, "Too few spatial blocks for cross-validation")
    cluster, ids = np.unique(layout.cluster[rows], return_inverse=True)
    size = np.bincount(inverse)
    hist = np.zeros((len(blocks), len(cluster)))
    np.add.at(hist, (inverse, ids), 1)
    coords = np.column_stack([np.bincount(inverse, weights=layout.xy[rows,k])/size for k in range(2)])
    quadrant = ((coords > np.median(coords, axis=0)) @ np.array([1, 2])).astype(int)
    features = np.column_stack((size, hist, np.eye(4)[quadrant], np.ones(len(blocks))))
    features /= np.maximum(features.sum(0)/count, 1)
    features[:, 1:1+len(cluster)] /= np.sqrt(len(cluster))
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(blocks)), -size))
    loads = np.zeros((count, features.shape[1]))
    assignments = np.empty(len(blocks), dtype=int)
    for index, b in enumerate(order):
        # Add the next block where it increases imbalance least.
        f = index if index < count else int(np.argmin(loads @ features[b]))
        assignments[b] = f
        loads[f] += features[b]
    return assignments[inverse]


def block_weights(layout, rows):
    keys = np.column_stack((layout.cluster[rows], layout.block[rows]))
    unique, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    _, ci, blocks_per_cluster = np.unique(unique[:,0], return_inverse=True, return_counts=True)
    w = 1./counts[inverse]/blocks_per_cluster[ci[inverse]]
    return w/w.mean()


def spatial_genes(ctx):
    mask = np.zeros_like(ctx.primary)
    for c in range(len(ctx.labels)):
        mask[c, pos.train_columns(ctx,c)[1]] = True
    return mask


class ProbabilityHead(nn.Module):
    def __init__(self, width, clusters, genes):
        super().__init__()
        self.cluster = nn.Embedding(clusters, 8)
        self.net = nn.Sequential(nn.Linear(width+8, 32), nn.SiLU(), nn.Linear(32, 32),
                                 nn.SiLU(), nn.Linear(32, genes))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, c):
        return self.net(torch.cat((x,self.cluster(c)), dim=1))


def head_features(layout):
    return np.column_stack((layout.xy, layout.env))


def head_metadata(ctx, rows, mask):
    x = head_features(ctx.train_layout)[rows]
    location = x.mean(0)
    scale = x.std(0)
    scale[scale == 0] = 1.
    y = ctx.train_raw[rows]>0
    cids = ctx.train_layout.cluster[rows]
    # If a cluster is missing, use the fitting-only pooled intercept.
    intercepts = np.tile((y.sum(0)+.5)/(len(y)+1), (len(mask),1))
    supported = np.zeros_like(mask)
    for c in np.unique(cids):
        loc = cids==c
        n = int(loc.sum())
        positive = y[loc].sum(0)
        empirical = positive/n
        intercepts[c] = np.where((positive>0)&(positive<n), empirical, (positive+.5)/(n+1))
        per_block = np.unique(ctx.train_layout.block[rows[loc]], return_counts=True)[1]
        if (per_block>=ctx.min_cells).sum() >= MIN_BLOCKS:
            supported[c] = mask[c] & (positive>=MIN_LABELS) & (n-positive>=MIN_LABELS)
    return location, scale, logit(np.clip(intercepts,P_MIN,1-P_MIN)), supported


def head_fit(ctx, rows, mask, path, seed, token):
    start = perf_counter()
    location, scale, base, supported = head_metadata(ctx,rows,mask)
    x = torch.as_tensor((head_features(ctx.train_layout)[rows]-location)/scale,
                        dtype=torch.float32,device=ctx.device)
    ci = torch.as_tensor(ctx.train_layout.cluster[rows],device=ctx.device)
    y = torch.as_tensor(ctx.train_raw[rows]>0,dtype=torch.float32,device=ctx.device)
    weights = torch.as_tensor(block_weights(ctx.train_layout,rows),dtype=torch.float32,device=ctx.device)
    base_t = torch.as_tensor(base,dtype=torch.float32,device=ctx.device)
    use = torch.as_tensor(supported,device=ctx.device)
    torch.manual_seed(seed)
    head = ProbabilityHead(x.shape[1],len(ctx.labels),len(ctx.genes)).to(ctx.device)
    opt = torch.optim.AdamW(head.parameters(),lr=HEAD_LR,weight_decay=0.)
    epoch, elapsed = 0, 0.
    if path.exists():
        state = torch.load(path,map_location="cpu",weights_only=True)
        req(state["protocol"]==token and state["seed"]==seed,"Invalid probability head checkpoint")
        head.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        epoch, elapsed = state["epoch"], state["seconds"]
        req(0<=epoch<=HEAD_EPOCHS,"Invalid probability head epoch")
    for i in range(epoch,HEAD_EPOCHS):
        order = np.random.default_rng([seed,i]).permutation(len(rows))
        for ids in np.array_split(order, max(1, int(np.ceil(len(order)/HEAD_BATCH)))):
            c = ci[ids]
            active = use[c]
            offset = head(x[ids],c)
            loss = nn.functional.binary_cross_entropy_with_logits(base_t[c]+offset,y[ids],reduction="none")
            per_row = ((loss+PENALTY*offset.square())*active).sum(1)/active.sum(1).clamp_min(1)
            obj = (weights[ids]*per_row).mean()
            req(torch.isfinite(obj).item(),"Non-finite probability loss")
            opt.zero_grad(set_to_none=True)
            obj.backward()
            opt.step()
        if (i+1)%5==0 or i+1==HEAD_EPOCHS:
            path.parent.mkdir(exist_ok=True,parents=True)
            spatial.atomic_save(dict(model=head.state_dict(),optimizer=opt.state_dict(),epoch=i+1,
                                     seed=seed,protocol=token,seconds=elapsed+perf_counter()-start),path)
            print(f"Probability fit {path.stem} epoch {i+1}/{HEAD_EPOCHS}", flush=True)
    return head.eval(),location,scale,base,supported


@torch.inference_mode()
def head_prediction(ctx, fit, layout, rows):
    model, location, scale, base, supported = fit
    x = (head_features(layout)[rows]-location)/scale
    ids = layout.cluster[rows]
    offset = np.empty((len(rows),len(ctx.genes)),dtype=np.float32)
    for lo in range(0,len(x),4096):
        s = slice(lo,lo+4096)
        offset[s] = model(torch.as_tensor(x[s],dtype=torch.float32,device=ctx.device),
                          torch.as_tensor(ids[s],device=ctx.device)).cpu().numpy()
    return base[ids], np.where(supported[ids],offset,0)


def probabilities(base, offset, size):
    return np.clip(expit(base+size*offset),P_MIN,1-P_MIN)


def probability_scores(ctx, rows, p, mask):
    active = mask[ctx.train_layout.cluster[rows]]
    y = ctx.train_raw[rows]>0
    per_entry = -np.where(y, np.log(p), np.log1p(-p))
    w = block_weights(ctx.train_layout,rows)
    per_row = active.sum(1)
    weighted = active*(w/np.maximum(per_row,1))[:,None]
    denominator = weighted.sum()
    req(denominator>0,"No probability-scoring genes in this spatial fold")
    return dict(log_loss=float((weighted*per_entry).sum()/denominator),
                brier=float((weighted*(p-y)**2).sum()/denominator),
                detected=float(y[active].mean()) if active.any() else np.nan,
                predicted=float(p[active].mean()) if active.any() else np.nan)


def select_head(ctx, rows, mask, folder, tag, seed, token):
    path = folder/f"{tag}_chosen.json"
    if path.exists():
        choice = spatial.json_at(path)
        req(choice["config"]==token and choice["strength"] in LAMBDAS,"Invalid probability selection")
        return choice["strength"]
    folds = block_folds(ctx.train_layout,rows,FOLDS-1,seed)
    records = []
    for fold in range(FOLDS-1):
        train, hold = rows[folds!=fold], rows[folds==fold]
        fit = head_fit(ctx,train,mask,folder/f"{tag}_inner{fold}.pth",seed+1+fold,token)
        base, offset = head_prediction(ctx,fit,ctx.train_layout,hold)
        for value in LAMBDAS:
            records.append(dict(fold=fold,strength=value,
                                **probability_scores(ctx,hold,probabilities(base,offset,value),mask)))
    table = pd.DataFrame(records)
    result = table.groupby("strength",as_index=False).log_loss.mean()
    chosen = float(result.sort_values(["log_loss","strength"]).iloc[0].strength)
    spatial.atomic_csv(table,folder/f"{tag}_cv.csv")
    spatial.write_json(path,dict(config=token,strength=chosen))
    return chosen


def fit_probabilities(ctx, out, token):
    folder = out/"probability"
    folder.mkdir(exist_ok=True)
    mask = spatial_genes(ctx)
    req(mask.any(),"No eligible spatial probability outcomes")
    rows = np.arange(len(ctx.train_raw))
    folds = block_folds(ctx.train_layout,rows,FOLDS,48171)
    layout = ctx.train_layout
    assignment = pd.DataFrame(dict(cell_id=layout.obs.index,block=np.asarray(layout.block_names)[layout.block],
                                   cluster=np.asarray(ctx.labels)[layout.cluster],fold=folds))
    req(assignment.groupby("block").fold.nunique().max()==1,"Spatial block split across folds")
    spatial.atomic_csv(assignment,folder/"outer_folds.csv")
    records, fit_seconds, calibration = [], [], []
    oof = np.full(ctx.train_raw.shape,np.nan,dtype=np.float64)
    for f in range(FOLDS):
        train, hold = rows[folds!=f],rows[folds==f]
        path = folder/f"oof_{f}.npz"
        if not path.exists():
            seed = 83001+100*f
            value = select_head(ctx,train,mask,folder,f"outer{f}",seed,token)
            fit = head_fit(ctx,train,mask,folder/f"outer{f}.pth",seed+20,token)
            base, offset = head_prediction(ctx,fit,layout,hold)
            save(path,rows=hold,p=probabilities(base,offset,value),base=probabilities(base,offset,0.),
                 strength=value,supported=fit[-1],token=token)
        item = read(path)
        req(item["token"].item()==token,"Wrong OOF probability shard")
        np.testing.assert_array_equal(hold,item["rows"])
        req(np.isfinite(item["p"]).all() and np.isnan(oof[hold]).all(),"Invalid OOF probabilities")
        oof[hold] = item["p"]
        for key in ("base","p"):
            records.append(dict(fold=f,model=key,strength=item["strength"].item(),
                                spatial_genes=int(item["supported"].sum()),
                                **probability_scores(ctx,hold,item[key],mask)))
            for c in np.unique(layout.cluster[hold]):
                here = layout.cluster[hold]==c
                selected = mask[c]
                y = (ctx.train_raw[hold[here]][:,selected]>0).ravel()
                pred = item[key][here][:,selected].ravel()
                bins = np.minimum((pred*10).astype(int),9)
                for b in np.unique(bins):
                    in_bin = bins==b
                    calibration.append(dict(fold=f,model=key,cluster=ctx.labels[c],bin=int(b),
                                            entries=int(in_bin.sum()),predicted=float(pred[in_bin].mean()),
                                            detected=float(y[in_bin].mean())))
        print(f"Probability OOF {f+1}/{FOLDS} ({(f+1)/FOLDS:.0%}) | {len(hold)} cells",flush=True)
    req(np.isfinite(oof).all(),"Missing OOF prediction")
    spatial.atomic_csv(pd.DataFrame(records),folder/"oof_metrics.csv")
    spatial.atomic_csv(pd.DataFrame(calibration),folder/"oof_calibration.csv")
    path = folder/"p_generate.npz"
    if not path.exists():
        seed = 84001
        value = select_head(ctx,rows,mask,folder,"full",seed,token)
        fit = head_fit(ctx,rows,mask,folder/"full.pth",seed+20,token)
        val_rows = np.arange(len(ctx.val.cluster))
        base, offset = head_prediction(ctx,fit,ctx.val,val_rows)
        predicted = probabilities(base,offset,value)
        fixed = np.stack([np.mean(ctx.train_raw[ids]>0,axis=0) if len(ids) else
                          np.zeros(len(ctx.genes)) for ids in ctx.groups])
        cs = ctx.val.cluster
        predicted = np.where(mask[cs],predicted,fixed[cs])
        save(path,rows=val_rows,p=predicted,strength=value,supported=fit[-1],token=token)
    item = read(path)
    req(item["token"].item()==token and item["p"].shape==(len(ctx.val.cluster),len(ctx.genes)),
        "Invalid generation probabilities")
    np.testing.assert_array_equal(item["rows"],np.arange(len(ctx.val.cluster)))
    for path in sorted(folder.glob("*.pth")):
        state = torch.load(path,map_location="cpu",weights_only=True)
        req(state["protocol"]==token and state["epoch"]==HEAD_EPOCHS,"Incomplete probability head fit")
        fit_seconds.append(dict(fit=path.stem,seconds=state["seconds"],
                                parameters=sum(t.numel() for t in state["model"].values())))
    spatial.atomic_csv(pd.DataFrame(fit_seconds),folder/"training_cost.csv")
    coverage = pd.DataFrame(dict(cluster=np.repeat(ctx.labels,len(ctx.genes)),gene=np.tile(ctx.genes,len(ctx.labels)),
                                 encoded=mask.ravel(),final_spatial_fit=item["supported"].ravel()))
    spatial.atomic_csv(coverage,folder/"gene_support.csv")
    print(f"Probability generation table ready | selected strength {item['strength'].item():g}",flush=True)
    return mask, oof, item["p"]


def interval_edges(template, raw, probability, mask):
    lo, hi = [np.empty((len(raw),len(template.active)),dtype=np.float64) for _ in range(2)]
    for j,g in enumerate(template.active):
        values, cdf = template.values[g], template.cdfs[g]
        ids = np.searchsorted(values,raw[:,g])
        req((ids<len(values)).all() and np.array_equal(values[ids],raw[:,g]),"Count outside training support")
        edges = np.r_[0.,cdf]
        left, right = edges[ids],edges[ids+1]
        if mask[g]:
            original = 1.-cdf[0]
            p = probability[:,g]
            q = 1.-p
            # Divide the original positive portion of the CDF by its total mass.
            a = q+p*((left-cdf[0])/original).clip(0.,1.)
            b = q+p*((right-cdf[0])/original).clip(0.,1.)
            a = np.where(ids==0,0.,a)
            b = np.where(ids==len(values)-1,1.,b)
            left = np.where(p==original,left,a)
            right = np.where(p==original,right,b)
        lo[:,j],hi[:,j] = left,right
    req((hi>lo).all(),"Collapsed count interval")
    return lo,hi


def encode(template, raw, probability, mask, jitter):
    lo, hi = interval_edges(template,raw,probability,mask)
    u = np.maximum(np.nextafter(lo,hi),lo+(hi-lo)*jitter)
    return ndtri(np.clip(u,EPS,1.-EPS)), int(((u<EPS)|(u>1.-EPS)).sum())


def decode(template, normal, probability, mask):
    req(np.isfinite(normal).all(),"Non-finite generated scores")
    u = ndtr(normal)
    out = np.broadcast_to([values[0] for values in template.values],
                          (len(u),len(template.values))).copy()
    for j,g in enumerate(template.active):
        values, cdf = template.values[g],template.cdfs[g]
        score = u[:,j]
        ids = np.searchsorted(cdf,score,side="left")
        if mask[g]:
            p = probability[:,g]
            original = 1.-cdf[0]
            conditional_cdf = (cdf[1:]-cdf[0])/original
            rank = ((score-(1.-p))/p).clip(0.,1.)
            positive = np.searchsorted(conditional_cdf,rank,side="left")+1
            spatial_ids = np.where(score<=1.-p,0,positive)
            ids = np.where(p==original,ids,spatial_ids)
        out[:,g] = values[ids]
    return out


def truncated_moments(lo, hi):
    a,b = ndtri(lo),ndtri(hi)
    da,db = (np.exp(-.5*x*x)/np.sqrt(2*np.pi) for x in (a,b))
    at,bt = (np.multiply(x,y,out=np.zeros_like(x),where=np.isfinite(x))
             for x,y in ((a,da),(b,db)))
    return (da-db)/(hi-lo), 1.+(at-bt)/(hi-lo)


def fit_prior(template, raw, p, mask):
    if not mask.any():
        return template
    means, squares = [], np.zeros(len(template.active))
    for step in range(0,len(raw),2048):
        s = slice(step,step+2048)
        first, second = truncated_moments(*interval_edges(template,raw[s],p[s],mask))
        means.append(first)
        squares += second.sum(0)
    means = np.concatenate(means,axis=0)
    mean = means.mean(0)
    centered = means-mean
    cov = (centered.T @ centered)/len(raw)
    np.fill_diagonal(cov,squares/len(raw)-mean**2)
    req(np.isfinite(cov).all(),"Non-finite OOF covariance")
    root, inverse, scale = covariance_transforms(cov,SHRINKAGE)
    return replace(template,mean=mean,cov=cov,root=root,inverse=inverse,scale=scale)


def conditional_priors(ctx, mask, p, out):
    folder = out/"priors"
    folder.mkdir(exist_ok=True)
    results, audit = [],[]
    for c,(template,rows) in enumerate(zip(ctx.priors,ctx.groups)):
        path = folder/f"cluster_{c}.npz"
        if not path.exists():
            fit_prior(template,ctx.train_raw[rows],p[rows],mask[c]).save(path)
        cp = spatial.CountPrior.load(path)
        np.testing.assert_array_equal(template.active,cp.active)
        np.testing.assert_allclose(cp.root @ cp.root,
            .95*cp.cov+.05*np.diag(np.diag(cp.cov)),rtol=1e-7,atol=1e-8)
        audit.append(dict(cluster=ctx.labels[c],cells=len(rows),active=len(cp.active),
                          spatial_genes=int(mask[c].sum()),
                          covariance_max_change=float(np.max(np.abs(cp.cov-template.cov),initial=0))))
        results.append(cp)
        print(f"Whitening {c+1}/{len(ctx.labels)} ({(c+1)/len(ctx.labels):.0%})",flush=True)
    spatial.atomic_csv(pd.DataFrame(audit),out/"whitening_audit.csv")
    return results


def assert_codec(ctx, probability=None, priors=None):
    clipped, tested = 0,0
    rng = np.random.default_rng(910877)
    for c,(cp,rows) in enumerate(zip(ctx.priors,ctx.groups)):
        mask = spatial_genes(ctx)[c]
        original = np.broadcast_to([1.-c[0] for c in cp.cdfs],(len(rows),len(ctx.genes)))
        raw = ctx.train_raw[rows]
        jitter_seed = int(rng.integers(1,2**31-1))
        jitter = np.random.default_rng(jitter_seed).random((len(rows),len(cp.active)))
        old, n_old = cp.encode(raw,np.random.default_rng(jitter_seed))
        new, n_new = encode(cp,raw,original,mask,jitter)
        np.testing.assert_array_equal(old,new)
        req(n_new==n_old,"Identity clipping differs")
        np.testing.assert_array_equal(decode(cp,new,original,mask),cp.decode(old))
        degenerate = fit_prior(cp,raw,original,mask)
        for key in ("mean","cov","root","inverse"):
            np.testing.assert_allclose(getattr(degenerate,key),getattr(cp,key),atol=2e-8,rtol=1e-7)
        np.testing.assert_array_equal(decode(degenerate,degenerate.restore(
            degenerate.transform(new,"CW"),"CW"),original,mask),raw)
        if probability is not None:
            p = probability[rows]
            z,n = encode(cp,raw,p,mask,jitter)
            clipped += n
            np.testing.assert_array_equal(decode(cp,z,p,mask),raw)
            fitted = priors[c]
            np.testing.assert_array_equal(decode(fitted,fitted.restore(fitted.transform(z,"CW"),"CW"),p,mask),raw)
            if mask.any():
                sample = raw[:8].copy()
                for g in np.flatnonzero(mask):
                    values = cp.values[g]
                    sample[:,g] = np.resize(values[[0,1,-1]],len(sample))
                for corner in (P_MIN,1-P_MIN):
                    p_extreme = np.full(sample.shape,corner)
                    z,_ = encode(cp,sample,p_extreme,mask,np.full((len(sample),len(cp.active)),.5))
                    np.testing.assert_array_equal(decode(cp,z,p_extreme,mask),sample)
        tested += raw.size
    return dict(codec_entries=int(tested),clipped_entries=int(clipped),clusters=len(ctx.labels))


def initial_model(ctx):
    source = spatial.source_model(ctx.fit,ctx.source_weights,len(ctx.genes),len(ctx.labels))
    model = spatial.build_arm(source,ctx,"C3",prior.SEED)
    opt = torch.optim.AdamW(model.parameters(),lr=ctx.fit["lr"])
    return model.train(),opt


def input_batch(ctx, sampler, step, p=None, mask=None, priors=None):
    shifted = step-ctx.start["step"]
    rows,c,rng,absolute = sampler.select("A",shifted)
    cp = ctx.priors[c]
    shape = (len(rows),len(cp.active))
    if p is None:
        z,clipped = cp.encode(ctx.train_raw[rows],rng)
        fit = cp
    else:
        z,clipped = encode(cp,ctx.train_raw[rows],p[rows],mask[c],rng.random(shape))
        fit = priors[c]
    h = torch.as_tensor(fit.transform(z,"CW"),dtype=torch.float32,device=ctx.device)
    gen = spatial.torch_rng(ctx.device,prior.SEED,absolute,13)
    t = torch.randint(1,1001,(len(rows),),device=ctx.device,generator=gen).float()/1000
    noise = torch.randn(h.shape,device=ctx.device,generator=gen)
    alpha,sigma = (a[:,None] for a in spatial.noise_coeff(t))
    return (rows,c,sampler.active[c],t,alpha*h+sigma*noise,alpha*noise-sigma*h), clipped


def step_update(model,opt,sampler,batch):
    opt.zero_grad(set_to_none=True)
    loss = sampler.loss(model,batch)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
    opt.step()
    return float(loss.detach()),float(norm)


def model_checkpoint(path, model, opt, trace, token, seconds):
    spatial.atomic_save(dict(model=model.state_dict(),optimizer=opt.state_dict(),trace=trace,step=len(trace),
                             config=token, seconds=seconds, cpu_rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state(next(model.parameters()).device)
                             if next(model.parameters()).is_cuda else None),path)


def model_restore(path, model, opt, token):
    item = torch.load(path,map_location="cpu",weights_only=True)
    req(item["config"]==token and item["step"]==len(item["trace"]),"Invalid diffusion checkpoint")
    model.load_state_dict(item["model"],strict=True)
    opt.load_state_dict(item["optimizer"])
    torch.set_rng_state(item["cpu_rng"])
    if item["cuda_rng"] is not None:
        torch.cuda.set_rng_state(item["cuda_rng"], next(model.parameters()).device)
    return item["trace"],item["seconds"]


def audit_schedule(ctx, control, start, lengths, out):
    sampler = continuation.TrainBatches(ctx)
    first,middle,last = lengths
    total = sum(lengths)
    audited = {0,first-1,first,first+middle-1,first+middle,total-1}
    rng_audit = []
    identity = np.empty(ctx.train_raw.shape,dtype=np.float64)
    for cp,rows in zip(ctx.priors,ctx.groups):
        identity[rows] = [1.-cdf[0] for cdf in cp.cdfs]
    mask = spatial_genes(ctx)
    for j in sorted(audited):
        expected = sampler.batch("A",j-first)
        observed,_ = input_batch(ctx,sampler,j)
        prior.assert_state(observed,expected)
        paired, _ = input_batch(ctx,sampler,j,identity,mask,ctx.priors)
        prior.assert_state(paired,expected)
        if j<first:
            # The pre-continuation C3 trainer used this explicit schedule.
            seed = spatial.stable_seed(prior.SEED,ctx.fit["steps"]+j,12)
            rng = np.random.default_rng(seed)
            c = int(rng.choice(len(sampler.prob),p=sampler.prob))
            rows = ctx.groups[c][rng.integers(len(ctx.groups[c]),size=ctx.fit["batch_size"])]
            np.testing.assert_array_equal(rows,observed[0])
        rng_audit.append(dict(spatial_update=j+1, index=ctx.fit["steps"]+j, cluster=ctx.labels[observed[1]]))
    spatial.atomic_csv(pd.DataFrame(rng_audit),out/"boundary_batches.csv")
    history = control["trace"]
    req(len(history)==last and start["step"]==middle and ctx.start["step"]==first,
        "Historical training phase lengths differ")
    exposure = np.zeros(len(ctx.train_raw),dtype=np.int64)
    records = []
    for j in range(total):
        rows,c,_,absolute = sampler.select("A",j-first)
        digest = sha256(rows.tobytes()).hexdigest()
        phase = 1 if j<first else (2 if j<first+middle else 3)
        if phase==1:
            req(ctx.start["trace"][j]["cluster"]==ctx.labels[c],"Phase 1 cluster schedule changed")
        elif phase==2:
            req(start["trace"][j-first]["cluster"]==ctx.labels[c],"Phase 2 cluster schedule changed")
            np.add.at(exposure,rows,1)
        else:
            ref = history[j-first-middle]
            req(ref["cells_sha256"]==digest and ref["cluster"]==c and ref["training_rng_index"]==absolute,
                "Phase 3 historical cell IDs or RNG index differ")
        records.append(dict(spatial_step=j+1,phase=phase,training_rng_index=absolute,
                            cluster=c,cells_sha256=digest))
    np.testing.assert_array_equal(exposure,start["exposure"].numpy())
    spatial.atomic_csv(pd.DataFrame(records),out/"training_batch_schedule.csv")
    return records


def resume_test(ctx, out, token, p=None, mask=None, priors=None):
    sampler = continuation.TrainBatches(ctx)
    batches = [input_batch(ctx,sampler,i,p,mask,priors)[0] for i in range(4)]
    model,opt = initial_model(ctx)
    with TemporaryDirectory(dir=out) as scratch:
        path = Path(scratch)/"resume.pth"
        values = []
        for i,batch in enumerate(batches):
            values.append(step_update(model,opt,sampler,batch))
            if i==1:
                model_checkpoint(path,model,opt,values,token,0.)
        resumed,resumed_opt = initial_model(ctx)
        trace,_ = model_restore(path,resumed,resumed_opt,token)
        for batch in batches[2:]:
            trace.append(step_update(resumed,resumed_opt,sampler,batch))
        prior.assert_state(trace,values)
        prior.assert_state(resumed.state_dict(),model.state_dict())
        prior.assert_state(resumed_opt.state_dict(),opt.state_dict())


def train_generator(ctx, out, token, p, mask, priors, schedule):
    sampler = continuation.TrainBatches(ctx)
    model,opt = initial_model(ctx)
    folder = out/"training"
    folder.mkdir(exist_ok=True)
    latest = folder/"latest.pth"
    trace,elapsed = model_restore(latest,model,opt,token) if latest.exists() else ([],0.)
    total = len(schedule)
    req(len(trace)<=total and all(trace[i]["cells_sha256"]==schedule[i]["cells_sha256"] and
        trace[i]["training_rng_index"]==schedule[i]["training_rng_index"] for i in range(len(trace))),
        "Restored training history differs from matched schedule")
    if trace:
        print(f"Resuming diffusion at {len(trace)}/{total}",flush=True)
    clock = perf_counter()
    for i in range(len(trace),total):
        batch,clipped = input_batch(ctx,sampler,i,p,mask,priors)
        req(sha256(batch[0].tobytes()).hexdigest()==schedule[i]["cells_sha256"] and
            batch[1]==schedule[i]["cluster"],"Candidate training batch differs")
        loss,grad = step_update(model,opt,sampler,batch)
        trace.append(dict(**schedule[i],velocity=loss,grad_norm=grad,clipped=clipped))
        step = i+1
        boundary = step==total or schedule[step]["phase"]!=schedule[i]["phase"]
        if step%SAVE_EVERY==0 or boundary:
            seconds = elapsed+perf_counter()-clock
            if boundary:
                model_checkpoint(folder/f"step_{step}.pth",model,opt,trace,token,seconds)
            model_checkpoint(latest,model,opt,trace,token,seconds)
            print(f"Diffusion train {step}/{total} ({step/total:.1%}) | phase {schedule[i]['phase']} | v MSE {loss:.6f}",
                  flush=True)
    final = torch.load(latest,map_location="cpu",weights_only=True)
    req(final["step"]==total,"Training checkpoint incomplete")
    spatial.atomic_csv(pd.DataFrame(trace),folder/"loss.csv")
    spatial.write_json(folder/"summary.json",dict(updates=total,seconds=final["seconds"],
                       parameters=sum(x.numel() for x in model.parameters())))
    return model.eval()


def predict_counts(ctx, model, mask, cp, c, rows, noise, p, batch_size):
    conditional = SimpleNamespace(device=ctx.device,fit=ctx.fit,priors=cp)
    z = pos.normal_scores(conditional,model,c,ctx.val,rows,noise,batch_size)
    return decode(cp[c],z,p[rows],mask[c])


def baseline_counts(ctx, args):
    generated = {A:{},REFERENCE:{}}
    for seed in DRAWS:
        raw = spatial.generated_file(args.position/f"{A}_{seed}.h5ad",ctx.val,ctx.genes,
                                     prior.SEED,"val",seed,A)
        for c,rows in enumerate(ctx.val_groups):
            if len(rows):
                archived = read(args.position/"paired"/f"val_{seed}_c{c}.npz")
                np.testing.assert_array_equal(archived["rows"],rows)
                np.testing.assert_array_equal(archived["corrected"],raw[rows])
        generated[A][seed] = raw
        reference_path = args.control/REFERENCE/f"step_{prior.STEPS}"/f"{REFERENCE}_{seed}.h5ad"
        generated[REFERENCE][seed] = spatial.generated_file(reference_path,ctx.val,ctx.genes,
                                                           prior.SEED,"val",seed,REFERENCE)
    return generated


def generate(ctx, args, model, p, mask, cp, generated, token):
    out = args.out
    generated[B] = {}
    total = sum(len(rows)>0 for rows in ctx.val_groups)*len(DRAWS)
    count = 0
    for seed in DRAWS:
        matrix = np.empty_like(generated[A][seed])
        for c,rows in enumerate(ctx.val_groups):
            if not len(rows):
                continue
            path = out/"ordinary"/f"val_{seed}_c{c}.npz"
            rng = np.random.default_rng(spatial.stable_seed(prior.SEED,seed,c,902))
            noise = rng.standard_normal((len(rows),len(ctx.priors[c].active)),dtype=np.float32)
            digest = sha256(noise.tobytes()).hexdigest()
            if not path.exists():
                raw = predict_counts(ctx,model,mask,cp,c,rows,noise,p,ctx.gen_batch)
                save(path,rows=rows,raw=raw,noise_sha=digest,config=token)
            item = read(path)
            np.testing.assert_array_equal(item["rows"],rows)
            req(item["noise_sha"].item()==digest and item["config"].item()==token,"Ordinary noise or protocol differs")
            matrix[rows] = item["raw"]
            count += 1
            print(f"Ordinary generation {count}/{total} ({count/total:.0%}) {ctx.labels[c]} seed {seed}",flush=True)
        raw = spatial.generated_file(out/f"{B}_{seed}.h5ad",ctx.val,ctx.genes,prior.SEED,"val",seed,B,matrix)
        np.testing.assert_array_equal(raw,matrix)
        generated[B][seed] = raw


def shared(ctx, args, model, p, mask, cp, pairs, tables, token):
    total = sum(split=="val" for split,_ in tables)*len(region.SPLIT_SEEDS[:3])*2
    audit = []
    for (split,c),(index,blocks) in tables.items():
        if split!="val":
            continue
        label = ctx.labels[c]
        panel = pairs[pairs.cluster==label].reset_index(drop=True)
        genes,eligible,*_ = strength.panel_for(ctx,c,panel)
        genes = genes[eligible]
        dest = args.out/"shared"/label
        for ix,seed,side,_,held in region.partitions(blocks,index):
            if ix>=3:
                break
            tag = f"{seed}_{side}"
            plan = read(args.strength/"shared"/"val"/str(c)/f"plan_{tag}.npz")
            ids,noise,noise_seed = strength.sampling_plan(ctx,c,held,ix,side,strength.PAIRED_REPS)
            for key,expected in dict(ids=ids,noise=noise,seed=noise_seed,held_block_ids=list(blocks)).items():
                np.testing.assert_array_equal(plan[key],expected)
            apath = dest/f"{A}_{tag}.npz"
            archived_path = args.position/"shared"/label/apath.name
            archive = read(archived_path)["det"]
            expected_shape = (*ids.shape,len(genes))
            req(archive.shape==expected_shape and archive.dtype==bool,"Archived A_position shared shape differs")
            if not apath.exists():
                save(apath,det=archive)
            np.testing.assert_array_equal(read(apath)["det"],archive)
            path = dest/f"{B}_{tag}.npz"
            digest = sha256(noise.tobytes()).hexdigest()
            if not path.exists():
                raw = predict_counts(ctx,model,mask,cp,c,ids.ravel(),np.repeat(noise,ids.shape[1],axis=0),p,64)
                save(path,det=(raw[:,genes]>0).reshape(expected_shape),noise_sha=digest,config=token)
            item = read(path)
            req(item["noise_sha"].item()==digest and item["config"].item()==token,"Shared noise or protocol differs")
            req(item["det"].shape==expected_shape and item["det"].dtype==bool,"Invalid candidate shared detections")
            audit.append(dict(cluster=label,split_seed=seed,side=side,entries=item["det"].size,noise_sha=digest))
            print(f"Shared generation {len(audit)}/{total} ({len(audit)/total:.0%}) {label} {tag}",flush=True)
    req(len(audit)==total,"Shared noise evaluation is incomplete")
    spatial.atomic_csv(pd.DataFrame(audit),args.out/"shared_noise_audit.csv")
    return prior.shared_endpoints(ctx,args,pairs,tables,{A:None,B:None},args.out)


def probability_comparison(ctx, pairs, tables, p, detail, out):
    # The held-out cells and weighting come from the same split halves as ordinary_endpoints.
    frames = []
    for (split,c),(index,blocks) in tables.items():
        if split!="val":
            continue
        panel = pairs[pairs.cluster==ctx.labels[c]].reset_index(drop=True)
        cols = ctx.genes.get_indexer(panel.gene)
        true = ctx.val_raw[:,cols]>0
        probability = p[:,cols]
        by_half = []
        for _,seed,side,discovery,held in region.partitions(blocks,index):
            observed = region.rates(true,discovery)
            valid = observed.max(0)>observed.min(0)
            head = region.rates(probability,held)
            high,low = region.high_low(observed,max(1,len(blocks)//4))
            rh,rl = region.endpoint(head,high,low)
            actual_high,actual_low = region.endpoint(region.rates(true,held),high,low)
            by_half.append(panel.loc[valid,["cluster","gene","historical_cohort"]].assign(
                split_seed=seed,side=side,head_high_pp=100*rh[valid],head_low_pp=100*rl[valid],
                real_high_pp=100*actual_high[valid],real_low_pp=100*actual_low[valid]))
        frames.extend(by_half)
    halves = pd.concat(frames,ignore_index=True)
    keys = ["cluster","gene","historical_cohort"]
    head = halves.groupby(keys,as_index=False)[["head_high_pp","head_low_pp","real_high_pp","real_low_pp"]].mean()
    generated = detail[detail.method.isin((A,B))].pivot(index=keys+["seed"],columns="method",
                         values=["high_pp","low_pp","real_high_pp","real_low_pp"])
    result = head.merge(generated[("high_pp",A)].rename("A_high_pp").reset_index(),on=keys,validate="1:m")
    result = result.set_index(keys+["seed"])
    for name,col in (("A_low_pp",("low_pp",A)),("B_high_pp",("high_pp",B)),("B_low_pp",("low_pp",B))):
        result[name] = generated[col]
    for item in ("real_high_pp","real_low_pp"):
        for method in (A,B):
            np.testing.assert_allclose(generated[(item,method)].reindex(result.index),result[item],atol=1e-10,rtol=0)
    for group in ("high","low"):
        result[f"head_bias_{group}_pp"] = result[f"head_{group}_pp"]-result[f"real_{group}_pp"]
        result[f"B_minus_head_{group}_pp"] = result[f"B_{group}_pp"]-result[f"head_{group}_pp"]
    columns = result.columns
    result = result.reset_index()
    spatial.atomic_csv(halves,out/"probability_vs_detection_by_half.csv.gz")
    spatial.atomic_csv(result,out/"probability_vs_detection_by_gene_seed.csv.gz")
    by_seed = result.groupby(["historical_cohort","seed","cluster"])[list(columns)].mean()
    by_seed = by_seed.groupby(level=[0,1]).mean()
    spatial.atomic_csv(by_seed.reset_index(),out/"probability_vs_detection_by_seed.csv")
    return by_seed.groupby(level=0).mean()


def endpoint_intervals(ctx, pairs, tables, generated, out):
    # Reuse the previous paired multiplier bootstrap with the historical three slots.
    names = {rescue.A:A,rescue.B:REFERENCE,rescue.C:B}
    original = rescue.high_intervals(ctx,pairs,tables,{key:generated[value] for key,value in names.items()},out)
    intervals = original.replace({"candidate":names,"reference":names})
    spatial.atomic_csv(intervals,out/"high_region_block_intervals.csv")
    return intervals


def quality(ctx, generated, metrics, out):
    checks = rescue.quality_checks(ctx,{rescue.A:generated[A],rescue.B:generated[REFERENCE],rescue.C:generated[B]},
                        metrics.assign(method=metrics.method.replace({REFERENCE:rescue.B,B:rescue.C})),out)
    names = {rescue.B:REFERENCE,rescue.C:B}
    for name in ("count_quality_by_draw.csv","count_quality_gates.csv"):
        path = out/name
        spatial.atomic_csv(pd.read_csv(path).replace({"method":names}),path)
    rows = []
    for c,idx in enumerate(ctx.val_groups):
        if not len(idx):
            continue
        for g,gene in enumerate(ctx.genes):
            real = ctx.val_raw[idx,g]
            real = real[real>0]
            for method,draws in generated.items():
                for seed,raw in draws.items():
                    x = raw[idx,g]
                    x = x[x>0]
                    rows.append(dict(cluster=ctx.labels[c],gene=gene,method=method,seed=seed,
                                     n_real=len(real),n_generated=len(x),
                                     mean_positive=float(x.mean()) if len(x) else None,
                                     w1_positive=wasserstein_distance(real,x) if len(real) and len(x) else None))
    spatial.atomic_csv(pd.DataFrame(rows),out/"positive_counts_by_gene.csv.gz")
    return bool(checks[rescue.C])


def hotspot(scores, archived, out, n_pairs=91, correct_A=76):
    rows = scores.query("historical_cohort=='historical_reversed'")
    gaps = rows.pivot(index=["cluster","gene"],columns="method",values="gap_pp")
    ranks = rows.pivot(index=["cluster","gene"],columns="method",values="rank_rho")
    req(len(gaps)==n_pairs and gaps[[A,B]].notna().all().all(),"Incomplete hotspot directions")
    old = pd.read_csv(archived).query("method==@A").set_index(["cluster","gene"])
    np.testing.assert_allclose(gaps[A],old.loc[gaps.index,"gap_pp"],atol=1e-9,rtol=0)
    np.testing.assert_allclose(ranks[A],old.loc[gaps.index,"rank_rho"],atol=1e-9,rtol=0,equal_nan=True)
    sign = gaps>0
    req(sign[A].sum()==correct_A,"Unexpected A_position direction count")
    panel = ranks[A].notna()
    coverage_ok = bool(ranks.loc[panel,B].notna().all())
    paired = ranks.loc[panel,[A,B]].dropna()
    delta = float((paired[B]-paired[A]).groupby(level="cluster").mean().mean())
    wrong_to_right = (~sign[A]) & sign[B]
    right_to_wrong = sign[A] & (~sign[B])
    frame = pd.concat([gaps.add_suffix("_gap_pp"),ranks.add_suffix("_rank")],axis=1)
    frame = frame.assign(wrong_to_right=wrong_to_right,right_to_wrong=right_to_wrong)
    spatial.atomic_csv(frame.reset_index(),out/"direction_91_by_gene.csv")
    return dict(passed=bool(sign[B].sum()>=correct_A and coverage_ok and delta>=-.02),
                correct_A=int(sign[A].sum()),correct_B=int(sign[B].sum()),rank_coverage_preserved=coverage_ok,
                rank_change=delta if np.isfinite(delta) else None,paired_ranks=len(paired),
                wrong_to_right=int(wrong_to_right.sum()),right_to_wrong=int(right_to_wrong.sum()))


def evaluate(ctx,args,pairs,tables,generated,head_p,shared_table):
    out = args.out
    contrasts = ((B,A),(B,REFERENCE))
    metrics,ci = reading.score_spatial(ctx,generated,out,prior.STEPS,contrasts)
    detail,ep = prior.ordinary_endpoints(ctx,pairs,tables,generated,out)
    spatial.atomic_csv(ep.reset_index(),out/"ordinary_cohorts_summary.csv")
    spatial.atomic_csv(shared_table,out/"shared_noise_by_gene.csv.gz")
    support = "persistent_under"
    fields = ["high_bias_pp","high_mae_pp","low_mae_pp","gap_mae_pp"]
    history = pd.read_csv(args.position/"ordinary_cohorts_summary.csv").set_index(["method","historical_cohort"])
    np.testing.assert_allclose(ep.loc[(A,support),fields],history.loc[(A,support),fields],atol=1e-8,rtol=0)
    np.testing.assert_allclose(ep.loc[(A,support),"high_bias_pp"],PARENT_HIGH_BIAS,atol=1e-8,rtol=0)
    archived_main = pd.read_csv(args.position/f"step_{prior.STEPS}_spatial_by_draw.csv")
    archived_main = archived_main.query("method==@A and metric=='detection_pp'").set_index("seed")
    current_main = metrics.query("method==@A and metric=='detection_pp'").set_index("seed")
    np.testing.assert_allclose(current_main.centered_mae,archived_main.loc[current_main.index].centered_mae,
                               atol=1e-8,rtol=0)
    prob = probability_comparison(ctx,pairs,tables,head_p,detail,out)
    intervals = endpoint_intervals(ctx,pairs,tables,generated,out)
    mean = intervals[intervals.seed=="mean"].set_index(["candidate","reference","metric"])
    for m,r in contrasts:
        for field in fields:
            np.testing.assert_allclose(mean.loc[(m,r,field),"delta"],
                ep.loc[(m,support),field]-ep.loc[(r,support),field],atol=1e-8,rtol=0)
    high = mean.loc[(B,A,"high_bias_pp")]
    seeds = intervals.query("seed!='mean' and candidate==@B and reference==@A and metric=='high_bias_pp'")
    improved_seeds = int((seeds.delta>0).sum())
    ordinary = detail.query("historical_cohort==@support")
    pivot = ordinary.pivot(index=["cluster","gene","seed"],columns="method",values=fields)
    req(len(pivot)==prior.PAIRS[support]*len(DRAWS) and pivot.notna().all().all(),"Incomplete 539-combination evaluation")
    pivot.columns = [f"{method}_{field}" for field,method in pivot.columns]
    gain = pivot.groupby(level=["cluster","gene"]).mean()
    gain["absolute_bias_gain"] = gain[f"{A}_high_bias_pp"].abs()-gain[f"{B}_high_bias_pp"].abs()
    spatial.atomic_csv(gain.reset_index(),out/"high_539_by_pair.csv")
    hot = hotspot(shared_table,args.position/"direction_91_by_gene.csv",out,
                  n_pairs=prior.PAIRS["historical_reversed"],correct_A=PARENT_DIRECTIONS)
    count_ok = quality(ctx,generated,metrics,out)
    errors = ep.xs(support,level="historical_cohort")
    recovery = float(abs(errors.loc[A,"high_bias_pp"])-abs(errors.loc[B,"high_bias_pp"]))
    spatial_ci = ci.set_index(["candidate","reference"])
    checks = dict(high_recovery=bool(recovery>=2. and high.low95>0 and improved_seeds>=2),
                  high_mae_lower=bool(mean.loc[(B,A,"high_mae_pp"),"delta"]<0),
                  low_mae_protected=bool(mean.loc[(B,A,"low_mae_pp"),"delta"]<=.15),
                  gap_mae_lower=bool(mean.loc[(B,A,"gap_mae_pp"),"delta"]<0),
                  hotspot_protected=hot["passed"],
                  main_spatial_protected=bool(spatial_ci.loc[(B,A),"gain_pp"]>=-.05),
                  count_quality_pass=count_ok)
    return dict(checks=checks,candidate_for_confirmation=all(checks.values()),
                high_region_recovery_pp=recovery,half_gap_recovered=bool(recovery>=3.72),
                high_gain_ci95_pp=[float(high.low95),float(high.high95)],improving_seeds=improved_seeds,
                improved_pairs=int((gain.absolute_bias_gain>1e-10).sum()),
                worsened_pairs=int((gain.absolute_bias_gain< -1e-10).sum()),
                tied_pairs=int((gain.absolute_bias_gain.abs()<=1e-10).sum()),
                high_and_low_pp={m:errors.loc[m,["high_pp","low_pp","high_bias_pp","low_bias_pp",
                                                "high_mae_pp","low_mae_pp","gap_mae_pp"]].to_dict() for m in generated},
                hotspot=hot,head_vs_detection_539=prob.loc[support].to_dict(),
                main_gain_vs_A_position_pp=float(spatial_ci.loc[(B,A),"gain_pp"]),
                main_gain_vs_A_continue_pp=float(spatial_ci.loc[(B,REFERENCE),"gain_pp"]))



def preflight_baseline(ctx, args, pairs, tables, generated):
    audit = args.out/"baseline_audit"
    audit.mkdir(exist_ok=True)
    _, summary = prior.ordinary_endpoints(ctx,pairs,tables,{A:generated[A]},audit)
    high = float(summary.loc[(A,"persistent_under"),"high_bias_pp"])
    np.testing.assert_allclose(high,PARENT_HIGH_BIAS,atol=1e-8,rtol=0)
    for (split,c) in tables:
        if split!="val":
            continue
        label = ctx.labels[c]
        for seed in region.SPLIT_SEEDS[:3]:
            for side in (0,1):
                name = f"{A}_{seed}_{side}.npz"
                archive = read(args.position/"shared"/label/name)["det"]
                save(audit/"shared"/label/name,det=archive)
    source = prior.shared_endpoints(ctx,args,pairs,tables,{A:None},audit)
    directions = source.query("historical_cohort=='historical_reversed'")
    correct = int((directions.gap_pp>0).sum())
    req(len(directions)==prior.PAIRS["historical_reversed"] and correct==PARENT_DIRECTIONS,
        "Archived A_position hotspot direction count differs")
    historical = pd.read_csv(args.position/"direction_91_by_gene.csv").query("method==@A")
    verified = directions.merge(historical,on=["cluster","gene"],validate="1:1")
    req(len(verified)==len(directions),"Archived hotspot genes differ")
    for key in ("gap_pp","rank_rho"):
        np.testing.assert_allclose(verified[key+"_x"],verified[key+"_y"],atol=1e-9,rtol=0,equal_nan=True)
    return dict(high_bias_pp=high,hotspot_directions=correct)


def registered_inputs(ctx, args, cfg, start, tables):
    digest = spatial.reference_hash
    origin = spatial.json_at(args.position/"protocol.json")
    status = spatial.json_at(args.position/"results_complete.json")
    req(status["config"]==rescue.HIST==digest(args.position/"protocol.json") and status["cap"]==.5
        and status["draws"]==list(DRAWS) and
        status["paired_baseline_mismatches"]==status["shared_baseline_mismatches"]==0,
        "Expected the completed formal A_position run")
    for key in ("source","shared_sources","first_training_rng_index","dependencies"):
        req(cfg[key]==origin["input"][key],f"A_position dependency mismatch: {key}")
    control_manifest = args.control/"protocol.json"
    control_done = spatial.json_at(args.control/"results_complete.json")
    control_path = args.control/REFERENCE/f"step_{prior.STEPS}.pth"
    req(control_done["total_steps"]==15000 and control_done["config"]==digest(control_manifest)==origin["control"]
        and origin["checkpoint"]==digest(control_path),"A_continue checkpoint differs from the archived parent")
    control = torch.load(control_path,map_location="cpu",weights_only=True)
    lengths = (ctx.start["step"],start["step"],control["step"])
    req(lengths==(5000,5000,5000) and ctx.fit["reverse_steps"]==200,"Expected three 5,000-step phases and 200 DDIM steps")
    req(cfg["first_training_rng_index"]==ctx.fit["steps"]+sum(lengths[:2]),"Training seed index differs")
    req(set(ctx.train_layout.obs.index).isdisjoint(ctx.val.obs.index) and
        set(ctx.train_layout.obs.split_group).isdisjoint(ctx.val.obs.split_group),"Overlapping training and evaluation")
    req(args.out.resolve() not in (args.position.resolve(),args.control.resolve()),
        "Choose a separate result directory")
    files = [control_manifest,control_path,args.continuation/"A"/f"step_{lengths[1]}.pth",
             args.position/"protocol.json",args.position/"results_complete.json",
             args.position/"ordinary_cohorts_summary.csv",args.position/"direction_91_by_gene.csv",
             args.position/f"step_{prior.STEPS}_spatial_by_draw.csv"]
    for seed in DRAWS:
        files.extend((args.position/f"{A}_{seed}.h5ad",
                      args.control/REFERENCE/f"step_{prior.STEPS}"/f"{REFERENCE}_{seed}.h5ad"))
        files.extend(args.position/"paired"/f"val_{seed}_c{c}.npz" for c,rows in enumerate(ctx.val_groups) if len(rows))
    files.extend(args.position/"shared"/ctx.labels[c]/f"{A}_{seed}_{side}.npz"
                 for split,c in tables if split=="val" for seed in region.SPLIT_SEEDS[:3] for side in (0,1))
    settings = dict(phase_steps=list(lengths),shrinkage=SHRINKAGE,folds=FOLDS,
                    probability_head=dict(widths=[32,32],cluster_embedding=8,epochs=HEAD_EPOCHS,
                    batch_size=HEAD_BATCH,lr=HEAD_LR,penalty=PENALTY,min_labels=MIN_LABELS,
                    min_supported_blocks=MIN_BLOCKS,p_min=P_MIN,strengths=list(LAMBDAS)),
                    save_every=SAVE_EVERY,draws=list(DRAWS),ddim=ctx.fit["reverse_steps"],
                    validation=dict(min_high_recovery_pp=2.,half_deficit_pp=3.72,min_positive_seeds=2,
                                    max_low_mae_increase_pp=.15,max_rank_decrease=.02,
                                    max_main_mae_increase_pp=.05,min_correct_directions=PARENT_DIRECTIONS))
    token = reading.manifest(args.out,dict(historical_inputs=cfg,settings=settings,code=digest(Path(__file__)),
            imports={Path(x.__file__).name:digest(Path(x.__file__)) for x in (pos,reading,rescue)},
            sources={str(path):digest(path) for path in files}))
    return token,control,lengths


def derived_protocol(out, token):
    return reading.manifest(out/"derived",dict(parent=token,
        priors={path.name:spatial.reference_hash(path) for path in sorted((out/"priors").glob("*.npz"))},
        probabilities={path.name:spatial.reference_hash(path) for path in sorted((out/"probability").glob("*.npz"))}))


def main():
    parser = reading.parser(__doc__)
    for key in ("position","control"):
        parser.add_argument(f"--{key}",required=True,type=Path)
    args = parser.parse_args()
    reading.configure_torch()
    ctx,unused,start,pairs,tables,_,cfg = prior.load(args)
    del unused
    ctx.val_groups = [np.flatnonzero(ctx.val.cluster==c) for c in range(len(ctx.labels))]
    out = args.out
    with spatial.run_lock(out):
        token,control,lengths = registered_inputs(ctx,args,cfg,start,tables)
        marker = out/"results_complete.json"
        preflight = out/"preflight.json"
        if args.action=="run" and marker.exists():
            req(spatial.json_at(marker)["config"]==token,"Invalid completion marker")
            print(f"Already complete: {out}",flush=True)
            return
        schedule = audit_schedule(ctx,control,start,lengths,out)
        del control,start
        generated = baseline_counts(ctx,args)
        if not preflight.exists():
            checks = assert_codec(ctx)
            resume_test(ctx,out,token)
            baseline = preflight_baseline(ctx,args,pairs,tables,generated)
            spatial.write_json(preflight,dict(config=token,identity=checks,baseline=baseline,batch_match=True,
                               baseline_counts_match=True,checkpoint_steps=[2,2]))
        else:
            req(spatial.json_at(preflight)["config"]==token,"Wrong preflight run")
        print("Preflight passed | archived baseline, matched training schedule, codec identity and restart",flush=True)
        if args.action=="check":
            return
        mask,p_oof,p = fit_probabilities(ctx,out,token)
        cp = conditional_priors(ctx,mask,p_oof,out)
        (out/"derived").mkdir(exist_ok=True)
        derived = derived_protocol(out,token)
        checked = out/"conditional_preflight.json"
        if not checked.exists():
            summary = assert_codec(ctx,p_oof,cp)
            resume_test(ctx,out,derived,p_oof,mask,cp)
            spatial.write_json(checked,dict(config=derived,roundtrip=summary,checkpoint_steps=[2,2]))
        else:
            req(spatial.json_at(checked)["config"]==derived,"Invalid conditional preflight")
        print("Conditional codec and checkpoint replay passed",flush=True)
        model = train_generator(ctx,out,derived,p_oof,mask,cp,schedule)
        generate(ctx,args,model,p,mask,cp,generated,derived)
        shared_scores = shared(ctx,args,model,p,mask,cp,pairs,tables,derived)
        decision = evaluate(ctx,args,pairs,tables,generated,p,shared_scores)
        spatial.write_json(out/"decision.json",decision)
        spatial.write_json(marker,dict(config=token,derived_config=derived,draws=list(DRAWS),updates=len(schedule),
                           shared_clusters=sum(split=="val" for split,_ in tables),
                           candidate_for_confirmation=decision["candidate_for_confirmation"]))
        print(f"Results complete: {out}",flush=True)


if __name__=="__main__":
    main()
