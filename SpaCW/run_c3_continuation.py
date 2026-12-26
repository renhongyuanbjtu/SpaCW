"""Breast C3 continuation ablation on frozen training and validation splits."""
import argparse
from contextlib import closing
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from scipy.stats import wasserstein_distance
import torch
from torch.utils.checkpoint import checkpoint

import run_cw_spatial_round1 as r
from diagnose_c3_spatial import ROOT, SPLIT_SEEDS, high_low
from probe_c3_conditions import paired


SEED = 42
DRAWS = (43, 44, 45)
ARMS = ("A", "B", "C")
SECTIONS = ("all", "interior", "edge", "lower_train_support", "higher_train_support")


def inputs(args):
    ot = r.json_at(args.root/"protocol/benchmark_config.json")
    done = r.json_at(args.root/"val/results_complete.json")
    source = Path(ot["source"])
    upstream = r.json_at(source/"protocol/benchmark_config.json")
    diag = r.json_at(args.diagnosis/"results_complete.json")
    path, base, fit, meta = r.cw_baseline(args.official, None, [SEED])
    r.require(done["split"] == diag["split"] == "val" and
              done["train_seed"] == diag["training_seed"] == SEED and
              tuple(done["draws"]) == tuple(diag["draws"]) == DRAWS and
              diag["official_scores_verified"] and set(SPLIT_SEEDS) == set(diag["split_seeds"]) and
              meta["reference_sha256"] == upstream["reference_sha256"] == ot["reference_sha256"],
              "Incompatible breast reference, diagnosis, or validation run")
    labels = ot["labels"]
    r.require(labels == upstream["labels"] and upstream["max_blocks"] is None and
              diag["min_cells"] == ot["settings"]["min_cells"], "Different frozen spatial protocol")
    ref = ad.read_h5ad(path, backed="r")
    with closing(ref.file):
        train, val = [r.obs_layout(ref, labels, split, None) for split in ("train", "val")]
        genes = ref.var_names.copy()
        train_raw, val_raw = [r.read_raw(ref, layout[0]) for layout in (train,val)]
        grid = float(ref.uns["preprocessing"]["block_size_um"])
        origin = ref.obs[["x","y"]].min().to_numpy(float)
    center, length = train[2].mean(0), max(float(train[2].std(0).max()),1.)
    radius = float(np.median(cKDTree(train[2]).query(train[2], k=[7])[0]))
    tl, vl = [r.make_layout(x,len(labels),center,length,radius,origin,grid) for x in (train,val)]
    r.require(len(val_raw) == diag["validation_cells"],"Different validation layout")
    groups = [np.flatnonzero(tl.cluster == c) for c in range(len(labels))]
    buckets = [{int(b): ids[tl.block[ids] == b] for b in np.unique(tl.block[ids])} for ids in groups]
    prior_files = [base/f"priors/cluster_{i}.npz" for i in range(len(labels))]
    priors = [r.CountPrior.load(f) for f in prior_files]
    for prior, ids in zip(priors, groups):
        r.require(prior.n == len(ids) and len(prior.values) == len(genes),"CW training rows or panel differ")
        np.testing.assert_allclose(prior.root @ prior.root,
                                   .95*prior.cov+.05*np.diag(np.diag(prior.cov)),rtol=1e-7,atol=1e-8)
    table = pd.read_csv(args.root/"protocol/genes.csv",dtype={"cluster":str,"gene":str})
    mask = table.pivot(index="cluster",columns="gene",values="primary").reindex(index=labels,columns=genes)
    r.require(not mask.isna().any().any(),"Missing primary gene flags")
    diagnosis_file = args.diagnosis/"split_half_by_gene_cluster.csv"
    hist = pd.read_csv(diagnosis_file,dtype={"cluster":str,"gene":str}).query("repeatable and arm == 'C3'")
    gaps = hist.pivot(index=["cluster","gene"],columns="draw",values="detection_gap")
    real = hist.groupby(["cluster","gene"]).real_detection_gap.first()
    tags = pd.Series("historical_reversed",index=gaps.index[gaps.lt(0).all(axis=1)])
    under = gaps.index[(gaps.gt(0)&gaps.lt(real,axis=0)).all(axis=1)]
    tags = pd.concat([tags,pd.Series("persistent_under",index=under)])
    start = source/"training/seed_42/C3/checkpoint.pth"
    source_weights = base/"seed_42/CW.pth"
    model_state = torch.load(start,map_location="cpu",weights_only=True)
    r.require(model_state["step"] == upstream["steps"] and model_state["seed"] == SEED
              and model_state["arm"] == "C3" and model_state.get("optimizer"),"Need completed C3 training state")
    cfg = dict(reference=meta["reference_sha256"],source=str(source.resolve()),device=str(torch.device(args.device).type),
               inputs=r.reference_hash(args.root/"protocol/benchmark_config.json"),
               upstream=r.reference_hash(source/"protocol/benchmark_config.json"),
               code=r.reference_hash(Path(__file__)),spatial_code=r.reference_hash(Path(r.__file__)),
               start=r.reference_hash(start),diagnosis=r.reference_hash(diagnosis_file),
               cw=r.reference_hash(source_weights),priors=[r.reference_hash(f) for f in prior_files],
               steps=args.steps,save_every=args.save_every,aux_every=args.aux_every,aux_cells=args.aux_cells,
               check_pairs=args.check_pairs,paired_reps=args.paired_reps,bootstrap=args.bootstrap)
    context = SimpleNamespace(fit=fit, labels=labels, genes=genes, priors=priors, train_layout=tl, val=vl,
                              train_raw=train_raw,val_raw=val_raw, groups=groups,buckets=buckets, primary=mask.to_numpy(bool),
                              device=torch.device(args.device), start=model_state,source=source,
                              source_weights=source_weights,min_cells=diag["min_cells"],tags=tags,grid=grid,
                              gen_batch=upstream["gen_batch"],config=cfg,
                              baseline_scores=pd.read_csv(args.root/"val/regional_by_repeat.csv"))
    print(f"Train cells {len(train_raw)} | validation cells {len(val_raw)} | frozen C3 step {model_state['step']} | "
          f"diagnosis groups {tags.value_counts().to_dict()}",flush=True)
    return context


def build(context):
    original = r.source_model(context.fit,context.source_weights,len(context.genes),len(context.labels))
    model = r.build_arm(original,context,"C3",SEED)
    model.load_state_dict(context.start["model"],strict=True)
    return model


class TrainBatches:
    def __init__(self, context):
        self.context = context
        sizes = np.array([p.n if p.active.size else 0 for p in context.priors])
        self.prob = sizes/sizes.sum()
        self.buckets = [list(blocks.values()) for blocks in context.buckets]
        self.weights = [np.sqrt([len(rows) for rows in blocks]) for blocks in self.buckets]
        self.active = [torch.as_tensor(p.active,device=context.device) for p in context.priors]

    def select(self, arm, step):
        ctx = self.context
        absolute = ctx.fit["steps"]+ctx.start["step"]+step
        rng = np.random.default_rng(r.stable_seed(SEED,absolute,12))
        c = int(rng.choice(len(self.prob),p=self.prob))
        n = ctx.fit["batch_size"]
        rows = ctx.groups[c][rng.integers(len(ctx.groups[c]),size=n)]
        if arm == "B":
            sampling = np.random.default_rng(r.stable_seed(SEED,absolute,6881))
            weights = self.weights[c]
            blocks = sampling.choice(len(weights),n,p=weights/weights.sum())
            rows = np.array([sampling.choice(self.buckets[c][b]) for b in blocks])
        return rows,c,rng,absolute

    def batch(self, arm, step):
        ctx = self.context
        rows,c,rng,absolute = self.select(arm,step)
        n = len(rows)
        prior = ctx.priors[c]
        z, _ = prior.encode(ctx.train_raw[rows],rng)
        h = torch.as_tensor(prior.transform(z,"CW"),dtype=torch.float32,device=ctx.device)
        gen = r.torch_rng(ctx.device,SEED,absolute,13)
        t = torch.randint(1,1001,(n,),device=ctx.device,generator=gen).float()/1000
        noise = torch.randn(h.shape,device=ctx.device,generator=gen)
        alpha,sigma = [x[:,None] for x in r.noise_coeff(t)]
        return rows,c,self.active[c],t,alpha*h+sigma*noise,alpha*noise-sigma*h

    def loss(self, model, batch):
        rows,c,active,t,x,y = batch
        return (model(x,t,c,active,r.feature_tensors(self.context.train_layout,rows,x.device))-y).square().mean()


class RegionLoss:
    def __init__(self, context, cells):
        self.ctx, self.cells = context,cells
        self.specs = {}
        for c,(prior,blocks) in enumerate(zip(context.priors,context.buckets)):
            active = np.flatnonzero(context.primary[c,prior.active])
            genes = prior.active[active]
            eligible = {b:rows for b,rows in blocks.items() if len(rows)>=context.min_cells}
            if len(eligible)<2 or not len(genes):
                continue
            rates = {b:(context.train_raw[np.ix_(rows,genes)]>0).mean(0) for b,rows in eligible.items()}
            thresholds = ndtri([prior.cdfs[g][0] for g in genes])
            r.require(all(prior.values[g][0]==0 for g in genes) and np.isfinite(thresholds).all(),
                      "Expected zero/nonzero mark for every primary active gene")
            self.specs[c] = SimpleNamespace(
                rows=eligible,rates=rates,genes=genes,active=torch.as_tensor(prior.active,device=context.device),
                root=torch.as_tensor(prior.root[:,active],dtype=torch.float32,device=context.device),
                offset=torch.as_tensor(prior.mean[active]-thresholds,dtype=torch.float32,device=context.device))
        r.require(self.specs,"No training cluster has two eligible blocks and primary genes")

    def sample(self, seed, cluster=None):
        rng = np.random.default_rng(seed)
        c = int(rng.choice(list(self.specs))) if cluster is None else cluster
        spec = self.specs[c]
        i,j = rng.choice(list(spec.rows),2,replace=False)
        rows = np.concatenate([rng.choice(spec.rows[b],self.cells,replace=len(spec.rows[b])<self.cells) for b in (i,j)])
        noise = rng.standard_normal((self.cells,len(spec.active)),dtype=np.float32)
        noise = torch.as_tensor(np.tile(noise,(2,1)),device=self.ctx.device)
        return c,rows,noise,spec.rates[i]-spec.rates[j],int(i),int(j)

    def scores(self, model, sample, steps, differentiable=False):
        c,rows,state,_,_,_ = sample
        spec = self.specs[c]
        features = r.feature_tensors(self.ctx.train_layout,rows,state.device)
        if not differentiable:
            return r.ddim(model,state,c,spec.active,steps,features) @ spec.root+spec.offset
        grid = torch.linspace(1,0,steps+1,device=state.device)
        alpha,sigma = r.noise_coeff(grid)
        for i in range(steps):
            time = grid[i].expand(len(state))
            velocity = checkpoint(model,state,time,c,spec.active,features,use_reentrant=False,preserve_rng_state=False)
            clean = alpha[i]*state-sigma[i]*velocity
            eps = sigma[i]*state+alpha[i]*velocity
            state = alpha[i+1]*clean+sigma[i+1]*eps
        return state @ spec.root+spec.offset

    def contrast(self, values):
        return values[:self.cells].mean(0)-values[self.cells:].mean(0)

    def loss(self, model, sample, settings):
        value = self.scores(model,sample,settings["steps"],differentiable=True)
        prediction = self.contrast((value/settings["tau"]).sigmoid())
        target = prediction.new_tensor(sample[3])
        return torch.nn.functional.huber_loss(prediction,target,delta=.1)


def preflight(ctx,args,folder):
    model = build(ctx).eval()
    regions = RegionLoss(ctx,args.aux_cells)
    clusters = np.random.default_rng(815).permutation(list(regions.specs))
    samples = [regions.sample(11001+i,int(clusters[i%len(clusters)])) for i in range(args.check_pairs)]
    detail = []
    candidate_steps = sorted({min(s,ctx.fit["reverse_steps"]) for s in (8,16,32)})
    with torch.inference_mode():
        for i,sample in enumerate(samples):
            c,rows,noise,_,b1,b2 = sample
            spec = regions.specs[c]
            prior = ctx.priors[c]
            features = r.feature_tensors(ctx.train_layout,rows,noise.device)
            full = r.ddim(model,noise,c,spec.active,ctx.fit["reverse_steps"],features)
            raw = prior.decode(prior.restore(full.cpu().double().numpy(),"CW"))[:,spec.genes]
            exact = regions.contrast(torch.from_numpy((raw>0).astype(float))).numpy()
            for steps in candidate_steps:
                z = regions.scores(model,sample,steps)
                for tau in (.2,.1,.35):
                    proxy = regions.contrast((z/tau).sigmoid()).cpu().numpy()
                    detail.append(pd.DataFrame(dict(pair=i,cluster=ctx.labels[c],first=b1,second=b2,steps=steps,tau=tau,
                                                    gene=ctx.genes[spec.genes],exact=exact,proxy=proxy)))
            print(f"Proxy training pair {i+1}/{len(samples)}",flush=True)
    detail = pd.concat(detail,ignore_index=True)
    r.atomic_csv(detail,folder/"proxy_detail.csv")
    checks = []
    for (steps,tau),rows in detail.groupby(["steps","tau"]):
        real, pred = rows.exact.to_numpy(),rows.proxy.to_numpy()
        strong = np.abs(real)>=.05
        rho = float(spearmanr(real,pred).statistic) if np.ptp(real)>0 and np.ptp(pred)>0 else np.nan
        ratio = np.abs(pred).mean()/max(np.abs(real).mean(),1e-12)
        agree = (np.sign(real[strong])==np.sign(pred[strong])).mean() if strong.any() else np.nan
        mae = np.abs(real-pred).mean()
        checks.append(dict(steps=int(steps),tau=float(tau),rho=rho,amplitude_ratio=ratio,strong_pairs=int(strong.sum()),
                           direction=agree,mae=mae,passed=bool(rho>=.65 and agree>=.75 and .6<=ratio<=1.4 and mae<=.08)))
    checks = pd.DataFrame(checks).sort_values(["steps","mae"])
    r.atomic_csv(checks,folder/"proxy_candidates.csv")
    passed = checks[checks.passed]
    r.require(len(passed)>0,"No proxy passed. Review proxy_candidates.csv before training C.")
    settings = dict(steps=int(passed.iloc[0].steps),tau=float(passed.iloc[0].tau))
    params = [*model.pos.parameters(),*model.env.parameters()]
    batches = TrainBatches(ctx)
    gradients = []
    model.train()
    for i, sample in enumerate(samples[:min(8,len(samples))]):
        main = batches.loss(model,batches.batch("A",i))
        aux = regions.loss(model,sample,settings)
        norms = [float(torch.linalg.vector_norm(torch.stack([
            g.norm() for g in torch.autograd.grad(loss,params)]))) for loss in (main,aux)]
        gradients.append(dict(pair=i,velocity_norm=norms[0],region_norm=norms[1]))
    g = pd.DataFrame(gradients)
    r.atomic_csv(g,folder/"gradient_calibration.csv")
    r.require(np.isfinite(g.to_numpy()).all() and g.region_norm.median()>0 and g.velocity_norm.median()>0,
              "Degenerate spatial gradient. Review gradient_calibration.csv before training C.")
    settings["weight"] = float(.2*g.velocity_norm.median()/g.region_norm.median())
    settings["preflight_gpu_wall_seconds"] = perf_counter()-args.started
    r.write_json(folder/"proxy_passed.json",settings)
    print(settings,flush=True)


def exposure_table(ctx, exposure):
    return [dict(cluster=ctx.labels[c],block=ctx.train_layout.block_names[b],
                 cells=len(rows),sampled=int(exposure[rows].sum()),unique_sampled=int((exposure[rows]>0).sum()))
            for c,blocks in enumerate(ctx.buckets) for b,rows in blocks.items()]


def audit_sampling(ctx,args,folder):
    batches = TrainBatches(ctx)
    work = [("original", "A", -ctx.start["step"],0),("A","A",0,args.steps),("B","B",0,args.steps)]
    results = []
    for label,arm,first,last in work:
        exposure = np.zeros(len(ctx.train_raw),dtype=np.int64)
        for i in range(first,last):
            rows,_,_,_ = batches.select(arm,i)
            np.add.at(exposure,rows,1)
        results.extend(dict(schedule=label,**row) for row in exposure_table(ctx,exposure))
    r.atomic_csv(pd.DataFrame(results),folder/"sampling_audit.csv")


def train(ctx,args,arm,folder):
    settings = r.json_at(args.out/"preflight/proxy_passed.json") if arm=="C" else None
    model = build(ctx).train()
    opt = torch.optim.AdamW(model.parameters(),lr=ctx.fit["lr"])
    opt.load_state_dict(ctx.start["optimizer"])
    latest = folder/"latest.pth"
    step, trace, seconds = 0, [], 0.
    exposure = np.zeros(len(ctx.train_raw),dtype=np.int64)
    if latest.exists():
        state = torch.load(latest,map_location="cpu",weights_only=True)
        model.load_state_dict(state["model"],strict=True)
        opt.load_state_dict(state["optimizer"])
        step,trace,seconds = state["step"],state["trace"],state["seconds"]
        exposure = state["exposure"].numpy()
    else:
        r.atomic_save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=0),folder/"step_0.pth")
    batches = TrainBatches(ctx)
    regions = RegionLoss(ctx,args.aux_cells) if settings else None
    middle = args.steps//2
    started = perf_counter()
    limit = args.stop_after if args.stop_after is not None else args.steps
    for i in range(step,limit):
        batch = batches.batch(arm,i)
        rows,c = batch[:2]
        np.add.at(exposure,rows,1)
        velocity = batches.loss(model,batch)
        aux = None
        if regions and (i+1)%args.aux_every == 0:
            sample = regions.sample(r.stable_seed(SEED,ctx.start["step"]+i,6543))
            aux = regions.loss(model,sample,settings)
        loss = velocity if aux is None else velocity+settings["weight"]*aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        trace.append(dict(step=i+1,cluster=ctx.labels[c],velocity=float(velocity.detach()),
                          region=float(aux.detach()) if aux is not None else None,
                          total=float(loss.detach()),grad=float(norm)))
        if (i+1)%args.save_every==0 or i+1 in (middle,args.steps,limit):
            state = dict(step=i+1,model=model.state_dict(),optimizer=opt.state_dict(),trace=trace,
                         exposure=torch.from_numpy(exposure),seconds=seconds+perf_counter()-started)
            if i+1 in (middle,args.steps):
                r.atomic_save(state,folder/f"step_{i+1}.pth")
            r.atomic_save(state,latest)
            print(f"{arm} {i+1}/{args.steps} velocity={trace[-1]['velocity']:.5f}",flush=True)
    r.atomic_csv(pd.DataFrame(trace),folder/"loss.csv")
    r.atomic_csv(pd.DataFrame(exposure_table(ctx,exposure)),folder/"training_exposure.csv")
    final = torch.load(latest,map_location="cpu",weights_only=True)
    r.write_json(folder/"training_time.json",dict(update_wall_seconds=final["seconds"],updates=args.steps))
    return final["step"]


def strata(ctx):
    val = ctx.val
    support = np.zeros(len(val.xy),dtype=int)
    low = np.zeros(len(val.xy),dtype=bool)
    for c,rows in enumerate(ctx.groups):
        ids = np.flatnonzero(val.cluster==c)
        tree = cKDTree(ctx.train_layout.xy[rows])
        support[ids] = tree.query_ball_point(val.xy[ids],ctx.grid,return_length=True)
        if len(ids):
            # Keep tied support counts in the same stratum.
            low[ids] = support[ids] <= np.median(support[ids])
    return dict(zip(SECTIONS,[np.ones(len(val.xy),bool),val.interior,~val.interior,low,~low])),support


def spatial_scores(ctx,raw,masks):
    records = []
    for part,mask in masks.items():
        real,real_mean,n,valid = r.group_levels(ctx.val,ctx.val_raw,len(ctx.labels),ctx.min_cells,mask)
        pred,pred_mean,_,_ = r.group_levels(ctx.val,raw,len(ctx.labels),ctx.min_cells,mask)
        for unit,a,b in (("detection",real,pred),("mean_raw_counts",real_mean,pred_mean)):
            contrast = r.spatial_region_error(a,b,n,valid,ctx.primary)[1][0]
            records.append(dict(stratum=part,unit=unit,contrast_macro=contrast,
                                cells=int(mask.sum()),eligible_blocks=int((valid&ctx.primary.any(1)).any(1).sum()),
                                eligible_clusters=int((valid.any(0)&ctx.primary.any(1)).sum())))
    return records


def quality(ctx,raw):
    rows = []
    tri = np.triu_indices(len(ctx.genes),1)
    for c,label in enumerate(ctx.labels):
        keep = ctx.val.cluster==c
        if keep.sum()<2:
            continue
        a,b = ctx.val_raw[keep],raw[keep]
        stats,_,_ = r.pair_metrics(r.pearson_matrix(a)[tri],r.pearson_matrix(b)[tri])
        rows.append(dict(cluster=label,correlation_mae=stats["mae"],correlation_coverage=stats["coverage"],
                         zero_fraction_mae=np.abs((a==0).mean(0)-(b==0).mean(0)).mean(),
                         total_count_w1=wasserstein_distance(a.sum(1),b.sum(1))))
    return rows


def draw_file(ctx,folder,arm,step,draw):
    if arm=="C3_0":
        return ctx.source/"val/seed_42"/f"C3_{draw}.h5ad", "C3"
    return folder/f"step_{step}"/f"C3_{draw}.h5ad", "C3"


def diagnostics(ctx,args,model,folder,arm,step,raws):
    chunks = []
    clusters = sorted(label for label, flags in zip(ctx.labels,ctx.primary) if flags.any())
    for index,cluster in enumerate(clusters):
        c = ctx.labels.index(cluster)
        wanted = ctx.tags[ctx.tags.index.get_level_values(0)==cluster]
        if wanted.empty:
            continue
        genes = wanted.index.get_level_values(1).to_numpy()
        cols = ctx.genes.get_indexer(genes)
        blocks = ctx.val.obs.split_group.to_numpy()
        ids = np.flatnonzero(ctx.val.cluster==c)
        groups = [ids[blocks[ids]==b] for b in sorted(set(blocks[ids]))]
        groups = [g for g in groups if len(g)>=ctx.min_cells]
        if len(groups)<4:
            continue
        reverse = wanted.to_numpy()=="historical_reversed"
        n_top = max(1,len(groups)//4)
        for split_index,seed in enumerate(SPLIT_SEEDS):
            rng = np.random.default_rng([seed,index])
            g = [rng.permutation(rows) for rows in groups]
            halves = [[row[:len(row)//2] for row in g],[row[len(row)//2:] for row in g]]
            for side in (0,1):
                discover = np.array([(ctx.val_raw[np.ix_(row,cols)]>0).mean(0) for row in halves[side]])
                hi,lo = high_low(discover,n_top)
                valid = discover.max(0)>discover.min(0)
                held = halves[1-side]
                def gap(array,high,low):
                    return (np.take_along_axis(array,high,axis=0).mean(0)
                            -np.take_along_axis(array,low,axis=0).mean(0))
                def levels(raw):
                    return np.array([(raw[np.ix_(row,cols)]>0).mean(0) for row in held])
                actual = gap(levels(ctx.val_raw),hi,lo)
                def add(method,draw,sim,mask):
                    chunks.append(pd.DataFrame(dict(arm=arm,step=step,method=method,draw=draw,cluster=cluster,gene=genes[mask],
                                                    cohort=wanted.to_numpy()[mask],split_seed=seed,side=side,
                                                    real_gap=actual[mask],pred_gap=sim[mask])))
                for draw,raw in zip(DRAWS,raws):
                    add("generated",draw,gap(levels(raw),hi,lo),valid)
                if split_index<3 and (valid&reverse).any():
                    mc = paired(model,ctx.priors[c],c,ctx.val,held,cols[reverse],ctx.fit,ctx.device,
                                args.paired_reps,r.stable_seed(991,c,split_index,side))
                    sim = np.full(len(cols),np.nan)
                    sim[reverse] = gap(mc.mean(0),hi[:,reverse],lo[:,reverse])
                    add("paired_noise",args.paired_reps,sim,valid&reverse)
    columns = ["arm","step","method","draw","cluster","gene","cohort","split_seed","side","real_gap","pred_gap"]
    records = pd.concat(chunks,ignore_index=True) if chunks else pd.DataFrame(columns=columns)
    r.atomic_csv(records,folder/"historical_detail.csv.gz")


def evaluate(ctx,args,arm,folder):
    model = build(ctx).eval()
    masks,support = strata(ctx)
    r.atomic_csv(pd.DataFrame(dict(cell=ctx.val.obs.index,same_cluster_train_cells=support,
                                  lower_train_support=masks["lower_train_support"],
                                  cluster=ctx.val.obs.cell_type,block=ctx.val.obs.split_group)),
                 folder/"validation_support.csv")
    steps = (0,) if arm=="C3_0" else (args.steps//2,args.steps)
    for step in steps:
        target = folder/f"step_{step}"
        target.mkdir(exist_ok=True)
        if (target/"results_complete.json").exists():
            continue
        if step:
            state = torch.load(folder/f"step_{step}.pth",map_location="cpu",weights_only=True)
            model.load_state_dict(state["model"],strict=True)
            del state
        metrics,qualities,raws = [],[],[]
        for draw in DRAWS:
            path,tag = draw_file(ctx,folder,arm,step,draw)
            if arm=="C3_0":
                raw = r.generated_file(path,ctx.val,ctx.genes,SEED,"val",draw,tag)
            else:
                raw = r.generate_c(ctx,model,ctx.val,SEED,"val",draw,tag,target)
            raws.append(raw)
            spatial = spatial_scores(ctx,raw,masks)
            if arm=="C3_0":
                old = ctx.baseline_scores.query(
                    "arm=='C3' and draw==@draw and train_seed==42 and genes=='primary' and subset=='all'")
                actual = pd.DataFrame(spatial).query("stratum=='all'").set_index("unit").contrast_macro
                np.testing.assert_allclose(actual,old.set_index("unit").contrast_macro.reindex(actual.index),atol=1e-10,rtol=0)
            metrics.extend(dict(arm=arm,step=step,draw=draw,**row) for row in spatial)
            qualities.extend(dict(arm=arm,step=step,draw=draw,**row) for row in quality(ctx,raw))
            print(f"{arm} step {step} validation draw {draw} scored",flush=True)
        r.atomic_csv(pd.DataFrame(metrics),target/"regional_scores.csv")
        r.atomic_csv(pd.DataFrame(qualities),target/"count_quality.csv")
        if step in (0,args.steps):
            diagnostics(ctx,args,model,target,arm,step,raws)
        r.write_json(target/"results_complete.json",dict(arm=arm,step=step,draws=list(DRAWS)))
    r.write_json(folder/"results_complete.json",dict(arm=arm,steps=list(steps)))


def compare(ctx,args):
    folders = [args.out/"C3_0"/"step_0"]+[args.out/arm/f"step_{step}" for arm in ARMS
                                         for step in (args.steps//2,args.steps)]
    r.require(all((x/"results_complete.json").exists() for x in folders),"Complete C3_0, A, B and C before comparison")
    for file in ("regional_scores.csv","count_quality.csv"):
        r.atomic_csv(pd.concat([pd.read_csv(x/file) for x in folders],ignore_index=True),args.out/file)
    hist = pd.concat([pd.read_csv(x/"historical_detail.csv.gz") for x in folders
                      if (x/"historical_detail.csv.gz").exists()],ignore_index=True)
    if len(hist):
        hist["abs_error_pp"] = 100*(hist.pred_gap-hist.real_gap).abs()
        hist["correct_direction"] = hist.pred_gap>0
        keys = ["arm","step","method","draw","cohort"]
        fields = ["real_gap","pred_gap","abs_error_pp","correct_direction"]
        per_gene = hist.groupby(keys+["cluster","gene"])[fields].mean()
        summary = per_gene.groupby(level=keys+["cluster"]).mean().groupby(level=keys).mean()
        coverage = per_gene.reset_index().groupby(keys).agg(pairs=("gene","size"),clusters=("cluster","nunique"))
        r.atomic_csv(summary.join(coverage).reset_index(),args.out/"historical_summary.csv")
    # Pair whole validation blocks and recompute centering inside every bootstrap replicate.
    rgen = np.random.default_rng(9187)
    records = []
    masks,_ = strata(ctx)
    for stratum,mask in masks.items():
        real,real_count,n,valid = r.group_levels(ctx.val,ctx.val_raw,len(ctx.labels),ctx.min_cells,mask)
        eligible = np.flatnonzero((valid&ctx.primary.any(1)).any(1))
        if len(eligible)<2:
            continue
        weights = [np.ones(len(n))]+[np.bincount(rgen.choice(eligible,len(eligible),replace=True),minlength=len(n))
                                     for _ in range(args.bootstrap)]
        scores = {}
        for arm in (*ARMS,"C3_0"):
            step = 0 if arm=="C3_0" else args.steps
            draws = []
            for d in DRAWS:
                path,tag = draw_file(ctx,args.out/arm,arm,step,d)
                raw = r.generated_file(path,ctx.val,ctx.genes,SEED,"val",d,tag)
                pred,count,_,_ = r.group_levels(ctx.val,raw,len(ctx.labels),ctx.min_cells,mask)
                draws.append([[r.spatial_region_error(a,b,n,valid,ctx.primary,w)[1][0] for w in weights]
                              for a,b in ((real,pred),(real_count,count))])
            scores[arm] = np.mean(draws,axis=0)
        for arm,ref in (("A","C3_0"),("B","A"),("C","A")):
            for u,kind in enumerate(("detection","mean_raw_counts")):
                delta = scores[arm][u]-scores[ref][u]
                present = delta[1:][np.isfinite(delta[1:])]
                lo,hi = np.quantile(present,[.025,.975]) if len(present) else (np.nan,np.nan)
                records.append(dict(arm=arm,reference=ref,stratum=stratum,unit=kind,delta=delta[0],
                                    low95=lo,high95=hi,valid_replicates=len(present),blocks=len(eligible)))
    r.atomic_csv(pd.DataFrame(records),args.out/"paired_block_bootstrap.csv")
    r.write_json(args.out/"results_complete.json",dict(arms=["C3_0",*ARMS],updates=args.steps,seed=SEED,draws=list(DRAWS)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("check","preflight","A","B","C","C3_0","compare"))
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--diagnosis",type=Path,required=True)
    parser.add_argument("--official",type=Path,default=r.SERVER/"comparison_test_correlations_v1")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--stop-after",type=int,help="Pause at this update and save a resumable checkpoint")
    for name,default in dict(steps=5000,save_every=100,aux_every=10,aux_cells=32,check_pairs=24,
                             paired_reps=64,bootstrap=500).items():
        parser.add_argument("--"+name.replace("_","-"),type=int,default=default)
    args = parser.parse_args()
    args.started = perf_counter()
    r.require(args.steps>=2 and args.steps%2==0 and min(args.save_every,args.aux_every,args.aux_cells,
              args.check_pairs,args.paired_reps,args.bootstrap)>0 and args.aux_every<=args.steps,"Invalid budgets")
    r.require(args.stop_after is None or (args.stage in ARMS and 1<=args.stop_after<args.steps),
              "--stop-after requires a training arm and a step below the full budget")
    args.out = args.out.resolve()
    r.require(not args.out.exists() or args.out.is_dir(),"Output must be a directory")
    ctx = inputs(args)
    if args.stage=="check":
        build(ctx)
        RegionLoss(ctx,args.aux_cells)
        print("Preflight paths and model verified",flush=True)
        return
    # The launcher can submit independent jobs to different GPUs; each has its own checkpoint lock.
    manifest = args.out/"protocol/benchmark_config.json"
    if manifest.exists():
        r.require(r.json_at(manifest)==ctx.config,"Different experiment configuration. Use a separate --out.")
    else:
        with r.run_lock(args.out):
            r.freeze_config(manifest.parent,ctx.config)
    if args.stage=="compare":
        with r.run_lock(args.out/"comparison_lock"):
            compare(ctx,args)
        return
    folder = args.out/args.stage
    with r.run_lock(folder):
        if args.stage=="preflight":
            if not (folder/"proxy_passed.json").exists():
                audit_sampling(ctx,args,folder)
                preflight(ctx,args,folder)
        else:
            if args.stage in ARMS and not (folder/"results_complete.json").exists():
                if train(ctx,args,args.stage,folder)<args.steps:
                    print(f"Paused with checkpoint: {folder/'latest.pth'}",flush=True)
                    return
            evaluate(ctx,args,args.stage,folder)


if __name__=="__main__":
    main()
