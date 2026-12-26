"""Run the fixed-layout breast and colorectal comparison on existing archives."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from baseline.scCube import archive as cube_archive
from evaluation import rna_counts
from evaluation import spatial_contrast_metrics as m
from evaluation.spatial_contrast_figures import make_figures
from legacy import choose_sources

CONFIG = HERE / "config.json"
SRT_ENTRY = PROJECT / "baseline/SRTsim/spatial_contrast_srtsim.R"
STA_ENTRY = PROJECT / "baseline/STADiffuser/spatial_contrast_stadiffuser.py"
METHODS = tuple(m.SCALES)
TISSUES = ("breast","colorectal")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def meta(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish(path, text):
    tmp = path.with_name(path.name+".tmp")
    tmp.write_text(text,encoding="utf-8")
    os.replace(tmp,path)


def record(path, obj):
    publish(path,json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))


def csv(path, frame):
    tmp = path.with_name(path.name+".tmp")
    frame.to_csv(tmp,index=False,compression="gzip" if path.suffix==".gz" else None)
    os.replace(tmp,path)


def save(path, **arrays):
    tmp = path.with_name(path.stem+".tmp.npz")
    np.savez(tmp,**arrays)
    os.replace(tmp,path)


def read(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def counts(x):
    x = x.toarray() if sparse.issparse(x) else np.asarray(x)
    require(np.isfinite(x).all() and (x>=0).all() and (x==np.floor(x)).all()
            and x.max(initial=0)<=np.iinfo(np.int32).max,"Expected finite nonnegative integer counts")
    return x.astype(np.int32,copy=False)


def layout(obs):
    columns = ["x","y","cell_type","split_group"]
    require(obs.index.is_unique and obs[columns].notna().all().all(),"Invalid required tissue metadata")
    frame = obs[columns].rename(columns={"split_group":"block"}).copy()
    for name in ("slice_ID","slice_id","section","sample_id"):
        if name in obs:
            require(obs[name].notna().all(),f"Missing slice ID in {name}")
            frame["section"] = obs[name].astype(str).to_numpy()
            break
    else:
        frame["section"] = "single_registered_section"
    frame.index = frame.index.astype(str)
    frame["cell_type"] = frame.cell_type.astype(str)
    frame["block"] = frame.block.astype(str)
    require(np.isfinite(frame[["x","y"]]).all().all(),"Nonfinite tissue coordinates")
    require(frame.groupby("block").section.nunique().max()==1,"Block IDs are not unique across sections")
    return frame


def archived_prediction(path, target, genes, method, draw):
    g = ad.read_h5ad(path)
    require(g.obs_names.is_unique and g.var_names.is_unique and set(g.obs_names)==set(target.index)
            and set(g.var_names)==set(genes),f"Archived cells or genes differ: {path}")
    required = dict(train_seed=42,split="val",generation_seed=draw,method=method)
    require(all(g.uns.get(k)==v for k,v in required.items())
            and str(g.uns.get("expression_scale")) in {"raw","raw_counts"},
            f"Wrong model/split/seed/scale: {path}")
    g = g[target.index,genes]
    np.testing.assert_array_equal(g.obsm["spatial"],target[["x","y"]])
    for src,dst in (("cell_type","cell_type"),("split_group","block")):
        np.testing.assert_array_equal(g.obs[src].astype(str),target[dst])
    np.testing.assert_array_equal(g.obs.reference_cell_id.astype(str),target.index)
    return counts(g.X)


def inputs(args,tissue):
    official = meta(Path(getattr(args,tissue+"_official"))/"benchmark_config.json")
    require(official["dataset"]==tissue,"Wrong registered dataset")
    src = Path(official["source_reference"])
    source_hash = digest(src)
    require(source_hash==official["reference_sha256"],f"Registered reference checksum differs: {src}")
    pins = args.settings["raw_protocol_sha256"]
    if tissue=="breast":
        baseline = args.breast_position
        control = args.breast_control
        for root, pin in ((baseline,pins["breast_position"]), (control,pins["breast_control"])):
            require(meta(root/"results_complete.json")["config"]==digest(root/"protocol.json")==pin,
                    f"Wrong archived provenance at {root}")
        require(meta(baseline/"protocol.json")["control"]==digest(control/"protocol.json"),"Wrong breast control")
        control = control/m.AC/"step_5000"
    else:
        baseline = control = args.colorectal_raw
        parent = baseline.parent
        require(meta(parent/"evaluation_complete.json")["config"] == digest(parent.parent/"protocol.json")
                == pins["colorectal_raw"], "Wrong provenance for colorectal raw draws")
    archives = {(arm,draw):root/f"{arm}_{draw}.h5ad" for arm,root in ((m.A,baseline),(m.AC,control)) for draw in m.DRAW}
    a = ad.read_h5ad(src,backed="r")
    with closing(a.file):
        require(a.var_names.is_unique and a.obs_names.is_unique,"Duplicate IDs in the registered reference")
        require(a.obs.groupby("split_group",observed=True).split.nunique().max()==1,"Split crosses a block")
        training = np.flatnonzero(a.obs.split.eq("train"))
        held = np.flatnonzero(a.obs.split.eq("val"))
        obs, target = layout(a.obs.iloc[training]),layout(a.obs.iloc[held])
        genes = a.var_names.to_numpy(dtype=str)
        raw = counts(a.X[training])
        control_genes = pd.Series(genes).str.contains(r"^(NegControl|NegativeControl|Blank|Unassigned)",case=False).to_numpy()
        for col in ("feature_type","probe_type","control_type"):
            if col in a.var:
                control_genes |= a.var[col].astype(str).str.contains(r"negative|blank|control",case=False).to_numpy()
        grid = float(a.uns["preprocessing"]["block_size_um"])
        origin = a.obs[["x","y"]].min().to_numpy()
    require(set(target.cell_type)<=set(obs.cell_type) and not set(obs.block)&set(target.block)
            and grid>0,"Incompatible frozen layout")
    return src,source_hash,obs,target,genes,raw,control_genes,grid,origin,held,archives


def labels_for(obs,labels):
    return pd.Categorical(obs.cell_type,categories=labels).codes.astype(np.int64)


def data_bundle(folder,obs,target,genes,raw,labels):
    def get_frame(frame):
        return dict(xy=frame[["x","y"]].to_numpy(),section=frame.section.to_numpy(dtype=str),
                    labels=labels_for(frame,labels),ids=frame.index.to_numpy(dtype=str))
    values = get_frame(target)
    target_path = folder/"target.npz"
    if target_path.exists():
        frozen = read(target_path)
        require(set(frozen)==set(values),"Target contains fields outside the layout schema")
        for key in values:
            np.testing.assert_array_equal(frozen[key],values[key])
    else:
        save(target_path,**values)
    path = folder/"train.npz"
    if not path.exists():
        save(path,raw=raw,genes=genes,**get_frame(obs))
    with np.load(path,allow_pickle=False) as frozen:
        reference = dict(raw=raw,genes=genes,**get_frame(obs))
        require(set(frozen.files)==set(reference),"Invalid cached training schema")
        for field, expected in reference.items():
            np.testing.assert_array_equal(frozen[field],expected,err_msg=f"Training input differs: {field}")
    train_hash = digest(path)
    stamp = folder/"train_hash.json"
    if stamp.exists():
        require(meta(stamp)["sha256"]==train_hash,"Cached train data changed")
    else:
        record(stamp,dict(sha256=train_hash))
    # Both external adapters receive only these files and derived train-only arrays.
    return digest(target_path)


def neighbors(obs,target,k):
    rows, ix, distances = {}, {}, {}
    for (section,cluster), test in target.groupby(["section","cell_type"],sort=True).indices.items():
        train = np.flatnonzero((obs.section.to_numpy()==section)&(obs.cell_type.to_numpy()==cluster))
        if not len(train):
            continue
        train = train[np.argsort(obs.index[train],kind="stable")]
        dist,near = cKDTree(obs.iloc[train][["x","y"]]).query(target.iloc[test][["x","y"]],
                                                           k=np.arange(1,min(k,len(train))+1))
        key = (section,cluster)
        rows[key],ix[key],distances[key] = test,train[near],dist
    return rows,ix,distances


def run_srtsim(args,folder,obs,target,raw,near,probe=False):
    if (folder/"output_complete.json").exists() and not probe and all(
            (folder/f"prediction_{d}.npz").is_file() for d in m.DRAW):
        return
    folder.mkdir(exist_ok=True)
    rows, neighbors_ix, _ = near
    for i,(key,test) in enumerate(rows.items()):
        local = folder/f"group_{i:03d}"
        local.mkdir(exist_ok=True)
        train = np.flatnonzero((obs.section.to_numpy()==key[0])&(obs.cell_type.to_numpy()==key[1]))
        if probe:
            # A deterministic, small subset containing the reference neighbors.
            test = test[:16]
            ref = neighbors_ix[key][:len(test),:3]
            train = np.unique(np.r_[train[:128],ref.ravel()])
        else:
            ref = neighbors_ix[key][:,:3]
        genes = np.arange(raw.shape[1])
        if probe:
            detected = (raw[train]>0).mean(0)
            genes = np.flatnonzero((detected>.1)&(detected<.9))[:16]
            if len(genes)<2:
                continue
        if len(train)<2 or len(test)<2:
            continue
        for name,values,dtype in (
            ("train.bin",raw[np.ix_(train,genes)],"<i4"),
            ("xy.bin",obs.iloc[train][["x","y"]],"<f8"),
            ("neighbors.bin",np.searchsorted(train,ref)+1,"<i4"),
        ):
            path = local/name
            if not path.exists():
                tmp = path.with_suffix(".tmp")
                np.asarray(values,dtype=dtype).tofile(tmp)
                os.replace(tmp,path)
        draws = (43,) if probe else m.DRAW
        command = [args.rscript,str(SRT_ENTRY),str(local),str(len(genes)),
                   str(len(train)),str(len(test)),str(ref.shape[1]),*map(str,draws)]
        if not all((local/f"{d}.bin").is_file() for d in draws):
            subprocess.run(command,check=True)
        if probe:
            first = (local/"43.bin").read_bytes()
            (local/"43.bin").unlink()
            subprocess.run(command,check=True)
            require(first==(local/"43.bin").read_bytes(),"SRTsim fixed-layout probe did not reproduce")
            return
        print(f"SRTsim {i+1}/{len(rows)} groups",flush=True)
    if probe:
        raise ValueError("No SRTsim cluster supports the fixed-layout probe")
    for d in m.DRAW:
        out = np.full((len(target),raw.shape[1]),-1,dtype=np.int32)
        for i,test in enumerate(rows.values()):
            path = folder/f"group_{i:03d}"/f"{d}.bin"
            if path.exists():
                out[test] = np.fromfile(path,dtype="<i4").reshape(len(test),raw.shape[1])
        save(folder/f"prediction_{d}.npz", expression=out, ids=target.index.to_numpy(dtype=str))
    record(folder/"output_complete.json",dict(draws=list(m.DRAW)))


def external_prediction(path,target,genes,method,signature):
    data = read(path)
    np.testing.assert_array_equal(data["ids"],target.index)
    x = data["expression"]
    require(x.shape==(len(target),len(genes)) and np.isfinite(x).all(),f"Bad output shape or values: {path}")
    if method==m.STA:
        require(str(data["scale"])==m.SCALES[method] and str(data["signature"])==signature,"STADiffuser metadata mismatch")
        np.testing.assert_array_equal(data["genes"],genes)
    else:
        require(np.issubdtype(x.dtype,np.integer) and
                np.all(np.all(x==-1,axis=1) | np.all(x>=0,axis=1)),
                f"Invalid raw-count or uncovered SRTsim row: {path}")
    return x


def select(folder,obs,raw,genes,excluded,labels,signature):
    gate = folder/"selection_complete.json"
    paths = [folder/name for name in ("train_gene_panel.csv","train_pair_panel.csv.gz","representatives.json",
                                    "weak_matches.csv","train_split_ids.csv.gz")]
    if not gate.exists():
        s,p = m.train_panels(obs,raw,genes,excluded,labels)
        csv(paths[0],s)
        csv(paths[1],p)
        record(paths[2],m.choose_examples(s,p))
        csv(paths[3],m.match_weak(s))
        plan = []
        for i,c in enumerate([*labels,m.ALL]):
            ordered = np.argsort(obs.index.to_numpy(dtype=str),kind="stable")
            inverse = np.argsort(ordered)
            blocks = {k:r[np.argsort(inverse[r])] for k,r in m.groups(obs,c).items()}
            if len(blocks)<8:
                continue
            for seed, side, a,b in m.halves(blocks,m.TRAIN_SPLITS,i):
                if side:
                    continue
                for key,aa,bb in zip(blocks,a,b):
                    plan.extend(pd.DataFrame(dict(cluster=c,block=key,seed=seed,half=h,cell_id=obs.index[r]))
                                for h,r in enumerate((aa,bb)))
        csv(paths[4],pd.concat(plan,ignore_index=True) if plan else pd.DataFrame(
            columns=["cluster","block","seed","half","cell_id"]))
        record(gate,dict(signature=signature,files={p.name:digest(p) for p in paths}))
    require(meta(gate)==dict(signature=signature,files={p.name:digest(p) for p in paths}),"Frozen panel changed")
    return (pd.read_csv(paths[0],dtype={"cluster":str,"gene":str}),
            pd.read_csv(paths[1],dtype={"cluster":str,"gene_a":str,"gene_b":str}),
            meta(paths[2]),pd.read_csv(paths[3],dtype=str))


def knn_predictions(obs,target,raw,near,seed):
    output = np.full((len(target),raw.shape[1]),-1,dtype=np.int32)
    donors = []
    rows, ix, distances = near
    for key,rr in rows.items():
        nn = ix[key]
        # A cell's assigned donor is invariant to input row order.
        keys = [int.from_bytes(sha256(f"{seed}:{i}".encode()).digest()[:8],"little") for i in target.index[rr]]
        col = np.array(keys,dtype=np.uint64)%nn.shape[1]
        chosen = nn[np.arange(len(rr)),col]
        output[rr] = raw[chosen]
        donors.append(pd.DataFrame(dict(seed=seed,cell_id=target.index[rr],donor=obs.index[chosen],
                                       nearest_um=distances[key][:,0],
                                       donor_um=distances[key][np.arange(len(rr)),col])))
    return output,pd.concat(donors,ignore_index=True)

def adj_blocks(obs, blocks, origin, grid):
    points = np.stack([np.floor((obs.iloc[ix][["x","y"]].to_numpy()-origin)/grid)[0]
                       for ix in blocks.values()])
    section = np.array([obs.iloc[ix[0]].section for ix in blocks.values()])
    return ((np.abs(points[:,None]-points[None]).sum(2)==1)&(section[:,None]==section[None])).astype(float)


def selected_rows(frame, genes, pair):
    ix = pd.Index(genes)
    if pair:
        return (ix.get_indexer(frame.gene_a),ix.get_indexer(frame.gene_b))
    return ix.get_indexer(frame.gene)


def matrix_stats(x,y):
    truth = np.corrcoef(x,rowvar=False)
    prediction = np.corrcoef(y,rowvar=False)
    ix = np.triu_indices(x.shape[1],1)
    actual, pred = truth[ix], prediction[ix]
    valid = np.isfinite(actual)
    shared = valid & np.isfinite(pred)
    return dict(correlation_mae=np.abs(actual[shared]-pred[shared]).mean() if shared.any() else np.nan,
                matrix_pearson=m.corr(actual[shared],pred[shared]).item() if shared.sum()>1 else np.nan,
                coverage=shared.sum()/max(1,valid.sum()),valid_pairs=int(valid.sum()))


def endpoint(discovery, truth, pred):
    k = max(1,len(truth)//4)
    order = np.argsort(discovery,axis=0,kind="stable")
    h,l = order[-k:],order[:k]
    rh,rl = m.group_mean(truth,h),m.group_mean(truth,l)
    ph,pl = m.group_mean(pred,h),m.group_mean(pred,l)
    hi,lo = 100*(ph-rh),100*(pl-rl)
    truth_gap = rh-rl
    gen_gap = ph-pl
    ok = (truth_gap!=0)&(np.ptp(discovery,axis=0)>0)
    rho = m.corr(truth,pred,True)
    return dict(high_bias=hi,low_bias=lo,high_mae=np.abs(hi),low_mae=np.abs(lo),gap_mae=np.abs(hi-lo),
                rank=np.where(np.ptp(truth,axis=0)>0,np.nan_to_num(rho),np.nan),
                rankable=np.isfinite(rho),direction=np.where(ok,np.sign(truth_gap)==np.sign(gen_gap),np.nan),
                truth_gap=100*truth_gap,generated_gap=100*gen_gap)


def summarize_depth(real,pred,rows,indices,bounds):
    a,b = indices
    n = len(rows)
    real_total = real[rows].sum(1)[:,None]-real[np.ix_(rows,a)]-real[np.ix_(rows,b)]
    pred_total = pred[rows].sum(1)[:,None]-pred[np.ix_(rows,a)]-pred[np.ix_(rows,b)]
    totals = [real_total,pred_total]
    excess = [np.zeros(len(a)),np.zeros(len(a))]
    covered = np.zeros(len(a))
    for layer in range(3):
        masks = [np.sum(total[:,:,None]>bounds.T[None,:,:],axis=2)==layer for total in totals]
        ns = [mask.sum(0) for mask in masks]
        valid = (ns[0]>=5)&(ns[1]>=5)
        weight = np.where(valid,ns[0]/n,0.)
        covered += weight
        for i,(mask,data) in enumerate(zip(masks,(real,pred))):
            p,q = data[np.ix_(rows,a)]>0,data[np.ix_(rows,b)]>0
            den = np.maximum(ns[i],2)
            j = (p&q&mask).sum(0)/den
            pa,pb = (p&mask).sum(0)/den,(q&mask).sum(0)/den
            excess[i] += weight*den/(den-1)*(j-pa*pb)
    return [np.divide(v,covered,out=np.full(len(a),np.nan),where=covered>0) for v in excess]+[covered]


def score_tissue(folder, obs, target, genes, raw, real, predictions, panel, pairs, weak, labels, origin, grid, expected):
    from scipy.stats import wasserstein_distance
    single, both, split, quality, spatial, abundance, depth = [],[],[],[],[],[],[]
    paired, weights = [], np.vstack((np.ones(len(target.block.unique())),
                                     np.random.default_rng(7421).exponential(size=(2000,target.block.nunique()))))
    global_ids = {b:i for i,b in enumerate(sorted(target.block.unique()))}
    truth_relative = m.relative(real)
    native = {key:(m.relative(np.maximum(x,0)) if m.SCALES[key[0]]=="raw" else x) for key,x in predictions.items()}
    full_location = []
    all_genes = panel.loc[panel.cluster.eq(m.ALL)&~panel.excluded,"gene"]
    ids_full = pd.Index(genes).get_indexer(all_genes)
    for (method,seed),x in native.items():
        original = predictions[method,seed]
        keep = original[:,0]>=0 if m.SCALES[method]=="raw" else np.ones(len(x),bool)
        if keep.any():
            actual, output = truth_relative[np.ix_(keep,ids_full)],x[np.ix_(keep,ids_full)]
            full_location.append(pd.DataFrame(dict(method=method,seed=seed,gene=all_genes.to_numpy(),
                                 position_pearson=m.corr(actual,output),position_mae=np.abs(actual-output).mean(0),
                                 covered_cells=keep.sum(),target_cells=len(x))))
    regular = {}
    for ci,c in enumerate([*labels,m.ALL]):
        blocks = m.groups(target,c)
        if len(blocks)<4:
            continue
        index = list(blocks)
        wt = weights[:,[global_ids[b] for b in index]]
        wt = wt/wt.sum(1)[:,None]
        first = panel[panel.cluster.eq(c)]
        second = pairs[pairs.cluster.eq(c)]
        weak_ids = weak.loc[weak.cluster.eq(c),"weak_gene"].dropna()
        rr = np.concatenate(list(blocks.values()))
        adj = adj_blocks(target,blocks,origin,grid)
        for set_name,frame,pair in (("regular",first[first.regular],False),("spatial",first[first.spatial],False),
                                    ("weak",first[first.gene.isin(weak_ids)],False),("stable",second[second.stable],True),
                                    ("spatial_pair",second[second.spatial],True)):
            if frame.empty:
                continue
            ids = selected_rows(frame,genes,pair)
            x = real if pair else real[:,ids]
            xb = x>0
            ref = m.across(xb,blocks.values(),ids if pair else None)
            if not pair:
                relatives = truth_relative[:,ids]
                ref["relative"] = np.stack([relatives[ix].mean(0) for ix in blocks.values()])
            keys = frame[["gene_a","gene_b"] if pair else ["gene"]].reset_index(drop=True)
            if set_name=="spatial_pair":
                tr = np.flatnonzero(obs.cell_type.to_numpy()==c)
                train_total = raw[tr].sum(1)
                a,b = ids
                bounds = np.column_stack([np.quantile(train_total-raw[tr,g]-raw[tr,h],[1/3,2/3])
                                          for g,h in zip(a,b)])
            full, partial = {},{}
            halves = list(m.halves(blocks,m.VAL_SPLITS,ci))
            evaluations = list(predictions.items())
            if set_name in ("spatial","weak","spatial_pair"):
                evaluations.append((("real_split_half",0),x))
            for (method,draw),original in evaluations:
                is_real = method=="real_split_half"
                y = (original if pair else original[:,ids]) if not is_real else x
                valid = is_real or (bool((original[rr,0]>=0).all()) if m.SCALES[method]=="raw" else True)
                raw_scale = is_real or m.SCALES[method]=="raw"
                if not valid or (pair and not raw_scale):
                    continue
                yb = y>0 if raw_scale else None
                estimated = m.across(yb,blocks.values(),ids if pair else None) if raw_scale else {}
                if not pair and not is_real:
                    rel = native[method,draw][:,ids]
                    estimated["relative"] = np.stack([rel[ix].mean(0) for ix in blocks.values()])
                if not is_real:
                    for metric,vals in estimated.items():
                        truth = ref[metric]
                        if set_name!="stable":
                            datum = pd.concat([keys.assign(block=block,truth=truth[i],value=vals[i],n=len(blocks[block]))
                                               for i,block in enumerate(index)],ignore_index=True)
                            (both if pair else single).append(datum.assign(
                                cluster=c,method=method,seed=draw,panel=set_name,metric=metric))
                        if metric in ("det","J","excess","relative"):
                            mae = m.maelog(truth,vals)
                            raw_mae = np.abs(truth-vals).mean(0)
                            spatial.append(dict(cluster=c,method=method,seed=draw,panel=set_name,metric=metric,
                                centered_mae=float(mae.mean()),mae=float(raw_mae.mean()),blocks=len(blocks),items=len(frame)))
                            if pair:
                                gene_ids = np.r_[keys.gene_a.to_numpy(),keys.gene_b.to_numpy()]
                                per_gene = pd.DataFrame(dict(gene=gene_ids,centered=np.tile(mae,2),
                                                             raw=np.tile(raw_mae,2))).groupby("gene").mean()
                                spatial[-1].update(genes=len(per_gene),gene_equal_centered_mae=per_gene.centered.mean(),
                                                   gene_equal_mae=per_gene.raw.mean())
                            if metric in ("relative","det") and set_name=="spatial":
                                ima = np.abs(m.moran(truth,adj)-m.moran(vals,adj))
                                basic = dict(cluster=c,method=method,seed=draw,scale=metric,items=len(frame),
                                             moran_mae=np.nanmean(ima) if np.isfinite(ima).any() else np.nan,
                                             moran_coverage=np.isfinite(ima).mean())
                                if metric=="relative":
                                    profile_r = m.corr(relatives[rr],rel[rr])
                                    block_r = m.corr(truth,vals)
                                    basic.update(pearson=np.nanmean(profile_r),pearson_coverage=np.isfinite(profile_r).mean(),
                                                 block_pearson=np.nanmean(block_r),block_pearson_coverage=np.isfinite(block_r).mean(),
                                                 point_mae=np.abs(relatives[rr]-rel[rr]).mean(),block_mae=raw_mae.mean())
                                abundance.append(basic)
                        if set_name=="regular" and metric=="det" and method==m.A and c!=m.ALL:
                            regular.setdefault(draw,[]).append(mae.mean()*100)
                    if set_name=="spatial_pair":
                        for row_name,row in blocks.items():
                            dep = []
                            for start in range(0,len(a),128):
                                s = slice(start,start+128)
                                dep.append(np.stack(summarize_depth(real,original,row,(a[s],b[s]),bounds[:,s]),axis=1))
                            vals = np.concatenate(dep)
                            depth.append(keys.assign(cluster=c,block=row_name,method=method,seed=draw,
                                      real_excess_std=vals[:,0],generated_excess_std=vals[:,1],coverage=vals[:,2]))
                    full[method,draw] = estimated
                if set_name in ("spatial","weak","spatial_pair"):
                    if not raw_scale:
                        continue
                    if "truth_halves" not in partial:
                        partial["truth_halves"] = [(seed,side,m.across(xb,u,ids if pair else None),
                                                  m.across(xb,v,ids if pair else None),v)
                                                 for seed,side,u,v in halves]
                    for seed,side,discover,actual,ids_val in partial["truth_halves"]:
                        produced = discover if is_real else m.across(yb,ids_val,ids if pair else None)
                        for metric in m.PAIR_METRICS if pair else ("det",):
                            stats = endpoint(discover[metric],actual[metric],produced[metric])
                            detail = keys.assign(**stats,cluster=c,method=method,seed=draw,split_seed=seed,
                                                 side=side,metric=metric,panel=set_name,blocks=len(blocks))
                            split.append(detail)
            if set_name in ("spatial","spatial_pair"):
                for other in (m.AC,m.SHUFFLE,m.INDEPENDENT,m.KNN,m.SRT,m.STA):
                    for metric in m.PAIR_METRICS if pair else ("det","relative"):
                        if any(metric not in full.get((other,d),{}) for d in m.DRAW):
                            continue
                        samples = []
                        for d in m.DRAW:
                            fa = full[m.A,d][metric]-ref[metric]
                            fo = full[other,d][metric]-ref[metric]
                            samples.append(m.paired_samples(fa,fo,wt))
                        paired.append((set_name,c,other,metric,len(frame),len(blocks),np.asarray(samples)))
        print(f"  scoring {c}: {len(blocks)} supported blocks",flush=True)
    value = np.mean([np.mean(regular[d]) for d in m.DRAW])
    np.testing.assert_allclose(value,expected,atol=1e-4,rtol=0,err_msg="Archive spatial MAE mismatch")
    for (method,seed),x in predictions.items():
        raw_scale = m.SCALES[method]=="raw"
        if raw_scale and (x[:,0]>=0).all():
            quality.append(dict(cluster=m.ALL,method=method,seed=seed,scale="raw",
                       total_w1=wasserstein_distance(real.sum(1),x.sum(1)),
                       zero_mae=np.abs((real==0).mean(0)-(x==0).mean(0)).mean()))
        groups = dict(target.groupby("cell_type",sort=True).indices)
        groups[m.ALL] = np.arange(len(target))
        for c,rows in groups.items():
            if len(rows)<30 or (raw_scale and (x[rows,0]<0).any()):
                continue
            for scale,a,b in (("raw",real,x),("relative",truth_relative,native[method,seed])):
                if scale=="raw" and not raw_scale:
                    continue
                quality.append(dict(cluster=c,method=method,seed=seed,scale=scale,
                                    **matrix_stats(a[rows],b[rows])))
    fidelity = []
    for method in dict.fromkeys(k[0] for k in native):
        if any((predictions[method,d][:,0]<0).any() for d in m.DRAW) and m.SCALES[method]=="raw":
            continue
        f = [np.nanmean(m.corr(truth_relative,native[method,d])) for d in m.DRAW]
        div = [1-np.nanmean(m.corr(native[method,a],native[method,b])) for a,b in ((43,44),(43,45),(44,45))]
        fidelity.append(dict(method=method,fidelity=float(np.mean(f)),diversity=float(np.mean(div))))
    write_tables(folder,{"single_by_block":single,"pair_by_block":both,"split_scores":split,"depth_sensitivity":depth,
                         "quality":quality,"spatial_by_cluster":spatial,"maps_metrics":abundance,
                         "fidelity_diversity":fidelity,"full_location_gene_metrics":full_location})
    contrasts = []
    sc = pd.DataFrame(spatial)
    for set_name in ("spatial","spatial_pair"):
        ss = sc[sc.panel.eq(set_name)&sc.cluster.ne(m.ALL)] if not sc.empty else sc
        for metric in (m.PAIR_METRICS if set_name=="spatial_pair" else ("det","relative")):
            baseline = ss[ss.method.eq(m.A)&ss.metric.eq(metric)&ss.seed.eq(43)]
            total = int(baseline["items"].sum()) if len(baseline) else 0
            for other in (m.AC,m.SHUFFLE,m.INDEPENDENT,m.KNN,m.SRT,m.STA):
                found = [x for p,c,q,z,n,b,x in paired if p==set_name and c!=m.ALL and q==other and z==metric]
                items = sum(n for p,c,q,z,n,b,x in paired if p==set_name and c!=m.ALL and q==other and z==metric)
                row = dict(panel=set_name,comparison=other,metric=metric,items=items,denominator=total,
                           clusters=len(found),coverage=items/max(1,total))
                if found:
                    draws = np.stack(found).mean(0)
                    estimate = draws[:,0,0]
                    values, uncentered = draws.mean(0)
                    low,high = np.quantile(values[1:],[.025,.975])
                    pval = (1+np.count_nonzero(values[1:]-values[0]>=values[0]))/len(values)
                    row.update(gain=float(values[0]),low95=float(low),high95=float(high),
                               uncentered_gain=float(uncentered[0]),positive_seeds=int((estimate>0).sum()),
                               p=float(pval),**{f"gain_seed_{d}":e for d,e in zip(m.DRAW,estimate)})
                contrasts.append(row)
    csv(folder/"comparisons.csv",pd.DataFrame(contrasts))
    if split:
        fields = ["high_bias","low_bias","high_mae","low_mae","gap_mae","rank","rankable",
                  "direction","truth_gap","generated_gap"]
        summary = (pd.concat(split,ignore_index=True).groupby(["panel","cluster","method","seed","metric"])[fields]
                   .mean().reset_index())
        csv(folder/"regional_summary.csv",summary)
    record(folder/"score_complete.json",dict(archive_centered_mae_pp=value))


def write_tables(folder,tables):
    for name,values in tables.items():
        if values and isinstance(values[0],pd.DataFrame):
            data = pd.concat(values,ignore_index=True)
        else:
            data = pd.DataFrame(values)
        csv(folder/f"{name}.csv.gz",data)

def correlation_supplement(folder,cfg,genes,target,real,predictions,pools):
    reliable_path = cfg/"reliable_gene_pairs.csv"
    table = pd.read_csv(reliable_path,dtype={"cluster":str,"gene_a":str,"gene_b":str})
    table = table[table.included.astype(str).str.lower().isin(("true","1"))]
    normalized = m.relative(real)
    gene_index = pd.Index(genes)
    sc, reliable = [],[]
    for seed in m.DRAW:
        pool,pool_labels = cube_archive.load_pool(pools[seed],genes,seed)
        for ci,(cluster,rows) in enumerate(target.groupby("cell_type",sort=True).indices.items()):
            same = np.flatnonzero(pool_labels==cluster) if pool is not None else np.array([],int)
            for scale,truth in (("raw_counts",real),("log1p(CP10k)",normalized)):
                ps = table[table.cluster.eq(cluster)&table.scale.eq(scale)]
                if len(rows)>=30 and len(ps):
                    a,b = gene_index.get_indexer(ps.gene_a),gene_index.get_indexer(ps.gene_b)
                    require((a>=0).all() and (b>=0).all(),"Archived reliable panel gene mismatch")
                    true = np.corrcoef(truth[rows],rowvar=False)[a,b]
                    for (method,d),x in predictions.items():
                        if d!=seed or (scale=="raw_counts" and m.SCALES[method]!="raw"):
                            continue
                        if m.SCALES[method]=="raw" and (x[rows,0]<0).any():
                            continue
                        vals = x[rows] if scale=="raw_counts" or method==m.STA else m.relative(x[rows])
                        r = np.corrcoef(vals,rowvar=False)[a,b]
                        valid = np.isfinite(true)
                        reliable.append(ps[["cluster","gene_a","gene_b","group"]].assign(
                            scale=scale,method=method,seed=seed,truth=true,value=r,
                            absolute_error=np.abs(r-true),reference_valid=valid,covered=valid&np.isfinite(r),
                            sign_correct=valid&np.isfinite(r)&(np.sign(r)==np.sign(true))))
            n = min(len(same),len(rows))
            if n<30:
                continue
            rng = np.random.default_rng([2871,seed,ci])
            rr = rng.choice(rows,n,replace=False)
            sp = rng.choice(same,n,replace=False)
            native = {"scCube_pool":pool[sp]}
            for (method,d),x in predictions.items():
                if d!=seed or (m.SCALES[method]=="raw" and (x[rr,0]<0).any()):
                    continue
                native[method] = x[rr] if method==m.STA else m.relative(x[rr])
            for method,values in native.items():
                sc.append(dict(cluster=cluster,seed=seed,method=method,scale="log1p(CP10k)",matched_cells=n,
                               **matrix_stats(normalized[rr],values)))
            ps = table[table.cluster.eq(cluster)&table.scale.eq("log1p(CP10k)")]
            if len(ps):
                a,b = gene_index.get_indexer(ps.gene_a),gene_index.get_indexer(ps.gene_b)
                true = np.corrcoef(normalized[rr],rowvar=False)[a,b]
                for method,values in native.items():
                    r = np.corrcoef(values,rowvar=False)[a,b]
                    ok = np.isfinite(true)
                    reliable.append(ps[["cluster","gene_a","gene_b","group"]].assign(
                        scale="log1p(CP10k)_matched_scCube",method=method,seed=seed,truth=true,value=r,
                        absolute_error=np.abs(r-true),reference_valid=ok,covered=ok&np.isfinite(r),
                        sign_correct=ok&np.isfinite(r)&(np.sign(r)==np.sign(true))))
    csv(folder/"scCube_matched_nonspatial.csv",pd.DataFrame(sc))
    detail = pd.concat(reliable,ignore_index=True) if reliable else pd.DataFrame()
    csv(folder/"reliable_pair_details.csv.gz",detail)
    if len(detail):
        agg = detail.groupby(["scale","method","seed","cluster","group"]).agg(
            mae=("absolute_error","mean"),denominator=("reference_valid","sum"),covered=("covered","sum"),
            correct=("sign_correct","sum")).reset_index()
        agg["coverage"] = agg.covered/agg.denominator
        agg["direction_agreement"] = agg.correct/agg.denominator
        csv(folder/"reliable_pair_summary.csv",agg)


def check_math():
    obs = pd.DataFrame(dict(cell_type=["c"]*12,block=["b"]*12))
    x = np.tile([[1,1],[0,0],[2,3]],(4,1))
    np.testing.assert_array_equal(np.corrcoef(x.T),np.corrcoef(m.shuffle(x,obs,43,["c"]).T))
    truth = m.moments(x>0,np.arange(len(x)),(np.array([0]),np.array([1])))
    assert abs(truth["J"][0]-2/3)<1e-12 and truth["excess"][0]>0
    shuffled = m.shuffle(x,obs,43,["c"],independent=True)
    np.testing.assert_array_equal((x>0).sum(0),(shuffled>0).sum(0))
    sample = np.array([[.1,.2],[-.3,.4]])
    a,b = m.paired_samples(sample,sample,np.array([[.5,.5],[.3,.7]]))
    assert not np.any(a) and not np.any(b)


def versions(args):
    def probe(label, command, remedy):
        try:
            result = subprocess.run(command, text=True, capture_output=True, check=False)
        except OSError as exc:
            raise SystemExit(f"{label} dependency check could not start: {exc}\n{remedy}") from None
        if result.returncode:
            explanation = "\n".join(s.strip() for s in (result.stderr, result.stdout) if s.strip())
            raise SystemExit(f"{label} dependency check failed (exit {result.returncode}).\n"
                             f"{explanation}\n{remedy}")
        return result.stdout.strip()

    result = {}
    if m.SRT in args.external:
        library = os.environ.get("R_LIBS_USER","<R default>")
        result[m.SRT] = probe(m.SRT,[args.rscript,str(SRT_ENTRY),"version"],
                             f"R_LIBS_USER={library}. Install SRTsim from the CRAN archive "
                             "using experiments/xenium_spatial_contrast/environment.md, then rerun the check.")
    if m.STA in args.external:
        command = ("import importlib.metadata as m; import inspect; import torch; "
                   "from stadiffuser.vae import SpaAE; from stadiffuser.models import SpaUNet1DModel; "
                   "from torch_geometric.typing import WITH_PYG_LIB, WITH_TORCH_SPARSE; "
                   "assert WITH_PYG_LIB or WITH_TORCH_SPARSE, 'NeighborLoader needs pyg-lib or torch-sparse'; "
                   "import hashlib; print([(x,m.version(x)) for x in ('torch','diffusers','torch-geometric')]); "
                   "print([hashlib.sha256(inspect.getsource(x).encode()).hexdigest() for x in (SpaAE,SpaUNet1DModel)])")
        result[m.STA] = probe(m.STA,[args.sta_python,"-c",command],
                             f"STA_PY={args.sta_python}. See the dependency setup in experiments/xenium_spatial_contrast/environment.md.")
    return result


def tissue_run(args,tissue,env):
    folder = args.out/tissue
    folder.mkdir(exist_ok=True)
    src,source_hash,obs,target,genes,raw,excluded,grid,origin,held,paths = inputs(args,tissue)
    labels = sorted(obs.cell_type.unique())
    official = Path(getattr(args,tissue+"_official"))
    pools = cube_archive.validation_paths(meta(official/"benchmark_config.json"),m.DRAW)
    linked = PROJECT/"baseline"/"scCube"/tissue/"seed_42"
    require(all((linked/p.name).samefile(p) for p in pools.values()),"Wrong scCube result link")
    pools = {d: linked/p.name for d,p in pools.items()}
    from_archive = {f"{arm}:{draw}":dict(path=str(path),sha256=digest(path))
                    for (arm,draw),path in paths.items()}
    protocol = dict(tissue=tissue,split="val",sha256=source_hash,draws=list(m.DRAW),train_seed=42,
                    archive=from_archive,external=args.external,versions=env,device=args.device,
                    sta_steps=[args.ae_steps,args.ddpm_steps],raw_oracle=args.settings["archived_A_position_centered_mae_pp"][tissue],
                    grid_um=grid,training_cells=len(obs),target_cells=len(target),
                    clusters=labels,training_split_seeds=list(m.TRAIN_SPLITS),
                    scoring_split_seeds=list(m.VAL_SPLITS),bootstrap_seed=7421,bootstrap_n=2000,
                    reliable_panel_sha256=digest(official/"reliable_gene_pairs.csv"),
                    sccube_pools={str(d):dict(path=str(p),sha256=digest(p)) for d,p in pools.items()},
                    runtime=dict(python=sys.executable, python_version=sys.version,
                                 rscript=args.rscript, sta_python=args.sta_python,
                                 numpy=np.__version__, pandas=pd.__version__),
                    code={p.relative_to(PROJECT).as_posix(): digest(p) for p in (
                        Path(__file__).resolve(), HERE/"legacy.py", CONFIG, HERE/"launch.sh",
                        Path(m.__file__), Path(rna_counts.__file__), Path(sys.modules[make_figures.__module__].__file__),
                        Path(cube_archive.__file__), SRT_ENTRY, STA_ENTRY)})
    lock = folder/"protocol.lock"
    if lock.exists():
        require(meta(lock)==protocol,f"Protocol changed. Choose a new result directory: {folder}")
    else:
        record(lock,protocol)
    sig = digest(lock)
    work = folder/"external_inputs"
    work.mkdir(exist_ok=True)
    layout_hash = data_bundle(work,obs,target,genes,raw,labels)
    info = dict(**protocol,config=sig,layout_sha256=layout_hash,coord_units="um",
                eligible_scale=m.SCALES,scCube="Archived validation expression pools; correlation only.",
                unrequested_external=[x for x in (m.SRT,m.STA) if x not in args.external])
    sources = choose_sources(args, tissue, folder, protocol, layout_hash, digest, external_prediction,
                             target, genes)
    source_plan_hash = digest(folder/"external_sources.json")
    info["external_sources"] = sources
    info["reference"] = str(src)
    info["official_config"] = str(official/"benchmark_config.json")
    info["scDesign3"] = "Registered expression-only historical baseline, outside spatial ranking"
    record(folder/"manifest.json",info)
    for method, source in sources.items():
        print(f"{tissue} | {method} | {source['mode']} | {source['folder']}", flush=True)
    print(f"{tissue} 1/5 archive | train={len(obs)}, val={len(target)}",flush=True)
    mask = rna_counts.freeze(target,obs,genes,folder)
    fairness = dict(train_cells=len(obs),validation_cells=len(target),shared_cells=int(mask.sum()),
                    genes=len(genes),target_fields=sorted(read(work/"target.npz")),
                    target_layout=layout_hash,
                    training_bundle=digest(work/"train.npz"),input_scale="raw_counts",
                    mask_hash=sha256(mask.tobytes()).hexdigest(), held_counts_given_to_models=False)
    if (folder/"fairness.json").exists():
        require(meta(folder/"fairness.json")==fairness,"Frozen common support changed")
    record(folder/"fairness.json",fairness)
    print(f"{tissue} common raw support {mask.sum()}/{len(mask)}",flush=True)
    preflight = folder/"preflight.json"
    if not preflight.exists():
        for d, path in pools.items():
            cube_archive.load_pool(path,genes,d)
        for (method,d),path in paths.items():
            archived_prediction(path,target,genes,method,d)
    panel,pairs,representatives,weak = select(folder,obs,raw,genes,excluded,labels,sig)
    print(f"{tissue} 2/5 train panels | genes={int(panel.spatial.sum())}, pairs={int(pairs.spatial.sum())}",flush=True)
    near = neighbors(obs,target,5)
    sta_folder = folder/"stadiffuser"
    if m.STA in args.external:
        sta_folder.mkdir(exist_ok=True)
        command = [args.sta_python,"-B","-u",str(STA_ENTRY),
                   str(work/"train.npz"),str(work/"target.npz")]
        parameters = ["--device",args.device,"--signature",sig,"--ae-steps",str(args.ae_steps),
                      "--ddpm-steps",str(args.ddpm_steps)]
    if not preflight.exists():
        if m.SRT in args.external:
            run_srtsim(args,folder/"srt_probe",obs,target,raw,near,probe=True)
        if m.STA in args.external:
            subprocess.run([*command,str(sta_folder/"probe"),*parameters,"--probe"],check=True)
        record(preflight,dict(config=sig,layout_sha256=layout_hash,external_sources_sha256=source_plan_hash,archived_rows_verified=True,
                              train_only_selector=True,exact_target_schema=True,
                              probes=args.external,held_expression_read=False))
    checked = meta(preflight)
    require(checked["config"]==sig and checked["layout_sha256"]==layout_hash
            and checked["external_sources_sha256"]==source_plan_hash,"Stale preflight or changed source plan")
    print(f"{tissue} preflight passed",flush=True)
    if args.action=="check":
        return
    done = folder/"complete.json"
    if done.exists():
        require(meta(done)["config"]==sig,"Completion marker is stale")
        for name,h in meta(done)["outputs"].items():
            require(digest(folder/name)==h,f"Completed output changed: {name}")
        for name,h in meta(done)["predictions"].items():
            require(digest(name)==h,f"Completed external prediction changed: {name}")
        print(f"{tissue} complete | verified cached products",flush=True)
        return
    begin = time.monotonic()
    if m.SRT in args.external and sources[m.SRT]["mode"]=="local":
        run_srtsim(args,folder/"srtsim",obs,target,raw,near)
    if m.STA in args.external and sources[m.STA]["mode"]=="local":
        subprocess.run([*command,str(sta_folder),*parameters],check=True)
    print(f"{tissue} 3/5 generated / reused",flush=True)
    predictions, donors, coverage = {},[],[]
    for d in m.DRAW:
        for method in (m.A,m.AC):
            predictions[method,d] = archived_prediction(paths[method,d],target,genes,method,d)
        x = predictions[m.A,d]
        predictions[m.SHUFFLE,d] = m.shuffle(x,target,d,labels)
        predictions[m.INDEPENDENT,d] = m.shuffle(x,target,d,labels,independent=True)
        predictions[m.KNN,d],trace = knn_predictions(obs,target,raw,near,d)
        donors.append(trace)
        for method, source in sources.items():
            path = Path(source["folder"])/f"prediction_{d}.npz"
            predictions[method,d] = external_prediction(path,target,genes,method,source["signature"])
        for (method,draw),x in predictions.items():
            if draw==d:
                n = int((x[:,0]>=0).sum()) if m.SCALES[method]=="raw" else len(x)
                coverage.append(dict(method=method,seed=d,valid_cells=n,target_cells=len(x),valid_genes=len(genes),
                                  scale=m.SCALES[method],detection_available=m.SCALES[method]=="raw"))
    csv(folder/"donors.csv.gz",pd.concat(donors))
    csv(folder/"coverage.csv",pd.DataFrame(coverage))
    # Unblind the held-out counts here, after model output and panel freezing.
    ref = ad.read_h5ad(src,backed="r")
    with closing(ref.file):
        real = counts(ref.X[held])
    distance_table = []
    for trace in donors:
        ids = target.index.get_indexer(trace.cell_id)
        cuts = np.quantile(trace.nearest_um.to_numpy(),[.25,.50,.75])
        bins = np.searchsorted(cuts,trace.nearest_um.to_numpy(),side="right")+1
        draw = int(trace.seed.iloc[0])
        for layer in np.unique(bins):
            ix = ids[bins==layer]
            for method in (m.A,m.KNN):
                x = predictions[method,draw][ix]
                actual = real[ix]
                distance_table.append(dict(seed=draw,quartile=layer,method=method,cells=len(ix),
                    nearest_um_min=float(trace.nearest_um.to_numpy()[bins==layer].min()),
                    nearest_um_max=float(trace.nearest_um.to_numpy()[bins==layer].max()),
                    cell_detection_disagreement=float(np.mean((x>0)!=(actual>0)))))
    csv(folder/"near_distance_sensitivity.csv",pd.DataFrame(distance_table))
    gate = folder/"score_complete.json"
    if not gate.exists():
        expected = protocol["raw_oracle"]
        score_tissue(folder,obs,target,genes,raw,real,predictions,panel,pairs,weak,labels,origin,grid,expected)
    if not (folder/"correlation_complete.json").exists():
        correlation_supplement(folder,official,genes,target,real,predictions,pools)
        record(folder/"correlation_complete.json",dict(config=sig))
    print(f"{tissue} 4/5 scored",flush=True)
    rna_counts.evaluate(folder,tissue,target,genes,real,predictions,panel,representatives,mask)
    for panel_name in "ABCD":
        for ext in ("pdf","png"):
            require((folder/"figures"/f"{panel_name}.{ext}").stat().st_size>0,f"Missing figure {panel_name}.{ext}")
    ext_paths = [Path(src["folder"])/f"prediction_{d}.npz" for src in sources.values() for d in m.DRAW]
    file_list = [folder/"comparisons.csv",folder/"score_complete.json",folder/"coverage.csv",
                 *sorted(folder.glob("*.csv*")),*sorted((folder/"figures").glob("*"))]
    record(done,dict(config=sig,outputs={str(p.relative_to(folder)):digest(p) for p in file_list},
                     predictions={str(p):digest(p) for p in ext_paths},
                     current_attempt_seconds=round(time.monotonic()-begin,1)))
    print(f"{tissue} 5/5 figures A–D complete",flush=True)


def decision(args):
    tables = [pd.read_csv(args.out/t/"comparisons.csv").assign(tissue=t) for t in TISSUES]
    result = pd.concat(tables,ignore_index=True)
    result["p_holm"] = np.nan
    external = result.panel.eq("spatial_pair") & result.comparison.isin([m.KNN,m.SRT,m.STA])
    available = external & result.p.notna() if "p" in result else external & False
    if available.any():
        # Keep unscorable comparisons visible but outside the test family.
        result.loc[available,"p_holm"] = m.holm(result.loc[available,"p"].to_numpy())
    csv(args.out/"supplement_coexpression_comparisons.csv",result)
    decisions = []
    for (t,ref), df in result[result.panel.eq("spatial_pair")].groupby(["tissue","comparison"]):
        row = dict(tissue=t,comparison=ref,passes=False)
        gain_present = "gain" in df and df.gain.notna().all()
        if not gain_present:
            row["status"] = "not_applicable_or_insufficient_support"
        elif (df.clusters<2).any() or (df["items"]<10).any() or (df.coverage<.90).any():
            row["status"] = "insufficient_coverage"
        else:
            gates = (df.low95>0)&(df.positive_seeds>=2)
            if ref in (m.KNN,m.SRT,m.STA):
                gates &= (df.uncentered_gain>=0)&(df.p_holm<=.05)
            if ref==m.INDEPENDENT:
                gates = gates[df.metric.eq("excess")]
            row["passes"] = bool(gates.all())
            row["status"] = "pass" if row["passes"] else "not_met"
        decisions.append(row)
    df = pd.DataFrame(decisions)
    csv(args.out/"supplement_coexpression_decision.csv",df)
    controlled = df[df.comparison.isin([m.SHUFFLE,m.INDEPENDENT])].groupby("tissue").passes.all()
    support = [method for method in (m.SRT,m.STA) if controlled.reindex(TISSUES).fillna(False).all()
               and df[df.comparison.eq(method)].set_index("tissue").reindex(TISSUES).passes.fillna(False).all()]
    return support


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["check","run"])
    p.add_argument("--rscript",required=True)
    p.add_argument("--sta-python",required=True)
    p.add_argument("--device",default="cuda:0")
    args = p.parse_args()
    args.settings = meta(CONFIG)
    cfg = args.settings
    args.out = PROJECT/"results"/cfg["experiment"]
    for key in ("breast_position", "breast_control", "colorectal_raw", "legacy_spatial"):
        setattr(args, key, PROJECT/cfg[key])
    for tissue in TISSUES:
        setattr(args, tissue+"_official", Path(cfg["official_root"])/tissue/"comparison_test_correlations_v1")
    args.external = cfg["external"]
    args.ae_steps, args.ddpm_steps = cfg["ae_steps"], cfg["ddpm_steps"]
    require((cfg["split"],cfg["train_seed"],cfg["generation_seeds"])==("val",42,list(m.DRAW))
            and args.external==[m.SRT] and min(args.ae_steps,args.ddpm_steps)>0,
            "Invalid registered protocol")
    print(f"New output: {args.out} | reference split=val | train=42 | draws={m.DRAW}")
    print(f"A_position: {args.breast_position} | A_continue: {args.breast_control}/A_continue/step_5000")
    print(f"Colorectal raw draws: {args.colorectal_raw} | scCube pools: {cfg['official_root']}")
    print(f"SRTsim: {args.rscript} {SRT_ENTRY} | STADiffuser: {args.sta_python} {STA_ENTRY}")
    args.out.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (args.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check_math()
        env = versions(args)
        for tissue in TISSUES:
            tissue_run(args,tissue,env)
        if args.action=="run":
            supported = decision(args)
            csv(args.out/"raw_primary_summary.csv",pd.concat([pd.read_csv(args.out/t/"raw_summary.csv").assign(tissue=t) for t in TISSUES]))
            path = args.out/"results_complete.json"
            record(path,dict(tissues=list(TISSUES),split="val",draws=list(m.DRAW),
                             external=args.external,secondary_coexpression_support=supported,primary_summary="raw_primary_summary.csv",
                             checksums={t:digest(args.out/t/"complete.json") for t in TISSUES}))
            print(f"Results complete: {path}",flush=True)


if __name__=="__main__":
    main()
