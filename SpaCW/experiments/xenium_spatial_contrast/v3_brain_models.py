"""Fit and evaluate the four raw-count simulators on the frozen Xenium brain layout."""
import argparse
import itertools
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import v3_brain as prep
from v3_common import OUT, freeze
from show_results import MODELS, DESIGN, check_files

r, m = prep.r, prep.m
sys.path[:0] = [str(r.PROJECT / p) for p in ("baseline/common", "evaluation")]
from baseline.scDesign3 import run_fixed_layout as design

CW_CONFIG = dict(steps=20000, width=96, layers=3, heads=4, lr=0.0003, batch_size=64,
                 reverse_steps=200)
SPATIAL_STEPS = 15000
TRAIN_SEED = 42
SHRINKAGE = 0.05
CHECKPOINT_EVERY = 100
EMPIRICAL = "train_type_resampling"


def checked_manifest(folder, name):
    manifest = r.meta(folder / name)
    r.require(bool(manifest), f"Empty manifest {folder / name}")
    check_files(folder, manifest)
    return manifest


def brain_inputs(source):
    checked_manifest(source, "results_complete.json")
    checked_manifest(source, "preanalysis_complete.json")
    decision = r.meta(source / "decision.json")
    labels = sorted(decision["selected_cell_types"])
    r.require(decision["ready_for_modeling"] and len(labels) == 3, "Brain preanalysis is not ready")
    layouts = {}
    for name in prep.SPLITS:
        path = source / f"{name}_layout.csv.gz"
        obs = pd.read_csv(path, dtype={"cell_id": str, "block": str}).set_index("cell_id", verify_integrity=True)
        r.require(set(obs) == {"x", "y", "cell_type", "block"} and set(obs.cell_type) == set(labels)
                  and np.isfinite(obs[["x", "y"]]).all().all(), f"Invalid {name} layout")
        obs["section"] = "brain_tiny"
        layouts[name] = obs
    for a, b in itertools.combinations(layouts.values(), 2):
        r.require(a.index.intersection(b.index).empty and set(a.block).isdisjoint(b.block),
                  "Spatial blocks or cell IDs overlap between partitions")
    geometry = r.meta(source / "geometry.json")
    audit = pd.read_csv(source / "candidate_type_audit.csv").set_index("cell_type")
    for name, obs in layouts.items():
        physical_blocks = np.floor((obs[["x", "y"]].to_numpy() - geometry["origin"]) / geometry["grid_um"])
        np.testing.assert_array_equal(obs.block, [f"{int(x)}_{int(y)}" for x, y in physical_blocks])
        for cell_type in labels:
            r.require(len(m.groups(obs, cell_type)) == audit.loc[cell_type, f"{name}_eligible_blocks"],
                      f"{cell_type} {name} support differs from preanalysis")
    bundle = r.read(source / "train_counts.npz")
    r.require(set(bundle) == {"ids", "genes", "raw"}, "Invalid training bundle fields")
    np.testing.assert_array_equal(bundle["ids"], layouts["train"].index)
    features = pd.read_csv(source / "features.csv")
    np.testing.assert_array_equal(bundle["genes"], features.loc[features.retained, "gene"])
    raw = r.counts(bundle["raw"])
    r.require(raw.shape == (len(layouts["train"]), decision["gene_count"]), "Wrong training matrix shape")
    return SimpleNamespace(source=source, layouts=layouts, train=layouts["train"], target=layouts["test"],
                           raw=raw, genes=bundle["genes"], labels=labels, geometry=geometry)


def cw_context(inputs, device, gen_batch, fit=None):
    import torch
    import run_cw_spatial_round1 as spatial

    xy = inputs.train[["x", "y"]].to_numpy()
    center = xy.mean(0)
    scale = max(float(xy.std(0).max()), 1.)
    radius = float(np.median(cKDTree(xy).query(xy, k=[7])[0]))
    r.require(np.isfinite(radius) and radius > 0, "Invalid train-derived neighborhood radius")

    def prepare(obs):
        obs = obs.rename(columns={"block": "split_group"}).copy()
        obs["reference_cell_id"] = obs.index
        labels = r.labels_for(obs, inputs.labels)
        names, block = np.unique(obs.split_group.to_numpy(dtype=str), return_inverse=True)
        data = (None, obs, obs[["x", "y"]].to_numpy(), labels, block, names)
        return spatial.make_layout(data, len(inputs.labels), center, scale, radius,
                                   np.asarray(inputs.geometry["origin"]), inputs.geometry["grid_um"])

    train = prepare(inputs.train)
    target = prepare(inputs.target)
    groups = [np.flatnonzero(train.cluster == c) for c in range(len(inputs.labels))]
    priors = [spatial.CountPrior.fit(inputs.raw[rows], SHRINKAGE) for rows in groups]
    for prior, rows in zip(priors, groups):
        np.testing.assert_allclose(prior.root @ prior.root, .95 * prior.cov + .05 * np.diag(np.diag(prior.cov)),
                                   rtol=1e-7, atol=1e-8)
        sample = inputs.raw[rows[::max(1, len(rows) // 128)]]
        z, _ = prior.encode(sample, np.random.default_rng(317))
        np.testing.assert_array_equal(prior.decode(prior.restore(prior.transform(z, "CW"), "CW")), sample)
    buckets = [{int(b): rows[train.block[rows] == b] for b in np.unique(train.block[rows])} for rows in groups]
    ctx = SimpleNamespace(fit=fit or CW_CONFIG, labels=inputs.labels, genes=inputs.genes, priors=priors,
                          groups=groups, train_groups=groups, buckets=buckets, train_raw=inputs.raw,
                          min_cells=prep.MIN_CELLS, device=torch.device(device), start={"step": 0},
                          gen_batch=gen_batch, train_layout=train, target_layout=target)
    ctx.primary, _, _, _ = spatial.select_genes(ctx)
    return ctx


def setup_training(ctx, phase, source=None):
    import torch
    from run_cw_xenium import build_model
    import run_cw_position_probability as prob

    if phase == "pretrain":
        model = build_model(SimpleNamespace(**ctx.fit), len(ctx.genes), len(ctx.labels), TRAIN_SEED, ctx.device)
    else:
        model = prob.spatial.build_arm(source, ctx, "C3", TRAIN_SEED)
    return model.train(), torch.optim.AdamW(model.parameters(), lr=ctx.fit["lr"])


def train_step(ctx, sampler, phase, index, model, optimizer):
    import torch
    import run_cw_position_probability as prob

    batch = sampler.batch("A", index - ctx.fit["steps"] if phase == "pretrain" else index)
    if phase == "spatial":
        loss, grad = prob.step_update(model, optimizer, sampler, batch)
    else:
        _, cluster, active, time, noisy, velocity = batch
        optimizer.zero_grad(set_to_none=True)
        objective = (model(noisy, time, cluster, active) - velocity).square().mean()
        objective.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True))
        optimizer.step()
        loss = float(objective.detach())
    return dict(step=index + 1, cluster=ctx.labels[batch[1]], loss=loss, grad=grad)


def restart_probe(ctx, folder):
    import torch
    import run_cw_position_probability as prob

    sampler = prob.continuation.TrainBatches(ctx)
    source = None
    with TemporaryDirectory(dir=folder) as scratch:
        for phase in ("pretrain", "spatial"):
            a, opt = setup_training(ctx, phase, source)
            if phase == "spatial":
                c = sampler.select("A", 0)[1]
                ids = ctx.groups[c][:2]
                active = sampler.active[c]
                x = torch.linspace(-1, 1, len(active), device=ctx.device).repeat(len(ids), 1)
                t = torch.tensor([.35, .65], device=ctx.device)
                with torch.no_grad():
                    features = prob.spatial.feature_tensors(ctx.train_layout, ids, ctx.device)
                    torch.testing.assert_close(a(x, t, c, active, features), source(x, t, c, active),
                                               atol=1e-6, rtol=1e-5)
            trace = [train_step(ctx, sampler, phase, 0, a, opt)]
            checkpoint = Path(scratch) / "resume.pth"
            prob.model_checkpoint(checkpoint, a, opt, trace, "probe", 0.)
            trace.append(train_step(ctx, sampler, phase, 1, a, opt))
            b, bopt = setup_training(ctx, phase, source)
            replay, _ = prob.model_restore(checkpoint, b, bopt, "probe")
            replay.append(train_step(ctx, sampler, phase, 1, b, bopt))
            prob.prior.assert_state(replay, trace)
            prob.prior.assert_state(b.state_dict(), a.state_dict())
            prob.prior.assert_state(bopt.state_dict(), opt.state_dict())
            if phase == "pretrain":
                source = a


def train(ctx, out, signature, phase, steps, source=None):
    import run_cw_position_probability as prob

    folder = out / phase
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "latest.pth"
    model, opt = setup_training(ctx, phase, source)
    token = f"{signature}:{phase}"
    done = folder / "training_complete.json"
    if done.exists():
        checked_manifest(folder, done.name)
    trace, seconds = prob.model_restore(path, model, opt, token) if path.exists() else ([], 0.)
    r.require(len(trace) <= steps and (not done.exists() or len(trace) == steps), "Invalid completed step")
    sampler = prob.continuation.TrainBatches(ctx)
    started = perf_counter()
    if trace:
        print(f"CW {phase} | restored {len(trace):,}/{steps:,} steps", flush=True)
    for index in range(len(trace), steps):
        info = train_step(ctx, sampler, phase, index, model, opt)
        trace.append(info)
        if (index + 1) % CHECKPOINT_EVERY == 0 or index + 1 == steps:
            prob.model_checkpoint(path, model, opt, trace, token, seconds + perf_counter() - started)
            print(f"CW {phase} {index+1:,}/{steps:,} ({(index+1)/steps:.1%}) | loss {info['loss']:.5f}", flush=True)
    if not done.exists():
        r.csv(folder / "loss.csv", pd.DataFrame(trace))
        r.record(done, {p: r.digest(folder / p) for p in ("latest.pth", "loss.csv")})
    return model.eval()


def fit_correction(ctx, model, folder):
    import run_a_position_correction as pos

    for name in ("scores", "fits"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    work, paths = [], {}
    for c, label in enumerate(ctx.labels):
        columns, genes, thresholds = pos.train_columns(ctx, c)
        groups = pos.region.groups(ctx.train_layout, c, ctx.min_cells)
        r.require(len(columns) > 0 and len(groups) >= 2 * pos.FOLDS, f"{label}: insufficient fit support")
        work.append((c, groups, columns, genes, thresholds))
        for seed in pos.TRAIN_DRAWS:
            path = folder / "scores" / f"train_{seed}_c{c}.npz"
            pos.score_cache(ctx, model, c, ctx.train_layout, seed, path)
            paths["train", seed, c] = path
            print(f"Position correction train cache | {label} | seed {seed}", flush=True)
    selection = folder / "selected_config.json"
    if not selection.exists():
        r.record(selection, dict(cap=pos.choose_config(ctx, work, paths, folder)))
    cap = r.meta(selection)["cap"]
    r.require(cap in pos.CAPS, "Invalid position cap")
    return pos.final_models(ctx, work, paths, folder, cap), cap


def save_prediction(folder, inputs, method, seed, x, signature):
    x = r.counts(x)
    r.require(x.shape == (len(inputs.target), len(inputs.genes)), "Invalid output dimensions")
    path = folder / f"{method}_{seed}.npz"
    r.save(path, expression=x, ids=inputs.target.index.to_numpy(dtype=str), genes=inputs.genes,
           xy=inputs.target[["x", "y"]].to_numpy(), labels=inputs.target.cell_type.to_numpy(dtype=str),
           block=inputs.target.block.to_numpy(dtype=str), seed=seed, method=method, signature=signature)
    return path


def prediction(folder, inputs, method, seed, signature):
    data = r.read(folder / f"{method}_{seed}.npz")
    expected = dict(ids=inputs.target.index, genes=inputs.genes, xy=inputs.target[["x", "y"]],
                    labels=inputs.target.cell_type, block=inputs.target.block, seed=seed, method=method,
                    signature=signature)
    for key, item in expected.items():
        np.testing.assert_array_equal(data[key], item, err_msg=f"{method} {seed}: {key}")
    x = data["expression"]
    r.require(x.shape == (len(inputs.target), len(inputs.genes)) and x.dtype.kind in "iu" and (x >= 0).all(),
              f"{method} {seed}: invalid integer counts")
    return x


def cw_draws(inputs, ctx, model, correction, folder, signature):
    import run_a_position_correction as pos

    scores = folder / "test_scores"
    scores.mkdir(exist_ok=True)
    audit = []
    for seed in m.DRAW:
        base = np.full((len(inputs.target), len(inputs.genes)), -1, dtype=np.int32)
        adjusted = base.copy()
        for c, label in enumerate(inputs.labels):
            path = scores / f"draw_{seed}_c{c}.npz"
            rows, z = pos.score_cache(ctx, model, c, ctx.target_layout, seed, path)
            np.testing.assert_array_equal(rows, np.flatnonzero(inputs.target.cell_type.eq(label)))
            base[rows], adjusted[rows], (shift, absmax, edited) = pos.decode_pair(
                ctx, c, ctx.target_layout, rows, z, correction)
            np.testing.assert_array_equal(base[rows], ctx.priors[c].decode(z))
            _, zero_cap, _ = pos.decode_pair(ctx, c, ctx.target_layout, rows, z, {})
            np.testing.assert_array_equal(base[rows], zero_cap)
            audit.append(dict(seed=seed, cell_type=label, cells=len(rows), changed_entries=edited,
                              shift_mean=shift, shift_max_abs=absmax, paired_score_sha256=r.digest(path)))
        for method, x in ((m.AC, base), (m.A, adjusted)):
            save_prediction(folder, inputs, method, seed, x, signature)
        print(f"CW paired generation | seed {seed} complete", flush=True)
    r.csv(folder / "cw_pairing.csv", pd.DataFrame(audit))


def external_draws(inputs, args, folder, signature, method):
    if method == m.SRT:
        local = folder / "srtsim"
        near = r.neighbors(inputs.train, inputs.target, 3)
        r.run_srtsim(SimpleNamespace(rscript=args.srt_rscript), local, inputs.train, inputs.target, inputs.raw, near)
        for seed in m.DRAW:
            x = r.external_prediction(local / f"prediction_{seed}.npz", inputs.target, inputs.genes, method, signature)
            save_prediction(folder, inputs, method, seed, x, signature)
        return
    train = inputs.train.groupby(["section", "cell_type"]).indices
    target = inputs.target.groupby(["section", "cell_type"]).indices
    for n, key in enumerate(sorted(target)):
        print(f"scDesign3 group {n+1}/{len(target)} | {key[1]} | fit log scdesign3_{n:03}/fit.log", flush=True)
        design.fit_group((folder / f"scdesign3_{n:03}", key, n, train[key], target[key]), args.design_rscript,
                         args.cores, inputs.train, inputs.target, inputs.raw, inputs.genes)
    for seed in m.DRAW:
        x = np.full((len(inputs.target), len(inputs.genes)), -1, dtype=np.int32)
        for n, key in enumerate(sorted(target)):
            rows = target[key]
            x[rows] = np.fromfile(folder / f"scdesign3_{n:03}" / f"draw_{seed}.bin",
                                  dtype="<i4").reshape(len(rows), len(inputs.genes))
        save_prediction(folder, inputs, method, seed, x, signature)


def record_draw_stage(folder, methods, inputs, signature):
    for method, seed in itertools.product(methods, m.DRAW):
        prediction(folder, inputs, method, seed, signature)
    names = [f"{method}_{seed}.npz" for method, seed in itertools.product(methods, m.DRAW)]
    if m.A in methods:
        names += ["cw_pairing.csv"]
    r.record(folder / f"{methods[0]}_complete.json", {name: r.digest(folder / name) for name in names})


def preflight(args, inputs):
    import torch
    import run_cw_position_probability as prob
    import v3_brain_fig2 as figures

    prob.reading.configure_torch()
    versions = r.versions(SimpleNamespace(external=[m.SRT], rscript=args.srt_rscript))
    version = subprocess.check_output([args.design_rscript, "-e",
                                       'suppressPackageStartupMessages(library(scDesign3)); cat(as.character(packageVersion("scDesign3")))'],
                                      text=True).strip()
    r.require(version == "1.8.0" and versions[m.SRT] == "0.99.7", "Unexpected baseline versions")
    checked_manifest(args.reuse, "results_complete.json")
    for tissue in ("breast", "colorectal"):
        checked_manifest(args.reuse / tissue, "spatial_metrics_complete.json")
    is_gpu = args.device.startswith("cuda")
    device = "cpu" if args.action == "check" and is_gpu and not torch.cuda.is_available() else args.device
    ctx = cw_context(inputs, device, args.gen_batch)
    if args.action == "check":
        restart_probe(ctx, args.out)
        subprocess.run([args.design_rscript, str(design.R_FILE), "check"], check=True)
        with TemporaryDirectory(dir=args.out) as scratch:
            near = r.neighbors(inputs.train, inputs.target, 3)
            r.run_srtsim(SimpleNamespace(rscript=args.srt_rscript), Path(scratch) / "srt", inputs.train,
                         inputs.target, inputs.raw, near, probe=True)
    sources = [__file__, prep.__file__, figures.__file__, r.__file__, m.__file__, design.__file__, design.R_FILE,
               r.SRT_ENTRY, prob.__file__, prob.pos.__file__, prob.spatial.__file__, prob.reading.__file__,
               prob.continuation.__file__, r.PROJECT / "run_cw_xenium.py"]
    spec = dict(brain_preanalysis=str(args.preanalysis.resolve()), brain_sha256=r.digest(args.preanalysis / "results_complete.json"),
                brain_protocol_sha256=r.digest(args.preanalysis / "protocol.json"),
                reuse=str(args.reuse.resolve()), reuse_sha256=r.digest(args.reuse / "results_complete.json"),
                train_cells=len(inputs.train), validation_cells=len(inputs.layouts["validation"]),
                test_cells=len(inputs.target), fit=CW_CONFIG, spatial_steps=SPATIAL_STEPS, gen_batch=args.gen_batch,
                train_seed=TRAIN_SEED, generation_seeds=list(m.DRAW), methods=list(MODELS), labels=inputs.labels,
                srt=dict(version=versions[m.SRT], neighbors=3, nn_func="ransam", rr=1, domain="cell_type"),
                scDesign3=dict(version=version, cores=args.cores), shrinkage=SHRINKAGE, device=device.split(":")[0],
                r_env=dict(srt=args.srt_rscript, design=args.design_rscript, libraries=os.environ.get("R_LIBS_USER")),
                torch=str(torch.__version__), input_scale="raw_counts", held_counts_given_to_models=False)
    print(f"Brain preflight passed | {len(inputs.train):,} train | {len(inputs.target):,} test | "
          f"{len(inputs.genes)} genes | radius {ctx.train_layout.radius:.2f} µm | device {device}", flush=True)
    return ctx, spec, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run"))
    parser.add_argument("--preanalysis", type=Path, required=True)
    parser.add_argument("--reuse", type=Path, default=OUT / "reuse")
    parser.add_argument("--out", type=Path, default=OUT / "brain_benchmark")
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda:0"))
    parser.add_argument("--srt-rscript", default=str(r.PROJECT / ".spatial_contrast_r_env/bin/Rscript"))
    parser.add_argument("--design-rscript", default=str(r.PROJECT /
                        "runs/xenium_coexp_calibration_20261115_190348/r-env/bin/Rscript"))
    parser.add_argument("--cores", type=int, default=int(os.environ.get("SPATIAL_THREADS", "4")))
    parser.add_argument("--gen-batch", type=int, default=64)
    args = parser.parse_args()
    r.require(args.cores > 0 and args.gen_batch > 0, "Batch size and thread count must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = brain_inputs(args.preanalysis)
    ctx, spec, code = preflight(args, inputs)
    if args.action == "check":
        return
    import v3_brain_fig2 as figures

    freeze(args.out / "experiment_manifest.json", spec, code)
    signature = r.digest(args.out / "experiment_manifest.json")
    generated = args.out / "generated"
    generated.mkdir(exist_ok=True)
    for methods in ((DESIGN,), (m.SRT,), (m.AC, m.A)):
        marker = f"{methods[0]}_complete.json"
        if (generated / marker).exists():
            checked_manifest(generated, marker)
            print(f"Reusing complete generation stage {methods}", flush=True)
            continue
        if m.AC in methods:
            restart_probe(ctx, args.out)
            source = train(ctx, args.out, signature, "pretrain", CW_CONFIG["steps"])
            model = train(ctx, args.out, signature, "spatial", SPATIAL_STEPS, source)
            correction, cap = fit_correction(ctx, model, args.out / "position")
            print(f"Position correction training-only cap {cap:g}", flush=True)
            cw_draws(inputs, ctx, model, correction, generated, signature)
        else:
            external_draws(inputs, args, generated, signature, methods[0])
        record_draw_stage(generated, methods, inputs, signature)

    # Read held-out expression only after all four methods' aligned count draws pass.
    data = {(method, seed): prediction(generated, inputs, method, seed, signature)
            for method, seed in itertools.product(MODELS, m.DRAW)}
    result = args.out / "evaluation"
    result.mkdir(exist_ok=True)
    if (result / "evaluation_complete.json").exists():
        checked_manifest(result, "evaluation_complete.json")
    else:
        figures.evaluate(result, inputs, data, args.reuse)
        r.record(result / "evaluation_complete.json",
                 {p.name: r.digest(p) for p in sorted(result.iterdir()) if p.is_file()})
    r.record(args.out / "results_complete.json", {
        p.relative_to(args.out).as_posix(): r.digest(p)
        for p in [args.out / "experiment_manifest.json", *generated.glob("*_complete.json"),
                  result / "evaluation_complete.json"]
    })
    print(f"Results complete: {args.out}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("RGL_USE_NULL", "TRUE")
    main()
