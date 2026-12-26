"""Breast Xenium, fixed-layout spatial expression simulation with CW 0.05."""

import argparse
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import anndata as ad
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
import torch
from torch import nn

from evaluate_spatial_correlations import pair_metrics, pearson_matrix
from run_cw_xenium import CountPrior, GeneTransformer, ddim, noise_coeff, torch_rng
from run_joint_countsdiff import atomic_save, stable_seed
from spatial_expression_benchmark import (
    GENERATION_SEEDS, RAW, TRAIN_SEEDS, freeze_config, labels_and_quotas,
    reference_hash, values, write_h5ad, write_json,
)


SERVER = Path("/data3/rhy/xenium_three_method_v1/breast")
ARMS = ("A", "B", "C0", "C1", "C2", "C3")
COMPARISONS = (("B","A"), ("C1","C0"), ("C2","C0"), ("C3","C0"), ("C3","C1"),
               ("C3","C2"), ("C3","B"), ("C0","A"))
MODEL_KEYS = ("width", "layers", "heads", "lr", "batch_size", "steps", "reverse_steps")
PROTOCOL = 1


def require(ok, message):
    if not ok:
        raise ValueError(message)


def json_at(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_csv(frame, path):
    with TemporaryDirectory(dir=path.parent) as scratch:
        tmp = Path(scratch) / path.name
        frame.to_csv(tmp, index=False)
        tmp.replace(path)


@contextmanager
def run_lock(directory):
    # flock is released automatically after a crash on the Linux server.
    import os
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a+b") as file:
        if os.name == "nt":
            import msvcrt
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Another process is using {directory}") from error
        yield


def cw_baseline(report, reference, seeds):
    path = report / "benchmark_config.json"
    official = json_at(path)
    reference = (reference or Path(official["source_reference"])).resolve()
    digest = reference_hash(reference)
    registration_path = Path(official["inputs"][0]).resolve() / "experiment.json"
    registration = json_at(registration_path)
    require(official["dataset"] == "breast" and official["split"] == "test"
            and official["reference_sha256"] == digest == registration["data_sha256"]
            and registration.get("dataset") == "breast" and registration.get("shrinkage") == .05
            and registration.get("condition_keys") == ["cell_type"],
            "Expected the breast reference and the registered cluster-conditioned CW 0.05")
    root = Path(registration.get("sample_root", registration_path.parent)).resolve()
    manifests = [path, registration_path]
    fit = registration
    if "legacy_baseline_sha256" in registration:
        sweep_path = root.parent / "shrinkage_experiment.json"
        sweep = json_at(sweep_path)
        fit_path = Path(sweep["baseline"]).resolve() / "experiment.json"
        require(root.name == "alpha_0.05" and sweep.get("dataset") == "breast"
                and sweep["baseline_sha256"] == registration["legacy_baseline_sha256"]
                == reference_hash(fit_path) and .05 in sweep["new_shrinkages"],
                f"Unable to verify the legacy CW 0.05 registration: {root}")
        manifests.extend([sweep_path, fit_path])
        fit = json_at(fit_path)
    require(fit["dataset"] == "breast" and fit["data_sha256"] == digest
            and fit["training_diffusion_steps"] == 1000 and fit["sampler"] == "DDIM eta=0"
            and set(seeds) <= (set(fit["train_seeds"]) & set(registration["train_seeds"]))
            and tuple(registration["generation_seeds"]) == GENERATION_SEEDS["val"],
            "Baseline weights or sampler configuration do not match the registered experiment")
    return reference, root, fit, dict(reference_sha256=digest,
                                       manifests={str(p): reference_hash(p) for p in manifests})


@dataclass
class Layout:
    obs: pd.DataFrame
    xy: np.ndarray
    cluster: np.ndarray
    block: np.ndarray
    block_names: np.ndarray
    radius: float
    grid_origin: np.ndarray
    block_size: float
    pos: np.ndarray
    env: np.ndarray
    interior: np.ndarray


def obs_layout(ref, labels, split, sizes):
    rows = np.flatnonzero(ref.obs.split.eq(split).to_numpy())
    obs = ref.obs.iloc[rows][["x", "y", "cell_type", "split_group"]].copy()
    obs["cell_type"] = obs.cell_type.astype(str)
    obs["split_group"] = obs.split_group.astype(str)
    if split != "train" and sizes is not None:
        # Select whole blocks with a frozen, expression-independent order.
        blocks = sorted(obs.split_group.unique(), key=lambda b: sha256(f"{split}:{b}:701".encode()).digest())
        keep = obs.split_group.isin(blocks[:sizes]).to_numpy()
        rows, obs = rows[keep], obs.iloc[keep].copy()
    require(len(obs) > 0, f"Empty {split} layout")
    obs["reference_cell_id"] = obs.index.astype(str)
    obs.index = pd.Index(obs.reference_cell_id, name=None)
    xy = obs[["x", "y"]].to_numpy(dtype=np.float64)
    require(np.isfinite(xy).all(), "Invalid reference coordinates")
    cluster = pd.Categorical(obs.cell_type, categories=labels).codes.astype(int)
    require((cluster >= 0).all(), f"Unknown cluster in {split}")
    blocks, block = np.unique(obs.split_group.to_numpy(dtype=str), return_inverse=True)
    return rows, obs, xy, cluster, block, blocks


def neighborhood(xy, cluster, types, radius):
    tree = cKDTree(xy)
    output = np.zeros((len(xy), 2 * (types + 2)), dtype=np.float32)
    for start in range(0, len(xy), 2048):
        stop = min(start + 2048, len(xy))
        neighbors = tree.query_ball_point(xy[start:stop], 2 * radius, workers=1)
        for i, ids in enumerate(neighbors, start):
            ids = np.asarray(ids, dtype=int)
            ids = ids[ids != i]
            distances = np.linalg.norm(xy[ids] - xy[i], axis=1)
            for j, members in enumerate((ids[distances <= radius], ids)):
                offset = j * (types + 2)
                if len(members):
                    output[i, offset:offset+types] = np.bincount(cluster[members], minlength=types) / len(members)
                output[i, offset+types:offset+types+2] = (np.log1p(len(members)), not len(members))
    return output


def make_layout(data, types, center, length, radius, origin, block_size):
    _, obs, xy, cluster, block, names = data
    position = ((xy - center) / length).astype(np.float32)
    env = neighborhood(xy, cluster, types, radius)
    # Each coarse block is an original rectangular spatial tile.
    distance = (xy - origin) % block_size
    interior = (np.minimum(distance, block_size - distance) >= 2 * radius).all(axis=1)
    obs["block_interior"] = interior
    return Layout(obs, xy, cluster, block, names, radius, origin, block_size, position, env, interior)


def read_raw(ref, rows):
    raw = values(ref.X[rows], RAW)
    return raw.astype(np.int32 if raw.max() <= np.iinfo(np.int32).max else np.int64)


def source_model(fit, checkpoint, panel, clusters):
    source = GeneTransformer(panel, clusters, fit["width"], fit["layers"], fit["heads"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(state["step"] == fit["steps"], f"Incomplete CW source checkpoint: {checkpoint}")
    source.load_state_dict(state["model"], strict=True)
    return source.eval()


class SpatialTransformer(GeneTransformer):
    def __init__(self, source, fit, panel, clusters, arm, env_width):
        super().__init__(panel, clusters, fit["width"], fit["layers"], fit["heads"])
        self.load_state_dict(source.state_dict(), strict=True)
        pos, env = self.branch(2, fit["width"]), self.branch(env_width, fit["width"])
        self.pos = pos if arm in ("C1", "C3") else None
        self.env = env if arm in ("C2", "C3") else None

    @staticmethod
    def branch(inputs, width):
        model = nn.Sequential(nn.Linear(inputs, 32), nn.SiLU(), nn.Linear(32, width))
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
        return model

    def forward(self, x, t, cluster, active, features=None):
        if self.pos is None and self.env is None:
            return super().forward(x, t, cluster, active)
        position, environment = features
        angle = torch.pi * t
        context = self.cluster.weight[cluster] + self.time(torch.stack((angle.sin(), angle.cos()), -1))
        if self.pos is not None:
            context = context + self.pos(position)
        if self.env is not None:
            context = context + self.env(environment)
        tokens = self.value(x.unsqueeze(-1)) + self.gene(active) + context[:, None, :]
        tokens = torch.cat((context[:, None, :], tokens), dim=1)
        for layer in self.blocks:
            tokens = layer(tokens)
        return self.readout(tokens[:, 1:]).squeeze(-1)


def feature_tensors(layout, ids, device):
    return tuple(torch.as_tensor(feature[ids], device=device) for feature in (layout.pos, layout.env))


def build_arm(source, context, arm, seed):
    torch.manual_seed(stable_seed(seed, 177))
    model = SpatialTransformer(source, context.fit, len(context.genes), len(context.labels),
                               arm, context.train_layout.env.shape[1])
    return model.to(context.device)


def train_arm(context, source, seed, arm, directory, stop_at=None):
    directory.mkdir(parents=True, exist_ok=True)
    model = build_arm(source, context, arm, seed)
    device = context.device
    checkpoint = directory / "checkpoint.pth"
    limit = min(context.steps, stop_at) if stop_at is not None else context.steps
    step, trace = 0, []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        step, trace = state["step"], state["trace"]
        require(state["arm"] == arm and state["seed"] == seed and step == len(trace) <= context.steps,
                f"Invalid resume state: {checkpoint}")
    else:
        c = next(i for i, p in enumerate(context.priors) if p.active.size)
        active = torch.as_tensor(context.priors[c].active)
        position, environment = feature_tensors(context.train_layout, context.train_groups[c][:1], "cpu")
        x = torch.linspace(-1, 1, len(active))[None]
        t = torch.tensor([.61])
        model.eval()
        source.cpu()
        with torch.inference_mode():
            torch.testing.assert_close(model.cpu()(x, t, c, active, (position, environment)),
                                       source(x, t, c, active), rtol=0, atol=0)
        model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=context.fit["lr"])
    if step:
        optimizer.load_state_dict(state["optimizer"])
    model.train()
    sizes = np.array([p.n if p.active.size else 0 for p in context.priors])
    probabilities = sizes / sizes.sum()
    active = [torch.as_tensor(p.active, device=device) for p in context.priors]
    for i in range(step, limit):
        rng = np.random.default_rng(stable_seed(seed, i + context.fit["steps"], 12))
        c = int(rng.choice(len(sizes), p=probabilities))
        sample = rng.integers(sizes[c], size=context.fit["batch_size"])
        ids = context.train_groups[c][sample]
        prior = context.priors[c]
        normal, _ = prior.encode(context.train_raw[ids], rng)
        clean = torch.as_tensor(prior.transform(normal, "CW"), dtype=torch.float32, device=device)
        gen = torch_rng(device, seed, i + context.fit["steps"], 13)
        t = torch.randint(1, 1001, (len(ids),), device=device, generator=gen).float() / 1000
        noise = torch.randn(clean.shape, device=device, generator=gen)
        alpha, sigma = (a[:, None] for a in noise_coeff(t))
        features = feature_tensors(context.train_layout, ids, device)
        pred = model(alpha * clean + sigma * noise, t, c, active[c], features)
        loss = (pred - (alpha * noise - sigma * clean)).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        trace.append(dict(step=i+1, cluster=context.labels[c], loss=loss.item(), grad=grad.item()))
        # Each update's random draws are derived from its index. The Transformer has no dropout.
        if (i + 1) % context.checkpoint_every == 0 or i + 1 == limit:
            atomic_save(dict(arm=arm, seed=seed, step=i+1, model=model.state_dict(),
                             optimizer=optimizer.state_dict(), trace=trace), checkpoint)
            print(f"{seed} {arm}: {i+1}/{context.steps}, loss {loss.item():.6f}", flush=True)
    atomic_csv(pd.DataFrame(trace), directory / "loss.csv")
    return model.eval()


@torch.inference_mode()
def draw_counts(context, model, c, n, rng, layout=None, ids=None):
    prior = context.priors[c]
    active = torch.as_tensor(prior.active, device=context.device)
    initial = rng.standard_normal((n, len(active)), dtype=np.float32)
    batches = []
    for start in range(0, n, context.gen_batch):
        end = min(n, start + context.gen_batch)
        noise = torch.as_tensor(initial[start:end], device=context.device)
        features = None if layout is None else feature_tensors(layout, ids[start:end], context.device)
        h0 = ddim(model, noise, c, active, context.fit["reverse_steps"], features) if len(active) else noise
        batches.append(prior.decode(prior.restore(h0.cpu().double().numpy(), "CW")))
    return np.concatenate(batches)


def get_pool(context, source, seed, split, draw, layout, directory):
    slot = GENERATION_SEEDS[split].index(draw)
    original_draw = GENERATION_SEEDS["val"][slot]
    original = context.root / f"seed_{seed}/CW_{original_draw}.h5ad"
    pool = ad.read_h5ad(original)
    uns = pool.uns
    require(pool.var_names.equals(context.genes) and pool.obs_names.is_unique
            and uns.get("method") == "CW" and uns.get("shrinkage") == .05
            and uns.get("train_seed") == seed and uns.get("generation_seed") == original_draw
            and uns.get("reverse_steps") == context.fit["reverse_steps"],
            f"Unexpected CW pool: {original}")
    types = pool.obs.cell_type.astype(str).to_numpy()
    require(set(types) == set(context.labels), f"Unexpected clusters in {original}")
    output, origins = [], []
    for c, label in enumerate(context.labels):
        n = int(np.count_nonzero(layout.cluster == c))
        if not n:
            continue
        candidates = np.flatnonzero(types == label)
        # Disjoint rows of the existing pool for validation and test.
        permutation = np.random.default_rng(stable_seed(seed, original_draw, c, 23)).permutation(candidates)
        old_ids = np.array_split(permutation, 2)[split == "test"][:n]
        rows = values(pool.X[old_ids], RAW)
        row_ids = [f"{original_draw}:{name}" for name in pool.obs_names[old_ids]]
        if len(rows) < n:
            path = directory / f"pool_extra_{draw}_{c}.npz"
            if not path.exists():
                rng = np.random.default_rng(stable_seed(seed, draw, c, 805))
                extra = draw_counts(context, source.to(context.device), c, n - len(rows), rng)
                with TemporaryDirectory(dir=directory) as scratch:
                    temporary = Path(scratch) / path.name
                    np.savez_compressed(temporary, counts=extra)
                    temporary.replace(path)
            with np.load(path, allow_pickle=False) as saved:
                extra = saved["counts"]
            require(extra.shape == (n-len(rows), len(context.genes)), f"Invalid cached pool supplement: {path}")
            rows = np.concatenate([rows, extra])
            row_ids.extend(f"extra:{split}:{draw}:{c}:{i}" for i in range(len(extra)))
        output.append(rows)
        origins.extend(row_ids)
    return np.concatenate(output), np.asarray(origins, dtype=str)


def pca_fit(raw):
    x = np.log1p(raw.astype(np.float64))
    center = x.mean(axis=0)
    x -= center
    eigen, vectors = np.linalg.eigh(x.T @ x / max(len(x)-1, 1))
    keep = np.flatnonzero(eigen > max(eigen[-1], 1.) * 1e-12)[-10:][::-1]
    require(len(keep) > 0, "No variable training genes for PCA placement")
    basis = vectors[:, keep]
    return center, basis, x @ basis


def spatial_anchors(context, layout):
    neighbors = {}
    for c, train_ids in enumerate(context.train_groups):
        target_ids = np.flatnonzero(layout.cluster == c)
        if not len(target_ids):
            continue
        k = min(32, len(train_ids))
        distance, indices = cKDTree(context.train_layout.xy[train_ids]).query(layout.xy[target_ids], k=k)
        distance, indices = distance.reshape(-1, k), indices.reshape(-1, k)
        scores = context.train_scores[train_ids]
        neighbors[c] = (target_ids, distance, scores[indices], scores.mean(axis=0))
    return neighbors


def match_indices(expected, samples):
    n = len(expected)
    if n <= 1200:
        target, candidate = linear_sum_assignment(cdist(expected, samples, metric="sqeuclidean"))
    else:
        # Sparse matching for large clusters. A rank-ordered edge per target
        # guarantees that a complete one-to-one assignment is feasible.
        k = min(48, n)
        near = cKDTree(samples).query(expected, k=k)[1]
        axis = np.argmax(expected.var(axis=0) + samples.var(axis=0))
        fallback = np.empty(n, dtype=int)
        fallback[np.argsort(expected[:, axis], kind="stable")] = np.argsort(samples[:, axis], kind="stable")
        cols = np.concatenate([near, fallback[:, None]], axis=1)
        keys = np.unique((np.arange(n)[:, None] * n + cols).ravel())
        rows, cols = np.divmod(keys, n)
        cost = np.square(expected[rows] - samples[cols]).sum(axis=1) + 1e-12
        target, candidate = min_weight_full_bipartite_matching(csr_matrix((cost, (rows, cols)), shape=(n, n)))
    order = np.empty(n, dtype=int)
    order[target] = candidate
    np.testing.assert_array_equal(np.sort(order), np.arange(n))
    return order


def placement(context, layout, anchors, pool, random_key, settings=None):
    order = np.empty(len(layout.xy), dtype=int)
    offset = 0
    distance = np.zeros(len(order))
    influence = np.zeros(len(order))
    for c, (ids, d, scores, cluster_mean) in anchors.items():
        n = len(ids)
        window = slice(offset, offset + n)
        if settings is None:
            indices = np.random.default_rng(stable_seed(*random_key, c, 401)).permutation(n)
        else:
            weights = np.exp(-.5 * np.square(d / settings["bandwidth_um"]))
            strength = weights.sum(axis=1)
            shrink = settings["shrink"]
            expected = (np.einsum("ij,ijk->ik", weights, scores) + shrink * cluster_mean) / (strength[:, None] + shrink)
            sample = (np.log1p(pool[window]) - context.pca_center) @ context.pca_basis
            indices = match_indices(expected, sample)
            distance[ids] = d[:, 0]
            influence[ids] = strength / (strength + shrink)
        order[ids] = indices + offset
        offset += n
    np.testing.assert_array_equal(np.sort(order), np.arange(len(order)))
    return order, distance, influence


def generated_file(path, layout, genes, seed, split, draw, arm, counts=None, original=None):
    expect = dict(train_seed=seed, split=split, generation_seed=draw, method=arm, expression_scale=RAW)
    if path.exists():
        sample = ad.read_h5ad(path)
        require(sample.var_names.equals(genes) and sample.obs_names.equals(layout.obs.index)
                and all(sample.uns.get(key) == value for key, value in expect.items())
                and sample.obs.reference_cell_id.astype(str).tolist() == layout.obs.reference_cell_id.tolist()
                and sample.obs.cell_type.astype(str).tolist() == layout.obs.cell_type.tolist()
                and sample.obs.split_group.astype(str).tolist() == layout.obs.split_group.tolist()
                and np.array_equal(sample.obsm["spatial"], layout.xy),
                f"Generated file differs from the frozen layout or run: {path}")
        raw = values(sample.X, RAW)
        if original is not None:
            np.testing.assert_array_equal(sample.obs.pool_row_id.astype(str), original)
            np.testing.assert_array_equal(raw, counts)
        return raw
    require(counts is not None, f"Missing generated counts for {path}")
    obs = layout.obs.copy()
    if original is not None:
        obs["pool_row_id"] = original
    values(counts, RAW)
    result = ad.AnnData(counts, obs=obs, var=pd.DataFrame(index=genes), uns=expect)
    result.obsm["spatial"] = layout.xy
    write_h5ad(path, result)
    return counts


def generate_c(context, model, layout, seed, split, draw, arm, directory):
    path = directory / f"{arm}_{draw}.h5ad"
    if path.exists():
        return generated_file(path, layout, context.genes, seed, split, draw, arm)
    parts = directory / f".{arm}_{draw}_parts"
    parts.mkdir(exist_ok=True)
    output = np.empty((len(layout.xy), len(context.genes)), dtype=np.int64)
    for c in range(len(context.labels)):
        ids = np.flatnonzero(layout.cluster == c)
        if not len(ids):
            continue
        shard = parts / f"cluster_{c}.npy"
        if not shard.is_file():
            rng = np.random.default_rng(stable_seed(seed, draw, c, 902))
            counts = draw_counts(context, model, c, len(ids), rng, layout, ids)
            with TemporaryDirectory(dir=parts) as temp:
                temporary = Path(temp) / shard.name
                np.save(temporary, counts, allow_pickle=False)
                temporary.replace(shard)
        counts = np.load(shard, allow_pickle=False)
        require(counts.shape == (len(ids), len(context.genes)) and np.issubdtype(counts.dtype, np.integer),
                f"Invalid cluster generation cache: {shard}")
        output[ids] = counts
    result = generated_file(path, layout, context.genes, seed, split, draw, arm, output)
    for c in np.unique(layout.cluster):
        (parts / f"cluster_{c}.npy").unlink()
    if not any(parts.iterdir()):
        parts.rmdir()
    return result


def group_levels(layout, raw, ntypes, min_cells, rows=None):
    rows = np.ones(len(raw), dtype=bool) if rows is None else rows
    keys = layout.block[rows] * ntypes + layout.cluster[rows]
    counts = np.bincount(keys, minlength=len(layout.block_names)*ntypes)
    shape = (len(layout.block_names), ntypes, raw.shape[1])
    mean, detected = np.zeros(shape), np.zeros(shape)
    np.add.at(mean.reshape(-1, raw.shape[1]), keys, raw[rows])
    np.add.at(detected.reshape(-1, raw.shape[1]), keys, raw[rows] > 0)
    divisor = np.maximum(counts, 1).reshape(*shape[:2], 1)
    n = counts.reshape(shape[:2])
    valid = n >= min_cells
    valid &= valid.sum(axis=0) >= 2
    return detected / divisor, mean / divisor, n, valid


def block_center(levels, supported, weights):
    weight = (supported * weights[:, None])[:, :, None]
    return levels - (levels * weight).sum(axis=0) / np.maximum(weight.sum(axis=0), 1)


def spatial_region_error(real, synthetic, n, support, genes, weights=None):
    weights = np.ones(len(n)) if weights is None else weights
    support = support & (weights[:, None] > 0)
    support &= support.sum(axis=0) >= 2
    valid = support[:, :, None] & genes[None, :, :]
    errors = [np.abs(synthetic - real),
              np.abs(block_center(synthetic, support, weights) - block_center(real, support, weights))]
    rows = []
    for error in errors:
        w = (valid * weights[:, None, None]).astype(float)
        den = w.sum(axis=(0, 2))
        available = den > 0
        macro = np.mean((error*w).sum(axis=(0, 2))[available] / den[available]) if available.any() else np.nan
        cell_weights = w * n[:, :, None]
        weighted = (error*cell_weights).sum() / cell_weights.sum() if cell_weights.sum() else np.nan
        rows.append((macro, weighted))
    return rows


def select_genes(context):
    train = context.train_raw
    features = group_levels(context.train_layout, train, len(context.labels), context.min_cells)
    p, _, _, keep = features
    detection = np.stack([(train[ids] > 0).mean(axis=0) for ids in context.train_groups])
    variable = np.stack([train[ids].max(axis=0) > train[ids].min(axis=0) for ids in context.train_groups])
    main = (.05 <= detection) & (detection <= .95) & variable
    require(main.any(), "No training genes meet the primary detection window")
    centered = block_center(p, keep, np.ones(len(keep)))
    strength = np.sqrt((centered**2 * keep[:, :, None]).sum(axis=0) / np.maximum(keep.sum(axis=0)[:, None], 1))
    table = pd.DataFrame(dict(cluster=np.repeat(context.labels, len(context.genes)),
                              gene=np.tile(context.genes, len(context.labels)), train_detection=detection.ravel(),
                              primary=main.ravel(), train_variable=variable.ravel(),
                              train_spatial_sd=strength.ravel(),
                              training_blocks=np.repeat(keep.sum(axis=0), len(context.genes))))
    candidates = table[table.primary & (table.training_blocks >= 2)]
    require(len(candidates) >= 2, "Need at least two training-supported cluster-gene pairs for the maps")
    ranked = candidates.sort_values(["train_spatial_sd", "cluster", "gene"], ascending=[False, True, True])
    chosen = ranked.iloc[[0, -1]][["cluster", "gene"]].to_dict("records")
    return main, variable, table, chosen


def pair_bins(layout, cap):
    edges = layout.radius * np.array([0, 1, 2, 4, 8])
    result = []
    for block, label in enumerate(layout.block_names):
        ids = np.flatnonzero(layout.block == block)
        pairs = cKDTree(layout.xy[ids]).query_pairs(edges[-1], output_type="ndarray")
        if not len(pairs):
            continue
        dist = np.linalg.norm(layout.xy[ids[pairs[:, 0]]] - layout.xy[ids[pairs[:, 1]]], axis=1)
        bins = np.searchsorted(edges[1:], dist, side="left")
        for j in range(len(edges)-1):
            select = np.flatnonzero(bins == j)
            available = len(select)
            if available > cap:
                select = np.random.default_rng(stable_seed(block, j, 772)).choice(select, cap, replace=False)
            if len(select):
                result.append((label, edges[j], edges[j+1], available, ids[pairs[select]]))
    return result


def variogram(x, residual, genes, bins):
    records = []
    for block, low, high, available, pairs in bins:
        for tag, values_ in (("log1p_raw", x), ("minus_train_cluster_mean", residual)):
            total = np.zeros(x.shape[1])
            for start in range(0, len(pairs), 2048):
                pair = pairs[start:start+2048]
                difference = values_[pair[:, 0]] - values_[pair[:, 1]]
                total += np.square(difference, dtype=np.float64).sum(axis=0)
            records.append(pd.DataFrame(dict(block=block, distance_low_um=low, distance_high_um=high,
                                            pairs=len(pairs), available_pairs=available, gene=genes,
                                            feature=tag, semivariance=total/(2*len(pairs)))))
    return pd.concat(records, ignore_index=True) if records else pd.DataFrame()


def grid_data(layout, raw, scale, cluster=None, minimum=10):
    xy = np.floor((layout.xy - layout.grid_origin) / (layout.block_size * scale)).astype(int)
    use = np.ones(len(raw), dtype=bool) if cluster is None else (layout.cluster == cluster)
    keys, ids, n = np.unique(xy[use], axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(keys), raw.shape[1]))
    np.add.at(sums, ids, raw[use])
    keep = n >= minimum
    return keys[keep], n[keep], sums[keep]/n[keep, None]


def grid_metrics(real, synthetic, genes, scale):
    def upper_mask(y):
        k = min(len(y)-1, max(1, int(np.ceil(len(y)*.2))))
        ordered = np.sort(y)
        lo, hi = ordered[-k-1], ordered[-k]
        return y >= hi if hi > lo else None

    records = []
    for g, name in enumerate(genes):
        a, b = real[:, g], synthetic[:, g]
        real_variable = len(a) >= 4 and np.ptp(a) > 0
        joint = real_variable and np.ptp(b) > 0
        u = upper_mask(a) if real_variable else None
        v = upper_mask(b) if joint else None
        records.append(dict(gene=name, grid_scale=scale, grid_bins=len(a), real_variable=real_variable,
                            mean_count_mae=np.abs(a-b).mean() if len(a) else np.nan,
                            pearson=np.corrcoef(a, b)[0, 1] if joint else np.nan,
                            real_high_defined=u is not None,
                            high_dice=(2*np.count_nonzero(u&v)/(u.sum()+v.sum())
                                       if u is not None and v is not None else np.nan)))
    return pd.DataFrame(records)


class Scorer:
    def __init__(self, context, layout, truth):
        self.ctx, self.layout, self.truth = context, layout, truth
        masks = (None, layout.interior, ~layout.interior)
        self.subsets = dict(zip(("all", "interior", "edge"), masks))
        self.real = {key: group_levels(layout, truth, len(context.labels), context.min_cells, mask)
                     for key, mask in self.subsets.items()}
        n, support = self.real["all"][2:]
        require(np.any(support[:, :, None] & context.primary[None, :, :]),
                "No primary blocks: need at least two blocks with sufficient cells in a supported cluster")
        self.bins = pair_bins(layout, context.pair_cap)
        self.grids = {s: grid_data(layout, truth, s) for s in (1., .5)}
        logged = np.log1p(truth.astype(np.float64))
        self.real_variogram = variogram(logged, logged-context.train_log_mean[layout.cluster], context.genes, self.bins)

    def region(self, data, directory):
        summaries, details = [], []
        for part, mask in self.subsets.items():
            real_det, real_mean, n, valid = self.real[part]
            det, mean, _, _ = group_levels(self.layout, data, len(self.ctx.labels), self.ctx.min_cells, mask)
            for name, gene_mask in (("primary", self.ctx.primary), ("all_train_variable", self.ctx.variable)):
                for unit, real, gen in (("detection", real_det, det), ("mean_raw_counts", real_mean, mean)):
                    level, difference = spatial_region_error(real, gen, n, valid, gene_mask)
                    summaries.append(dict(subset=part, genes=name, unit=unit, level_macro=level[0],
                                          level_cell_weighted=level[1], contrast_macro=difference[0],
                                          contrast_cell_weighted=difference[1],
                                          supported_blocks=int((valid & gene_mask.any(axis=1)).any(axis=1).sum()),
                                          supported_clusters=int((valid.any(axis=0) & gene_mask.any(axis=1)).sum())))
            b, c, g = np.where((n >= self.ctx.min_cells)[:, :, None] & self.ctx.variable[None, :, :])
            weights = np.ones(len(n))
            details.append(pd.DataFrame(dict(subset=part, block=self.layout.block_names[b],
                 cluster=np.asarray(self.ctx.labels)[c], gene=self.ctx.genes[g], cells=n[b,c],
                 primary_gene=self.ctx.primary[c,g], used_for_contrasts=valid[b,c],
                 det_real=real_det[b,c,g], det_sim=det[b,c,g], mean_real=real_mean[b,c,g], mean_sim=mean[b,c,g],
                 det_centered_real=block_center(real_det, valid, weights)[b,c,g],
                 det_centered_sim=block_center(det, valid, weights)[b,c,g],
                 mean_centered_real=block_center(real_mean, valid, weights)[b,c,g],
                 mean_centered_sim=block_center(mean, valid, weights)[b,c,g])))
        pd.concat(details, ignore_index=True).to_csv(directory / "by_block_cluster_gene.csv.gz", index=False, compression="gzip")
        atomic_csv(pd.DataFrame(summaries), directory / "regional_summary.csv")
        return group_levels(self.layout, data, len(self.ctx.labels), self.ctx.min_cells)[0]

    def score(self, data, directory):
        directory.mkdir(parents=True, exist_ok=True)
        det = self.region(data, directory)
        clusters = []
        tri = np.triu_indices(len(self.ctx.genes), 1)
        for c, label in enumerate(self.ctx.labels):
            keep = self.layout.cluster == c
            if keep.sum() < 2:
                continue
            a, b = self.truth[keep], data[keep]
            stats, _, _ = pair_metrics(pearson_matrix(a)[tri], pearson_matrix(b)[tri])
            clusters.append(dict(cluster=label, cells=int(keep.sum()), correlation_mae=stats["mae"],
                                 correlation_coverage=stats["coverage"],
                                 zero_fraction_mae=np.abs((a == 0).mean(axis=0)-(b == 0).mean(axis=0)).mean(),
                                 total_count_w1=wasserstein_distance(a.sum(axis=1), b.sum(axis=1))))
        atomic_csv(pd.DataFrame(clusters), directory / "expression_by_cluster.csv")
        grids = []
        for s, (cells, _, real) in self.grids.items():
            ids, _, gen = grid_data(self.layout, data, s)
            np.testing.assert_array_equal(ids, cells)
            grids.append(grid_metrics(real, gen, self.ctx.genes, s))
        atomic_csv(pd.concat(grids, ignore_index=True), directory / "grid_by_gene.csv")
        logged = np.log1p(data.astype(np.float64))
        result = variogram(logged, logged-self.ctx.train_log_mean[self.layout.cluster], self.ctx.genes, self.bins)
        if not result.empty:
            result["real_semivariance"] = self.real_variogram.semivariance
            result["absolute_error"] = (result.semivariance-result.real_semivariance).abs()
            result.to_csv(directory / "variogram_by_gene.csv.gz", index=False, compression="gzip")
        return det


def sanity_check(scorer, directory, draws):
    real, _, n, support = scorer.real["all"]
    rows = []
    first = None
    for draw in draws:
        order = np.arange(len(scorer.truth))
        for c in range(len(scorer.ctx.labels)):
            ids = np.flatnonzero(scorer.layout.cluster == c)
            order[ids] = np.random.default_rng(stable_seed(draw, c, 333)).permutation(ids)
        shuffled = scorer.truth[order]
        if first is None:
            first = shuffled
        levels = group_levels(scorer.layout, shuffled, len(scorer.ctx.labels), scorer.ctx.min_cells)[0]
        error = spatial_region_error(real, levels, n, support, scorer.ctx.primary)
        flat = np.broadcast_to(real.mean(axis=0), real.shape)
        spatial_amplitude = spatial_region_error(real, flat, n, support, scorer.ctx.primary)[1][0]
        rows.append(dict(draw=draw, shuffled_level_mae=error[0][0], shuffled_contrast_mae=error[1][0],
                         true_contrast_amplitude=spatial_amplitude))
    atomic_csv(pd.DataFrame(rows), directory / "real_within_cluster_shuffle.csv")
    map_examples(scorer.ctx, scorer, {"Within-cluster shuffle": first}, directory, prefix="shuffle")


def tune_placement(context, layout, anchors, scorer, directory):
    path = directory / "placement_settings.json"
    if path.exists():
        return json_at(path)
    seed, draw = context.seeds[0], GENERATION_SEEDS["val"][0]
    source = source_model(context.fit, context.source_files[seed], len(context.genes), len(context.labels))
    pool, _ = get_pool(context, source, seed, "val", draw, layout, directory)
    real, _, n, support = scorer.real["all"]
    rows = []
    for multiplier in (.5, 1.0, 2.0):
        for shrink in (4, 16):
            settings = dict(bandwidth_um=multiplier*layout.block_size, shrink=shrink)
            order, _, _ = placement(context, layout, anchors, pool, (seed, draw), settings)
            levels = group_levels(layout, pool[order], len(context.labels), context.min_cells)[0]
            level, contrast = spatial_region_error(real, levels, n, support, context.primary)
            rows.append(dict(**settings, contrast_mae=contrast[0], regional_mae=level[0]))
    trials = pd.DataFrame(rows).sort_values(["contrast_mae", "regional_mae", "bandwidth_um", "shrink"])
    atomic_csv(trials, directory / "placement_validation_trials.csv")
    best = trials.iloc[0]
    settings = dict(bandwidth_um=float(best.bandwidth_um), shrink=int(best.shrink))
    write_json(path, settings)
    return settings


def generate_ab(context, source, settings, anchors, layout, seed, split, draw, directory):
    paths = {arm: directory / f"{arm}_{draw}.h5ad" for arm in ("A", "B")}
    audit = directory / f"placement_{draw}.csv"
    if audit.is_file() and all(path.is_file() for path in paths.values()):
        row_ids = pd.read_csv(audit, dtype=str)
        np.testing.assert_array_equal(row_ids.reference_cell_id, layout.obs.index)
        result, orders = {}, {}
        for arm, path in paths.items():
            result[arm] = generated_file(path, layout, context.genes, seed, split, draw, arm)
            sample = ad.read_h5ad(path, backed="r")
            with closing(sample.file):
                ids = sample.obs.pool_row_id.astype(str).to_numpy()
            np.testing.assert_array_equal(ids, row_ids[f"pool_id_{arm}"])
            require(len(set(ids)) == len(ids), "Duplicate cached pool ID")
            orders[arm] = np.argsort(ids)
        np.testing.assert_array_equal(np.sort(row_ids.pool_id_A), np.sort(row_ids.pool_id_B))
        np.testing.assert_array_equal(result["A"][orders["A"]], result["B"][orders["B"]])
        return result
    pool, row_id = get_pool(context, source, seed, split, draw, layout, directory)
    require(len(set(row_id)) == len(row_id), "Duplicate source pool ID")
    a, _, _ = placement(context, layout, anchors, pool, (seed, draw))
    b, nearest, weight = placement(context, layout, anchors, pool, (seed, draw), settings)
    result = {}
    for arm, order in (("A", a), ("B", b)):
        result[arm] = generated_file(directory / f"{arm}_{draw}.h5ad", layout, context.genes,
                                     seed, split, draw, arm, pool[order], row_id[order])
    np.testing.assert_array_equal(result["A"][np.argsort(row_id[a])], result["B"][np.argsort(row_id[b])])
    atomic_csv(pd.DataFrame(dict(reference_cell_id=layout.obs.index, pool_id_A=row_id[a], pool_id_B=row_id[b],
                                 nearest_same_cluster_train_um=nearest, local_weight_fraction=weight)), audit)
    return result


def compare_bootstrap(context, scorer, detection, directory):
    real, _, n, support = scorer.real["all"]
    available = sorted({key[0] for key in detection})
    comparisons = [(a, b) for a, b in COMPARISONS if a in available and b in available]
    replicates = {arm: [m for (a, _, _), m in detection.items() if a == arm] for arm in available}

    def compute(weights):
        # Center across resampled blocks separately for each complete generated slice.
        results = {}
        for arm, draws in replicates.items():
            scores = [spatial_region_error(real, det, n, support, context.primary, weights)[1][0]
                      for det in draws]
            results[arm] = float(np.mean(scores))
        return np.array([results[a] - results[b] for a, b in comparisons])

    point = compute(np.ones(len(n)))
    rng = np.random.default_rng(9187)
    # Empty-support blocks still belong to the layout, but supply no primary units.
    blocks = np.flatnonzero((support & context.primary.any(axis=1)).any(axis=1))
    reps = []
    for _ in range(context.bootstraps):
        chosen = rng.choice(blocks, len(blocks), replace=True)
        reps.append(compute(np.bincount(chosen, minlength=len(n))))
    reps = np.asarray(reps)
    records = []
    for i, (a, b) in enumerate(comparisons):
        valid = reps[:, i][np.isfinite(reps[:, i])]
        ci = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
        records.append(dict(arm=a, comparator=b, contrast_mae_delta=point[i], ci_low=ci[0], ci_high=ci[1],
                            available_block_replicates=len(valid), training_seeds=len(context.seeds)))
    atomic_csv(pd.DataFrame(records), directory / "paired_block_bootstrap.csv")


def map_examples(context, scorer, arrays, directory, prefix="example"):
    layout = scorer.layout
    panels = {"Real": scorer.truth, **arrays}
    for i, example in enumerate(context.examples):
        g, c = context.genes.get_loc(example["gene"]), context.labels.index(example["cluster"])
        scale = .5
        if not len(grid_data(layout, scorer.truth[:, g:g+1], scale, cluster=c)[0]):
            scale = 1.
        all_positions = np.floor((layout.xy-layout.grid_origin)/(layout.block_size*scale)).astype(int)
        mn, mx = all_positions.min(axis=0), all_positions.max(axis=0)
        images = []
        for key, raw in panels.items():
            xy, _, means = grid_data(layout, raw[:, g:g+1], scale, cluster=c)
            image = np.full((mx[1]-mn[1]+1, mx[0]-mn[0]+1), np.nan)
            image[(xy[:, 1]-mn[1], xy[:, 0]-mn[0])] = means[:, 0]
            images.append((key, image))
        # The same fixed coordinate extent and count scale apply to every method.
        finite = np.concatenate([im[np.isfinite(im)] for _, im in images])
        vmax = max(float(finite.max()), 1e-6) if len(finite) else 1.
        errmax = 1.
        if "C3" in arrays:
            error = images[-1][1] - images[0][1]
            images.append(("C3 minus real", error))
            if np.isfinite(error).any():
                errmax = max(float(np.max(np.abs(error[np.isfinite(error)]))), 1e-6)
        step = layout.block_size * scale
        low = layout.grid_origin + mn * step
        high = layout.grid_origin + (mx + 1) * step
        extent = [low[0], high[0], low[1], high[1]]
        fig, axes = plt.subplots(1, len(images), figsize=(3.2*len(images), 4.2), layout="constrained")
        for ax, (name, image) in zip(axes, images):
            difference = name == "C3 minus real"
            color = ax.imshow(image, extent=extent, origin="lower", interpolation="none",
                              cmap="coolwarm" if difference else "viridis",
                              vmin=-errmax if difference else 0, vmax=errmax if difference else vmax)
            ax.set_title(name)
            ax.set_xlabel("x (µm)")
        axes[0].set_ylabel("y (µm)")
        fig.colorbar(axes[0].images[0], ax=axes[:-1] if "C3" in arrays else axes,
                     shrink=.75, label="Mean raw count")
        if "C3" in arrays:
            fig.colorbar(color, ax=axes[-1], shrink=.75, label="Count error")
        fig.suptitle(f"{example['gene']} | {example['cluster']} | {step:g} um grid" +
                     (" | insufficient in-layout support" if not len(finite) else ""))
        fig.savefig(directory / f"{prefix}_map_{i+1}.png", dpi=160)
        plt.close(fig)


def location_scores(context, layout, truth, directory, split, draws, arms):
    results = []
    for seed in context.seeds:
        folder = directory / f"seed_{seed}"
        for arm in arms:
            detection = np.zeros_like(truth, dtype=np.float32)
            average = np.zeros_like(truth, dtype=np.float32)
            for draw in draws:
                raw = generated_file(folder / f"{arm}_{draw}.h5ad", layout, context.genes, seed, split, draw, arm)
                detection += raw > 0
                average += raw
            detection /= len(draws)
            average /= len(draws)
            for c, label in enumerate(context.labels):
                ids = np.flatnonzero(layout.cluster == c)
                genes = np.flatnonzero(context.primary[c])
                if not len(ids) or not len(genes):
                    continue
                index = np.ix_(ids, genes)
                results.append(dict(arm=arm, train_seed=seed, cluster=label, cells=len(ids), genes=len(genes),
                                    generation_repeats=len(draws),
                                    brier=np.square(detection[index]-(truth[index] > 0)).mean(),
                                    mean_raw_count_mae=np.abs(average[index]-truth[index]).mean()))
    atomic_csv(pd.DataFrame(results), directory / "position_by_cluster_seed.csv")


def summarize_scores(directory, paths):
    def collect(name):
        frames = [pd.read_csv(path / name).assign(arm=arm, train_seed=seed, draw=draw)
                  for (arm, seed, draw), path in paths.items() if (path / name).exists()]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    region = collect("regional_summary.csv")
    keys = ["arm", "subset", "genes", "unit"]
    columns = ["level_macro", "contrast_macro", "level_cell_weighted", "contrast_cell_weighted",
               "supported_blocks", "supported_clusters"]
    fits = region.groupby([*keys, "train_seed"], as_index=False)[columns].mean()
    atomic_csv(region, directory / "regional_by_repeat.csv")
    atomic_csv(fits, directory / "regional_by_training_seed.csv")
    atomic_csv(fits.groupby(keys, as_index=False)[columns].mean(), directory / "regional_summary.csv")

    expression = collect("expression_by_cluster.csv")
    metrics = ["correlation_mae", "correlation_coverage", "zero_fraction_mae", "total_count_w1"]
    fits = expression.groupby(["arm", "train_seed", "cluster"], as_index=False)[metrics].mean()
    atomic_csv(expression, directory / "expression_by_cluster_repeat.csv")
    atomic_csv(fits.groupby("arm", as_index=False)[metrics].mean(), directory / "expression_summary.csv")

    grid = collect("grid_by_gene.csv")
    grid["pearson_defined"] = grid.pearson.notna()
    grid["dice_defined"] = grid.high_dice.notna()
    keys = ["arm", "train_seed", "draw", "grid_scale"]
    grid = grid.groupby(keys, as_index=False).agg(
        mean_count_mae=("mean_count_mae", "mean"), pearson=("pearson", "mean"), dice=("high_dice", "mean"),
        real_variable=("real_variable", "sum"), real_high_defined=("real_high_defined", "sum"),
        pearson_defined=("pearson_defined", "sum"), dice_defined=("dice_defined", "sum"))
    grid["pearson_coverage"] = grid.pearson_defined / grid.real_variable.replace(0, np.nan)
    grid["dice_coverage"] = grid.dice_defined / grid.real_high_defined.replace(0, np.nan)
    atomic_csv(grid, directory / "grid_by_repeat.csv")
    variogram_data = collect("variogram_by_gene.csv.gz")
    if not variogram_data.empty:
        keys = ["arm", "train_seed", "draw", "distance_low_um", "distance_high_um", "feature"]
        columns = ["semivariance", "real_semivariance", "absolute_error"]
        summary = variogram_data.groupby(keys, as_index=False)[columns].mean()
        atomic_csv(summary, directory / "variogram_by_repeat.csv")


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("check", "pilot", "validate", "test"), required=True)
    p.add_argument("--official-report", type=Path, default=SERVER/"comparison_test_correlations_v1")
    p.add_argument("--reference", type=Path)
    p.add_argument("--output", type=Path, default=SERVER/"cw_spatial_round1")
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--train-seeds", type=int, nargs="+", default=[42], choices=TRAIN_SEEDS)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--checkpoint-every", type=int, default=100)
    p.add_argument("--gen-batch", type=int, default=32)
    p.add_argument("--max-blocks", type=int, help="Optional layout-only limit per held-out split")
    p.add_argument("--min-cells", type=int, default=30)
    p.add_argument("--pair-cap", type=int, default=8000, help="Maximum spatial pairs per block and distance bin")
    p.add_argument("--bootstraps", type=int, default=200)
    args = p.parse_args()
    require(min(args.steps, args.checkpoint_every, args.gen_batch, args.min_cells, args.pair_cap, args.bootstraps) > 0
            and (args.max_blocks is None or args.max_blocks >= 2), "Invalid positive budget or block limit")
    args.train_seeds = sorted(set(args.train_seeds))
    args.output, args.official_report = args.output.resolve(), args.official_report.resolve()
    return args


def prepare(ref, root, fit, labels, args, source_files):
    ref_layouts = {s: obs_layout(ref, labels, s, args.max_blocks) for s in ("train", "val", "test")}
    train = ref_layouts["train"]
    center = train[2].mean(axis=0)
    length = max(float(train[2].std(axis=0).max()), 1.)
    require(len(train[0]) >= 7, "Need at least seven training cells to set the neighborhood radii")
    radii = cKDTree(train[2]).query(train[2], k=7, workers=1)[0][:, -1]
    radius = float(np.median(radii))
    require(radius > 0, "Nonpositive training radius; check coordinate duplicates and units")
    origin = ref.obs[["x", "y"]].min(axis=0).to_numpy(dtype=np.float64)
    block_size = float(ref.uns["preprocessing"]["block_size_um"])
    require(np.isfinite(block_size) and block_size > 0, "Missing breast spatial grid size")
    split = "test" if args.stage == "test" else "val"
    train_layout, layout = [make_layout(ref_layouts[s], len(labels), center, length, radius, origin, block_size)
                            for s in ("train", split)]
    groups = [np.flatnonzero(train_layout.cluster == c) for c in range(len(labels))]
    raw = read_raw(ref, train[0])
    priors = [CountPrior.load(root / f"priors/cluster_{i}.npz") for i in range(len(labels))]
    for prior, ids in zip(priors, groups):
        require(prior.n == len(ids) and len(prior.values) == ref.n_vars,
                "CW priors and the training layout use different rows or gene panels")
        shrunk = .95*prior.cov + .05*np.diag(np.diag(prior.cov))
        np.testing.assert_allclose(prior.root @ prior.root, shrunk, rtol=1e-7, atol=1e-8)
    require(any(p.active.size for p in priors), "All CW clusters have constant counts")
    genes = ref.var_names.copy()
    pca_center, basis, projected = pca_fit(raw)
    train_log_mean = np.stack([np.log1p(raw[ids].astype(np.float64)).mean(axis=0) for ids in groups])
    context = SimpleNamespace(root=root, fit=fit, labels=labels, genes=genes, priors=priors, source_files=source_files,
        train_raw=raw, train_layout=train_layout, train_groups=groups, train_scores=projected, train_log_mean=train_log_mean,
        pca_center=pca_center, pca_basis=basis, min_cells=args.min_cells, bootstraps=args.bootstraps, pair_cap=args.pair_cap,
        gen_batch=args.gen_batch, steps=args.steps, checkpoint_every=args.checkpoint_every, seeds=args.train_seeds,
        device=torch.device(args.device))
    context.primary, context.variable, gene_table, context.examples = select_genes(context)
    return context, layout, ref_layouts[split][0], gene_table


def protocol(args, ref, root, fit, baseline, labels, source_files):
    return dict(version=PROTOCOL, **baseline, data=str(ref), baseline_root=str(root), labels=labels,
                script_sha256=reference_hash(Path(__file__)), device=args.device, train_seeds=args.train_seeds,
                generation_seeds={k: list(v) for k, v in GENERATION_SEEDS.items()},
                fit={k: fit[k] for k in MODEL_KEYS}, steps=args.steps, checkpoint_every=args.checkpoint_every,
                gen_batch=args.gen_batch, min_cells=args.min_cells, max_blocks=args.max_blocks,
                bootstraps=args.bootstraps, pair_cap=args.pair_cap,
                source_weights={str(s): reference_hash(p) for s, p in source_files.items()},
                source_priors=[reference_hash(root / f"priors/cluster_{i}.npz") for i in range(len(labels))],
                source_pools={f"{s}/{d}": reference_hash(root / f"seed_{s}/CW_{d}.h5ad")
                              for s in source_files for d in GENERATION_SEEDS["val"]})


def run(ref, context, layout, ids, split, output, pilot=False):
    directory = output / split
    directory.mkdir(parents=True, exist_ok=True)
    summary_dir = directory / "pilot" if pilot else directory
    summary_dir.mkdir(exist_ok=True)
    draws = GENERATION_SEEDS[split]
    atomic_csv(layout.obs.reset_index(drop=True), directory / "layout.csv")
    # The truth array is accessed only by scoring and validation parameter selection.
    truth = read_raw(ref, ids)
    scorer = Scorer(context, layout, truth)
    print(f"{split}: {len(ids)} locations in {len(layout.block_names)} blocks, radius={layout.radius:.2f} um", flush=True)
    anchors = spatial_anchors(context, layout)
    if split == "val":
        sanity_check(scorer, directory, draws)
        tune_dir = directory / f"seed_{context.seeds[0]}"
        tune_dir.mkdir(exist_ok=True)
        settings = tune_placement(context, layout, anchors, scorer, tune_dir)
    else:
        settings = json_at(output / "val/results_complete.json")["placement"]

    score_dirs, det, examples = {}, {}, {}

    def save_scores(arm, seed, draw, raw):
        group = directory / f"seed_{seed}/scores/{arm}_{draw}"
        key = (arm, seed, draw)
        score_dirs[key] = group
        if (group / "scored.json").exists():
            det[key] = group_levels(layout, raw, len(context.labels), context.min_cells)[0]
        else:
            det[key] = scorer.score(raw, group)
            write_json(group / "scored.json", dict(arm=arm, train_seed=seed, draw=draw))
        if seed == context.seeds[0] and draw == draws[0] and arm in ("A", "B", "C3"):
            examples[arm] = raw
        print(f"{split} seed {seed} draw {draw} {arm}: scored", flush=True)

    for seed in context.seeds:
        folder = directory / f"seed_{seed}"
        folder.mkdir(exist_ok=True)
        source = source_model(context.fit, context.source_files[seed], len(context.genes), len(context.labels))
        for draw in draws:
            for arm, raw in generate_ab(context, source, settings, anchors, layout, seed, split, draw, folder).items():
                save_scores(arm, seed, draw, raw)
        for arm in (() if pilot else ARMS[2:]):
            model_dir = output / f"training/seed_{seed}/{arm}"
            if split == "test":
                state = torch.load(model_dir / "checkpoint.pth", map_location="cpu", weights_only=True)
                require(state["arm"] == arm and state["seed"] == seed and state["step"] == context.steps,
                        f"Incomplete validation training for {seed}/{arm}")
                model = build_arm(source, context, arm, seed)
                model.load_state_dict(state["model"], strict=True)
                model.eval()
                del state
            else:
                model = train_arm(context, source, seed, arm, model_dir)
            for draw in draws:
                raw = generate_c(context, model, layout, seed, split, draw, arm, folder)
                save_scores(arm, seed, draw, raw)
            del model
        del source
    arms = ARMS[:2] if pilot else ARMS
    summarize_scores(summary_dir, score_dirs)
    compare_bootstrap(context, scorer, det, summary_dir)
    map_examples(context, scorer, {arm: examples[arm] for arm in ("A", "B", "C3") if arm in arms}, summary_dir)
    location_scores(context, layout, truth, directory, split, draws, arms)
    completion = summary_dir / "results_complete.json"
    write_json(completion,
               dict(split=split, placement=settings, radius_um=layout.radius, examples=context.examples,
                    genes_sha256=reference_hash(output / "protocol/genes.csv"),
                    layout_sha256=reference_hash(directory / "layout.csv"), training_seeds=context.seeds,
                    generation_seeds=list(draws), methods=list(arms)))
    print(f"Finished {'pilot' if pilot else split}: {completion}", flush=True)


def main():
    args = arguments()
    report = args.official_report
    reference, root, fit, baseline = cw_baseline(report, args.reference, args.train_seeds)
    old_paths = (reference, root, report)
    require(all(args.output != p and args.output not in p.parents and p not in args.output.parents for p in old_paths),
            "Use a new output directory separate from the original CW run and reference")
    source_files = {s: root/f"seed_{s}/CW.pth" for s in args.train_seeds}
    ref = ad.read_h5ad(reference, backed="r")
    with closing(ref.file):
        labels, _, _ = labels_and_quotas(ref, 512)
        require(len(ref.var_names) >= 2, "Need at least two panel genes")
        require(fit.get("cluster_labels", labels) == labels, "Original CW uses a different cluster order")
        require({"x", "y"} <= set(ref.obs) and "block_size_um" in ref.uns["preprocessing"],
                "Expected the prepared breast layout and spatial grid size")
        config = protocol(args, reference, root, fit, baseline, labels, source_files)
        if args.stage == "check":
            for seed, path in source_files.items():
                source_model(fit, path, ref.n_vars, len(labels))
            for split in ("val", "test"):
                _, obs, _, _, _, blocks = obs_layout(ref, labels, split, args.max_blocks)
                counts = obs.groupby(["cell_type", "split_group"], observed=True).size()
                supported = (counts >= args.min_cells).groupby(level=0).sum()
                require((supported >= 2).any(), f"No eligible cluster across held-out {split} blocks")
                print(f"{split}: {len(obs)} cells in {len(blocks)} blocks, {int((supported >= 2).sum())} eligible clusters")
            print(f"Preflight passed. Reference: {reference}\nCW 0.05: {root}\nOutput: {args.output}", flush=True)
            return
        device = torch.device(args.device)
        require(device.type != "cuda" or (torch.cuda.is_available() and
                (device.index is None or device.index < torch.cuda.device_count())), f"CUDA device unavailable: {device}")
        with run_lock(args.output):
            protocol_dir = args.output / "protocol"
            if args.stage == "test":
                require((args.output / "val/results_complete.json").is_file(),
                        "Run and review validation before opening the test counts")
            freeze_config(protocol_dir, config)
            split = "test" if args.stage == "test" else "val"
            context, layout, ids, gene_table = prepare(ref, root, fit, labels, args, source_files)
            genes_path = protocol_dir / "genes.csv"
            if split == "val":
                atomic_csv(gene_table, genes_path)
            else:
                val = json_at(args.output / "val/results_complete.json")
                require(reference_hash(genes_path) == val["genes_sha256"] and val["training_seeds"] == context.seeds
                        and val["examples"] == context.examples, "Frozen validation choices differ")
                pd.testing.assert_frame_equal(pd.read_csv(genes_path, dtype={"gene": str, "cluster": str}),
                                              gene_table, check_dtype=False, check_exact=False, rtol=1e-10)
            run(ref, context, layout, ids, split, args.output, pilot=args.stage == "pilot")


if __name__ == "__main__":
    main()
