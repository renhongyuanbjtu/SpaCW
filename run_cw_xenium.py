"""Compare a Gaussian prior, ordinary diffusion and ZCA diffusion on Xenium counts."""

import argparse
from contextlib import closing
from dataclasses import dataclass, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
import torch
from torch import nn

from evaluate_reliable_coexpression import PRESETS, SEEDS, read_counts
from evaluate_whole_cell_coupling import freeze_guards
from run_joint_countsdiff import atomic_save, file_digest, stable_seed


ARMS = ("G", "D", "CW")
EPS = np.finfo(np.float64).eps


def covariance_transforms(cov, shrinkage):
    if not cov.size:
        return cov.copy(), cov.copy(), np.empty(0)
    regularized = (1 - shrinkage) * cov + shrinkage * np.diag(np.diag(cov))
    eigenvalues, basis = np.linalg.eigh(regularized)
    if eigenvalues.min() <= 0:
        raise ValueError("Conditional covariance must be positive definite after shrinkage")
    root = (basis * np.sqrt(eigenvalues)) @ basis.T
    inverse = (basis / np.sqrt(eigenvalues)) @ basis.T
    return root, inverse, np.sqrt(np.diag(regularized))


@dataclass
class CountPrior:
    values: list
    cdfs: list
    active: np.ndarray
    mean: np.ndarray
    cov: np.ndarray
    root: np.ndarray
    inverse: np.ndarray
    scale: np.ndarray
    q90_nonzero: np.ndarray
    q99: np.ndarray
    n: int

    @classmethod
    def fit(cls, counts, shrinkage):
        n, genes = counts.shape
        values, cdfs = [], []
        active, conditional_means, means, second_moments = [], [], [], []
        high = np.full(genes, np.inf)
        q99 = np.empty(genes)
        for j, column in enumerate(counts.T):
            support, ids, frequency = np.unique(column, return_inverse=True, return_counts=True)
            cdf = frequency.cumsum(dtype=np.int64) / n
            values.append(support)
            cdfs.append(cdf)
            q99[j] = support[np.searchsorted(cdf, .99)]
            positive = support > 0
            if positive.any():
                positive_freq = frequency[positive]
                level = .90 * positive_freq.sum()
                high[j] = support[positive][np.searchsorted(positive_freq.cumsum(), level)]
            if len(support) == 1:
                continue
            active.append(j)
            edges = ndtri(np.r_[0., cdf])
            prob = frequency / n
            density = np.exp(-.5 * edges**2) / np.sqrt(2 * np.pi)
            edge_density = np.zeros_like(edges)
            finite = np.isfinite(edges)
            edge_density[finite] = edges[finite] * density[finite]
            # Moments of a standard normal restricted to each count's CDF interval.
            first = (density[:-1] - density[1:]) / prob
            second = 1 + (edge_density[:-1] - edge_density[1:]) / prob
            conditional_means.append(first[ids])
            means.append(prob @ first)
            second_moments.append(prob @ second)
        active = np.asarray(active, dtype=np.int64)
        mean = np.asarray(means, dtype=np.float64)
        if active.size:
            centered = np.column_stack(conditional_means) - mean
            cov = centered.T @ centered / n
            # The conditional jitter contributes only to the diagonal.
            np.fill_diagonal(cov, np.asarray(second_moments) - mean**2)
        else:
            cov = np.empty((0, 0))
        root, inverse, scale = covariance_transforms(cov, shrinkage)
        return cls(values, cdfs, active, mean, cov, root, inverse, scale, high, q99, n)

    def with_shrinkage(self, shrinkage):
        root, inverse, scale = covariance_transforms(self.cov, shrinkage)
        return replace(self, root=root, inverse=inverse, scale=scale)

    def encode(self, raw, random):
        shape = (len(raw), len(self.active))
        low, high = np.empty(shape), np.empty(shape)
        for i, j in enumerate(self.active):
            ids = np.searchsorted(self.values[j], raw[:, j])
            if (ids >= len(self.values[j])).any() or not np.array_equal(self.values[j][ids], raw[:, j]):
                raise ValueError("Cannot encode counts outside the training support")
            edges = np.r_[0., self.cdfs[j]]
            low[:, i], high[:, i] = edges[ids], edges[ids + 1]
        u = low + (high - low) * random.random(shape)
        # A floating point draw exactly at a lower endpoint belongs inside this atom.
        u = np.maximum(np.nextafter(low, high), u)
        clipped = np.count_nonzero((u < EPS) | (u > 1 - EPS))
        return ndtri(np.clip(u, EPS, 1-EPS)), int(clipped)

    def transform(self, normal, arm):
        centered = normal - self.mean
        return centered / self.scale if arm == "D" else centered @ self.inverse

    def restore(self, residual, arm):
        centered = residual * self.scale if arm == "D" else residual @ self.root
        return self.mean + centered

    def decode(self, normal):
        if not np.isfinite(normal).all():
            raise FloatingPointError("Non-finite generated normal scores")
        counts = np.broadcast_to([v[0] for v in self.values], (len(normal), len(self.values))).copy()
        u = ndtr(normal)
        for i, j in enumerate(self.active):
            # Left search gives the exact discrete generalized inverse at CDF jumps.
            counts[:, j] = self.values[j][np.searchsorted(self.cdfs[j], u[:, i], side="left")]
        return counts

    def save(self, path):
        boundaries = np.cumsum([0, *(len(v) for v in self.values)])
        with TemporaryDirectory(dir=path.parent) as scratch:
            temporary = Path(scratch) / path.name
            np.savez_compressed(temporary, boundaries=boundaries, values=np.concatenate(self.values),
                                cdfs=np.concatenate(self.cdfs), active=self.active, mean=self.mean,
                                cov=self.cov, root=self.root, inverse=self.inverse, scale=self.scale,
                                q90_nonzero=self.q90_nonzero, q99=self.q99, n=self.n)
            temporary.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as stored:
            offsets = stored["boundaries"][1:-1]
            return cls(np.split(stored["values"], offsets), np.split(stored["cdfs"], offsets),
                       stored["active"], stored["mean"], stored["cov"], stored["root"],
                       stored["inverse"], stored["scale"], stored["q90_nonzero"],
                       stored["q99"], int(stored["n"]))


class GeneTransformer(nn.Module):
    def __init__(self, genes, clusters, width, layers, heads, *, condition_on_total=False):
        super().__init__()
        self.gene = nn.Embedding(genes, width)
        self.cluster = nn.Embedding(clusters, width)
        self.value = nn.Linear(1, width)
        self.time = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, 4*width, 0., "gelu", batch_first=True, norm_first=True)
            for _ in range(layers)
        ])
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.total_projection = nn.Linear(1, width, bias=False) if condition_on_total else None
        if self.total_projection is not None:
            nn.init.zeros_(self.total_projection.weight)

    def forward(self, x, t, cluster, active, total=None):
        angle = torch.pi * t
        context = self.cluster.weight[cluster] + self.time(torch.stack((angle.sin(), angle.cos()), -1))
        if self.total_projection is not None:
            if total is None or total.shape != t.shape:
                raise ValueError("Supply one standardized panel total per cell")
            context = context + self.total_projection(total[:, None])
        tokens = self.value(x.unsqueeze(-1)) + self.gene(active) + context[:, None, :]
        tokens = torch.cat((context[:, None, :], tokens), dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        return self.readout(tokens[:, 1:]).squeeze(-1)


def noise_coeff(t):
    angle = (torch.pi / 2) * t
    return angle.cos().masked_fill(t == 1, 0), angle.sin()


@torch.inference_mode()
def ddim(model, noise, cluster, active, steps, total=None):
    """Deterministic DDIM given a random terminal draw, using the v parameterization."""
    grid = torch.linspace(1, 0, steps+1, device=noise.device)
    alpha, sigma = noise_coeff(grid)
    state = noise
    for i in range(steps):
        velocity = model(state, grid[i].expand(len(state)), cluster, active, total)
        clean = alpha[i]*state - sigma[i]*velocity
        epsilon = sigma[i]*state + alpha[i]*velocity
        state = alpha[i+1]*clean + sigma[i+1]*epsilon
    return state


def preflight_self_tests():
    rng = np.random.default_rng(190)
    raw = np.array([[0, 0, 7], [0, 3, 7], [5, 0, 7], [5, 3, 7]], dtype=np.int64)
    prior = CountPrior.fit(raw, .1)
    score, _ = prior.encode(np.repeat(raw, 100, axis=0), rng)
    np.testing.assert_array_equal(prior.decode(score), np.repeat(raw, 100, axis=0))
    for arm in ("D", "CW"):
        np.testing.assert_allclose(prior.restore(prior.transform(score, arm), arm), score, atol=1e-10)
    np.testing.assert_allclose(prior.transform(score, "D"), prior.transform(score, "CW"), atol=1e-10)
    np.testing.assert_allclose(prior.cov, np.eye(2), atol=1e-10)
    paired = np.array([[0, 1], [1, 0]], dtype=np.int64)
    prior = CountPrior.fit(paired, .1)
    repeated, _ = prior.encode(np.repeat(paired, 30_000, axis=0), rng)
    np.testing.assert_allclose(np.cov(repeated, rowvar=False, ddof=0), prior.cov, atol=.025)
    for rho in (-.6, 0., .6):
        matrix = np.array([[1., rho], [rho, 1.]])
        eigenvalues, basis = np.linalg.eigh(matrix)
        root = (basis * np.sqrt(eigenvalues)) @ basis.T
        normal = rng.normal(size=(50_000, 2)) @ root
        np.testing.assert_allclose(np.cov(normal, rowvar=False, ddof=0), matrix, atol=.025)
        simultaneous = (prior.decode(normal) > 0).all(axis=1).mean()
        np.testing.assert_allclose(simultaneous, .25 + np.arcsin(rho)/(2*np.pi), atol=.008)
    a, b = noise_coeff(torch.tensor([0., .35, 1.]))
    torch.testing.assert_close(a.square() + b.square(), torch.ones_like(a))
    clean, noise = torch.randn(3), torch.randn(3)
    state, velocity = a*clean+b*noise, a*noise-b*clean
    torch.testing.assert_close(a*state - b*velocity, clean)
    torch.testing.assert_close(b*state + a*velocity, noise)


def torch_rng(device, *keys):
    return torch.Generator(device=device).manual_seed(stable_seed(*keys))


def build_model(args, panel, clusters, seed, device, *, condition_on_total=False):
    torch.manual_seed(seed)
    return GeneTransformer(panel, clusters, args.width, args.layers, args.heads,
                           condition_on_total=condition_on_total).to(device)


@dataclass
class PanelTotalCondition:
    totals: list
    mean: float
    std: float

    @classmethod
    def fit(cls, counts):
        totals = [matrix.sum(axis=1, dtype=np.int64) for matrix in counts]
        log_totals = np.log1p(np.concatenate(totals))
        mean, std = float(log_totals.mean()), float(log_totals.std())
        if not np.isfinite([mean, std]).all() or std <= 0:
            raise ValueError("Panel log totals must have finite, nonzero training variance")
        return cls(totals, mean, std)

    def encode(self, totals, device):
        return torch.as_tensor((np.log1p(totals) - self.mean) / self.std,
                               dtype=torch.float32, device=device)

    def draw(self, cluster, generation_seed, cells):
        rng = np.random.default_rng(stable_seed(generation_seed, cluster, 27))
        return rng.choice(self.totals[cluster], size=cells)


def fit_model(args, arm, seed, counts, priors, panel, folder, device, *, total_condition=None):
    model = build_model(args, panel, len(priors), seed, device,
                        condition_on_total=total_condition is not None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    checkpoint = folder / f"{arm}.pth"
    start, trace = 0, []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, trace = state["step"], state["trace"]
    sizes = np.array([p.n if p.active.size else 0 for p in priors])
    if sizes.sum() == 0:
        raise ValueError("All training clusters have constant counts")
    weights = sizes / sizes.sum()
    active = [torch.as_tensor(p.active, device=device) for p in priors]
    for step in range(start, args.steps):
        random = np.random.default_rng(stable_seed(seed, step, 12))
        cluster = int(random.choice(len(priors), p=weights))
        prior = priors[cluster]
        ids = random.integers(prior.n, size=args.batch_size)
        normal, clipped = prior.encode(counts[cluster][ids], random)
        clean = torch.as_tensor(prior.transform(normal, arm), dtype=torch.float32, device=device)
        gen = torch_rng(device, seed, step, 13)
        t = torch.randint(1, 1001, (len(clean),), device=device, generator=gen).float() / 1000
        noise = torch.randn(clean.shape, device=device, generator=gen)
        a, b = (coef[:, None] for coef in noise_coeff(t))
        velocity = a*noise - b*clean
        total = None if total_condition is None else total_condition.encode(
            total_condition.totals[cluster][ids], device)
        prediction = model(a*clean+b*noise, t, cluster, active[cluster], total)
        loss = (prediction - velocity).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        trace.append(dict(step=step+1, cluster=cluster, loss=loss.item(), grad=grad.item(),
                          probability_clips=clipped, coordinates=normal.size))
        if (step+1) % args.checkpoint_every == 0 or step+1 == args.steps:
            atomic_save(dict(step=step+1, model=model.state_dict(), optimizer=optimizer.state_dict(),
                             trace=trace), checkpoint)
            print(f"{arm} seed {seed}: {step+1}/{args.steps}, loss {loss.item():.4f}", flush=True)
    pd.DataFrame(trace).to_csv(folder / f"{arm}_loss.csv", index=False)
    return model.eval()


def sample_arm(args, arm, train_seed, generation_seed, model, priors, labels, panel, path, device,
               *, record_shrinkage=False, total_condition=None):
    if path.exists():
        return
    arrays, diagnostics, targets = [], [], []
    for cluster, (name, prior) in enumerate(zip(labels, priors)):
        active = torch.as_tensor(prior.active, device=device)
        # All arms use the same terminal draw for a given cluster and generation seed.
        rng = np.random.default_rng(stable_seed(generation_seed, cluster, 19))
        initial = rng.standard_normal((args.cells, len(active)))
        total = None
        if total_condition is not None:
            target = total_condition.draw(cluster, generation_seed, args.cells)
            targets.append(target)
            total = total_condition.encode(target, device)
        if model is None or not len(active):
            residual = initial
        else:
            batches = np.array_split(np.arange(len(initial)), (len(initial)+args.gen_batch-1)//args.gen_batch)
            residual = np.concatenate([
                ddim(model, torch.as_tensor(initial[batch], dtype=torch.float32, device=device),
                     cluster, active, args.reverse_steps,
                     total=None if total is None else total[batch.tolist()]).cpu().double().numpy()
                for batch in batches
            ])
        normal = prior.restore(residual, arm)
        generated = prior.decode(normal)
        arrays.append(generated)
        p = ndtr(normal)
        ordered = np.sort(p, axis=0)
        upper = np.arange(1, len(p)+1)[:, None] / len(p)
        lower = np.arange(len(p))[:, None] / len(p)
        ks = np.maximum((upper-ordered).max(axis=0), (ordered-lower).max(axis=0))
        for index, j in enumerate(prior.active):
            values = prior.values[j]
            cdf = prior.cdfs[j]
            fitted_zero = cdf[0] if values[0] == 0 else 0.
            diagnostics.append(dict(cluster=name, gene=panel[j], rank_uniform_ks=ks[index],
                                    normal_mean=normal[:, index].mean(), normal_sd=normal[:, index].std(),
                                    training_zero=fitted_zero, output_zero=(generated[:, j] == 0).mean()))
    data = ad.AnnData(np.concatenate(arrays), obs=pd.DataFrame({"cell_type": np.repeat(labels, args.cells)},
                      index=[f"sim_{i}" for i in range(args.cells*len(labels))]), var=pd.DataFrame(index=panel))
    data.uns.update(method=arm, train_seed=train_seed, generation_seed=generation_seed,
                    reverse_steps=args.reverse_steps if arm != "G" else 0)
    if record_shrinkage:
        data.uns["shrinkage"] = args.shrinkage
    if total_condition is not None:
        data.obs["target_total"] = np.concatenate(targets)
        data.uns["total_count_condition"] = "empirical_train_by_cluster_log1p_zscore"
    header = ["cluster", "gene", "rank_uniform_ks", "normal_mean", "normal_sd", "training_zero", "output_zero"]
    pd.DataFrame(diagnostics, columns=header).to_csv(path.with_name(f"{path.stem}_rank_diagnostics.csv"), index=False)
    with TemporaryDirectory(dir=path.parent) as scratch:
        temporary = Path(scratch) / path.name
        data.write_h5ad(temporary, compression="gzip")
        temporary.replace(path)
    print(f"Generated {arm} seed {train_seed}/{generation_seed}: {path}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--dataset", choices=sorted(PRESETS))
    for name in ("reference", "evaluation", "output", "scdesign3"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--runs", nargs="+", type=Path, help="Original A runs, one per training seed")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--reverse-steps", type=int, default=200)
    parser.add_argument("--cells", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gen-batch", type=int, default=32)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--shrinkage", type=float, default=.10)
    args = parser.parse_args()
    if args.self_test:
        return args
    if not (args.dataset and args.evaluation and args.output and args.runs):
        parser.error("--dataset, --evaluation, --output and --runs are required")
    if args.split == "test" and not args.evaluate_only:
        parser.error("Use --evaluate-only for the reserved test split")
    if (min(args.steps, args.reverse_steps, args.cells, args.batch_size, args.gen_batch, args.checkpoint_every,
            args.width, args.layers, args.heads) < 1 or args.width % args.heads
            or not 0 < args.shrinkage <= 1 or not np.isfinite(args.lr) or args.lr <= 0):
        parser.error("Invalid model, training or shrinkage parameters")
    return args


def main():
    args = parse_args()
    preflight_self_tests()
    if args.self_test:
        print("Passed integer and ZCA round trips, Gaussian-to-count covariance and v-prediction checks.")
        return
    from evaluate_cw_xenium import evaluate, experiment_inputs

    args.reference = args.reference or Path(PRESETS[args.dataset][0])
    digest = file_digest(args.reference)
    manifests, config, pairs = experiment_inputs(args, digest)
    protocol = {k: v for k, v in vars(args).items() if k not in {"split", "evaluate_only", "scdesign3"}}
    protocol.update(data_sha256=digest, train_seeds=[m["seed"] for m in manifests],
                    training_pairs_sha256=file_digest(args.evaluation / "training_pairs.csv.gz"),
                    generation_seeds=list(SEEDS), training_diffusion_steps=1000, sampler="DDIM eta=0")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "experiment.json"
    protocol = json.loads(json.dumps(protocol, default=str))
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text(encoding="utf-8"))
        compare = {k: v for k, v in protocol.items() if k not in {"checkpoint_every", "device"}}
        if compare != {k: old[k] for k in compare}:
            raise ValueError("Output already belongs to a different experiment configuration")
    elif args.evaluate_only:
        raise ValueError("Cannot evaluate without a completed experiment configuration")
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    guards = freeze_guards(args, protocol["train_seeds"])

    ref = ad.read_h5ad(args.reference, backed="r")
    with closing(ref.file):
        obs = ref.obs
        if not ref.var_names.is_unique or not obs.index.is_unique:
            raise ValueError("Expected unique cell and gene identifiers")
        if obs[["split_group", "split", "cell_type"]].isna().any().any():
            raise ValueError("Missing label, spatial block or split")
        if obs.groupby("split_group", observed=True).split.nunique().max() != 1:
            raise ValueError("Spatial blocks overlap across splits")
        train_mask = obs.split.eq("train")
        labels = sorted(obs.loc[train_mask, "cell_type"].unique())
        priors, counts, diagnostics = [], [], []
        prior_dir = args.output / "priors"
        prior_dir.mkdir(exist_ok=True)
        for i, label in enumerate(labels):
            path = prior_dir / f"cluster_{i}.npz"
            if args.evaluate_only:
                priors.append(CountPrior.load(path))
                continue
            raw = read_counts(ref, np.flatnonzero(train_mask & obs.cell_type.eq(label))).astype(np.int64)
            prior = CountPrior.fit(raw, args.shrinkage)
            sample = raw[np.linspace(0, len(raw)-1, min(256, len(raw)), dtype=int)]
            normal, clipped = prior.encode(sample, np.random.default_rng(170+i))
            np.testing.assert_array_equal(prior.decode(normal), sample)
            for arm in ("D", "CW"):
                np.testing.assert_allclose(prior.restore(prior.transform(normal, arm), arm), normal, atol=1e-9)
            prior.save(path)
            eig = np.linalg.eigvalsh(prior.cov)
            reg = np.linalg.eigvalsh(prior.root)**2
            whitened = prior.inverse @ prior.cov @ prior.inverse
            diagnostics.append(dict(cluster=label, file=f"cluster_{i}.npz", train_cells=len(raw),
                                    active_genes=len(prior.active),
                                    all_zero_genes=sum(len(v) == 1 and v[0] == 0 for v in prior.values),
                                    prior_min_eigenvalue=eig.min() if len(eig) else np.nan,
                                    prior_condition=eig.max()/eig.min() if len(eig) and eig.min() > 0 else np.nan,
                                    shrunk_min_eigenvalue=reg.min() if len(reg) else np.nan,
                                    shrunk_condition=reg.max()/reg.min() if len(reg) else np.nan,
                                    max_whitened_cov_deviation=np.max(np.abs(whitened - np.eye(len(eig)))) if len(eig) else np.nan,
                                    roundtrip_clips=clipped))
            priors.append(prior)
            counts.append(raw.astype(np.int32) if raw.max() <= np.iinfo(np.int32).max else raw)
        if not args.evaluate_only:
            pd.DataFrame(diagnostics).to_csv(args.output / "prior_diagnostics.csv", index=False)
            device = torch.device(args.device)
            gaussian = args.output / "gaussian"
            gaussian.mkdir(exist_ok=True)
            for repeat in SEEDS:
                sample_arm(args, "G", 0, repeat, None, priors, labels, ref.var_names,
                           gaussian / f"G_{repeat}.h5ad", device)
            for item in manifests:
                seed = item["seed"]
                folder = args.output / f"seed_{seed}"
                folder.mkdir(exist_ok=True)
                for arm in ("D", "CW"):
                    model = fit_model(args, arm, seed, counts, priors, ref.n_vars, folder, device)
                    for repeat in SEEDS:
                        sample_arm(args, arm, seed, repeat, model, priors, labels, ref.var_names,
                                   folder / f"{arm}_{repeat}.h5ad", device)
                    del model
        evaluate(args, ref, manifests, config, pairs, dict(zip(labels, priors)), guards)
    print(f"CW Xenium complete: {args.output / args.split}", flush=True)


if __name__ == "__main__":
    main()
