"""Training-only reference tables. Indices always address the archived train matrix."""
import numpy as np
from scipy.spatial import cKDTree

K = 16

def find(src, target, allowed):
    allowed = np.asarray(allowed, dtype=int)
    ids = np.zeros((len(target), K), dtype=np.int64)
    dist = np.full(ids.shape, np.inf)
    xy = src[['x','y']].to_numpy()
    for label, rows in target.groupby('cell_type').indices.items():
        donors = allowed[src.cell_type.to_numpy()[allowed] == label]
        if not len(donors):
            continue
        donors = donors[np.argsort(src.index.to_numpy()[donors], kind='stable')]
        d, j = cKDTree(xy[donors]).query(target.iloc[rows][['x','y']].to_numpy(),
                                          k=np.arange(1, min(K,len(donors))+1))
        ids[rows,:d.shape[1]] = donors[j]
        dist[rows,:d.shape[1]] = d
    if np.any((src.index.to_numpy()[ids] == target.index.to_numpy()[:,None]) & np.isfinite(dist)):
        raise ValueError('Self reference in neighbor table')
    return ids,dist

def fold_banks(src):
    rng = np.random.default_rng(1843)
    banks = []
    for grouped in (False, True):
        units, inverse = np.unique(src.block if grouped else src.index, return_inverse=True)
        fold = (rng.permutation(len(units)) % 5)[inverse]
        for i in range(5):
            rows = np.flatnonzero(fold == i)
            donors = np.flatnonzero(fold != i)
            ids,d = find(src, src.iloc[rows], donors)
            assert not np.isin(ids[np.isfinite(d)], rows).any()
            banks.append((rows, ids, d))
    return banks

def distance_weights(d, ell, cap):
    mask = d <= cap
    # Shift before exponentiation to avoid underflow for an isolated point.
    logits = np.where(mask, -0.5*(d/ell)**2, -1e30)
    w = np.exp(logits-logits.max(1,keepdims=True))*mask
    return w/np.maximum(w.sum(1,keepdims=True),1e-20)

def interpolation(raw, ids, d, ell, cap, labels, means):
    w = distance_weights(d,ell,cap)
    pred = np.einsum('nk,nkg->ng',w,raw[ids])
    empty = ~w.any(1)
    pred[empty] = means[labels[empty]]
    return pred

def expression_state(raw, groups):
    u = np.log1p(raw.astype(np.float64))
    for rows in groups:
        sub = u[rows]
        u[rows] = (sub-sub.mean(0))/np.maximum(sub.std(0),0.25)
    _, vec = np.linalg.eigh(u.T@u)
    state = u @ vec[:,-16:]
    return u.astype('float32'), (state/np.maximum(state.std(0),0.1)).astype('float32')

