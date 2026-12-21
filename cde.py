"""DE/clustered-sorted-best/1 -- the clustered agglomerative DE of
Ali et al. (Symmetry 2023, 'ABCDE') as used in PREP (Algorithm 1) and the
JNCA 2025 VM-scheduling paper.

Algorithm (PREP, Algorithm 1):
    pop      = generate_pop(...)                       # mu P, Eq.(1)
    clusters = agglomerative(pop)                      # similar genes grouped
    rank clusters by their best gene                   # "sorted"
    differential = Best(K_rand_i) - Best(K_rand_j)     # two distinct random clusters
    donor   U_i = X_i + F * differential               # Eq.(3), F = 0.5
    trial   = binomial crossover(donor, X_i, CR)       # adaptive CR (CRL / CRS)
    keep trial if better (greedy selection), assign it to the
    cluster the agglomerative model predicts, re-rank clusters.

Implementation choices that the papers leave open (all are parameters,
documented, and reported in the manuscript):
  * number of clusters k: cut the Ward dendrogram at its largest gap,
    bounded to [k_min, k_max]   (ABCDE: "chosen from the dendrogram")
  * agglomerative 'predict' for a new gene: nearest cluster centroid
  * adaptive CR: CR_L after a successful trial, CR_S after a failure
    (ABCDE CRL/CRS rule); per-individual, initial CR = 0.7
  * optional periodic full re-clustering (`recluster_every`, default off
    = faithful to Algorithm 1, which clusters once)

Multi-objective mode (needed for the cost / CO2 / SLA-risk front):
  the same operator, with 'best' and 'better' read in Pareto terms --
  a cluster's best gene is its member with the lowest non-dominated rank,
  ties broken by largest crowding distance; selection is (mu + lambda)
  non-dominated sorting with crowding (Deb et al. 2002).
"""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage


# ---------------------------------------------------------------- clustering
def agglomerative(pop, k_min=2, k_max=None):
    """Ward-linkage agglomerative clustering; k from the largest dendrogram gap."""
    n = len(pop)
    k_max = k_max or max(k_min, int(np.sqrt(n)))
    Z = linkage(pop, method="ward")
    h = Z[:, 2]                                   # merge heights, ascending
    # cutting between merge n-k-1 and n-k leaves k clusters
    ks = np.arange(k_min, min(k_max, n - 1) + 1)
    gaps = h[n - ks] - h[n - ks - 1]
    k = int(ks[np.argmax(gaps)])
    labels = fcluster(Z, t=k, criterion="maxclust") - 1
    return labels


def centroids(pop, labels):
    ids = np.unique(labels)
    return ids, np.stack([pop[labels == c].mean(axis=0) for c in ids])


# ------------------------------------------------------- Pareto utilities
def nondominated_rank(F):
    """Fast non-dominated sort. F: (n, m), minimise. Returns rank (0 = front)."""
    n = len(F)
    le = (F[:, None, :] <= F[None, :, :]).all(-1)
    lt = (F[:, None, :] < F[None, :, :]).any(-1)
    dom = le & lt                                  # dom[i, j]: i dominates j
    n_dom = dom.sum(0)
    rank = np.full(n, -1)
    front = np.where(n_dom == 0)[0]
    r = 0
    while len(front):
        rank[front] = r
        n_dom = n_dom - dom[front].sum(0)
        n_dom[rank >= 0] = -1
        front = np.where(n_dom == 0)[0]
        r += 1
    return rank


def crowding(F, rank):
    cd = np.zeros(len(F))
    for r in np.unique(rank):
        idx = np.where(rank == r)[0]
        if len(idx) <= 2:
            cd[idx] = np.inf
            continue
        for m in range(F.shape[1]):
            o = idx[np.argsort(F[idx, m])]
            span = F[o[-1], m] - F[o[0], m] or 1.0
            cd[o[0]] = cd[o[-1]] = np.inf
            cd[o[1:-1]] += (F[o[2:], m] - F[o[:-2], m]) / span
    return cd


def pareto_order(F):
    """Sort key: lower rank first, then larger crowding."""
    rank = nondominated_rank(F)
    cd = crowding(F, rank)
    return np.lexsort((-cd, rank)), rank, cd


# ---------------------------------------------------------------- the DE
class ClusteredDE:
    """DE/clustered-sorted-best/1.

    f       : callable(X) -> (n,) single objective, or (n, m) for multi-objective.
              Receives a whole batch (vectorised evaluation).
    bounds  : (D, 2) array.
    """

    def __init__(self, f, bounds, np_=50, F=0.5, cr_init=0.7, cr_large=0.9,
                 cr_small=0.1, k_min=2, k_max=None, recluster_every=0,
                 multi_objective=False, seed=0, init=None, clustered=True):
        self.f, self.b = f, np.asarray(bounds, float)
        self.D = len(self.b)
        self.NP, self.F = np_, F
        self.crL, self.crS = cr_large, cr_small
        self.k_min, self.k_max = k_min, k_max
        self.recluster_every = recluster_every
        self.mo = multi_objective
        self.clustered = clustered          # False: ablation without clustering
        self.rng = np.random.default_rng(seed)
        lo, hi = self.b[:, 0], self.b[:, 1]
        self.X = lo + self.rng.random((np_, self.D)) * (hi - lo)   # mu P ~ U(lo, hi)
        if init is not None:                                       # optional seeds
            init = np.atleast_2d(init)[:np_]
            self.X[:len(init)] = np.clip(init, lo, hi)
        self.CR = np.full(np_, cr_init)
        self.fit = self._eval(self.X)
        self.nfe = np_
        self.labels = agglomerative(self.X, k_min, k_max)
        self.history = []

    # -- helpers ------------------------------------------------------------
    def _eval(self, X):
        y = np.asarray(self.f(X), float)
        return y if self.mo else y.reshape(-1)

    def _cluster_bests(self):
        """Rank (sort) the clusters by their best gene; return best index per cluster."""
        ids = np.unique(self.labels)
        if self.mo:
            order, _, _ = pareto_order(self.fit)
            pos = np.empty(len(order), int)
            pos[order] = np.arange(len(order))
            score = pos.astype(float)                  # lower = better
        else:
            score = self.fit
        bests = np.array([np.where(self.labels == c)[0][np.argmin(score[self.labels == c])]
                          for c in ids])
        return bests[np.argsort(score[bests], kind="stable")]   # sorted clusters

    # -- one generation -------------------------------------------------------
    def step(self):
        lo, hi = self.b[:, 0], self.b[:, 1]
        bests = self._cluster_bests()
        K = len(bests)
        n = self.NP
        # differential = Best(K_rand_i) - Best(K_rand_j), two distinct clusters
        if not self.clustered:             # ablation: random-member differential
            r1 = self.rng.integers(0, n, n)
            r2 = (r1 + self.rng.integers(1, n, n)) % n
            diff = self.X[r1] - self.X[r2]
        elif K >= 2:
            a = self.rng.integers(0, K, n)
            c = (a + self.rng.integers(1, K, n)) % K
            diff = self.X[bests[a]] - self.X[bests[c]]
        else:                                          # degenerate: one cluster
            r1, r2 = self.rng.integers(0, n, (2, n))
            diff = self.X[r1] - self.X[r2]
        V = self.X + self.F * diff                     # Eq.(3): U = X_i + F * diff
        # binomial crossover with per-individual adaptive CR
        mask = self.rng.random((n, self.D)) < self.CR[:, None]
        mask[np.arange(n), self.rng.integers(0, self.D, n)] = True
        U = np.where(mask, V, self.X)
        # bounce-back repair into the box
        U = np.where(U < lo, lo + self.rng.random(U.shape) * (self.X - lo), U)
        U = np.where(U > hi, hi - self.rng.random(U.shape) * (hi - self.X), U)
        fu = self._eval(U)
        self.nfe += n

        if not self.mo:
            win = fu <= self.fit                       # greedy selection, Eq.(10)
            self.X[win], self.fit[win] = U[win], fu[win]
        else:
            # (mu + lambda) Pareto survival; a trial "wins" if it survives
            Xall = np.vstack([self.X, U])
            Fall = np.vstack([self.fit, fu])
            order, _, _ = pareto_order(Fall)
            keep = np.sort(order[:n])
            self.X, self.fit = Xall[keep], Fall[keep]
            # each survivor carries its parent's label; win = it is a new trial
            self.labels = np.concatenate([self.labels, self.labels])[keep]
            win = keep >= n
        # adaptive CR: CR_L after success, CR_S after failure (ABCDE)
        self.CR = np.where(win, self.crL, self.crS)
        # agglomerative 'predict': accepted genes join their nearest cluster
        ids, C = centroids(self.X, self.labels)
        moved = win
        if moved.any():
            d = ((self.X[moved, None, :] - C[None]) ** 2).sum(-1)
            self.labels[moved] = ids[np.argmin(d, axis=1)]
        self.history.append(self.best_value())

    def best_value(self):
        if self.mo:
            return nondominated_rank(self.fit).tolist().count(0)
        return float(self.fit.min())

    def run(self, max_gen=None, max_nfe=None, callback=None):
        g = 0
        while (max_gen is None or g < max_gen) and (max_nfe is None or self.nfe < max_nfe):
            if self.recluster_every and g and g % self.recluster_every == 0:
                self.labels = agglomerative(self.X, self.k_min, self.k_max)
            self.step()
            g += 1
            if callback:
                callback(self, g)
        return self

    # -- results ----------------------------------------------------------------
    def best(self):
        i = int(np.argmin(self.fit))
        return self.X[i], self.fit[i]

    def front(self):
        r = nondominated_rank(self.fit)
        return self.X[r == 0], self.fit[r == 0]


# ------------------------------------------------------------------------------
class DennDE(ClusteredDE):
    """DE/clustered-sorted-best/1 exactly as in the authors' implementation
    (THE_Denn.ipynb, used for DENN/PREP):

      * every generation the CURRENT population is clustered by agglomerative
        clustering on cosine distance with average linkage into k = 5 clusters
        (the original implementation's cluster_population re-initialised a random population
        at this point; we treat that as an unintended leftover and cluster the
        evolving population);
      * each cluster is sorted by fitness (multi-objective: non-dominated rank,
        then crowding distance);
      * for every target, three distinct clusters are drawn at random and their
        best genes a, b, c form the donor  v = a + F (b - c);
      * binomial crossover with CR = max(0.9, min(improvement, 1)), which is
        >= 0.9; we use CR = 0.9 (improvement above 90 % is negligible);
      * greedy one-to-one selection (single objective) or (mu + lambda) Pareto
        survival with crowding (multi-objective).
    """

    def __init__(self, f, bounds, np_=50, F=0.5, n_clusters=5, cr=0.9,
                 multi_objective=False, seed=0, init=None):
        super().__init__(f, bounds, np_=np_, F=F, multi_objective=multi_objective,
                         seed=seed, init=init)
        self.k, self.cr = n_clusters, cr

    def _labels(self):
        from scipy.spatial.distance import pdist
        Z = linkage(pdist(self.X, "cosine"), method="average")
        return fcluster(Z, t=min(self.k, len(self.X)), criterion="maxclust") - 1

    def step(self):
        lo, hi = self.b[:, 0], self.b[:, 1]
        n = self.NP
        self.labels = self._labels()
        if self.mo:
            order, _, _ = pareto_order(self.fit)
            score = np.empty(n); score[order] = np.arange(n)
        else:
            score = self.fit
        ids = np.unique(self.labels)
        bests = np.array([np.where(self.labels == c)[0][np.argmin(score[self.labels == c])]
                          for c in ids])
        K = len(bests)
        if K >= 3:
            pick = np.array([self.rng.choice(K, 3, replace=False) for _ in range(n)])
            a, b, c = (self.X[bests[pick[:, i]]] for i in range(3))
        else:                                    # too few clusters: random members
            r = np.array([self.rng.choice(n, 3, replace=False) for _ in range(n)])
            a, b, c = self.X[r[:, 0]], self.X[r[:, 1]], self.X[r[:, 2]]
        V = a + self.F * (b - c)
        mask = self.rng.random((n, self.D)) < self.cr
        mask[np.arange(n), self.rng.integers(0, self.D, n)] = True
        U = np.where(mask, V, self.X)
        U = np.where(U < lo, lo + self.rng.random(U.shape) * (self.X - lo), U)
        U = np.where(U > hi, hi - self.rng.random(U.shape) * (hi - self.X), U)
        fu = self._eval(U)
        self.nfe += n
        if not self.mo:
            win = fu <= self.fit
            self.X[win], self.fit[win] = U[win], fu[win]
        else:
            Xall, Fall = np.vstack([self.X, U]), np.vstack([self.fit, fu])
            order, _, _ = pareto_order(Fall)
            keep = np.sort(order[:n])
            self.X, self.fit = Xall[keep], Fall[keep]
        self.history.append(self.best_value())
