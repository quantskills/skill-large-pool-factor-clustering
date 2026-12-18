"""Fixed-K curve clustering and co-assignment consensus."""
import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import Birch, KMeans, SpectralClustering
from sklearn.mixture import GaussianMixture

from curve_runtime import Result, assignments, correlation_distance, pca_embedding, zscore_rows

BASE_METHODS = ('average_linkage', 'complete_linkage', 'ward', 'spectral', 'birch',
                'gmm', 'standard_kmeans', 'greedy_kmedoids')
LARGE_METHODS = ('average_linkage', 'complete_linkage', 'ward', 'spectral', 'greedy_kmedoids')


def validate_distance_matrix(data):
    distance = np.asarray(data, dtype=float)
    if distance.ndim != 2 or distance.shape[0] != distance.shape[1]:
        raise ValueError('Precomputed distance must be a square matrix')
    if not np.isfinite(distance).all():
        raise ValueError('Precomputed distance contains nonfinite values')
    if (distance < -1e-12).any():
        raise ValueError('Precomputed distance contains negative values')
    if not np.allclose(distance, distance.T, atol=1e-12, rtol=0):
        raise ValueError('Precomputed distance must be symmetric')
    if not np.allclose(np.diag(distance), 0.0, atol=1e-12, rtol=0):
        raise ValueError('Precomputed distance diagonal must be zero')
    return np.maximum(distance, 0.0)


def tree_labels(data, k, method, precomputed=False):
    n = len(data)
    if n == 1:
        return np.zeros(1, dtype=int), np.empty((0, 4))
    data = validate_distance_matrix(data) if precomputed else np.asarray(data, dtype=float)
    if not np.isfinite(data).all():
        raise ValueError('Clustering features contain nonfinite values')
    condensed_or_vectors = squareform(data, checks=False) if precomputed else data
    tree = linkage(condensed_or_vectors, method=method)
    if k == 1:
        return np.zeros(n, dtype=int), tree
    if k == n:
        return np.arange(n), tree
    return cut_tree(tree, n_clusters=[k]).ravel(), tree


def greedy_build(distance, k):
    n = len(distance)
    medoids = [int(np.argmin(distance.sum(axis=0)))]
    nearest = distance[:, medoids[0]].copy()
    while len(medoids) < k:
        gain = np.maximum(nearest[:, None] - distance, 0).sum(axis=0)
        gain[medoids] = -np.inf
        winner = int(np.argmax(gain))
        medoids.append(winner)
        nearest = np.minimum(nearest, distance[:, winner])
    labels = distance[:, medoids].argmin(axis=1)
    labels[medoids] = np.arange(k)  # duplicates stay uniquely represented on distance ties
    return labels, medoids


def configure_gamma(parser):
    parser.add_argument('--gamma', type=float, default=1.0, help='RBF exp(-gamma * distance^2)')


class CurveMethods:
    def __init__(self, data, args):
        self.data, self.seed, self.args = data, args.random_state, args
        self._dist = self._embedding = None

    @property
    def dist(self):
        if self._dist is None:
            self._dist = correlation_distance(self.data)
        return self._dist

    @property
    def embedding(self):
        if self._embedding is None:
            self._embedding = pca_embedding(self.data, self.seed)
        return self._embedding

    def fit(self, method, k):
        n = len(self.data.names)
        if method in ('average_linkage', 'complete_linkage'):
            mode = method.split('_')[0]
            labels, tree = tree_labels(self.dist, k, mode, precomputed=True)
            return Result(labels, {'linkage': mode, 'metric': 'mean IC/spread correlation distance'},
                          distance=self.dist, arrays={'linkage': tree})
        if method == 'ward':
            x = zscore_rows(self.data.values[:, :, :2]).transpose(0, 2, 1).reshape(n, -1)
            labels, tree = tree_labels(x, k, 'ward')
            return Result(labels, {'linkage': 'ward', 'metric': 'euclidean', 'feature': 'row-zscore IC and spread'},
                          embedding=x, arrays={'linkage': tree})
        if method == 'spectral':
            gamma = self.args.gamma
            if not np.isfinite(gamma) or gamma <= 0:
                raise ValueError('gamma must be positive and finite')
            affinity = np.exp(-gamma * self.dist**2)
            if k in (1, n):
                labels = np.zeros(n, dtype=int) if k == 1 else np.arange(n)
            else:
                labels = SpectralClustering(n_clusters=k, affinity='precomputed', assign_labels='kmeans',
                                            n_init=20, random_state=self.seed).fit_predict(affinity)
            return Result(labels, dict(gamma=gamma, affinity='rbf', assign_labels='kmeans', n_init=20),
                          distance=self.dist, arrays={'affinity': affinity})
        if method == 'greedy_kmedoids':
            labels, medoids = greedy_build(self.dist, k)
            return Result(labels, {'algorithm': 'BUILD (no swap)', 'ties': 'lexicographic factor ID; medoid owns itself',
                                   'objective': float(self.dist[np.arange(n), np.asarray(medoids)[labels]].sum())},
                          distance=self.dist, forced=dict(enumerate(medoids)), rule='actual BUILD medoid',
                          arrays={'medoid_indices': np.asarray(medoids)})
        x = self.embedding
        embedding = dict(pca_components=x.shape[1], standardization='Train feature-wise', row_normalization=True)
        if method == 'birch':
            thresholds = (0.5, 0.3, 0.2, 0.1, 0.05, 0.02)
            attempts = []
            for threshold in thresholds:
                birch = Birch(threshold=threshold, branching_factor=50, n_clusters=None).fit(x)
                all_centers = birch.subcluster_centers_
                used, inverse = np.unique(birch.labels_, return_inverse=True)
                centers = all_centers[used]
                attempts.append(dict(threshold=threshold, occupied_subclusters=len(centers)))
                if len(centers) >= k:
                    break
            else:
                raise ValueError(f'BIRCH did not yield {k} occupied subclusters: {attempts}')
            groups, tree = tree_labels(centers, k, 'ward')
            return Result(groups[inverse], dict(**embedding, birch_threshold=threshold, attempts=attempts,
                                                branching_factor=50, merge='unweighted Ward on occupied subcluster centers'),
                          embedding=x, arrays={'subcluster_centers': centers, 'subcluster_indices': inverse,
                                               'subcluster_linkage': tree})
        if method == 'gmm':
            params = dict(covariance_type='diag', reg_covar=1e-5, max_iter=200, n_init=1)
            model = GaussianMixture(n_components=k, **params, random_state=self.seed).fit(x)
            if not model.converged_:
                raise ValueError('Gaussian Mixture failed to converge')
            return Result(model.predict(x), dict(**embedding, **params, iterations=int(model.n_iter_)), embedding=x,
                          arrays={'component_means': model.means_, 'component_covariances': model.covariances_,
                                  'component_weights': model.weights_})
        if method == 'standard_kmeans':
            params = dict(n_init=20, max_iter=500, algorithm='lloyd')
            model = KMeans(n_clusters=k, **params, random_state=self.seed).fit(x)
            return Result(model.labels_, dict(**embedding, **params), embedding=x,
                          arrays={'cluster_centers': model.cluster_centers_})
        raise ValueError(f'Unknown method {method}')


def consensus(data, k, args):
    engine = CurveMethods(data, args)
    n = len(data.names)
    agreement = np.zeros((n, n), dtype=float)
    votes = np.zeros(n, dtype=int)
    parameters = {}
    base_labels = []
    for method in BASE_METHODS:
        run = engine.fit(method, k)
        _, winners, _ = assignments(data.names, data.scores, run, k)
        mask = np.isin(data.names, [row['factor'] for row in winners])
        votes += mask
        agreement += run.labels[:, None] == run.labels
        base_labels.append(run.labels)
        parameters[method] = run.parameters
    agreement /= len(BASE_METHODS)
    dist = 1 - agreement
    labels, tree = tree_labels(dist, k, 'average', precomputed=True)
    stability = np.empty(n, dtype=float)
    for label in np.unique(labels):
        i = np.flatnonzero(labels == label)
        stability[i] = (agreement[np.ix_(i, i)].sum(axis=1) - 1) / (len(i) - 1) if len(i) > 1 else 1.0
    return Result(labels, dict(base_methods=list(BASE_METHODS), base_k=k, base_weight='equal', recluster='average',
                               singleton_stability=1.0, base_parameters=parameters), distance=dist,
                  arrays={'consensus': agreement, 'base_labels': np.stack(base_labels), 'linkage': tree},
                  fields={'cluster_stability': stability, 'representative_stability': votes / len(BASE_METHODS)})
