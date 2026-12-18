"""Train-only cross-sectional panel processing, PCA loadings and bulk curve runs."""
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from curve_runtime import (Result, dates, emit, json_file, load_curves, output_allowed, read_table,
                           sha256, train_slice)


PAIRWISE_MULTIPLIER = {
    'average_linkage': 2,
    'complete_linkage': 2,
    'ward': 1,
    'spectral': 3,
    'greedy_kmedoids': 2,
}


def panel_days(path, names, args, require_returns=False):
    frame = read_table(path)
    required = {'date', 'ticker'}
    if require_returns:
        required.update(('forward_return', 'return_end_date'))
    if set(names) & {'date', 'ticker', 'forward_return', 'return_end_date'}:
        raise ValueError('Factor IDs collide with reserved panel columns')
    missing = (required | set(names)) - set(frame)
    if missing:
        raise ValueError(f'Panel is missing columns: {sorted(missing)}')
    frame = train_slice(frame, args.train_start, args.train_end)
    if frame['ticker'].isna().any() or frame['ticker'].astype(str).str.strip().eq('').any():
        raise ValueError('Ticker must be nonempty')
    if frame.duplicated(['date', 'ticker']).any():
        raise ValueError('Duplicate (date, ticker) keys in Train')
    for date, day in frame.sort_values(['date', 'ticker']).groupby('date', sort=True):
        yield (date, day[names].apply(pd.to_numeric, errors='coerce').to_numpy(float), day)


def pca_loadings(path, names, args):
    p = len(names)
    if p < 2 or args.min_cross_section < 2:
        raise ValueError('PCA requires at least two factors and min-cross-section >= 2')
    corr = np.zeros((p, p))
    daily = []
    for date, x, _ in panel_days(path, names, args):
        complete = x[np.isfinite(x).all(axis=1)]
        reason = ''
        if len(complete) < args.min_cross_section:
            reason = 'insufficient_complete_cross_section'
        else:
            centered = complete - complete.mean(axis=0)
            std = centered.std(axis=0, ddof=0)
            if (std <= 1e-12).any():
                reason = 'constant_factor_on_complete_cross_section'
            else:
                z = centered / std
                corr += z.T @ z / len(z)
        daily.append(dict(date=str(date.date()), stocks=len(x), complete_stocks=len(complete), reason=reason))
    accepted = sum(not row['reason'] for row in daily)
    if not accepted:
        raise ValueError('No eligible daily cross-section: check missing and constant factors')
    corr /= accepted
    eigenvalues, eigenvectors = np.linalg.eigh(corr)
    eigenvalues, eigenvectors = eigenvalues[::-1].copy(), eigenvectors[:, ::-1].copy()
    if eigenvalues.min() < -1e-8:
        raise ValueError('Mean daily correlation is not positive semidefinite')
    eigenvalues = eigenvalues.clip(0)
    signs = np.sign(eigenvectors[np.abs(eigenvectors).argmax(axis=0), np.arange(p)])
    eigenvectors *= signs
    cumulative = np.cumsum(eigenvalues) / eigenvalues.sum()
    components = int(np.searchsorted(cumulative, 0.9)) + 1
    embedding = eigenvectors[:, :components] * np.sqrt(eigenvalues[:components])
    return embedding, dict(daily_correlation=corr, eigenvalues=eigenvalues, eigenvectors=eigenvectors,
                           cumulative_explained_variance=cumulative), pd.DataFrame(daily), accepted


def run_loading(args, names, ks, hashes):
    x, arrays, daily, accepted = pca_loadings(args.panel, names, args)
    audit = dict(input_factor_count=len(names), train_days_observed=len(daily), eligible_days=accepted,
                 min_cross_section=args.min_cross_section, missing_policy='common finite stocks within each day',
                 degenerate_day_policy='audit and skip date; never remove a manifest factor')
    for k in ks:
        model = KMeans(n_clusters=k, n_init=20, max_iter=500, algorithm='lloyd', random_state=args.random_state).fit(x)
        labels = model.labels_
        nearest = {}
        for c in np.unique(labels):
            indices = np.flatnonzero(labels == c)
            nearest[int(c)] = int(indices[np.linalg.norm(x[indices] - model.cluster_centers_[c], axis=1).argmin()])
        result = Result(labels, dict(target_variance=0.9, actual_components=x.shape[1], row_normalization=False,
                                     eigen_loading='eigenvector * sqrt(eigenvalue)', date_weight='equal', ddof=0,
                                     n_init=20, max_iter=500, algorithm='lloyd'), embedding=x, forced=nearest,
                        rule='nearest member to K-Means centroid; ties by factor ID',
                        arrays=dict(arrays, cluster_centers=model.cluster_centers_))
        out = args.output_dir / f'k_{k}' if len(ks) > 1 else args.output_dir
        emit(out, 'pca_loading_kmeans', args, names, np.zeros(len(names)), audit, result, k, hashes,
             aliases=True, extras={'daily_cross_section_audit': daily})


def build_panel_curves(path, names, args):
    if args.min_cross_section < 2:
        raise ValueError('min-cross-section must be at least 2')
    n = len(names)
    records, by_date = [], []
    stock_count = 0
    finite_total = np.zeros(n, dtype=int)
    seen_dates = np.zeros(n, dtype=int)
    min_valid = np.full(n, np.iinfo(np.int64).max)
    for date, x, day in panel_days(path, names, args, require_returns=True):
        stock_count += len(x)
        valid = np.isfinite(x)
        counts = valid.sum(axis=0)
        finite_total += counts
        seen_dates += counts > 0
        min_valid = np.minimum(min_valid, counts)
        end_dates = dates(day['return_end_date'])
        returns = pd.to_numeric(day['forward_return'], errors='coerce').to_numpy(float)
        finite_return = np.isfinite(returns)
        if (finite_return & (end_dates.isna() | (end_dates <= date)).to_numpy()).any():
            raise ValueError(f'Missing or invalid forward-return end date on {date.date()}')
        eligible = (end_dates.notna() & (end_dates > date) & (end_dates <= pd.Timestamp(args.train_end))).to_numpy()
        mature = finite_return & eligible
        usable_pairs = valid & mature[:, None]
        complete_counts = usable_pairs.sum(axis=0)
        for j, name in enumerate(names):
            by_date.append(dict(date=str(date.date()), factor=name, panel_stocks=len(x), finite_factor_stocks=int(counts[j]),
                                missing_factor_fraction=float(1 - counts[j] / len(x)), mature_return_stocks=int(mature.sum()),
                                usable_pairs=int(complete_counts[j])))
        if not mature.any():
            continue
        for j, name in enumerate(names):
            record = dict(date=date, factor=name, ic=np.nan, layer_spread=np.nan)
            use = usable_pairs[:, j]
            if complete_counts[j] >= max(10, args.min_cross_section):
                a, b = x[use, j], returns[use]
                if a.std() > 1e-12 and b.std() > 1e-12:
                    record['ic'] = np.corrcoef(a, b)[0, 1]
                    ordered_returns = b[np.argsort(a, kind='stable')]
                    layers = [chunk.mean() for chunk in np.array_split(ordered_returns, 10)]
                    record.update({f'layer_{i+1}': v for i, v in enumerate(layers)})
                    record['layer_spread'] = layers[-1] - layers[0]
            records.append(record)
    if not records:
        raise ValueError('No available forward returns whose horizon ends within Train')
    curves = pd.DataFrame(records)
    daily = pd.DataFrame(by_date)
    factor = pd.DataFrame(dict(factor=names, panel_rows=stock_count, finite_rows=finite_total,
                               missing_fraction=1 - finite_total / stock_count, observed_dates=seen_dates,
                               date_coverage=seen_dates / daily['date'].nunique(), min_daily_finite_stocks=min_valid))
    factor['high_missing'] = factor['missing_fraction'] >= args.high_missing_fraction
    return curves, {'daily_panel_audit': daily, 'factor_panel_audit': factor}


def run_large(args, names, hashes):
    from hierarchical_methods import LARGE_METHODS, CurveMethods
    from curve_runtime import sizes

    started = perf_counter()
    output_allowed(args.output_dir)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('Large pool run requires an empty output directory')
    if not 0 < args.high_missing_fraction <= 1:
        raise ValueError('high-missing-fraction must be in (0, 1]')
    if not np.isfinite(args.memory_budget_mib) or args.memory_budget_mib <= 0:
        raise ValueError('memory-budget-mib must be positive and finite')
    if args.panel:
        frame, extras = build_panel_curves(args.panel, names, args)
        day_policy = ('mature labels only; Pearson IC; decile means from sorted factor values; '
                      'ties by ticker; no raw panel imputation')
    else:
        frame, extras = read_table(args.curves), {}
        day_policy = 'precomputed curves from user; upstream stock coverage not available'
    try:
        data = load_curves(frame, args.train_start, args.train_end, names, args.impute_missing,
                           args.high_missing_fraction)
    except ValueError as exc:
        # Preserve raw Train audit even when no curves survive quality checks.
        if extras:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            for name, table in extras.items():
                table.to_csv(args.output_dir / f'{name}.csv', index=False)
        raise exc
    data.audit['source_policy'] = day_policy
    data.audit['high_missing_fraction'] = args.high_missing_fraction
    rejected = [row for row in data.audit['factor_audit'] if row['reason']]
    if rejected and not args.allow_exclusions:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(data.audit['factor_audit']).to_csv(args.output_dir / 'factor_curve_audit.csv', index=False)
        for name, table in extras.items():
            table.to_csv(args.output_dir / f'{name}.csv', index=False)
        raise ValueError(f'{len(rejected)} factors failed the Train audit; see output, or explicitly --allow-exclusions')
    extras['factor_curve_audit'] = pd.DataFrame(data.audit['factor_audit'])
    data.audit['allow_exclusions'] = args.allow_exclusions
    prep = perf_counter() - started
    engine = CurveMethods(data, args)
    ks = sizes(args.n_clusters, len(data.names))
    methods = list(LARGE_METHODS) if args.all_methods else args.method
    if len(set(methods)) != len(methods):
        raise ValueError('Repeated large-pool method')
    budget_bytes = int(args.memory_budget_mib * 1024 ** 2)
    curve_bytes = int(data.values.nbytes)
    pairwise_bytes = int(len(data.names) ** 2 * 8)
    preflight = []
    for method in methods:
        multiplier = PAIRWISE_MULTIPLIER[method]
        estimate = curve_bytes + multiplier * pairwise_bytes
        preflight.append(dict(method=method, factor_count=len(data.names), train_dates=len(data.audit['train_dates']),
                              curve_array_bytes=curve_bytes, dense_pairwise_bytes=pairwise_bytes,
                              pairwise_multiplier=multiplier, estimated_minimum_bytes=estimate,
                              declared_budget_bytes=budget_bytes, within_budget=estimate <= budget_bytes,
                              estimate_scope='major NumPy arrays only; not peak process RSS'))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    preflight_path = args.output_dir / 'resource_preflight.json'
    json_file(preflight_path, preflight)
    preflight_sha256 = sha256(preflight_path)
    failed = [row for row in preflight if not row['within_budget']]
    if failed:
        methods_text = ', '.join(row['method'] for row in failed)
        raise ValueError(f'Estimated major arrays exceed declared memory budget for: {methods_text}')
    for method in methods:
        resource = next(row for row in preflight if row['method'] == method)
        for k in ks:
            started = perf_counter()
            result = engine.fit(method, k)
            meta = dict(data.audit, resources=dict(resource,
                                                   resource_preflight='artifact://local/../../resource_preflight.json',
                                                   resource_preflight_sha256=preflight_sha256,
                                                   preprocess_seconds=prep,
                                                   fit_seconds=perf_counter() - started,
                                                   numerical_library_threads=1))
            emit(args.output_dir / method / f'k_{k}', method, args, data.names, data.scores, meta,
                 result, k, hashes, extras=extras)
