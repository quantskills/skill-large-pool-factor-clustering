"""Train-only data loading, representative selection, and reproducible CLI outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from threadpoolctl import threadpool_limits

from ranked_factor_output import build_ranked_factor_set


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read_table(path):
    path = Path(path)
    if path.suffix.lower() in {'.parquet', '.pq'}:
        return pd.read_parquet(path)
    if path.suffix.lower() == '.csv':
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    raise ValueError('Input must be a CSV or a single Parquet file')


def dates(values):
    return pd.to_datetime(values.astype(str), format='mixed', errors='coerce').dt.normalize()


def train_slice(frame, start, end):
    if pd.Timestamp(start) > pd.Timestamp(end):
        raise ValueError('train-start must be on or before train-end')
    frame = frame.copy()
    frame['date'] = dates(frame['date'])
    if frame['date'].isna().any():
        raise ValueError('Input contains unparseable dates')
    frame = frame.loc[frame['date'].between(start, end, inclusive='both')].copy()
    if frame.empty:
        raise ValueError('No rows in the declared Train range')
    return frame


def manifest_names(path):
    if path is None:
        return None
    payload = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if isinstance(payload, dict):
        payload = next((payload[key] for key in ('selected_factors', 'factors', 'candidates', 'items')
                        if key in payload), None)
    if not isinstance(payload, list) or not payload:
        raise ValueError('Manifest must contain a nonempty list of factor IDs')
    names = []
    for item in payload:
        if isinstance(item, dict):
            item = next((item[key] for key in ('factor', 'factor_id', 'factor_name', 'name') if key in item), None)
        if not isinstance(item, str) or not item.strip():
            raise ValueError('Invalid factor ID in manifest')
        names.append(item)
    if len(set(names)) != len(names):
        raise ValueError('Manifest factor IDs must be unique')
    return sorted(names)


def percentile(x):
    return (rankdata(x) - 1) / max(1, len(x) - 1)


def quality(series, calendar):
    annual = []
    for year in calendar.year.unique():
        chunk = series[:, calendar.year == year, :2]
        std = chunk.std(axis=1, ddof=1) if chunk.shape[1] > 1 else np.zeros((len(series), 2))
        means = chunk.mean(axis=1)
        annual.append(np.divide(means, std, out=np.zeros_like(means), where=std > 1e-12))
    annual = np.stack(annual)
    med, low = np.median(annual, axis=0), annual.min(axis=0)
    layer_means = series[:, :, 2:].mean(axis=1)
    monotone = [spearmanr(np.arange(len(v)), v).statistic if len(v) > 1 and np.ptp(v) > 0 else 0.0
                for v in layer_means]
    return (0.35 * percentile(med[:, 0]) + 0.20 * percentile(low[:, 0])
            + 0.25 * percentile(med[:, 1]) + 0.10 * percentile(low[:, 1])
            + 0.10 * percentile(monotone))


@dataclass
class Curves:
    names: list[str]
    values: np.ndarray  # factor × date × (IC, spread, optional layer returns)
    scores: np.ndarray
    audit: dict

    def matrix(self):
        return np.concatenate((self.values[:, :, 0], self.values[:, :, 1],
                               self.values[:, :, 2:].reshape(len(self.names), -1)), axis=1)


def load_curves(frame, start, end, expected=None, impute=False, high_missing=0.20):
    aliases = {'date': ('trade_date', 'datetime'), 'factor': ('factor_name', 'factor_id', 'name'),
               'ic': ('daily_ic', 'pearson_ic', 'rank_ic'), 'layer_spread': ('spread', 'layer_spread_mean')}
    frame = frame.rename(columns={c: str(c).lower() for c in frame})
    for target, options in aliases.items():
        if target not in frame:
            source = next((c for c in options if c in frame), None)
            if source is None:
                raise ValueError(f'Curve table is missing {target}')
            frame = frame.rename(columns={source: target})
    frame = train_slice(frame, start, end)
    if frame['factor'].isna().any() or frame['factor'].astype(str).str.strip().eq('').any():
        raise ValueError('Train factor IDs must be nonempty')
    frame['factor'] = frame['factor'].astype(str)
    if frame.duplicated(['factor', 'date']).any():
        raise ValueError('Duplicate (factor, date) keys in Train')
    layers = sorted((c for c in frame if c.startswith('layer_') and c[6:].isdigit()), key=lambda c: int(c[6:]))
    fields = ['ic', 'layer_spread', *layers]
    calendar = pd.DatetimeIndex(sorted(frame['date'].unique()))
    groups = {name: group.set_index('date') for name, group in frame.groupby('factor', sort=True)}
    if expected is not None and set(groups) - set(expected):
        raise ValueError('Train curve table contains factor IDs outside the frozen manifest')
    names, series, records = [], [], []
    for name in (expected if expected is not None else sorted(groups)):
        row = {'factor': name}
        group = groups.get(name)
        if group is None:
            records.append(dict(row, reason='absent_from_train', missing_fraction=1.0, high_missing=True))
            continue
        data = group.reindex(calendar)[fields].apply(pd.to_numeric, errors='coerce').to_numpy(float, copy=True)
        invalid = ~np.isfinite(data)
        missing = float(invalid.mean())
        row.update(missing_fraction=missing, high_missing=bool(missing >= high_missing), imputed_values=0)
        records.append(row)
        if invalid.any():
            if not impute or invalid.all(axis=0).any():
                row['reason'] = 'incomplete_train_curve' if not impute else 'all_missing_curve_channel'
                continue
            data[invalid] = np.nan
            data = np.where(invalid, np.nanmedian(data, axis=0), data)
            row['imputed_values'] = int(invalid.sum())
        sign = -1 if data[:, 0].mean() < 0 else 1
        data[:, :2] *= sign
        if sign < 0 and layers:
            data[:, 2:] = data[:, 2:][:, ::-1]
        row.update(reason='', orientation=sign)
        names.append(name)
        series.append(data)
    if len(names) < 2 or len(calendar) < 2:
        raise ValueError('Need at least two usable factors and two Train dates')
    values = np.stack(series)
    return Curves(names, values, quality(values, calendar), {
        'train_dates': calendar.strftime('%Y-%m-%d').tolist(), 'layer_columns': layers,
        'input_factor_count': len(records), 'factor_audit': records,
        'imputation': 'factor/channel Train median' if impute else 'none',
        'calendar_source': 'observed Train dates in input',
    })


def zscore_rows(values):
    x = values - values.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    return np.divide(x, std, out=np.zeros_like(x), where=std > 1e-12)


def correlation_distance(curves):
    x = zscore_rows(curves.values[:, :, :2])
    corr = sum(x[:, :, j] @ x[:, :, j].T for j in range(2)) / (2 * x.shape[1])
    distance = np.clip(1 - corr, 0, 2)
    np.fill_diagonal(distance, 0)
    return distance


def pca_embedding(curves, seed):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    matrix = StandardScaler().fit_transform(curves.matrix())
    n = min(96, *matrix.shape)
    if not np.any(matrix):
        raise ValueError('No variation in standardized Train curves')
    embedding = PCA(n_components=n, random_state=seed).fit_transform(matrix)
    norm = np.linalg.norm(embedding, axis=1, keepdims=True)
    return np.divide(embedding, norm, out=np.zeros_like(embedding), where=norm > 1e-12)


@dataclass
class Result:
    labels: np.ndarray
    parameters: dict
    distance: np.ndarray | None = None
    embedding: np.ndarray | None = None
    forced: dict[int, int] | None = None  # cluster -> original factor row
    rule: str = '0.80 Train robust quality + 0.20 within-cluster centrality'
    arrays: dict = field(default_factory=dict)
    fields: dict = field(default_factory=dict)  # per-factor assignment diagnostics


def assignments(names, scores, result, k):
    labels = np.asarray(result.labels, dtype=int)
    if labels.shape != (len(names),) or (labels < -1).any():
        raise ValueError('Invalid cluster labels')
    clusters = sorted(set(labels) - {-1})
    if k is not None and len(clusters) != k:
        raise ValueError(f'Observed {len(clusters)} nonempty clusters; requested {k}')
    rows, selected = [], []
    for cluster in sorted(set(labels)):
        members = np.flatnonzero(labels == cluster)
        if cluster == -1:
            centrality = [None] * len(members)
            score = [None] * len(members)
            winner = -1
        else:
            if result.distance is not None:
                distances = result.distance[np.ix_(members, members)].mean(axis=1)
            elif result.embedding is not None:
                x = result.embedding[members]
                distances = np.linalg.norm(x - x.mean(axis=0), axis=1)
            else:
                distances = np.zeros(len(members))
            centrality = rankdata(-distances) / len(members)
            score = 0.80 * scores[members] + 0.20 * centrality
            winner = (int(result.forced[cluster]) if result.forced is not None
                      else int(members[np.argmax(score)]))
            if winner not in members:
                raise ValueError('Representative is not a member of its assigned cluster')
        for j, index in enumerate(members):
            row = dict(factor=names[index], cluster=int(cluster), cluster_size=int(len(members)),
                       robust_quality=float(scores[index]), centrality=None if cluster == -1 else float(centrality[j]),
                       selection_score=None if cluster == -1 else float(score[j]),
                       representative=bool(index == winner), is_noise=bool(cluster == -1))
            for field_name, values in result.fields.items():
                row[field_name] = np.asarray(values)[index].item()
            rows.append(row)
            if index == winner:
                selected.append(row)
    return rows, selected, len(clusters)


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def output_allowed(path):
    # For this file inside scripts/, keep artifacts out of the distributable skill.
    skill = Path(__file__).resolve().parent.parent
    if (skill / 'SKILL.md').is_file() and path.resolve().is_relative_to(skill):
        raise ValueError('Use an output directory outside the Skill directory')


def emit(output, method, args, names, scores, audit, result, k, input_hashes, aliases=False, extras=None):
    rows, selected, observed = assignments(names, scores, result, k)
    arrays = dict(result.arrays)
    if result.embedding is not None:
        arrays.setdefault('train_embedding', result.embedding)
    if result.distance is not None:
        arrays.setdefault('train_distance', result.distance)
    if any(not np.isfinite(array).all() for array in arrays.values()):
        raise ValueError('Method produced a nonfinite artifact')
    output_allowed(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f'Output directory is not empty: {output}')
    json_file(output / 'selected_factors.json', dict(schema_version='1.0.0', selected_factors=selected, train_only=True))
    pd.DataFrame(rows).to_csv(output / 'cluster_assignments.csv', index=False)
    json_file(output / 'factor_order.json', names)
    meta = dict(method=method, parameters=result.parameters, representative_rule=result.rule, curve_audit=audit)
    json_file(output / 'method_metadata.json', meta)
    for name, values in arrays.items():
        np.save(output / f'{name}.npy', values, allow_pickle=False)
    for name, frame in (extras or {}).items():
        frame.to_csv(output / f'{name}.csv', index=False)
    if aliases:
        json_file(output / 'clusters.json', rows)
        json_file(output / 'audit.json', meta)
    receipt = dict(method=method, train_range=[args.train_start, args.train_end],
                   input_sha256=next(iter(input_hashes.values())), inputs_sha256=input_hashes,
                   factor_count=len(names), factor_count_before_audit=audit.get('input_factor_count', len(names)),
                   n_clusters_requested=k, n_clusters_observed=observed, representatives=len(selected),
                   parameters=result.parameters, finite_artifacts=True, unique_factors=len(set(names)) == len(names),
                   outlier_count=sum(row['is_noise'] for row in rows),
                   no_valid_or_oos_used=True, random_state=args.random_state,
                   outputs_sha256={p.name: sha256(p) for p in sorted(output.iterdir())})
    json_file(output / 'audit_receipt.json', receipt)
    primary = getattr(args, 'panel', None) or getattr(args, 'curves', None)
    envelope = build_ranked_factor_set(
        selected,
        dataset_id=f"{method}-k{'auto' if k is None else k}-{args.train_end}",
        producer=Path(__file__).resolve().parent.parent.name,
        selection_method=method,
        source_profile='factor-panel' if getattr(args, 'panel', None) else 'factor-curve-table',
        source_path=Path(primary),
        source_sha256=input_hashes[str(Path(primary).resolve())],
        as_of=args.train_end,
        score_key='selection_score',
        evaluation_ref='artifact://local/method_metadata.json',
        evidence_ref='artifact://local/audit_receipt.json',
        checks=['train-only-input', 'finite-curves', 'cluster-count', 'real-factor-representatives'],
        warnings=[f"{audit.get('input_factor_count', len(names)) - len(names)} factors rejected"]
        if audit.get('input_factor_count', len(names)) - len(names) > 0 else [],
    )
    json_file(output / 'ranked_factor_set.json', envelope)
    if aliases:
        json_file(output / 'receipt.json', receipt)
    print(f'{method}: {len(names)} factors, {observed} clusters, {len(selected)} selected -> {output}')


def cli_base(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--manifest', type=Path, help='Frozen JSON manifest')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--train-start', required=True)
    parser.add_argument('--train-end', required=True)
    parser.add_argument('--random-state', type=int, default=20261117)
    return parser


def sizes(values, n, default=(160,)):
    requested = values or list(default)
    if len(set(requested)) != len(requested) or any(not 1 <= k <= n for k in requested):
        raise ValueError(f'Provide unique --n-clusters values between 1 and {n}')
    return requested


def run_curve(method, fit, configure=None, variable=False, default=(160,)):
    parser = cli_base(f'Train-only {method} factor clustering')
    parser.add_argument('--curves', required=True, type=Path)
    parser.add_argument('--impute-missing', action='store_true')
    if not variable:
        parser.add_argument('--n-clusters', type=int, action='append')
    if configure:
        configure(parser)
    args = parser.parse_args()
    try:
        with threadpool_limits(limits=1):
            hashes = {str(p.resolve()): sha256(p) for p in (args.curves, args.manifest) if p is not None}
            output_allowed(args.output_dir)
            data = load_curves(read_table(args.curves), args.train_start, args.train_end,
                               manifest_names(args.manifest), args.impute_missing)
            ks = [None] if variable else sizes(args.n_clusters, len(data.names), default)
            for k in ks:
                result = fit(data, k, args)
                out = args.output_dir / f'k_{k}' if len(ks) > 1 else args.output_dir
                emit(out, method, args, data.names, data.scores, data.audit, result, k, hashes)
    except (ValueError, OSError, ImportError, KeyError) as exc:
        parser.exit(2, f'error: {exc}\n')
