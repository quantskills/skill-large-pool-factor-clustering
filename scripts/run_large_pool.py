#!/usr/bin/env python3
from pathlib import Path
from threadpoolctl import threadpool_limits

from curve_runtime import cli_base, manifest_names, output_allowed, sha256, sizes
from panel_methods import run_large


def main():
    parser = cli_base('Train-only large_pool')
    from hierarchical_methods import LARGE_METHODS, configure_gamma
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--panel', type=Path)
    source.add_argument('--curves', type=Path)
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument('--method', choices=LARGE_METHODS, action='append')
    method.add_argument('--all-methods', action='store_true')
    parser.add_argument('--memory-budget-mib', type=float, required=True,
                        help='Declared budget for conservative major-array preflight')
    parser.add_argument('--allow-exclusions', action='store_true')
    parser.add_argument('--impute-missing', action='store_true')
    parser.add_argument('--high-missing-fraction', type=float, default=0.20)
    configure_gamma(parser)
    parser.add_argument('--min-cross-section', type=int, default=20)
    parser.add_argument('--n-clusters', type=int, action='append')
    args = parser.parse_args()
    if not args.manifest:
        parser.error('--manifest is required')
    try:
        with threadpool_limits(limits=1):
            output_allowed(args.output_dir)
            names = manifest_names(args.manifest)
            hashes = {str(p.resolve()): sha256(p) for p in (args.panel or args.curves, args.manifest)}
            run_large(args, names, hashes)
    except (ValueError, OSError, ImportError, KeyError) as exc:
        parser.exit(2, f'error: {exc}\n')


if __name__ == '__main__':
    main()
