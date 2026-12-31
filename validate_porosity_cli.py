#!/usr/bin/env python3
"""CLI entry point for the porosity validation suite.

Runs model predictions against all bundled experimental datasets and
generates an aggregated MAE report (PNG plot + Markdown table). The
interlaminar toughness datasets (G_Ic, G_IIc) are reported in their own
section and summary line, apart from the strength / modulus headline MAE.

Usage:
    validate_porosity                    # uses bundled datasets, writes to cwd
    validate_porosity --output-dir PATH  # write reports to specified dir
    validate_porosity --datasets PATH    # use datasets from specified dir
    validate_porosity --quiet            # suppress per-dataset output
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path


def _resolve_version() -> str:
    """Return the package version from importlib.metadata when installed.

    Falls back to ``porosity_fe.__version__`` when running from a source
    checkout that hasn't been pip-installed (e.g. during tests) or from the
    frozen executable, so the only hand-synced version literal is the one
    in ``porosity_fe/__init__.py``. The package is imported only on this
    fallback path, keeping ``--version`` fast for installed copies.
    """
    try:
        from importlib.metadata import PackageNotFoundError, version
        try:
            return version("porosity-fe")
        except PackageNotFoundError:
            pass
    except ImportError:
        pass
    from porosity_fe import __version__
    return __version__


def _resolve_bundled_datasets_dir() -> str:
    """Return path to the bundled datasets directory.

    When frozen by PyInstaller, the datasets are under sys._MEIPASS.
    When run from source, they're at validation/datasets/ next to this file.
    """
    if getattr(sys, 'frozen', False):
        # Running inside a PyInstaller bundle
        base = sys._MEIPASS
        return str(Path(base) / 'validation' / 'datasets')
    # Running from source
    here = Path(__file__).resolve().parent
    return str(here / 'validation' / 'datasets')


def _resolve_bundled_schema_dir() -> str:
    """Return path to the bundled schemas directory."""
    if getattr(sys, 'frozen', False):
        base = sys._MEIPASS
        return str(Path(base) / 'validation' / 'schemas')
    here = Path(__file__).resolve().parent
    return str(here / 'validation' / 'schemas')


def _configure_debug_logging(output_dir: str | os.PathLike) -> str:
    """Attach a DEBUG file handler so a failed run leaves a diagnosable log.

    Returns the path of the log file. The validation pipeline already calls
    ``logger.exception(...)`` on swallowed errors (#19); without a handler at
    DEBUG those tracebacks go nowhere.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
    log_path = output_dir / f'validate_porosity_{stamp}.log'
    handler = logging.FileHandler(log_path, encoding='utf-8')
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter(
        '%(asctime)s %(levelname)s %(name)s: %(message)s'
    ))
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.addHandler(handler)
    # Third-party libraries emit a flood of DEBUG records that bury the
    # validation-pipeline tracebacks this log exists to capture (#19).
    for noisy in ('matplotlib', 'PIL', 'fontTools'):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return str(log_path)


def _ensure_validation_imports():
    """Make validation/ importable regardless of whether we're frozen."""
    if getattr(sys, 'frozen', False):
        # The PyInstaller bundle dir is trusted (we built it), so prepending
        # it is fine.
        base = sys._MEIPASS
        if base not in sys.path:
            sys.path.insert(0, base)
    else:
        # Append, not insert(0, ...): a file dropped next to this script
        # must not be able to shadow a stdlib / site-packages module of the
        # same name on import (#29).
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.append(here)


def _build_arg_parser() -> argparse.ArgumentParser:
    """Construct the argparse driver (also rendered by the docs CLI page)."""
    parser = argparse.ArgumentParser(
        prog='validate_porosity',
        description='Run porosity validation suite against experimental datasets.',
    )
    parser.add_argument(
        '--datasets', type=str, default=None,
        help='Directory containing dataset JSON files '
             '(default: bundled datasets)',
    )
    parser.add_argument(
        '--output-dir', type=str, default=None,
        help='Directory to write report files (default: current directory)',
    )
    parser.add_argument(
        '--quiet', action='store_true',
        help='Suppress per-dataset progress output',
    )
    parser.add_argument(
        '--debug', action='store_true',
        help='Write a per-run DEBUG log (with tracebacks for any failed '
             'datasets) to the output directory',
    )
    parser.add_argument(
        '--jobs', type=int, default=1, metavar='N',
        help='Number of worker processes for the per-dataset validation '
             'walk. 1 (default) runs serially (deterministic, unchanged '
             'behaviour); N>1 parallelises across processes; -1 or 0 uses '
             'all available CPU cores. Results are identical regardless of N.',
    )
    parser.add_argument(
        '--fe', action='store_true',
        help='Also run the FE solver against the strength and modulus '
             'datasets (one FE analysis per data point; about a minute) and '
             'add an "FE path" section to the detail report. Its MAE is '
             'reported apart from the overall MAE.',
    )
    parser.add_argument(
        '--fe-strength', choices=('stiffness', 'empirical'), default=None,
        metavar='RULE',
        help='With --fe: the rule of the FE ply strengths. "empirical" '
             '(the solver\'s default) puts each ply strength on the '
             'calibrated Judd-Wright law of its mode; "stiffness" is the '
             'uncalibrated sqrt(stiffness retention) heuristic, the default '
             'before 1.3.0. The FE moduli do not depend on it.',
    )
    parser.add_argument(
        '--fe-criterion', choices=('tsai_wu', 'hashin', 'max_stress', 'larc04'),
        default=None, metavar='CRITERION',
        help='With --fe: the FE failure criterion, hashin, max_stress, larc04 or, '
             'with --fe-first-ply, tsai_wu. By default max_stress for the '
             'ultimate loads and tsai_wu for the first-ply failures. With larc04 '
             'the compressive strength of '
             'a porous ply is a fibre-kinking prediction from its shear '
             'strength and stiffness.',
    )
    strength = parser.add_mutually_exclusive_group()
    strength.add_argument(
        '--fe-ultimate', action='store_true',
        help='With --fe: compare the tension, compression and shear strengths '
             'with the ultimate load of the laminate, as the tests do '
             '(progressive failure after the first ply). This is the default.',
    )
    strength.add_argument(
        '--fe-first-ply', action='store_true',
        help='With --fe: compare them with the first-ply-failure load instead, '
             'as the interlaminar shear strength always is. In a laminate with '
             'plies across the load that is below what the test measures.',
    )
    parser.add_argument(
        '--no-parity-plots', action='store_true',
        help='Skip the parity figures (predicted against measured, a panel '
             'per property with the 1:1 line): validation_parity_'
             'strength_modulus.png, validation_parity_toughness.png and, '
             'with --fe, validation_parity_fe.png.',
    )
    parser.add_argument(
        '--version', action='version',
        version=f'validate_porosity {_resolve_version()}',
    )
    return parser


def main(argv=None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    if args.fe_strength is not None and not args.fe:
        parser.error("--fe-strength sets the strength rule of the FE run: give --fe.")
    if args.fe_criterion is not None and not args.fe:
        parser.error("--fe-criterion sets the failure criterion of the FE run: give --fe.")
    for given, option in ((args.fe_ultimate, '--fe-ultimate'),
                          (args.fe_first_ply, '--fe-first-ply')):
        if given and not args.fe:
            parser.error(f"{option} sets the strengths of the FE run: give --fe.")
    if args.fe_criterion == 'tsai_wu' and not args.fe_first_ply:
        parser.error("--fe-criterion tsai_wu does not say which mode fails, so it has no "
                     "ultimate load: add --fe-first-ply.")
    # Resolved here, not as the argparse default, so the help text (and the
    # docs built from it) does not embed whatever directory built them.
    if args.output_dir is None:
        args.output_dir = os.getcwd()

    debug_log_path = None
    if args.debug:
        debug_log_path = _configure_debug_logging(args.output_dir)

    _ensure_validation_imports()

    # Import after path setup
    try:
        from validation.validate_all import (
            PARITY_PNG_EMPIRICAL,
            PARITY_PNG_FE,
            PARITY_PNG_TOUGHNESS,
            fe_path_title,
            generate_master_report,
            run_all_datasets,
            run_all_datasets_fe,
            summarize_fe_mae,
            summarize_mae,
            summarize_mae_by_range,
            summarize_toughness_mae,
        )
    except ImportError as e:
        print(f"ERROR: Cannot import validation module: {e}", file=sys.stderr)
        return 2

    # Resolve dataset directory
    datasets_dir = args.datasets or _resolve_bundled_datasets_dir()
    if not Path(datasets_dir).is_dir():
        print(f"ERROR: Datasets directory not found: {datasets_dir}",
              file=sys.stderr)
        return 2

    if not args.quiet:
        print("Running porosity validation suite")
        print(f"  Datasets: {datasets_dir}")
        print(f"  Output:   {args.output_dir}")
        print()

    # Run predictions
    results = run_all_datasets(datasets_dir=datasets_dir, n_jobs=args.jobs)
    fe_results = None
    if args.fe:
        if not args.quiet:
            print("Running the FE solver against the datasets...")
        fe_results = run_all_datasets_fe(
            datasets_dir=datasets_dir, n_jobs=args.jobs,
            **({} if args.fe_strength is None
               else {'strength_degradation': args.fe_strength}),
            **({} if args.fe_criterion is None
               else {'failure_criterion': args.fe_criterion}),
            **({'ultimate': False} if args.fe_first_ply else {}))

    if not args.quiet:
        print(f"Loaded {len(results)} datasets. Generating report...")

    # Ensure output dir exists
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Generate report
    plot_path, md_path = generate_master_report(
        results, output_dir=args.output_dir, fe_results=fe_results,
        emit_parity_pngs=not args.no_parity_plots)

    # Print summary
    n_datasets_ok = 0
    n_datasets_err = 0
    n_props_err = 0
    for ds_name, ds_results in results.items():
        if 'error' in ds_results:
            n_datasets_err += 1
            if not args.quiet:
                print(f"  [ERROR] {ds_name}: {ds_results['error']}")
            continue
        n_datasets_ok += 1
        # A property whose prediction failed is left out of every MAE below;
        # say so rather than let the headline shrink silently.
        for prop, entry in ds_results.items():
            if 'error' in entry:
                n_props_err += 1
                if not args.quiet:
                    print(f"  [ERROR] {ds_name} / {prop}: {entry['error']}")

    summary = summarize_mae(results)

    print()
    print(f"Report: {plot_path}")
    print(f"Detail: {md_path}")
    if not args.no_parity_plots:
        names = [PARITY_PNG_EMPIRICAL, PARITY_PNG_TOUGHNESS]
        if args.fe:
            names.append(PARITY_PNG_FE)
        for name in names:
            parity_path = Path(args.output_dir) / name
            if parity_path.is_file():
                print(f"Parity: {parity_path}")
    if debug_log_path is not None:
        print(f"Debug log: {debug_log_path}")
    print()
    print(f"Datasets processed:  {n_datasets_ok} succeeded, "
          f"{n_datasets_err} failed")
    if n_props_err:
        print(f"Property entries failed: {n_props_err} (left out of the MAE)")
    if summary['n_entries']:
        print(
            f"Overall MAE (property-weighted): "
            f"{summary['property_weighted_mae']:.2f}%  "
            f"(n={summary['n_entries']} paper-property entries)"
        )
        print(
            f"Overall MAE (point-weighted):    "
            f"{summary['point_weighted_mae']:.2f}%  "
            f"(n={summary['n_points']} individual data points)"
        )
        split = summarize_mae_by_range(results)
        if split['within']['n_entries'] and split['beyond']['n_entries']:
            print(f"  up to {split['bound_pct']:g} % voids (calibrated):     "
                  f"{split['within']['property_weighted_mae']:.2f}%  "
                  f"(n={split['within']['n_entries']} entries)")
            print(f"  beyond it (extrapolated):       "
                  f"{split['beyond']['property_weighted_mae']:.2f}%  "
                  f"(n={split['beyond']['n_entries']} entries)")
        print(f"Best MAE:            {summary['best_mae']:.2f}%")
        print(f"Worst MAE:           {summary['worst_mae']:.2f}%")

    # Exploratory and uncalibrated: never folded into the headline above.
    toughness = summarize_toughness_mae(results)
    if toughness['n_entries']:
        print()
        print("Interlaminar toughness (exploratory; uncalibrated placeholder "
              "law, not in the overall MAE):")
        print(
            f"  Toughness MAE (property-weighted): "
            f"{toughness['property_weighted_mae']:.2f}%  "
            f"(n={toughness['n_entries']} paper-property entries)"
        )
        print(
            f"  Toughness MAE (point-weighted):    "
            f"{toughness['point_weighted_mae']:.2f}%  "
            f"(n={toughness['n_points']} individual data points)"
        )

    if fe_results is not None:
        for ds_name, ds_results in fe_results.items():
            for prop, entry in ds_results.items():
                if isinstance(entry, dict) and 'error' in entry and not args.quiet:
                    print(f"  [FE ERROR] {ds_name} / {prop}: {entry['error']}")
        fe = summarize_fe_mae(fe_results, results)
        if fe['overall']['n_entries']:
            print()
            print(f"FE path ({fe_path_title(fe_results)}; not in the "
                  "overall MAE" + (
                      "; ply strengths by the stiffness heuristic"
                      if args.fe_strength == 'stiffness' else "")
                  + (f"; criterion {args.fe_criterion}"
                     if args.fe_criterion is not None else "") + "):")
            print(
                f"  FE MAE (property-weighted): "
                f"{fe['overall']['property_weighted_mae']:.2f}%  "
                f"(n={fe['overall']['n_entries']} paper-property entries)"
            )
            print(
                f"  FE MAE (point-weighted):    "
                f"{fe['overall']['point_weighted_mae']:.2f}%  "
                f"(n={fe['overall']['n_points']} individual data points)"
            )
            for key, label, reference in (
                    ('modulus', 'Moduli', 'CLT'),
                    ('strength', 'Strengths', 'empirical Judd-Wright')):
                cat = fe[key]
                if cat['n_entries']:
                    print(
                        f"  {label + ':':<10} FE {cat['fe_mae']:.2f}% against "
                        f"{reference} {cat['reference_mae']:.2f}%  "
                        f"(n={cat['n_entries']} entries, property-weighted)"
                    )

    return 0


if __name__ == '__main__':
    sys.exit(main())
