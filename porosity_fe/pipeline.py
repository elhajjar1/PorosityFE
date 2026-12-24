"""Sweep orchestrator: ``_analyze_one`` worker + ``compare_configurations``."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import logging
import math
import os
from typing import Any

import numpy as np

from ._ply_angles import _resolve_ply_angles
from .empirical import EmpiricalSolver
from .materials import MATERIALS, MaterialProperties
from .mesh import CompositeMesh, _expand_layup, _layers_merge_angles
from .porosity_field import POROSITY_CONFIGS, PorosityField
from .results import ConfigArtifacts, ConfigResult

logger = logging.getLogger("porosity_fe_analysis")

# Layup descriptor accepted by both ``CompositeMesh`` and ``EmpiricalSolver``:
# either a sentinel string (``'QI'`` / ``'UD'``) or an explicit list of ply
# angles in degrees. ``tuple`` is included for callers that build the layup
# from an immutable sequence.
LayupSpec = str | list[float] | tuple[float, ...]

# Production mesh resolution ``(nx, ny, nz)``, the single source of truth for
# the sweep (``_analyze_one``), the app and ``refinement_study``. ``nz = None``
# means one element layer per ply; resolve the triple for a laminate with
# :func:`_default_mesh_resolution`, never by reading this tuple directly.
_DEFAULT_MESH_RES: tuple[int, int, int | None] = (30, 10, None)

# Largest ``nz`` of the production default (``nz_max`` of
# :func:`_default_mesh_resolution` and :func:`build_empirical_pipeline`). A
# laminate with more plies gets the largest ``nz`` up to it whose element
# layers each cover plies of a single angle (a blocked layup such as
# ``[0_4/90_4]`` resolves within it); without one it gets this many layers,
# which do not resolve its plies (a warning; ``FESolver`` warns too and
# thermal solves refuse), and an explicit ``mesh_res`` resolves them. At the
# cap the mesh has 14,400 elements, and a direct FE solve with the knockdown
# peaked at 1.3 GB (pristine reference solved first, as the app does) to
# 2.3 GB (``FESolver.solve`` alone keeps the porous factorization while it
# solves the pristine reference).
_DEFAULT_NZ_MAX = 48


def _check_nz_max(nz_max) -> int:
    if isinstance(nz_max, bool) or not isinstance(nz_max, (int, np.integer)) or nz_max <= 0:
        raise ValueError(f"nz_max must be a positive integer, got {nz_max!r}.")
    return int(nz_max)


def _default_mesh_resolution(n_plies: int, ply_angles: LayupSpec | None = None, *,
                             nz_max: int = _DEFAULT_NZ_MAX) -> tuple[int, int, int]:
    """Production ``(nx, ny, nz)`` for a laminate of ``n_plies`` plies.

    ``nx`` and ``ny`` come from :data:`_DEFAULT_MESH_RES`; ``nz`` is
    ``n_plies`` (one element layer per ply, so the FE laminate is the
    requested one) up to ``nz_max`` (default :data:`_DEFAULT_NZ_MAX`), which
    bounds the memory of an FE solve on the default mesh of a thick custom
    laminate. The 24-ply presets give ``(30, 10, 24)``. The empirical
    failure loads do not depend on the mesh.

    Above ``nz_max`` plies, with the layup ``ply_angles`` (a pattern repeats
    to ``n_plies``, as in :class:`~porosity_fe.CompositeMesh`), ``nz`` is
    the largest value up to ``nz_max`` whose element layers each cover plies
    of a single angle, so the FE layup is still the requested one (issue
    #226): a unidirectional laminate keeps ``nz_max``, blocks of four plies
    of one angle resolve with as many layers as blocks or more. Without such
    a value, or without ``ply_angles``, ``nz = nz_max``, whose element
    layers merge plies of different angles: logged as a WARNING, with the
    ``mesh_res`` that resolves them.

    Raises
    ------
    ValueError
        If ``n_plies`` or ``nz_max`` is not a positive integer.
    """
    if isinstance(n_plies, bool) or not isinstance(n_plies, (int, np.integer)) \
            or n_plies <= 0:
        raise ValueError(f"n_plies must be a positive integer, got {n_plies!r}.")
    nz_max = _check_nz_max(nz_max)
    nx, ny, nz = _DEFAULT_MESH_RES
    if nz is not None:
        return (nx, ny, nz)
    n_plies = int(n_plies)
    if n_plies <= nz_max:
        return (nx, ny, n_plies)
    if ply_angles is not None:
        layup = _expand_layup(_resolve_ply_angles(ply_angles), n_plies)
        for candidate in range(nz_max, 0, -1):
            if not _layers_merge_angles(layup, candidate):
                logger.info(
                    "Default mesh: nz = %d for the %d-ply laminate (at most %d); "
                    "each element layer covers plies of one angle, so the FE "
                    "layup is the requested one.", candidate, n_plies, nz_max)
                return (nx, ny, candidate)
    logger.warning(
        "Default mesh: nz capped at %d for the %d-ply laminate, so its element "
        "layers merge plies of different angles and an FE solve analyses the "
        "element layup, not the requested one; pass mesh_res=(%d, %d, %d) to "
        "resolve every ply.", nz_max, n_plies, nx, ny, n_plies)
    return (nx, ny, nz_max)


def build_empirical_pipeline(
    material: MaterialProperties,
    void_volume_fraction: float,
    *,
    ply_angles: LayupSpec = 'QI',
    mesh_res: tuple[int, int, int] | None = None,
    porosity_config: dict[str, Any] | None = None,
    seed: int | None = None,
    solver_kwargs: dict[str, Any] | None = None,
    nz_max: int = _DEFAULT_NZ_MAX,
    mesh_kwargs: dict[str, Any] | None = None,
) -> tuple[PorosityField, CompositeMesh, EmpiricalSolver]:
    """Factory: ``(material, Vp) -> (PorosityField, CompositeMesh, EmpiricalSolver)``.

    Single point of change for mesh defaults and ply-angle handling. The
    three-step construction recurs in :func:`_analyze_one`, the UQ helper
    in :mod:`porosity_fe.uq`, every script in ``examples/``, and several
    tests; channeling them through this factory means future tweaks to the
    mesh defaults or ply-angle handling happen exactly once. See issue
    #120.

    Parameters
    ----------
    material : MaterialProperties
        Pristine composite material.
    void_volume_fraction : float
        Specimen-average void volume fraction in ``[0, 1]``.
    ply_angles : str or list of float, optional
        Layup descriptor passed to both :class:`CompositeMesh` and
        :class:`EmpiricalSolver`. Defaults to ``'QI'``.
    mesh_res : (int, int, int), optional
        ``(nx, ny, nz)`` element counts. Defaults to the production
        resolution ``(30, 10, material.n_plies)``, one element layer per ply
        (``nz`` up to ``nz_max``; see :func:`_default_mesh_resolution`). The
        empirical failure loads do not depend on it; the per-node
        ``nodal_knockdown`` field is sampled at its nodes.
    nz_max : int, optional
        Keyword-only cap on the default ``nz`` (default 48): above it a
        layup that has no ``nz`` up to the cap with single-angle element
        layers gets ``nz_max`` layers that merge plies, with a warning.
        Ignored with ``mesh_res``.
    porosity_config : dict, optional
        Extra keyword arguments forwarded to :class:`PorosityField` (e.g.
        ``distribution``, ``void_shape``, ``cluster_location``,
        ``discrete_voids``). ``seed`` may be set here or via the dedicated
        ``seed`` parameter — the explicit ``seed=`` argument wins.
    seed : int, optional
        Recorded into the porosity field for reproducibility provenance.
        Overrides any ``seed`` key in ``porosity_config``.
    solver_kwargs : dict, optional
        Extra keyword arguments for :class:`EmpiricalSolver`, e.g. the
        coefficient overrides ``judd_wright_alpha`` / ``power_law_n`` /
        ``linear_beta``, or ``toughness_knockdown``, the law of the toughness
        modes ``'mode_I_toughness'`` / ``'mode_II_toughness'``.
    mesh_kwargs : dict, optional
        Extra keyword arguments for :class:`CompositeMesh`, e.g. the plate
        size ``length`` / ``width`` in mm (default 50 x 20) or
        ``delaminations``.

    Returns
    -------
    (PorosityField, CompositeMesh, EmpiricalSolver)
        The fully-constructed pipeline ready for ``get_failure_load`` /
        ``get_all_failure_loads`` calls.
    """
    pf_kwargs: dict[str, Any] = dict(porosity_config or {})
    if seed is not None:
        pf_kwargs['seed'] = seed
    pf = PorosityField(material, void_volume_fraction, **pf_kwargs)
    nx, ny, nz = (_default_mesh_resolution(material.n_plies, ply_angles, nz_max=nz_max)
                  if mesh_res is None else mesh_res)
    mesh = CompositeMesh(pf, material, nx=nx, ny=ny, nz=nz,
                         ply_angles=ply_angles, **(mesh_kwargs or {}))
    emp = EmpiricalSolver(mesh, material, ply_angles=ply_angles,
                          **(solver_kwargs or {}))
    return pf, mesh, emp


# ============================================================
# SECTION 8: ANALYSIS PIPELINE
# ============================================================

def _laminate_material(material: MaterialProperties, ply_angles: LayupSpec = 'QI',
                       t_ply: float | None = None) -> MaterialProperties:
    """``material`` with the laminate of a sweep: an explicit layup sets the
    ply count, ``t_ply`` the ply thickness (mm). The material itself for the
    defaults."""
    changes: dict[str, Any] = {}
    if not isinstance(ply_angles, str):
        angles = list(ply_angles)
        if not angles:
            raise ValueError("ply_angles is empty.")
        changes['n_plies'] = len(angles)
    if t_ply is not None:
        if isinstance(t_ply, bool) or not isinstance(t_ply, (int, float)) \
                or not (math.isfinite(t_ply) and t_ply > 0.0):
            raise ValueError(
                f"t_ply must be a positive ply thickness in mm; got {t_ply!r}.")
        changes['t_ply'] = float(t_ply)
    return dataclasses.replace(material, **changes) if changes else material


def _sweep_material(material_name: str, ply_angles: LayupSpec = 'QI',
                    t_ply: float | None = None,
                    material: MaterialProperties | None = None
                    ) -> MaterialProperties:
    """:func:`_laminate_material` of a preset, or of ``material`` when one
    is given (``material_name`` is then only its label)."""
    return _laminate_material(
        MATERIALS[material_name] if material is None else material,
        ply_angles, t_ply)


def _check_sweep_material(material_name: str,
                          material: MaterialProperties | None) -> None:
    """Refuse an unknown preset, or a ``material`` that is not one."""
    if material is None:
        if material_name not in MATERIALS:
            raise ValueError(
                f"Unknown material {material_name!r}. "
                f"Available presets: {sorted(MATERIALS)}."
            )
    elif not isinstance(material, MaterialProperties):
        raise TypeError(
            f"material must be a MaterialProperties or None; got "
            f"{type(material).__name__}.")


def _laminate_task_args(material_name: str, ply_angles: LayupSpec,
                        t_ply: float | None,
                        material: MaterialProperties | None = None) -> tuple:
    """The laminate arguments a sweep appends to each ``_analyze_one`` task:
    none for the default laminate of a preset, so its tasks are the
    six-tuples they always were. Raises here, in the parent, for a bad
    laminate."""
    _sweep_material(material_name, ply_angles, t_ply, material)
    if material is not None:
        # The object travels with the task: a worker process has only the
        # presets to look a name up in.
        return (ply_angles, t_ply, material)
    if isinstance(ply_angles, str) and ply_angles == 'QI' and t_ply is None:
        return ()
    return (ply_angles, t_ply)


def _analyze_one(Vp: float,
                 name: str,
                 config: dict,
                 material_name: str,
                 applied_stress: float,
                 seed: int | None = None,
                 ply_angles: LayupSpec = 'QI',
                 t_ply: float | None = None,
                 material: MaterialProperties | None = None
                 ) -> tuple[float, str, dict]:
    """Build PorosityField/CompositeMesh/EmpiricalSolver for one (Vp, config).

    Top-level (picklable) helper so this can be dispatched to a
    :class:`concurrent.futures.ProcessPoolExecutor` from
    :func:`compare_configurations` for a ~Nx speedup on the 5 x 5 sweep
    (#52). Each call is fully independent — no shared mutable state — so
    the result of the parallel execution is order-invariant.

    The returned dict carries both the live solver objects (mesh /
    empirical_solver / porosity_field) and the headline empirical
    knockdown table; the public-facing :func:`compare_configurations`
    splits this into :class:`ConfigResult` / :class:`ConfigArtifacts`
    (#44 item 3). Keeping the worker dict intact preserves the
    parallel-sweep pickle contract (#52).

    Parameters
    ----------
    Vp : float
        Void volume fraction in [0, 1].
    name : str
        Configuration name (key in ``POROSITY_CONFIGS``).
    config : dict
        Porosity-field constructor kwargs.
    material_name : str
        Material preset name. Resolved inside the worker so the parent
        process doesn't need to pickle the :class:`MaterialProperties`
        dataclass across the boundary (it's keyed by name anyway).
    applied_stress : float
        Reserved for downstream solver hooks; **currently unused**.
        Accepted for parity with the ``compare_configurations`` signature
        even though the empirical knockdown does not consume it, so
        changing this value will not affect the worker's output (#132).
    seed : int, optional
        Recorded into the porosity field for reproducibility provenance.
    ply_angles, t_ply : optional
        The laminate of the sweep, as :func:`compare_configurations` takes
        them.

    Returns
    -------
    (Vp, name, result_dict)
        Tuple keyed on ``(Vp, name)`` so the caller can deterministically
        re-assemble results even when the worker pool reorders completion.
    """
    material = _sweep_material(material_name, ply_angles, t_ply, material)
    porosity_field, mesh, empirical = build_empirical_pipeline(
        material, Vp, ply_angles=ply_angles, porosity_config=config, seed=seed,
    )
    emp_results = empirical.get_all_failure_loads()

    result = {
        'config': config,
        'mesh': mesh,
        'porosity_field': porosity_field,
        'empirical_solver': empirical,
        'empirical': emp_results,
    }
    return (Vp, name, result)


def _build_config_result(name: str, Vp: float, raw: dict) -> ConfigResult:
    """Distill the worker-dict shape into a lightweight :class:`ConfigResult`.

    Reads the headline compression / Judd-Wright knockdown from the inner
    ``empirical`` table so the convenience scalars on the result match
    what the existing rankings code prints (#44 item 3). The nested
    ``empirical`` dict is carried verbatim so existing callers (JSON
    exporter, plot helpers, tests reading
    ``cfg['empirical']['compression'][model]['knockdown']``) keep working.
    """
    emp = raw['empirical']
    headline = emp['compression']['judd_wright']
    # Carry the seed off the PorosityField so the JSON exporter's
    # provenance block can recover it without holding the live field.
    pf = raw.get('porosity_field')
    seed_val = getattr(pf, 'seed', None) if pf is not None else None
    # Headline is now a FailureResult; the dict-style shim keeps the
    # legacy ``['failure_stress']`` access working too.
    return ConfigResult(
        Vp=float(Vp),
        config_name=str(name),
        config=raw['config'],
        failure_stress=float(headline['failure_stress']),
        knockdown=float(headline['knockdown']),
        model=str(headline['model']),
        empirical=emp,
        seed=seed_val,
    )


def _build_config_artifacts(raw: dict) -> ConfigArtifacts:
    """Bundle the live worker objects into a :class:`ConfigArtifacts`."""
    return ConfigArtifacts(
        mesh=raw['mesh'],
        empirical_solver=raw['empirical_solver'],
        porosity_field=raw['porosity_field'],
        field_results=raw.get('field_results'),
    )


def _resolve_n_jobs(n_jobs: int | None) -> int:
    """Normalise ``n_jobs`` to a positive worker count.

    ``None``/``0``/``-1`` map to ``os.cpu_count() or 1`` so callers can
    request "all cores" without having to look up the count themselves.
    ``1`` preserves the serial path for reproducibility / debugging.
    """
    if n_jobs is None or n_jobs <= 0:
        return os.cpu_count() or 1
    return int(n_jobs)


def _log_result_summary(name: str, result: dict, *, is_parallel: bool) -> None:
    """Emit the per-config result-summary log lines.

    Both branches of :func:`compare_configurations` (serial + parallel)
    surface the same headline numbers — Judd-Wright compression /ILSS
    knockdowns and the closed-form local sensitivities (#65). Keeping the
    formatting in one place means future log-format tweaks happen once
    (#122).

    Parameters
    ----------
    name : str
        Configuration name (used in the message text).
    result : dict
        The raw worker dict returned by :func:`_analyze_one`. Contains the
        nested ``empirical`` table and the live ``empirical_solver``.
    is_parallel : bool
        ``True`` formats a single-line "Configuration X done — ..." line
        suitable for interleaved parallel completions. ``False`` uses the
        indented multi-line serial UX. The tornado line is always emitted
        last when sensitivities are available.
    """
    comp_kd = result['empirical']['compression']['judd_wright']['knockdown']
    ilss_kd = result['empirical']['ilss']['judd_wright']['knockdown']
    if is_parallel:
        logger.info("  Configuration %s done — "
                    "compression KD (J-W) %.3f, ILSS KD (J-W) %.3f",
                    name, comp_kd, ilss_kd)
    else:
        logger.info("    Compression KD (J-W): %.3f", comp_kd)
        logger.info("    ILSS KD (J-W):        %.3f", ilss_kd)

    # Issue #65: surface the closed-form local sensitivities at the same
    # Vp_mean used for the headline KD. The empirical solver only lives
    # on the worker dict (post-#103 it moves to ConfigArtifacts), so when
    # the caller has stripped artifacts we degrade gracefully rather than
    # raise.
    solver = result.get('empirical_solver')
    if solver is None:
        logger.info(
            "    Tornado [%s]: (sensitivities unavailable: "
            "re-run with return_artifacts=True)", name)
        return
    s = solver.local_sensitivities(mode='compression', model='judd_wright')
    logger.info(
        "    Tornado [%s]: dKD/dVp=%.3g, dKD/dcoef=%.3g",
        name, s['dKD_dVp'], s['dKD_dcoef'])


def _run_config_tasks(tasks: list[tuple], workers: int
                      ) -> dict[tuple[float, str], dict]:
    """Run ``_analyze_one`` over ``tasks``, serially or in one process pool.

    Returns the raw worker dicts keyed by ``(Vp, name)``.
    """
    raw_results: dict[tuple[float, str], dict] = {}
    if workers == 1 or len(tasks) <= 1:
        # Serial path — preserves the legacy behaviour byte-for-byte and
        # avoids the ProcessPoolExecutor fork cost for trivially small
        # sweeps. The per-config "Configuration: ..." log lines fire here
        # too, mirroring the original CLI UX.
        for task in tasks:
            logger.info("\n  Configuration: %s", task[1])
            Vp_out, name_out, result = _analyze_one(*task)
            raw_results[(Vp_out, name_out)] = result
            _log_result_summary(name_out, result, is_parallel=False)
    else:
        logger.info("Parallel sweep: %d task(s) across %d worker process(es)",
                    len(tasks), workers)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_analyze_one, *task) for task in tasks]
            for fut in concurrent.futures.as_completed(futures):
                Vp_out, name_out, result = fut.result()
                raw_results[(Vp_out, name_out)] = result
                _log_result_summary(name_out, result, is_parallel=True)
    return raw_results


def _assemble_vp_results(void_volume_fraction: float, configs: dict,
                         raw_results: dict[tuple[float, str], dict]
                         ) -> tuple[dict[str, ConfigResult], dict[str, ConfigArtifacts]]:
    """Split one Vp's raw worker dicts into results and artifacts, and log
    the ranking."""
    # Re-assemble in the original config insertion order so callers see a
    # deterministic dict regardless of which worker finished first.
    # Split the worker dict into the public-facing lightweight
    # ConfigResult (numbers + nested empirical table) and the parallel
    # ConfigArtifacts (live mesh / solver / field), per #44 item 3.
    results: dict[str, ConfigResult] = {}
    artifacts: dict[str, ConfigArtifacts] = {}
    for name in configs:
        raw = raw_results[(void_volume_fraction, name)]
        results[name] = _build_config_result(name, void_volume_fraction, raw)
        artifacts[name] = _build_config_artifacts(raw)

    _bar = '=' * 70
    logger.info("\n%s", _bar)
    logger.info("RANKINGS (by compression strength, Judd-Wright)")
    logger.info("%s", _bar)
    ranked = sorted(
        results.keys(),
        key=lambda c: results[c].failure_stress,
        reverse=True,
    )
    for i, name in enumerate(ranked, 1):
        logger.info("  %d. %s: %.1f MPa", i, name, results[name].failure_stress)
    return results, artifacts


def compare_configurations(void_volume_fraction: float,
                           material_name: str = 'T800_epoxy',
                           applied_stress: float = -1500.0,
                           configs: dict | None = None,
                           seed: int | None = None,
                           n_jobs: int = 1,
                           return_artifacts: bool = False,
                           *,
                           ply_angles: LayupSpec = 'QI',
                           t_ply: float | None = None,
                           material: MaterialProperties | None = None):
    """Main analysis function — loops through porosity configurations.

    Parameters
    ----------
    void_volume_fraction : float
        Specimen-average void volume fraction in [0, 1].
    material_name : str
        Material preset name; validated against :data:`MATERIALS`. With
        ``material=`` it is only the label of that material.
    applied_stress : float
        Reserved for downstream solver hooks; **currently unused**. The
        empirical knockdown sweep does not consume this value, so passing
        a different number will not change the returned results. Retained
        in the signature for forward compatibility (#132).
    configs : dict, optional
        Mapping of configuration name -> :class:`PorosityField` kwargs.
        Defaults to the bundled :data:`POROSITY_CONFIGS`.
    seed : int, optional
        Recorded into provenance and threaded into each
        :class:`PorosityField` for reproducibility (#55). The pipeline is
        deterministic, so this does not alter results today.
    n_jobs : int, optional
        Number of worker processes to use for the per-configuration sweep
        (#52). ``1`` (default) runs serially — bit-for-bit identical to
        the legacy behaviour, useful for tests / debugging. ``N > 1``
        dispatches the (Vp, config) calls to a
        :class:`concurrent.futures.ProcessPoolExecutor` of that size.
        ``0`` / ``-1`` / ``None`` resolve to :func:`os.cpu_count`. Results
        are deterministically re-assembled by ``(Vp, name)`` regardless
        of completion order, so the returned dict is independent of ``N``.
    return_artifacts : bool, optional
        If ``False`` (default), returns ``Dict[str, ConfigResult]`` —
        numbers only, JSON-friendly, safe to retain in long batch loops
        (#44 item 3). If ``True``, returns a tuple
        ``(Dict[str, ConfigResult], Dict[str, ConfigArtifacts])`` so
        callers that need the live ``mesh`` / ``empirical_solver`` /
        ``porosity_field`` objects (plot helpers, the GUI, the
        ``--plots`` CLI path) can still get them. Existing callers that
        accessed ``results[name]['mesh']`` need to switch to the
        artifacts dict; the legacy keys now raise :class:`KeyError` with
        a hint pointing to ``return_artifacts=True``.
    ply_angles : str or list of float, optional
        Keyword-only. The layup: ``'QI'`` (default) or ``'UD'``, tiled to
        the preset's ply count, or an explicit list of ply angles in
        degrees, which also sets the ply count.
    t_ply : float, optional
        Keyword-only. Ply thickness in mm, replacing the preset's: the porous
        laminate's own, voids included.
    material : MaterialProperties, optional
        Keyword-only. A material to analyse instead of a preset, e.g. one
        read with :func:`~porosity_fe.load_material_from_json`.

    Returns
    -------
    Dict[str, ConfigResult]
        When ``return_artifacts=False`` (default).
    Tuple[Dict[str, ConfigResult], Dict[str, ConfigArtifacts]]
        When ``return_artifacts=True``.
    """
    _check_sweep_material(material_name, material)
    # ``None`` means the bundled set; an explicit empty dict runs nothing.
    configs = POROSITY_CONFIGS if configs is None else configs
    workers = _resolve_n_jobs(n_jobs)

    _bar = '=' * 70
    logger.info("\n%s", _bar)
    logger.info("POROSITY ANALYSIS: Vp = %.1f%%", void_volume_fraction * 100)
    logger.info("Material: %s", material_name)
    logger.info("%s", _bar)

    # Build the (Vp, name, config, ...) task list once. We always iterate
    # the original ``configs`` dict so the assembled output preserves the
    # caller's configuration ordering (Python dicts are insertion-ordered)
    # regardless of which worker finishes first.
    laminate = _laminate_task_args(material_name, ply_angles, t_ply, material)
    tasks = [
        (void_volume_fraction, name, config, material_name, applied_stress, seed,
         *laminate)
        for name, config in configs.items()
    ]
    raw_results = _run_config_tasks(tasks, workers)
    results, artifacts = _assemble_vp_results(void_volume_fraction, configs,
                                              raw_results)

    if return_artifacts:
        return results, artifacts
    return results


def sweep_configurations(void_volume_fractions, material_name: str = 'T800_epoxy',
                         applied_stress: float = -1500.0,
                         configs: dict | None = None,
                         seed: int | None = None,
                         n_jobs: int = 1,
                         return_artifacts: bool = False,
                         *,
                         ply_angles: LayupSpec = 'QI',
                         t_ply: float | None = None,
                         material: MaterialProperties | None = None) -> dict:
    """:func:`compare_configurations` for several porosity levels at once.

    Every ``(Vp, config)`` pair goes into one task list, so with
    ``n_jobs > 1`` a single process pool stays busy across porosity levels
    instead of being rebuilt, and drained, once per level
    (IMPROVEMENT_PLAN 4.6). Results equal a loop of
    :func:`compare_configurations` calls.

    Returns
    -------
    dict
        ``{Vp: results}``, or ``{Vp: (results, artifacts)}`` with
        ``return_artifacts=True``, in the order of
        ``void_volume_fractions`` (duplicates collapse).
    """
    _check_sweep_material(material_name, material)
    # ``None`` means the bundled set; an explicit empty dict runs nothing.
    configs = POROSITY_CONFIGS if configs is None else configs
    vps = list(dict.fromkeys(float(v) for v in void_volume_fractions))
    laminate = _laminate_task_args(material_name, ply_angles, t_ply, material)
    tasks = [
        (Vp, name, config, material_name, applied_stress, seed, *laminate)
        for Vp in vps for name, config in configs.items()
    ]
    raw_results = _run_config_tasks(tasks, _resolve_n_jobs(n_jobs))
    out: dict = {}
    for Vp in vps:
        logger.info("\nPOROSITY ANALYSIS: Vp = %.1f%%", Vp * 100)
        results, artifacts = _assemble_vp_results(Vp, configs, raw_results)
        out[Vp] = (results, artifacts) if return_artifacts else results
    return out
