"""Publication-quality plotting helpers (matplotlib)."""

from __future__ import annotations

import logging
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ._style import (
    LABEL_KNOCKDOWN,
    LABEL_POROSITY_PCT,
    LABEL_SCF,
    LABEL_X_MM,
    LABEL_Y_MM,
    LABEL_Z_MM,
)
from ._types import _DEFAULT_STRENGTH_DEGRADATION
from .mesh import CompositeMesh
from .porosity_field import PorosityField
from .void_geometry import VoidGeometry

logger = logging.getLogger("porosity_fe_analysis")

# ============================================================
# SECTION 7: VISUALIZATION
# ============================================================

#: Colours of :meth:`FEVisualizer.plot_failure_envelope`: the model's
#: outline, the pristine reference (a neutral, dashed), the zero axes,
#: the grid and the note.
_ENVELOPE_SERIES = '#257de0'
_ENVELOPE_REFERENCE = '#666666'
_ENVELOPE_AXIS = '#9c9c9c'
_ENVELOPE_GRID = '#e8e8e8'
_ENVELOPE_NOTE = '#666666'

_CRITERION_NAMES = {'tsai_wu': 'Tsai-Wu', 'hashin': 'Hashin',
                    'max_stress': 'maximum stress', 'larc04': 'LaRC04'}


def _progressive_note(result) -> str:
    """What a progressive-failure figure rests on: criterion, strength rule
    and what a failed ply keeps."""
    note = _CRITERION_NAMES[result.failure_criterion]
    if result.strength_degradation != _DEFAULT_STRENGTH_DEGRADATION:
        note += f", {result.strength_degradation} strength rule"
    energy = getattr(result, 'fiber_fracture_energy', None)
    if energy is not None:
        note += f", fibre fracture energy {energy:g} N/mm"
    if result.delta_T is not None:
        note += f", residual stress of {result.delta_T:g} K"
    if result.matrix_cracking == 'density':
        return f"{note}; matrix cracking by crack density"
    keep = result.discount
    kept = f"{keep.matrix:g}" if keep.matrix == keep.fiber else \
        f"{keep.matrix:g} (matrix), {keep.fiber:g} (fibre)"
    return f"{note}; a failed ply keeps {kept} of its stiffness"


def _contour_levels(values) -> int | np.ndarray:
    """Contour levels of a field: 20 over its range, or, for a field that is
    constant to round-off, three levels around its value (a 20-level scale
    over round-off showed an offset such as ``1e-13+3`` and meaningless
    ticks)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 20
    lo, hi = float(v.min()), float(v.max())
    if hi - lo > max(1e-6 * max(abs(lo), abs(hi)), 1e-12):
        return 20
    mid = 0.5 * (lo + hi)
    half = max(0.01 * abs(mid), 1e-6)
    return np.array([mid - half, mid, mid + half])


def _label_to_pct(label: str) -> float:
    """Porosity percent from a CLI label: ``'3pct'`` -> 3.0, ``'2p5pct'`` -> 2.5."""
    return float(label.removesuffix('pct').replace('p', '.'))


def _finish(fig, save_path):
    """Save ``fig`` when ``save_path`` is given, then close it.

    Closing detaches the figure from pyplot so batch runs (the CLI
    ``--plots`` sweep draws 100+) do not accumulate open figures; the
    returned ``Figure`` can still be saved again. Without ``save_path`` the
    caller owns the figure and is responsible for closing it.
    """
    if save_path:
        fig.savefig(save_path)
        logger.info("Saved: %s", save_path)
        plt.close(fig)
    return fig


def _require_grid(mesh: CompositeMesh, what: str) -> None:
    """Refuse an open-hole mesh in a plot of the rectangular grid."""
    if getattr(mesh, 'open_hole_geometry', None) is not None:
        raise ValueError(
            f"{what} plots the rectangular grid of a coupon mesh; an open-hole "
            f"mesh is mapped around its hole (export it to VTU instead).")


class FEVisualizer:
    """Publication-quality plotting for porosity analysis.

    Every method returns its ``Figure``. When ``save_path`` is given the
    figure is written there and closed; otherwise it is left open for the
    caller.
    """

    @staticmethod
    def plot_porosity_field(porosity_field: PorosityField, save_path: str | os.PathLike | None = None):
        """Single panel: through-thickness porosity profile."""
        fig, ax = plt.subplots(1, 1, figsize=(6, 5))

        z, Vp = porosity_field.effective_porosity_profile(nz=200)
        ax.plot(Vp * 100, z, 'b-', linewidth=2)
        ax.set_xlabel(LABEL_POROSITY_PCT)
        ax.set_ylabel(LABEL_Z_MM)
        ax.set_title('Through-Thickness Porosity Profile')
        ax.set_xlim(left=0)

        plt.tight_layout()
        return _finish(fig, save_path)

    @staticmethod
    def plot_mesh_3d(mesh: CompositeMesh, save_path: str | os.PathLike | None = None):
        """3D hex mesh wireframe with void elements highlighted."""
        _require_grid(mesh, 'plot_mesh_3d')
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')

        # Plot top and bottom surface grids
        nx, ny = mesh.nx, mesh.ny
        n_per_layer = (nx + 1) * (ny + 1)

        for layer_idx in [0, mesh.nz]:
            start = layer_idx * n_per_layer
            end = start + n_per_layer
            layer_nodes = mesh.nodes[start:end]
            X = layer_nodes[:, 0].reshape(ny + 1, nx + 1)
            Y = layer_nodes[:, 1].reshape(ny + 1, nx + 1)
            Z = layer_nodes[:, 2].reshape(ny + 1, nx + 1)
            ax.plot_wireframe(X, Y, Z, alpha=0.3, color='gray', linewidth=0.5)

        # Highlight void elements as red wireframe hex boxes
        hex_edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),  # bottom face
            (4, 5), (5, 6), (6, 7), (7, 4),  # top face
            (0, 4), (1, 5), (2, 6), (3, 7),  # verticals
        ]
        if len(mesh.void_elements) > 0:
            for eidx in mesh.void_elements[:50]:  # limit for performance
                corners = mesh.nodes[mesh.elements[eidx]]  # (8, 3)
                for i1, i2 in hex_edges:
                    ax.plot3D(
                        *zip(corners[i1], corners[i2], strict=True),
                        color='red', linewidth=1.5, alpha=0.8, zorder=6,
                    )

        ax.set_xlabel(LABEL_X_MM)
        ax.set_ylabel(LABEL_Y_MM)
        ax.set_zlabel(LABEL_Z_MM)
        ax.set_title('3D Mesh with Porosity')

        return _finish(fig, save_path)

    @staticmethod
    def plot_mesh_detail(mesh: CompositeMesh, save_path: str | os.PathLike | None = None):
        """Cross-section with porosity contour + single hex element."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Left: cross-section at mid-y
        section = mesh.mid_y_section_indices()   # (nz + 1, nx + 1)
        X = mesh.nodes[section, 0]
        Z = mesh.nodes[section, 2]
        P = mesh.porosity[section]

        im = axes[0].contourf(X, Z, P * 100, levels=_contour_levels(P * 100), cmap='YlOrRd')
        cb = plt.colorbar(im, ax=axes[0], label=LABEL_POROSITY_PCT)
        cb.formatter.set_useOffset(False)
        cb.update_ticks()
        axes[0].set_xlabel(LABEL_X_MM)
        axes[0].set_ylabel(LABEL_Z_MM)
        axes[0].set_title('Cross-Section Porosity')
        axes[0].set_aspect('equal')

        # Right: single hex element diagram
        ax = axes[1]
        corners = np.array([
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
        ], dtype=float)
        edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),
                 (0,4),(1,5),(2,6),(3,7)]
        for e in edges:
            pts = corners[list(e)]
            ax.plot(pts[:, 0] + pts[:, 1]*0.3, pts[:, 2] + pts[:, 1]*0.3,
                   'b-', linewidth=1.5)
        for idx, c in enumerate(corners):
            ax.plot(c[0] + c[1]*0.3, c[2] + c[1]*0.3, 'ko', markersize=6)
            ax.annotate(str(idx), (c[0] + c[1]*0.3 + 0.05, c[2] + c[1]*0.3 + 0.05),
                       fontweight='bold')
        ax.set_title('8-Node Hexahedral Element')
        # A schematic of the node numbering, not drawn to the mesh's scale:
        # its axes are the element's directions, without units.
        ax.set_xlabel('x (element axis)')
        ax.set_ylabel('z (element axis)')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect('equal')

        plt.tight_layout()
        return _finish(fig, save_path)

    @staticmethod
    def plot_damage_contour(mesh: CompositeMesh, solver, save_path: str | os.PathLike | None = None,
                            *, mode: str = 'compression', model: str = 'judd_wright'):
        """Midplane map of the empirical strength knockdown of one loading
        ``mode`` and ``model``.

        With an :class:`~porosity_fe.EmpiricalSolver` the map is the nodal
        knockdown of ``apply_loading(mode, model)`` (which it sets on the
        solver). An object with only a ``nodal_knockdown`` array is plotted
        as given. Without either, the map is the mesh's solid fraction
        ``1 - Vp`` (``mesh.stiffness_reduction``), labelled as such: it is
        not a stiffness ratio.
        """
        _require_grid(mesh, 'plot_damage_contour')
        fig, ax = plt.subplots(figsize=(10, 4))

        # Get midplane slice
        nz_mid = mesh.nz // 2
        nx1 = mesh.nx + 1
        ny1 = mesh.ny + 1
        start = nz_mid * ny1 * nx1
        end = start + ny1 * nx1
        X = mesh.nodes[start:end, 0].reshape(ny1, nx1)
        Y = mesh.nodes[start:end, 1].reshape(ny1, nx1)

        if hasattr(solver, 'apply_loading'):
            # The nodal knockdown is whatever was evaluated last (after
            # get_all_failure_loads, transverse_tension / linear): evaluate
            # the requested pair so the map says what it shows.
            solver.apply_loading(mode, model)
            kd = solver.nodal_knockdown[start:end].reshape(ny1, nx1)
            label = f"Strength knockdown, {mode} ({model.replace('_', '-')}) (-)"
            title = f'Strength Knockdown at Midplane: {mode}, {model.replace("_", "-")}'
        elif getattr(solver, 'nodal_knockdown', None) is not None:
            kd = solver.nodal_knockdown[start:end].reshape(ny1, nx1)
            label = 'Nodal knockdown (-)'
            title = 'Knockdown at Midplane'
        else:
            kd = mesh.stiffness_reduction[start:end].reshape(ny1, nx1)
            label = 'Solid fraction 1 - Vp (-)'
            title = 'Solid Fraction at Midplane'

        levels = _contour_levels(kd)
        im = ax.contourf(X, Y, kd, levels=levels, cmap='cividis')
        cb = plt.colorbar(im, ax=ax, label=label)
        cb.formatter.set_useOffset(False)
        cb.update_ticks()
        ax.set_xlabel(LABEL_X_MM)
        ax.set_ylabel(LABEL_Y_MM)
        ax.set_title(title)
        ax.set_aspect('equal')

        plt.tight_layout()
        return _finish(fig, save_path)

    @staticmethod
    def plot_void_scf(void_geometry: VoidGeometry, save_path: str | os.PathLike | None = None):
        """Stress concentration field around a single void."""
        fig, ax = plt.subplots(figsize=(8, 8))

        r_max = 3 * max(void_geometry.radii)
        x = np.linspace(-r_max, r_max, 200)
        y = np.linspace(-r_max, r_max, 200)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)

        dist = void_geometry.distance_field(X.ravel(), Y.ravel(), Z.ravel())
        dist = dist.reshape(X.shape)

        scf = void_geometry.stress_concentration_factor()
        scf_max = scf['compression']
        field = np.where(dist < 0, 0, 1.0 + (scf_max - 1) * np.exp(-dist / max(void_geometry.radii)))

        im = ax.contourf(X, Y, field, levels=30, cmap='magma')
        plt.colorbar(im, ax=ax, label=LABEL_SCF)
        ax.set_xlabel(LABEL_X_MM)
        ax.set_ylabel(LABEL_Y_MM)
        ax.set_title(
            f'SCF Field (aspect ratio={void_geometry.aspect_ratio:.1f})'
        )
        ax.set_aspect('equal')

        plt.tight_layout()
        return _finish(fig, save_path)

    @staticmethod
    def plot_knockdown_curves(results_by_porosity: dict, save_path: str | os.PathLike | None = None):
        """Strength vs porosity % for all loading modes."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.ravel()
        modes = ['compression', 'tension', 'shear', 'ilss']
        colors = {'judd_wright': 'blue', 'power_law': 'red', 'linear': 'green'}

        # Keys are the CLI's porosity labels ('3pct', '2p5pct'). Order them
        # numerically once and use that order for both axes; sorting the
        # labels as text put '10pct' before '2pct' against sorted x values.
        labels = sorted(results_by_porosity, key=_label_to_pct)
        Vp_vals = [_label_to_pct(k) for k in labels]

        for idx, mode in enumerate(modes):
            ax = axes[idx]

            for config_name in list(list(results_by_porosity.values())[0].keys()):
                # Empirical models
                for model in ['judd_wright', 'power_law', 'linear']:
                    kd_vals = []
                    for Vp_label in labels:
                        r = results_by_porosity[Vp_label][config_name]['empirical']
                        kd_vals.append(r[mode][model]['knockdown'])
                    ax.plot(Vp_vals, kd_vals, color=colors[model],
                           linestyle='-' if 'uniform' in config_name else '--',
                           alpha=0.7, linewidth=1.5)

            ax.set_xlabel(LABEL_POROSITY_PCT)
            ax.set_ylabel(LABEL_KNOCKDOWN)
            ax.set_title(mode.upper())
            ax.set_ylim(0, 1.1)

        # Colour is the model, line style the configuration.
        handles = [Line2D([], [], color=c, label=m.replace('_', '-'))
                   for m, c in colors.items()]
        handles += [Line2D([], [], color='0.3', linestyle='-', label='uniform configurations'),
                    Line2D([], [], color='0.3', linestyle='--', label='other configurations')]
        axes[0].legend(handles=handles, loc='lower left', fontsize=8)

        plt.suptitle('Porosity Knockdown Curves')
        plt.tight_layout()
        return _finish(fig, save_path)

    @staticmethod
    def plot_model_comparison(results: dict, save_path: str | os.PathLike | None = None):
        """Empirical model comparison bar chart."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        configs = list(results.keys())
        x = np.arange(len(configs))
        width = 0.2

        # Left: compression knockdown
        for i, model in enumerate(['judd_wright', 'power_law', 'linear']):
            vals = [results[c]['empirical']['compression'][model]['knockdown'] for c in configs]
            axes[0].bar(x + i * width, vals, width, label=model.replace('_', ' ').title())
        axes[0].set_xticks(x + width)
        # Tick labels intentionally smaller than rcParams.xtick.labelsize
        # because the config names are long and wrap to two lines.
        axes[0].set_xticklabels(
            [c.replace('_', '\n') for c in configs], fontsize=8,
        )
        axes[0].set_ylabel(LABEL_KNOCKDOWN)
        axes[0].set_title('Compression')
        axes[0].legend()
        axes[0].grid(True, axis='y')

        # Right: ILSS knockdown
        for i, model in enumerate(['judd_wright', 'power_law', 'linear']):
            vals = [results[c]['empirical']['ilss'][model]['knockdown'] for c in configs]
            axes[1].bar(x + i * width, vals, width, label=model.replace('_', ' ').title())
        axes[1].set_xticks(x + width)
        axes[1].set_xticklabels(
            [c.replace('_', '\n') for c in configs], fontsize=8,
        )
        axes[1].set_ylabel(LABEL_KNOCKDOWN)
        axes[1].set_title('ILSS')
        axes[1].legend()
        axes[1].grid(True, axis='y')

        plt.suptitle('Model Comparison')
        plt.tight_layout()
        return _finish(fig, save_path)

    @staticmethod
    def plot_progressive_failure(result, save_path: str | os.PathLike | None = None):
        """A :class:`~porosity_fe.ProgressiveFailure`: average stress against
        strain up to collapse, with the first and the ultimate failure
        marked, over the pristine laminate's path when the result has it."""
        fig, ax = plt.subplots(1, 1, figsize=(6.4, 4.6))
        pristine = result.pristine
        porous = pristine is not None and not np.array_equal(pristine.stress, result.stress)
        if porous:
            ax.plot(*pristine.curve(), color=_ENVELOPE_REFERENCE, linewidth=1.5,
                    linestyle=(0, (5, 3)), label="Pristine laminate", zorder=2)
        ax.plot(*result.curve(), color=_ENVELOPE_SERIES, linewidth=2.0,
                label="With porosity" if porous else "Laminate", zorder=3)
        first, last = 0, result.ultimate_step
        for step, name in ((first, "First failure"), (last, "Ultimate load")):
            if step == last and first == last:
                name = "First failure is the ultimate load"
            elif step == first and first == last:
                continue
            ax.plot(result.strain[step], result.stress[step], marker='o', markersize=8,
                    color=_ENVELOPE_SERIES if step == last else 'white',
                    markeredgecolor='white' if step == last else _ENVELOPE_SERIES,
                    markeredgewidth=1.5, linestyle='none', zorder=4, label=name)
        ax.set_xlabel("Laminate strain")
        ax.set_ylabel("Average stress (MPa)")
        ax.set_xlim(left=0.0)
        ax.set_ylim(bottom=0.0)
        ax.grid(True, color=_ENVELOPE_GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.legend(loc='upper left', bbox_to_anchor=(0.0, -0.16), frameon=False,
                  handlelength=2.6, borderaxespad=0.0, ncol=2, columnspacing=2.0)
        load = f"coupon in {result.loading}"
        if result.direction is not None:
            axis = [k for k, v in enumerate(result.direction) if v != 0.0]
            if axis == [2]:
                load = "in-plane shear"
            elif len(axis) == 1:
                load = ("tension" if result.direction[axis[0]] > 0.0 else "compression") \
                    + f" along {'xy'[axis[0]]}"
            else:
                load = "$N$ along (" + ", ".join(f"{v:.2g}" for v in result.direction) + ")"
        ax.set_title(f"Progressive failure, {load}", loc='left', pad=20)
        ax.text(0.0, 1.015, _progressive_note(result), transform=ax.transAxes, ha='left',
                va='bottom', fontsize=9, color=_ENVELOPE_NOTE)
        plt.tight_layout()
        return _finish(fig, save_path)

    @staticmethod
    def plot_ultimate_envelope(envelope, save_path: str | os.PathLike | None = None, *,
                               stress: bool = False):
        """A :class:`~porosity_fe.UltimateEnvelope`: the ultimate loads of the
        model over the pristine laminate's, around its first-ply-failure
        envelope. The axes are as in :meth:`plot_failure_envelope`."""
        scale = 1.0 / envelope.thickness if stress else 1.0
        unit, letter = ("MPa", '\u03c3') if stress else ("N/mm", 'N')
        fig, ax = plt.subplots(1, 1, figsize=(6.4, 5.6))
        ax.axhline(0.0, color=_ENVELOPE_AXIS, linewidth=0.8, zorder=1)
        ax.axvline(0.0, color=_ENVELOPE_AXIS, linewidth=0.8, zorder=1)

        def outline(points: np.ndarray, **style) -> None:
            closed = np.vstack([points, points[:1]]) * scale
            ax.plot(closed[:, 0], closed[:, 1], **style)

        porous = not np.array_equal(envelope.load_factors, envelope.pristine_load_factors)
        if porous:
            outline(envelope.pristine_points, color=_ENVELOPE_REFERENCE, linewidth=1.5,
                    linestyle=(0, (5, 3)), label="Ultimate, pristine", zorder=2)
        outline(envelope.points, color=_ENVELOPE_SERIES, linewidth=2.0, zorder=4,
                label="Ultimate, with porosity" if porous else "Ultimate")
        outline(envelope.first_ply_points, color=_ENVELOPE_SERIES, linewidth=1.2, alpha=0.6, zorder=3,
                label="First ply, with porosity" if porous else "First ply")
        symbol = {'Nx': 'x', 'Ny': 'y', 'Nxy': 'xy'}
        a, b = (symbol[name] for name in envelope.plane)
        ax.set_xlabel(f"${letter}_{{{a}}}$ ({unit})")
        ax.set_ylabel(f"${letter}_{{{b}}}$ ({unit})")
        ax.grid(True, color=_ENVELOPE_GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.margins(0.08)
        ax.legend(loc='upper left', bbox_to_anchor=(0.0, -0.16), frameon=False,
                  handlelength=2.6, borderaxespad=0.0, ncol=2, columnspacing=2.0)
        ax.set_title("Ultimate-load envelope", loc='left', pad=20)
        ax.text(0.0, 1.015, _progressive_note(envelope), transform=ax.transAxes,
                ha='left', va='bottom', fontsize=9, color=_ENVELOPE_NOTE)
        plt.tight_layout()
        return _finish(fig, save_path)

    @staticmethod
    def plot_failure_envelope(envelope, save_path: str | os.PathLike | None = None, *,
                              stress: bool = False):
        """A :class:`~porosity_fe.FailureEnvelope`: the first-ply-failure
        outline of the model over the pristine laminate's, with the four
        uniaxial points marked.

        The axes are the two stress resultants of the envelope's plane in
        N/mm, or with ``stress`` the laminate-average stresses in MPa
        (resultant over thickness). Tension is positive.
        """
        scale = 1.0 / envelope.thickness if stress else 1.0
        unit = "MPa" if stress else "N/mm"
        symbol = {'Nx': 'x', 'Ny': 'y', 'Nxy': 'xy'}
        fig, ax = plt.subplots(1, 1, figsize=(6.4, 5.6))
        ax.axhline(0.0, color=_ENVELOPE_AXIS, linewidth=0.8, zorder=1)
        ax.axvline(0.0, color=_ENVELOPE_AXIS, linewidth=0.8, zorder=1)

        def outline(points: np.ndarray, **style) -> None:
            closed = np.vstack([points, points[:1]]) * scale
            ax.plot(closed[:, 0], closed[:, 1], **style)

        same = bool(np.array_equal(envelope.points, envelope.pristine_points,
                                   equal_nan=True))
        if not same:
            outline(envelope.pristine_points, color=_ENVELOPE_REFERENCE, linewidth=1.5,
                    linestyle=(0, (5, 3)), label="Pristine laminate", zorder=2)
        outline(envelope.points, color=_ENVELOPE_SERIES, linewidth=2.0,
                label="Pristine laminate" if same else "With porosity", zorder=3)
        columns = [list(envelope.plane).index(name) for name in envelope.plane]
        for name, point in envelope.axes.items():
            load = point['load']
            if not np.isfinite(load):
                continue
            xy = [0.0, 0.0]
            xy[columns[envelope.plane.index(name[1:])]] = \
                (load if name[0] == '+' else -load) * scale
            # A ring of the surface colour keeps the marker off the line.
            ax.plot(*xy, marker='o', markersize=7, color=_ENVELOPE_SERIES,
                    markeredgecolor='white', markeredgewidth=1.5, linestyle='none',
                    zorder=4)
        letter = '\u03c3' if stress else 'N'
        a, b = (symbol[name] for name in envelope.plane)
        ax.set_xlabel(f"${letter}_{{{a}}}$ ({unit})")
        ax.set_ylabel(f"${letter}_{{{b}}}$ ({unit})")
        ax.grid(True, color=_ENVELOPE_GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.margins(0.08)
        # Below the plot, clear of an outline that fills the axes.
        ax.legend(loc='upper left', bbox_to_anchor=(0.0, -0.16), frameon=False,
                  handlelength=2.6, borderaxespad=0.0, ncol=2, columnspacing=2.0)
        ax.set_title("First-ply-failure envelope", loc='left', pad=20)
        criterion = _CRITERION_NAMES[envelope.criterion]
        note = f"{criterion}, {envelope.region} elements"
        if envelope.strength_degradation != _DEFAULT_STRENGTH_DEGRADATION:
            note += f", {envelope.strength_degradation} strength rule"
        if envelope.fixed != 0.0:
            fixed = symbol[envelope.fixed_resultant]
            note += f"; ${letter}_{{{fixed}}}$ = {envelope.fixed * scale:.3g} {unit}"
        if envelope.delta_T is not None:
            note += f"; residual stress of {envelope.delta_T:g} K"
        ax.text(0.0, 1.015, note, transform=ax.transAxes, ha='left', va='bottom',
                fontsize=9, color=_ENVELOPE_NOTE)
        plt.tight_layout()
        return _finish(fig, save_path)
