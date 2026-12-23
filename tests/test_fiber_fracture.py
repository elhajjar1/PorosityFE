"""Fibres that break with a fracture energy (:mod:`porosity_fe.fe.fiber_fracture`)
in progressive failure of an open-hole coupon.

``_Membrane`` is a 2-D laminate model of a quarter of the coupon, written here
apart from the package: bilinear plane-stress elements, its own softening
staircase and its own load-path loop. The package's 3-D path is checked
against it. The published open-hole tests are behind
``POROSITY_FE_NOTCH_BENCH=1`` (about ten minutes on three cores).
"""

import dataclasses
import json
import os
from pathlib import Path

import jsonschema
import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.optimize
import scipy.sparse
import scipy.sparse.linalg

from porosity_fe import (
    MATERIALS,
    CompositeMesh,
    FESolver,
    FEVisualizer,
    PorosityField,
    save_progressive_failure_to_json,
)
from porosity_fe.fe import fiber_fracture, progressive
from porosity_fe.fe.ply_cracking import LEVEL_RATIO

#: Camanho, Maimi and Davila (2007), Tables 1 and 2: the ply of their tests.
IM7 = dataclasses.replace(
    MATERIALS['IM7_8552_epoxy'], E11=171420.0, E22=9080.0, E33=9080.0, G12=5290.0, G13=5290.0,
    nu12=0.32, nu13=0.32, sigma_1t=2326.2, sigma_1c=1200.1, sigma_2t=62.3, sigma_2c=199.8,
    tau_12=92.3, t_ply=0.131)
#: Table 5, N/mm: fibre fracture in tension and compression.
G_TENSION, G_COMPRESSION = 81.5, 106.3
#: Lee and Soutis (2008), Table 1: the ply of their open-hole compression tests.
LEE_SOUTIS = dataclasses.replace(
    IM7, E11=150000.0, E22=11000.0, E33=11000.0, G12=4600.0, G13=4600.0, nu12=0.30, nu13=0.30,
    sigma_1t=2400.0, sigma_1c=1690.0, sigma_2t=111.0, sigma_2c=250.0, tau_12=120.0, t_ply=0.125)
#: NASA/TM-20205009618, Table 3, its fibre energy in compression with it. The
#: tensile strength is not given there and does not enter.
NASA = dataclasses.replace(
    IM7, E11=140653.0, E22=8703.0, E33=8703.0, G12=5164.0, G13=5164.0, sigma_1c=1731.0,
    sigma_2t=80.1, sigma_2c=288.2, tau_12=97.6, t_ply=0.183)
G_COMPRESSION_NASA = 61.0
#: Its plies do not split enough to relieve the hole, as a cross ply's do.
LAYUP = [0, 45, -45, 0]
BAND = 1.0


def _coupon(angles, Vp=0.0, mat=IM7, D=6.0, **mesh):
    mat = dataclasses.replace(mat, n_plies=len(angles))
    pf = PorosityField(mat, Vp)
    options = {'n_circumferential': 4, 'n_radial': 4, 'length': 9.0 * D, 'width': 6.0 * D,
               'band_width': BAND, **mesh}
    mesh = CompositeMesh.for_open_hole(pf, mat, hole_diameter=D, ply_angles=angles, **options)
    return FESolver(mesh, mat, pf, ply_angles=angles)


# ----------------------------------------------------------------------
# A quarter of the coupon as a 2-D laminate, apart from the package
# ----------------------------------------------------------------------

class _Membrane:
    """Net-section strength of ``[angles]`` (``share`` of the thickness each)."""

    RATIO = 1.05

    def __init__(self, mat, D, angles, share, energy, n_theta, n_rings, band=BAND):
        R, w, end = 0.5 * D, 3.0 * D, 4.5 * D
        theta = np.linspace(0.0, 0.5 * np.pi, 2 * n_theta + 1)
        edge = w * np.where(theta <= 0.25 * np.pi + 1e-12, np.tan(np.minimum(theta, 0.8)), 1.0)
        side = w * np.where(theta <= 0.25 * np.pi + 1e-12, 1.0,
                            np.tan(np.minimum(0.5 * np.pi - theta, 0.8)))
        hole_x, hole_y = R * np.cos(theta), R * np.sin(theta)
        # A band 'band' wide, its half here, straight up from the hole.
        back = np.arange(2 * n_theta - 1, n_theta - 1, -1)
        part = np.arange(n_theta) / (n_theta - 1)
        lean = np.arcsin(0.5 * band / R)
        lean = lean + (0.25 * np.pi - lean) * part
        hole_x[back], hole_y[back] = R * np.sin(lean), R * np.cos(lean)
        side[back], edge[back] = 0.5 * band + (w - 0.5 * band) * part, w
        first = 0.25 * R * theta[1]
        grow = scipy.optimize.brentq(
            lambda q: first * (q ** n_rings - 1) / (q - 1) - (w - R), 1.0001, 10.0)
        s = (grow ** np.arange(n_rings + 1) - 1) / (grow ** n_rings - 1)
        x = (1 - s)[:, None] * hole_x + s[:, None] * side
        y = (1 - s)[:, None] * hole_y + s[:, None] * edge
        ids = np.arange(x.size).reshape(x.shape)
        nodes, quads = [np.column_stack((x.ravel(), y.ravel()))], []
        quads.append(np.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]),
                              axis=-1).reshape(-1, 4))
        column, count = ids[-1, :n_theta + 1], x.size
        for a in np.linspace(w, end, 4)[1:]:
            nodes.append(np.column_stack((np.full(n_theta + 1, a), y[-1, :n_theta + 1])))
            new = count + np.arange(n_theta + 1)
            quads.append(np.column_stack((column[:-1], new[:-1], new[1:], column[1:])))
            column, count = new, count + n_theta + 1
        P, q = np.vstack(nodes), np.vstack(quads)
        self.mat, self.share, self.half, self.end = mat, np.asarray(share), w, end
        angle = np.radians(angles)
        c, s = np.cos(angle), np.sin(angle)
        self.T = np.moveaxis(np.array([[c * c, s * s, s * c], [s * s, c * c, -s * c],
                                       [-2 * s * c, 2 * s * c, c * c - s * s]]), -1, 0)
        xi, eta = np.array([-1, 1, 1, -1.0]), np.array([-1, -1, 1, 1.0])
        self.B, self.w = np.zeros((len(q), 4, 3, 8)), np.zeros((len(q), 4))
        for k, (a, b) in enumerate(zip(xi / 3 ** 0.5, eta / 3 ** 0.5, strict=True)):
            dN = 0.25 * np.array([xi * (1 + eta * b), eta * (1 + xi * a)])
            J = np.einsum('ij,ejk->eik', dN, P[q])
            grad = np.linalg.solve(J, np.broadcast_to(dN, (len(q), 2, 4)))
            self.B[:, k, 0, 0::2] = self.B[:, k, 2, 1::2] = grad[:, 0]
            self.B[:, k, 1, 1::2] = self.B[:, k, 2, 0::2] = grad[:, 1]
            self.w[:, k] = np.linalg.det(J)
        self.dof = np.stack((2 * q, 2 * q + 1), axis=-1).reshape(len(q), 8)
        left, right, bottom = P[:, 0] < 1e-9, P[:, 0] > end - 1e-9, P[:, 1] < 1e-9
        fixed = {**{2 * i: 0.0 for i in np.flatnonzero(left)},
                 **{2 * i + 1: 0.0 for i in np.flatnonzero(bottom)},
                 **{2 * i: end for i in np.flatnonzero(right)}}
        self.fixed, self.value = np.array(list(fixed)), np.array(list(fixed.values()))
        self.free = np.setdiff1d(np.arange(2 * len(P)), self.fixed)
        self.loaded = 2 * np.flatnonzero(right)
        # The crack runs up x = 0, the plane of symmetry: with its mirror image
        # each element there makes a band twice its own width.
        touches = left[q].any(axis=1)
        on = np.array([np.ptp(P[row][left[row], 1]) if left[row].any() else 1.0 for row in q])
        band = 2.0 * self.w.sum(axis=1) / on
        self.breaks = touches[:, None] & (np.abs(c) > 1e-9)
        length = np.where(self.breaks, band[:, None] / np.maximum(np.abs(c), 1e-9), 1.0)
        # Exponential law, each level ending on it, A for the right area.
        ends = self.RATIO ** np.arange(121)
        goal = 2 * mat.E11 * energy / (length * mat.sigma_1t ** 2)
        lo, hi = np.full(goal.shape, 1e-9), np.full(goal.shape, 1e6)
        for _ in range(100):
            A = np.sqrt(lo * hi)
            area = 1 + (np.exp(-A[..., None] * (ends[1:] - 1)) / ends[1:]
                        * np.diff(ends ** 2)).sum(axis=-1)
            lo, hi = np.where(area > goal, A, lo), np.where(area > goal, hi, A)
        self.ends = ends
        self.kept = np.maximum(np.exp(-A[..., None] * (ends - 1)) / ends, 1e-6)

    def strength(self, tolerance=0.01):
        m, shape = self.mat, self.breaks.shape
        S0 = np.array([[1 / m.E11, -m.nu12 / m.E11, 0], [-m.nu12 / m.E11, 1 / m.E22, 0],
                       [0, 0, 1 / m.G12]])
        level, cracked = np.zeros(shape, int), np.zeros(shape, bool)
        rows, cols = np.repeat(self.dof, 8, axis=1).ravel(), np.tile(self.dof, 8).ravel()
        held = peak = 0.0
        for _ in range(2000):
            keep = np.take_along_axis(self.kept, level[..., None], axis=-1)[..., 0]
            S = np.broadcast_to(S0, (*shape, 3, 3)).copy()
            S[..., 0, 0] /= keep
            S[..., 1, 1] /= np.where(cracked, 1e-3, 1.0)
            S[..., 2, 2] /= np.where(cracked, 1e-3, 1.0) * np.maximum(keep, 1e-4)
            Q = np.linalg.inv(S)
            A = np.einsum('p,pji,epjk,pkl->eil', self.share, self.T, Q, self.T)
            ke = np.einsum('egki,ekl,eglj,eg->eij', self.B, A, self.B, self.w)
            size = self.dof.max() + 1
            K = scipy.sparse.csr_matrix((ke.ravel(), (rows, cols)), (size, size))
            u = np.zeros(size)
            u[self.fixed] = self.value
            u[self.free] = scipy.sparse.linalg.spsolve(
                K[self.free][:, self.free].tocsc(),
                -(K[self.free][:, self.fixed] @ self.value))
            modulus = float((K @ u)[self.loaded].sum()) / self.half
            if held * modulus < 0.5 * peak:
                return peak
            strain = np.einsum('pij,egjk,ek->epgi', self.T, self.B, u[self.dof])
            s1, s2, s12 = np.moveaxis(np.einsum('epij,epgj->epgi', Q, strain), -1, 0)
            fibre = np.where(self.breaks, np.maximum(s1.mean(axis=-1), 0.0) / m.sigma_1t, 0.0)
            fibre = fibre / (keep * self.ends[level])
            matrix = np.where(cracked[..., None], 0.0, np.maximum(
                np.where(s2 > 0, s2 / m.sigma_2t, -s2 / m.sigma_2c),
                np.abs(s12) / m.tau_12)).max(axis=-1)
            reached = 1.0 / max(fibre.max(), matrix.max())
            peak, at = max(peak, reached * modulus), max(held, reached) * (1 + tolerance)
            up = np.maximum(np.ceil(np.log(np.maximum(fibre * at, 1.0))
                                    / np.log(self.RATIO) - 1e-9), 1).astype(int)
            level = np.where(fibre * at >= 1.0, np.minimum(level + up, 120), level)
            cracked |= matrix * at >= 1.0
            held = max(held, reached)
        raise AssertionError("no collapse")


class TestSofteningLaw:
    @pytest.mark.parametrize('energy_ratio', [1.5, 4.0, 40.0])
    def test_the_steps_take_the_energy(self, energy_ratio):
        """Area under the staircase over the elastic energy at the strength."""
        A = float(fiber_fracture.softening_rate(np.array([energy_ratio]))[0])
        ends = LEVEL_RATIO ** np.arange(fiber_fracture.N_LEVELS + 1)
        area = 1.0
        for before, after in zip(ends[:-1], ends[1:], strict=True):
            strain = np.linspace(before, after, 201)
            kept = np.exp(-A * (after - 1.0)) / after
            area += 2.0 * np.trapezoid(kept * strain, strain)
        assert area == pytest.approx(energy_ratio, rel=2e-3)
        # Close to the published constant, 2 l X^2 / (2 E G - l X^2), where the
        # steps are fine beside the law.
        if energy_ratio > 2.0:
            assert A == pytest.approx(2.0 / (energy_ratio - 1.0), rel=0.15)


class TestBand:
    def test_the_pairs_on_the_net_section(self):
        mesh = _coupon([0, 45, 90], band_width=None).mesh
        pairs, width, distance = fiber_fracture.net_section_band(mesh)
        assert distance[0] == 0 and distance[mesh.open_hole_geometry.n_radial] == 0
        g = mesh.open_hole_geometry
        assert pairs.shape == (2 * g.n_radial, 2)
        x = mesh.in_plane_nodes[mesh.in_plane_quads][..., 0] - g.center[0]
        assert np.all(x[pairs[:, 0]].min(axis=1) * x[pairs[:, 1]].max(axis=1) <= 0)
        assert np.all(np.abs(x[pairs]).min(axis=-1) < 1e-9)
        # The energy per height of the net section: width times height is area.
        heights = np.abs(np.diff(mesh.in_plane_nodes[mesh.net_section_nodes()[0]][:, 1]))
        spans = np.ptp(x[pairs].reshape(len(pairs), -1), axis=1)
        assert np.all(width <= spans + 1e-12) and np.all(width > 0.5 * spans)
        assert heights.sum() == pytest.approx(0.5 * g.width - g.radius)

    def _band(self, energy, angles=(0, 45, 90), X=2000.0, **mesh):
        mesh = _coupon(list(angles), **{'band_width': None, 'n_circumferential': 8, **mesh}).mesh
        n = mesh.n_elements
        return mesh, fiber_fracture.FiberBand(
            mesh, energy, np.full(n, X), np.full(n, 150e3), 1e-3)

    def test_who_may_break(self):
        mesh, band = self._band(80.0)
        kept, factor = band.state(np.zeros(mesh.n_elements, int))
        assert np.all(kept == 1.0)
        inside = np.zeros(mesh.n_elements, bool)
        inside[band.elements] = True
        assert np.all(factor[~inside] == 0) and np.all(factor[inside] > 0)
        # Fibres along the band do not cross it.
        angles = np.asarray(mesh.ply_angles)
        assert set(angles[inside]) == {0.0, 45.0}
        assert np.array_equal(band.partner[band.partner[band.elements]], band.elements)

    def test_oblique_fibres_take_less_energy_per_height(self):
        """An element 'l' long along its fibres: width / cos."""
        mesh, band = self._band(80.0)
        layer = mesh.n_elements // 3
        first = band.elements[0]
        level = np.full(mesh.n_elements, 3)
        kept = band.state(level)[0]
        assert kept[first + layer] < kept[first] < 1.0
        width = fiber_fracture.net_section_band(mesh)[1][0]
        A = fiber_fracture.softening_rate(np.array(
            [2 * 150e3 * 80.0 / (width / np.cos(np.pi / 4) * 2000.0 ** 2)]))[0]
        end = LEVEL_RATIO ** 3
        assert kept[first + layer] == pytest.approx(np.exp(-A * (end - 1)) / end)

    def test_too_coarse_at_the_hole_is_refused(self):
        with pytest.raises(ValueError, match='a narrow band across the net section'):
            self._band(5.0)

    def test_too_coarse_away_from_it_breaks_at_once(self):
        mesh, band = self._band(80.0)
        pairs, width, _ = fiber_fracture.net_section_band(mesh)
        ratio = 2 * 150e3 * 80.0 / (width * 2000.0 ** 2)
        assert ratio[0] > 1.0 > ratio.min()
        wide = pairs[int(np.argmin(ratio)), 0]
        assert band.last[wide] == 0 and band.last[pairs[0, 0]] > 10
        assert band.state(np.zeros(mesh.n_elements, int))[1][wide] == 1.0


    def test_a_band_of_constant_width(self):
        """``band_width`` runs two columns straight from the hole to the
        edge; the default mesh does not change."""
        for D, width in ((2.0, 0.5), (6.0, 1.0), (10.0, 1.0)):
            mesh = _coupon([0, 90], D=D, n_circumferential=8, band_width=width).mesh
            pairs, found, _ = fiber_fracture.net_section_band(mesh)
            assert found == pytest.approx(np.full(8, width), rel=0.02)
            x, y = np.moveaxis(mesh.in_plane_nodes[mesh.in_plane_quads], -1, 0)
            side = np.roll(x, -1, 1) - x, np.roll(y, -1, 1) - y
            turn = side[0] * np.roll(side[1], -1, 1) - side[1] * np.roll(side[0], -1, 1)
            assert np.all(turn > 0)
            area = 0.5 * np.sum(x * np.roll(y, -1, 1) - y * np.roll(x, -1, 1))
            assert area == pytest.approx(mesh.L_x * mesh.L_y - np.pi * D ** 2 / 4, rel=2e-3)
            fanned = _coupon([0, 90], D=D, n_circumferential=8, band_width=None).mesh
            assert fanned.open_hole_geometry.band_width is None
            assert fanned.n_nodes == mesh.n_nodes
        with pytest.raises(ValueError, match='band_width must be at most'):
            _coupon([0, 90], n_circumferential=8, band_width=3.0)


class TestOpenHole:
    @pytest.fixture(scope='class')
    def paths(self):
        solver = _coupon(LAYUP)
        return solver, {G: solver.progressive_failure(
            'tension', reference=False, load_tolerance=0.01, fiber_fracture_energy=G)
            for G in (40.0, G_TENSION)}

    def test_against_a_separate_laminate_model(self, paths):
        for energy, path in paths[1].items():
            membrane = _Membrane(IM7, 6.0, LAYUP[:3], [0.5, 0.25, 0.25], energy, 2, 4)
            assert path.ultimate_stress == pytest.approx(membrane.strength(), rel=0.06)

    def test_the_fibres_break_across_the_net_section(self, paths):
        solver, found = paths
        path, mesh = found[G_TENSION], solver.mesh
        assert path.stop == 'collapsed' and path.fiber_fracture_energy == G_TENSION
        assert path.ultimate_stress > found[40.0].ultimate_stress
        broken = np.flatnonzero(path.damage[:, 0])
        x = mesh.nodes[mesh.elements[broken], 0] - 0.5 * mesh.L_x
        assert broken.size and np.all(np.abs(x).min(axis=1) < 1e-9)
        assert np.any(np.asarray(mesh.ply_angles)[broken] == 0)
        partner = fiber_fracture.net_section_band(mesh)[0]
        flags = path.damage[:, 0].reshape(4, -1)
        assert np.array_equal(flags[:, partner[:, 0]], flags[:, partner[:, 1]])

    def test_more_than_when_they_let_go_at_once(self, paths):
        solver, found = paths
        plain = solver.progressive_failure('tension', reference=False, load_tolerance=0.01)
        assert plain.fiber_fracture_energy is None
        assert found[G_TENSION].ultimate_stress > plain.ultimate_stress
        assert found[G_TENSION].first_ply_stress == plain.first_ply_stress

    def test_porosity_and_compression(self):
        """The porous coupon against the pristine one, in compression."""
        path = _coupon(LAYUP, 0.03).progressive_failure(
            'compression', fiber_fracture_energy=G_COMPRESSION, load_tolerance=0.05)
        assert path.ultimate_mode == 'fiber_c'
        assert 0.75 < path.retention < 1.0
        assert path.pristine.fiber_fracture_energy == G_COMPRESSION

    def test_with_crack_densities(self):
        path = _coupon(LAYUP).progressive_failure(
            'tension', reference=False, load_tolerance=0.05,
            matrix_cracking='density', fiber_fracture_energy=G_TENSION)
        assert path.stop == 'collapsed' and path.crack_density.max() > 0
        assert path.damage[:, 0].any()

    def test_export(self, paths, tmp_path):
        save_progressive_failure_to_json(paths[1][40.0], tmp_path / 'out.json')
        doc = json.loads((tmp_path / 'out.json').read_text())
        assert doc['progressive_failure']['fiber_fracture_energy'] == 40.0
        schema = Path(__file__).parent.parent / 'validation' / 'schemas' \
            / 'porosity_results_schema.json'
        jsonschema.validate(doc, json.loads(schema.read_text()))
        figure = FEVisualizer.plot_progressive_failure(paths[1][40.0])
        assert any('fibre fracture energy 40 N/mm' in text.get_text()
                   for text in [*figure.texts, *figure.axes[0].texts])
        plt.close(figure)

    @pytest.mark.parametrize('kwargs, message', [
        ({'loading': 'tension', 'fiber_fracture_energy': 0.0}, 'must be a positive energy'),
        ({'loading': 'tension', 'fiber_fracture_energy': True}, 'must be a positive energy'),
        ({'loading': 'shear', 'fiber_fracture_energy': 80.0}, 'net section of an open-hole'),
        ({'resultants': (1, 0, 0), 'fiber_fracture_energy': 80.0}, 'net section of an open-hole'),
        ({'loading': 'tension', 'fiber_fracture_energy': 80.0, 'failure_criterion': 'hashin'},
         "needs failure_criterion='max_stress'")])
    def test_refusals(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            _coupon(LAYUP).progressive_failure(**kwargs)

    def test_a_coupon_without_a_hole_is_refused(self):
        mat = dataclasses.replace(IM7, n_plies=4)
        pf = PorosityField(mat, 0.0)
        mesh = CompositeMesh(pf, mat, nx=4, ny=2, nz=4, ply_angles=LAYUP)
        with pytest.raises(ValueError, match='for_open_hole'):
            FESolver(mesh, mat, pf, ply_angles=LAYUP).progressive_failure(
                'tension', fiber_fracture_energy=80.0)

    def test_a_pair_is_one_crack(self):
        """One element of a pair at its strength softens both."""
        solver = _coupon(LAYUP)
        model = progressive._DamagedModel(
            solver, solver.mesh, progressive.PlyDiscount(), 'direct', 1e-9, 'discount',
            'tension', G_TENSION)
        n, first = solver.mesh.n_elements, model.band.elements[0]
        stress = np.zeros((n, 8, 6))
        stress[first, :, 0] = 1.3 * IM7.sigma_1t
        hit = np.zeros(n, bool)
        hit[first] = True
        damage, _ = progressive._advance(model, progressive._Damage.none(n), stress, hit,
                                         np.zeros(n, int))
        other = model.band.partner[first]
        assert damage.fiber[first] == damage.fiber[other] == 3
        assert np.count_nonzero(damage.fiber) == 2 and not damage.failed.any()


@pytest.mark.skipif(os.environ.get('POROSITY_FE_NOTCH_BENCH') != '1',
                    reason="several minutes a hole; set POROSITY_FE_NOTCH_BENCH=1")
class TestPublishedStrengths:
    """Open-hole strengths of IM7/8552 laminates from the ply data alone. On this
    mesh; the failure theory page has a finer one too."""

    @pytest.fixture(autouse=True)
    def half_a_laminate(self, monkeypatch):
        """Holds z = 0 flat: the mid-plane of the symmetric laminate."""
        plain = progressive.apply_boundary_conditions

        def symmetric(handler, *args):
            constrained, F = plain(handler, *args)
            for node in np.flatnonzero(handler.mesh.nodes[:, 2] < 1e-12):
                constrained[3 * int(node) + 2] = 0.0
            return constrained, F
        monkeypatch.setattr(progressive, 'apply_boundary_conditions', symmetric)

    @pytest.mark.parametrize('D, band, measured', [
        (2.0, 0.5, 555.7), (6.0, 1.0, 438.7), (10.0, 1.0, 373.7)])
    def test_hole_size(self, D, band, measured):
        """Tension, [90/0/45/-45]3s, w/d = 6 (Camanho, Maimi and Davila 2007,
        Table 7)."""
        solver = _coupon([-45, 45, 0, 90], D=D, n_circumferential=8, n_radial=8,
                         length=12.0 * D, band_width=band)
        path = solver.progressive_failure(
            'tension', reference=False, matrix_cracking='density',
            fiber_fracture_energy=G_TENSION, max_steps=1500)
        assert path.stop == 'collapsed'
        assert path.ultimate_stress == pytest.approx(measured, rel=0.08)

    @pytest.mark.parametrize('D, measured', [(6.35, 351.0), (12.7, 301.0), (25.4, 285.0)])
    def test_hole_size_in_compression(self, D, measured):
        """[45/90/-45/0]4s, w/d = 5 (Lee and Soutis 2008, Fig. 6), with the ply of
        their Table 1 and NASA's fracture energy."""
        self._compression([0, -45, 90, 45], LEE_SOUTIS, D, 5.0 * D, 5.0 * D, measured)

    @pytest.mark.parametrize('angles, measured', [
        ([90, -45, 0, 45], 334.0), ([0, 0, -45, 45], 456.2)])
    def test_layups_in_compression(self, angles, measured):
        """The quasi-isotropic and the hard laminate of NASA/TM-20205009618,
        6.35 mm hole, 38.1 mm wide (Tables 1 to 3)."""
        self._compression(angles, NASA, 6.35, 38.1, 76.2, measured)

    def _compression(self, angles, ply, D, width, length, measured):
        solver = _coupon(angles, mat=ply, D=D, n_circumferential=8, n_radial=8,
                         width=width, length=length)
        path = solver.progressive_failure(
            'compression', reference=False, matrix_cracking='density',
            fiber_fracture_energy=G_COMPRESSION_NASA, max_steps=1500)
        assert path.stop == 'collapsed'
        assert abs(path.ultimate_stress) == pytest.approx(measured, rel=0.09)
