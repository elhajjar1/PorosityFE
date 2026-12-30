"""Discrete voids in the FE mesh: mapped by the volume they fill.

A void used to be tested at points: at the element centres for the void
elements and at the nodes for the porosity. One far smaller than the elements
then did nothing, or emptied a node or a whole element, by where it fell.
"""

import dataclasses
import math

import numpy as np
import pytest

from porosity_fe import MATERIALS, CompositeMesh, FESolver, PorosityField, VoidGeometry
from porosity_fe.mesh import _void_fractions

PLY = dataclasses.replace(MATERIALS['T700_epoxy'], n_plies=8)

pytestmark = pytest.mark.filterwarnings("ignore:Mesh has .* highly distorted")


def _mesh(voids, Vp=0.0, res=(12, 4, 8), **kwargs):
    field = PorosityField(PLY, Vp, discrete_voids=list(voids), **kwargs)
    return field, CompositeMesh(field, PLY, *res, ply_angles='QI')


def _held(mesh, Vp=0.0):
    """Void volume the nodal field holds beyond the distributed ``Vp`` (mm3):
    the integral of the trilinear interpolation over the bricks."""
    extra = np.asarray(mesh.porosity) - Vp
    corners = mesh.nodes[mesh.elements]
    volume = np.prod(np.ptp(corners, axis=1), axis=1)
    return float((extra[mesh.elements].mean(axis=1) * volume).sum())


def _ellipsoid(radii):
    return 4.0 / 3.0 * math.pi * float(np.prod(radii))


@pytest.fixture(scope='module')
def grid():
    _, mesh = _mesh([])
    return [np.unique(np.round(mesh.nodes[:, a], 9)) for a in range(3)]


class TestVolume:
    @pytest.mark.parametrize('radii', [(0.025, 0.025, 0.025), (0.5, 0.3, 0.05), (2.0, 1.5, 0.2),
                                       (9.0, 6.0, 0.4)])
    @pytest.mark.parametrize('where', ['node', 'centre', 'off'])
    def test_the_mesh_holds_the_void_s_volume(self, grid, radii, where):
        """From a void 40 000 times smaller than an element to one over dozens,
        wherever it lies between the nodes."""
        x, y, z = grid
        shift = {'node': 0.0, 'centre': 0.5, 'off': 0.3}[where]
        centre = (x[6] + shift * (x[7] - x[6]), y[2] + shift * (y[3] - y[2]),
                  z[4] + shift * (z[5] - z[4]))
        _, mesh = _mesh([VoidGeometry(center=centre, radii=radii)])
        assert _held(mesh) == pytest.approx(_ellipsoid(radii), rel=0.03)

    def test_a_rotated_void_and_two_voids(self, grid):
        x, y, z = grid
        a = VoidGeometry(center=(x[5] + 1.0, y[2] + 0.7, z[4]), radii=(3.0, 1.0, 0.2),
                         orientation=math.radians(35.0))
        b = VoidGeometry(center=(x[9], y[1], z[2] + 0.05), radii=(1.0, 1.0, 0.1))
        _, mesh = _mesh([a, b])
        assert _held(mesh) == pytest.approx(_ellipsoid(a.radii) + _ellipsoid(b.radii), rel=0.03)

    def test_on_top_of_distributed_porosity(self, grid):
        x, y, z = grid
        void = VoidGeometry(center=(x[6], y[2], z[4]), radii=(2.0, 1.5, 0.2))
        _, mesh = _mesh([void], Vp=0.02)
        assert _held(mesh, 0.02) == pytest.approx(_ellipsoid(void.radii), rel=0.03)
        assert mesh.porosity.min() == 0.02 and mesh.porosity.max() <= 1.0
        np.testing.assert_array_equal(mesh.stiffness_reduction, 1.0 - mesh.porosity)

    def test_fractions_of_bricks_and_of_other_hexahedra_agree(self):
        """A sheared copy of a brick mesh, with the void sheared with it in
        effect: the general sampling against the brick one."""
        _, mesh = _mesh([], res=(6, 4, 4))
        void = VoidGeometry(center=(25.0, 10.0, 0.5), radii=(9.0, 6.0, 0.4))
        brick, volume = _void_fractions(mesh.nodes, mesh.elements, [void])
        tilted = mesh.nodes.copy()
        tilted[:, 0] += 1e-6 * tilted[:, 1]                      # no longer bricks
        general, volume_g = _void_fractions(tilted, mesh.elements, [void])
        np.testing.assert_allclose(volume_g, volume, rtol=1e-6)
        assert float((general * volume_g).sum()) == pytest.approx(
            float((brick * volume).sum()), rel=0.03)
        assert np.abs(general - brick).max() < 0.06


class TestVoidElements:
    def test_a_void_smaller_than_the_elements_empties_none(self, grid):
        x, y, z = grid
        centre = (0.5 * (x[6] + x[7]), 0.5 * (y[2] + y[3]), 0.5 * (z[4] + z[5]))
        _, mesh = _mesh([VoidGeometry(center=centre, radii=(0.025,) * 3)])
        assert len(mesh.void_elements) == 0 and mesh.void_element_set == set()
        assert mesh.porosity.max() < 1e-4

    def test_a_resolved_void_is_the_elements_it_fills_by_half(self):
        void = VoidGeometry(center=(25.0, 10.0, 0.5), radii=(9.0, 6.0, 0.4))
        _, mesh = _mesh([void], res=(24, 12, 16))
        fraction, volume = _void_fractions(mesh.nodes, mesh.elements, [void])
        np.testing.assert_array_equal(mesh.void_elements, np.where(fraction >= 0.5)[0])
        assert float(volume[mesh.void_elements].sum()) == pytest.approx(
            _ellipsoid(void.radii), rel=0.10)
        deep = np.linalg.norm((mesh.nodes - void.center) / (np.array(void.radii) * 0.6),
                              axis=1) <= 1.0
        assert deep.any()
        np.testing.assert_array_equal(mesh.porosity[deep], 1.0)

    def test_no_void_is_the_mesh_it_always_was(self):
        field, mesh = _mesh([], Vp=0.03, distribution='clustered')
        np.testing.assert_array_equal(
            mesh.porosity, field.local_porosity(*mesh.nodes.T))
        assert mesh.void_elements.size == 0


class TestSolve:
    def test_a_tiny_void_does_not_move_the_answer_by_where_it_falls(self, grid):
        """It took 31 % of the first-ply-failure load on a node and nothing
        beside it."""
        x, y, z = grid

        def load(void):
            field, mesh = _mesh(void, Vp=0.01)
            return FESolver(mesh, PLY, field, ply_angles='QI').solve(
                'compression').first_ply_failure_load_factor

        plain = load([])
        for shift in (0.0, 0.3, 0.5):
            centre = (x[6] + shift * (x[7] - x[6]), y[2] + shift * (y[3] - y[2]),
                      z[4] + shift * (z[5] - z[4]))
            assert load([VoidGeometry(center=centre, radii=(0.025,) * 3)]) == \
                pytest.approx(plain, rel=1e-3)

    def test_a_large_void_still_costs_stiffness(self):
        field, mesh = _mesh([VoidGeometry(center=(25.0, 10.0, 0.5), radii=(9.0, 6.0, 0.4))])
        assert len(mesh.void_elements) > 0
        result = FESolver(mesh, PLY, field, ply_angles='QI').solve('compression')
        assert 0.5 < result.knockdown < 0.99


def test_open_hole_mesh():
    """Its elements are not bricks: the general sampling."""
    ply = dataclasses.replace(MATERIALS['T700_epoxy'], n_plies=4)
    void = VoidGeometry(center=(8.0, 6.0, 0.25), radii=(3.0, 2.0, 0.2))
    field = PorosityField(ply, 0.0, discrete_voids=[void])
    mesh = CompositeMesh.for_open_hole(field, ply, hole_diameter=6.0, width=36.0,
                                       ply_angles=[0, 90, 90, 0])
    fraction, volume = _void_fractions(mesh.nodes, mesh.elements, [void])
    assert float((fraction * volume).sum()) == pytest.approx(_ellipsoid(void.radii), rel=0.10)
    np.testing.assert_array_equal(mesh.void_elements, np.where(fraction >= 0.5)[0])
    assert 0.0 < mesh.porosity.max() <= 1.0
