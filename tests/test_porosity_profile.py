"""``PorosityField.from_profile``: a measured through-thickness void content."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from porosity_fe import (
    MATERIALS,
    CompositeMesh,
    EmpiricalSolver,
    FESolver,
    PlyStack,
    PorosityField,
    PorosityMap,
)
from porosity_fe.fe.failure import ply_porosity
from porosity_fe.material_cards import ply_porosities

PLY4 = replace(MATERIALS['T800_epoxy'], n_plies=4)
ONE_POROUS_PLY = [0.01, 0.05, 0.01, 0.01]


def _through(field, n=40001):
    z = np.linspace(0.0, field.Lz, n)
    vp = field.local_porosity(np.zeros(n), np.zeros(n), z)
    return z, vp


class TestProfile:
    def test_one_value_per_ply_sits_at_its_middle(self):
        field = PorosityField.from_profile(PLY4, ONE_POROUS_PLY)
        z = (np.arange(4) + 0.5) * PLY4.t_ply
        np.testing.assert_allclose(field.local_porosity(0 * z, 0 * z, z), ONE_POROUS_PLY)
        # Linear in between, constant at the faces.
        assert field.local_porosity(0.0, 0.0, PLY4.t_ply) == pytest.approx(0.03)
        assert field.local_porosity(0.0, 0.0, 0.0) == pytest.approx(0.01)
        assert field.distribution == 'profile'

    def test_the_average_is_that_of_the_profile(self):
        field = PorosityField.from_profile(PLY4, ONE_POROUS_PLY)
        assert field.Vp == pytest.approx(np.mean(ONE_POROUS_PLY), rel=1e-12)
        slices = PorosityField.from_profile(PLY4, [0.0, 0.06, 0.02], [0.1, 0.35, 0.8])
        z, vp = _through(slices)
        area = np.sum(0.5 * (vp[1:] + vp[:-1]) * np.diff(z))
        assert slices.Vp == pytest.approx(area / slices.Lz, rel=1e-6)

    def test_a_porous_ply_shares_its_voids_with_its_neighbours(self):
        """The docstring's numbers, by the ply averages of the material cards."""
        plies = ply_porosities(PorosityField.from_profile(PLY4, ONE_POROUS_PLY))
        np.testing.assert_allclose(plies, [0.015, 0.04, 0.015, 0.01],
                                   atol=5e-5)     # Gauss points across the kink

    def test_the_plies_of_a_stack_have_their_own_middles(self):
        thick = replace(PLY4, t_ply=2 * PLY4.t_ply)
        stack = PlyStack([PLY4, thick, PLY4])
        field = PorosityField.from_profile(stack, [0.01, 0.04, 0.02])
        z = np.array([0.5, 2.0, 3.5]) * PLY4.t_ply
        np.testing.assert_allclose(field.local_porosity(0 * z, 0 * z, z), [0.01, 0.04, 0.02])

    def test_the_constructor_scales_it_to_the_average(self):
        profile = ([0.0, 0.5, 1.0], [0.0, 0.04, 0.0])
        field = PorosityField(PLY4, 0.03, profile=profile)
        assert field.local_porosity(0.0, 0.0, field.Lz / 2) == pytest.approx(0.06)
        assert PorosityField(PLY4, 0.0, profile=profile).local_porosity(
            0.0, 0.0, field.Lz / 2) == 0.0

    def test_an_in_plane_map_multiplies_it(self):
        lumpy = PorosityMap([0.0, 50.0], [0.0, 20.0], [[0.01, 0.01], [0.03, 0.03]])
        field = PorosityField.from_profile(PLY4, ONE_POROUS_PLY, in_plane_map=lumpy)
        middle = 1.5 * PLY4.t_ply
        assert field.local_porosity(50.0, 0.0, middle) == pytest.approx(0.05 * 1.5)

    def test_no_voids_anywhere_is_a_void_free_laminate(self):
        field = PorosityField.from_profile(PLY4, [0.0] * 4)
        assert field.Vp == 0.0 and _through(field, 9)[1].max() == 0.0


class TestRefusals:
    @pytest.mark.parametrize('vp, heights, message', [
        ([0.01, 0.02], None, 'one void content per ply'),
        ([1.0, 5.0, 1.0, 1.0], None, 'Did you pass a percent'),
        ([0.01, 0.02], [0.0, 1.5], 'strictly increasing fractions'),
        ([0.01, 0.02], [0.5, 0.5], 'strictly increasing fractions'),
        ([0.01, 0.02], [0.5, np.nan], 'strictly increasing fractions'),
        ([0.01, 0.02, 0.03], [0.0, 1.0], 'one void content for each'),
        ([0.01], [0.5], 'at least two heights')])
    def test_from_profile(self, vp, heights, message):
        with pytest.raises(ValueError, match=message):
            PorosityField.from_profile(PLY4, vp, heights)

    def test_constructor(self):
        profile = ([0.0, 1.0], [0.01, 0.02])
        with pytest.raises(ValueError, match='profile replaces the distribution'):
            PorosityField(PLY4, 0.02, distribution='clustered', profile=profile)
        with pytest.raises(ValueError, match='profile is zero everywhere'):
            PorosityField(PLY4, 0.02, profile=([0.0, 1.0], [0.0, 0.0]))
        with pytest.raises(ValueError, match='two sequences of one length'):
            PorosityField(PLY4, 0.02, profile=0.02)
        with pytest.raises(ValueError, match='Unknown distribution'):
            PorosityField(PLY4, 0.02, distribution='profile')


class TestSolvers:
    LAYUP = (0, 90, 90, 0)

    def _mesh(self, field, per_ply):
        return CompositeMesh(field, PLY4, nx=2, ny=2, nz=4 * per_ply,
                             ply_angles=list(self.LAYUP))

    @pytest.mark.parametrize('per_ply', [1, 2, 3, 8])
    def test_every_mesh_keeps_the_average(self, per_ply):
        mesh = self._mesh(PorosityField.from_profile(PLY4, ONE_POROUS_PLY), per_ply)
        layers = mesh.porosity.reshape(4 * per_ply + 1, -1)[:, 0]
        assert np.mean(0.5 * (layers[1:] + layers[:-1])) == pytest.approx(0.02, rel=1e-12)

    def test_two_layers_a_ply_carry_the_plys_own_value(self):
        mesh = self._mesh(PorosityField.from_profile(PLY4, ONE_POROUS_PLY), 2)
        np.testing.assert_allclose(ply_porosity(mesh).reshape(8, -1)[::2, 0],
                                   [0.015, 0.04, 0.015, 0.01], rtol=1e-12)

    def test_an_even_profile_is_the_uniform_field(self):
        measured = PorosityField.from_profile(PLY4, [0.02] * 4)
        results = [FESolver(self._mesh(f, 2), PLY4, f, ply_angles=list(self.LAYUP)).solve('tension')
                   for f in (measured, PorosityField(PLY4, 0.02))]
        assert results[0].knockdown == pytest.approx(results[1].knockdown, rel=1e-12)
        assert results[0].first_ply_failure_load_factor == pytest.approx(
            results[1].first_ply_failure_load_factor, rel=1e-9)

    def test_voids_in_the_90_plies_cost_more_transverse_strength(self):
        """The first ply to fail in tension is a 90: voids there bring its
        failure forward, the same voids in the 0s put it off."""
        loads = []
        for vp in ([0.0, 0.04, 0.04, 0.0], [0.04, 0.0, 0.0, 0.04]):
            field = PorosityField.from_profile(PLY4, vp)
            loads.append(FESolver(self._mesh(field, 4), PLY4, field,
                                  ply_angles=list(self.LAYUP), failure_criterion='max_stress')
                         .solve('tension').first_ply_failure_load_factor)
        assert loads[0] < 0.95 * loads[1]

    def test_the_empirical_path_reads_the_average_alone(self):
        fields = (PorosityField.from_profile(PLY4, ONE_POROUS_PLY), PorosityField(PLY4, 0.02))
        loads = [EmpiricalSolver(self._mesh(f, 1), PLY4, ply_angles=list(self.LAYUP))
                 .get_failure_load('compression').failure_stress for f in fields]
        assert loads[0] == pytest.approx(loads[1], rel=1e-12)
