"""In-situ strengths of plies held between others (:mod:`porosity_fe.in_situ`)."""

import dataclasses

import numpy as np
import pytest

from porosity_fe import (
    MATERIALS,
    CompositeMesh,
    FESolver,
    PlyStack,
    PorosityField,
    degraded_ply,
    in_situ_stack,
    in_situ_strengths,
)
from porosity_fe.fe.failure import (
    _in_plane_matrix_strengths,
    degraded_interlaminar_strengths,
    degraded_strengths,
)
from porosity_fe.fe.larc import larc04_constants
from porosity_fe.in_situ import _blocks

IM7 = MATERIALS['IM7_8552_epoxy']
#: Camanho, Maimi and Davila (2007), Tables 1 to 3 and section 2.1.
PAPER = dataclasses.replace(IM7, E11=171420.0, E22=9080.0, G12=5290.0, nu12=0.32, sigma_2t=62.3,
                            tau_12=92.3, G_Ic=0.2774, G_IIc=0.7879)
BETA = 2.98e-8


class TestStrengths:
    @pytest.mark.parametrize('position, Y, S', [
        ('embedded', 160.2, 130.2), ('surface', 101.4, 107.0)])
    def test_published_table(self, position, Y, S):
        """Table 4 of the paper, with the 0.125 mm ply it implies."""
        found = in_situ_strengths(PAPER, 0.125, position, shear_nonlinearity=BETA)
        assert found == pytest.approx((Y, S), abs=0.06)

    def test_thick_embedded_block(self):
        """Eq. 47 and 55 of the report: no thickness in them."""
        Y, S = in_situ_strengths(PAPER, 2.0, shear_nonlinearity=BETA)
        assert (Y, S) == in_situ_strengths(PAPER, 5.0, shear_nonlinearity=BETA)
        assert Y == pytest.approx(1.12 * np.sqrt(2.0) * 62.3)

        def energy(tau):
            return tau ** 2 / (2 * PAPER.G12) + 0.75 * BETA * tau ** 4
        assert energy(S) == pytest.approx(2.0 * energy(PAPER.tau_12))

    def test_thin_embedded_shear(self):
        """Eq. 61: the energy release rate of the slit crack is the toughness."""
        S = in_situ_strengths(PAPER, 0.125, shear_nonlinearity=BETA)[1]
        released = np.pi * 0.125 * (S ** 2 / (8 * PAPER.G12) + 3 / 16 * BETA * S ** 4)
        assert released == pytest.approx(PAPER.G_IIc)

    def test_thinner_is_stronger_and_never_below_the_ply(self):
        t = np.array([0.05, 0.1, 0.2, 0.4, 0.8, 1.6])
        for position in ('embedded', 'surface'):
            rows = np.array([in_situ_strengths(PAPER, x, position, shear_nonlinearity=BETA)
                             for x in t])
            assert np.all(np.diff(rows, axis=0) <= 0)
            assert np.all(rows[:, 0] >= PAPER.sigma_2t) and np.all(rows[:, 1] >= PAPER.tau_12)
        assert in_situ_strengths(PAPER, 0.1, 'whole', shear_nonlinearity=BETA) == (
            PAPER.sigma_2t, PAPER.tau_12)

    def test_shear_needs_its_non_linearity(self):
        """Without it the shear strength is the ply's, and no G_IIc is needed."""
        ply = dataclasses.replace(PAPER, G_IIc=None, G_IIIc=None, bk_eta=None)
        assert in_situ_strengths(ply, 0.125) == pytest.approx((160.2, PAPER.tau_12), abs=0.06)

    def test_measured_cracking_of_blocks(self):
        """AS4/3501-6 90 degree blocks of NASA CR-4472, Fig. 2.10: a toughness
        that gives the thinnest leaves the thicker ones 17 and 37 % too high."""
        ply = dataclasses.replace(MATERIALS['AS4_3501_6_epoxy'], E11=134e3, E22=9.7e3,
                                  nu12=0.3, G_Ic=0.194, G_IIc=0.5)
        found = [in_situ_strengths(ply, t)[0] for t in (0.254, 0.508, 1.016)]
        ratio = np.array(found) / [97.1, 76.9, 66.1]
        assert ratio == pytest.approx([1.0, 1.17, 1.37], abs=0.01)

    @pytest.mark.parametrize('kwargs, message', [
        ({'position': 'inner'}, 'position must be one of'),
        ({'thickness': 0.0}, 'thickness must be a positive'),
        ({'thickness': True}, 'thickness must be a positive'),
        ({'shear_nonlinearity': -1e-8}, 'shear_nonlinearity must be a positive'),
        ({'material': MATERIALS['T800_epoxy']}, 'need the toughness G_Ic of the material'),
        ({'material': MATERIALS['T800_epoxy'], 'shear_nonlinearity': BETA},
         'need the toughness G_Ic and G_IIc')])
    def test_refusals(self, kwargs, message):
        call = {'material': PAPER, 'thickness': 0.125, **kwargs}
        with pytest.raises(ValueError, match=message):
            in_situ_strengths(call.pop('material'), call.pop('thickness'),
                              call.pop('position', 'embedded'), **call)


class TestStack:
    def test_blocks(self):
        assert _blocks([0, 90, 90, -90, 45, 45, 0]) == [(0, 1), (1, 4), (4, 6), (6, 7)]
        assert _blocks([0, 180, 180 - 1e-12, 0]) == [(0, 4)]

    def test_each_ply_takes_its_block(self):
        ply = dataclasses.replace(PAPER, n_plies=6, t_ply=0.125)
        stack = in_situ_stack(ply, [0, 0, 90, 45, 45, 0], shear_nonlinearity=BETA)
        expected = [in_situ_strengths(PAPER, t, where, shear_nonlinearity=BETA)
                    for t, where in ((0.25, 'surface'), (0.25, 'surface'), (0.125, 'embedded'),
                                     (0.25, 'embedded'), (0.25, 'embedded'),
                                     (0.125, 'surface'))]
        found = [_in_plane_matrix_strengths(m) for m in stack.ply_materials]
        assert found == expected
        for m in stack.ply_materials:
            assert dataclasses.replace(m, sigma_2t_in_situ=None, tau_12_in_situ=None) == ply
            assert m.tau_12_in_situ != 92.3
        assert stack.thicknesses.tolist() == [0.125] * 6

    def test_unidirectional_is_the_ply(self):
        ply = dataclasses.replace(PAPER, n_plies=4)
        stack = in_situ_stack(ply, [0, 0, 0, 0])
        assert not stack.is_hybrid and stack.materials == (ply,)

    def test_a_stack_keeps_its_plies(self):
        other = dataclasses.replace(PAPER, sigma_2t=50.0, G_Ic=0.2)
        base = PlyStack([PAPER, other, other, PAPER], thicknesses=[0.1, 0.2, 0.2, 0.1])
        stack = in_situ_stack(base, [0, 90, 90, 0])
        Y = [in_situ_strengths(PAPER, 0.1, 'surface')[0], in_situ_strengths(other, 0.4)[0]]
        assert [m.sigma_2t_in_situ for m in stack.ply_materials] == [Y[0], Y[1], Y[1], Y[0]]
        assert stack.thicknesses.tolist() == [0.1, 0.2, 0.2, 0.1]


class TestWhichStrengthsChange:
    PLY = dataclasses.replace(PAPER, sigma_2t_in_situ=160.0, tau_12_in_situ=130.0)
    SPHERE = (1.0, 1.0, 1.0)

    @pytest.mark.parametrize('rule', ['empirical', 'stiffness'])
    @pytest.mark.parametrize('Vp', [0.0, 0.03])
    def test_two_of_them_by_the_same_factor(self, rule, Vp):
        own, held = (np.array(degraded_strengths(m, self.SPHERE, Vp, strength_degradation=rule))
                     for m in (PAPER, self.PLY))
        assert held / own == pytest.approx([1, 1, 160.0 / 62.3, 1, 130.0 / 92.3, 1])

    @pytest.mark.parametrize('rule', ['empirical', 'stiffness'])
    @pytest.mark.parametrize('criterion, own', [
        ('max_stress', 'tau_12'), ('tsai_wu', 'tau_12'), ('hashin', 'tau_ilss'),
        ('larc04', 'tau_ilss')])
    def test_through_thickness_strengths_stay_the_plys(self, rule, criterion, own):
        found = degraded_interlaminar_strengths(self.PLY, self.SPHERE, 0.0, criterion=criterion,
                                                strength_degradation=rule)
        assert found == pytest.approx((PAPER.sigma_2t, getattr(PAPER, own)))

    def test_no_criterion_to_choose_by(self):
        with pytest.raises(ValueError, match='A material with in-situ strengths needs the crit'):
            degraded_interlaminar_strengths(self.PLY, self.SPHERE, 0.0,
                                            strength_degradation='stiffness')

    def test_larc04_constants_are_the_plys(self):
        assert larc04_constants(self.PLY) == larc04_constants(PAPER)

    def test_material_file_and_validation(self):
        assert type(PAPER).from_dict(self.PLY.to_dict()) == self.PLY
        for name in ('sigma_2t_in_situ', 'tau_12_in_situ'):
            with pytest.raises(ValueError, match=f'{name} must be None or a positive'):
                dataclasses.replace(PAPER, **{name: 0.0})

    def test_material_card(self):
        for strengths in ('degraded', 'pristine'):
            ply = degraded_ply(self.PLY, 0.0, strengths=strengths)
            assert (ply.Yt, ply.S12, ply.Zt, ply.S13) == (160.0, 130.0, None, None)


class TestInTheFEPath:
    ANGLES = [0, 90, 90, 0]
    QI = [0, 45, -45, 90, 90, -45, 45, 0]

    def _solver(self, material, Vp=0.0, angles=None):
        angles = self.ANGLES if angles is None else angles
        pf = PorosityField(material, Vp)
        mesh = CompositeMesh(pf, material, nx=2, ny=2, nz=len(angles), ply_angles=angles)
        return FESolver(mesh, material, pf, ply_angles=angles)

    @pytest.fixture
    def pair(self):
        ply = dataclasses.replace(PAPER, n_plies=4, t_ply=0.125)
        return ply, in_situ_stack(ply, self.ANGLES)

    def test_only_the_strengths_move(self, pair):
        plain, held = (self._solver(m, 0.02).in_plane() for m in pair)
        np.testing.assert_allclose(held.stiffness, plain.stiffness, rtol=1e-12)
        a, b = (r.results(resultants=(100.0, 0.0, 0.0), failure_criterion='max_stress')
                for r in (plain, held))
        np.testing.assert_allclose(b.stress_local, a.stress_local, atol=1e-9)
        assert b.max_failure_index < a.max_failure_index

    def test_first_ply_later_ultimate_the_same(self, pair):
        """The load at which the 90 degree block cracks rises by the ratio of
        its strengths, and the fibres still decide the end."""
        plain, held = (self._solver(m).progressive_failure(resultants=(1, 0, 0),
                                                           reference=False) for m in pair)
        assert plain.ply_angle[0] == held.ply_angle[0] == 90
        ratio = in_situ_strengths(PAPER, 0.25)[0] / PAPER.sigma_2t
        assert held.first_ply_stress / plain.first_ply_stress == pytest.approx(ratio, rel=1e-6)
        assert held.ultimate_stress == pytest.approx(plain.ultimate_stress, rel=0.01)

    def test_porosity_takes_the_same_share(self, pair):
        """The void knockdown acts on the in-situ strength as on the ply's."""
        retention = [self._solver(m, 0.03).progressive_failure(resultants=(1, 0, 0)) for m in pair]
        first = [r.first_ply_stress / r.pristine.first_ply_stress for r in retention]
        assert first[1] == pytest.approx(first[0], rel=1e-9)

    def test_shear_cracks_lead_without_the_shear_strength(self):
        """In a quasi-isotropic laminate the 90 degree plies crack first, unless
        their strength alone is raised: then the 45s do, in shear."""
        ply = dataclasses.replace(PAPER, n_plies=8, t_ply=0.125)
        first = [self._solver(m, angles=self.QI).progressive_failure(
            resultants=(1, 0, 0), reference=False)
            for m in (ply, in_situ_stack(ply, self.QI),
                      in_situ_stack(ply, self.QI, shear_nonlinearity=BETA))]
        assert [abs(r.ply_angle[0]) for r in first] == [90, 45, 90]
        assert [r.mode[0] for r in first] == ['matrix_t', 'shear', 'matrix_t']
        loads = [r.first_ply_stress for r in first]
        assert loads[0] < loads[1] < loads[2]
        assert loads[2] / loads[0] == pytest.approx(
            in_situ_strengths(PAPER, 0.25)[0] / PAPER.sigma_2t, rel=1e-6)

    @pytest.mark.parametrize('rule', ['empirical', 'stiffness'])
    @pytest.mark.parametrize('criterion', ['max_stress', 'hashin', 'tsai_wu', 'larc04'])
    def test_failure_index_follows_the_strengths(self, criterion, rule):
        """One ply of the 90 degree block, pulled across its fibres: the index
        is the one the criterion gives with the in-situ strength as the ply's."""
        ply = dataclasses.replace(PAPER, n_plies=4, t_ply=0.125)
        stack = in_situ_stack(ply, self.ANGLES)
        fe = self._solver(stack, 0.02)
        r = fe.in_plane().results(resultants=(150.0, 0.0, 0.0), failure_criterion=criterion,
                                  strength_degradation=rule)
        e = int(np.flatnonzero(fe.mesh.ply_angles == 90)[0])
        stress = r.stress_local[e, 0]
        assert stress[1] > 10 * abs(stress[5])
        Y = degraded_strengths(stack.ply_materials[1], (1.0, 1.0, 1.0), 0.02,
                               strength_degradation=rule)[2]
        if criterion == 'max_stress':
            assert r.per_element_failure_index[e] == pytest.approx(stress[1] / Y)
        elif criterion == 'hashin':
            assert r.per_element_failure_index[e] == pytest.approx((stress[1] / Y) ** 2, rel=1e-6)
        else:
            weak = self._solver(ply, 0.02).in_plane().results(
                resultants=(150.0, 0.0, 0.0), failure_criterion=criterion,
                strength_degradation=rule)
            assert r.per_element_failure_index[e] < weak.per_element_failure_index[e]
