"""``FESolver(strength_porosity='ply')``: ply strengths that read the void
content of the whole ply, through its thickness, instead of the element's own.
"""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from porosity_fe import (
    MATERIALS,
    CompositeMesh,
    FESolver,
    PlyStack,
    PorosityField,
    PorosityMap,
)
from porosity_fe._types import STRENGTH_POROSITIES
from porosity_fe.fe import failure

T800 = MATERIALS['T800_epoxy']
LAYUP = [0, 45, -45, 90]
SHAPE = None  # the default of the stiffness rule
SCHEMA = json.loads((Path(__file__).resolve().parent.parent / 'validation' / 'schemas'
                     / 'porosity_results_schema.json').read_text())


def _model(per_ply=4, distribution='interface', nx=2, ny=2, in_plane_map=None, Vp=0.03,
           layup=LAYUP):
    from dataclasses import replace
    material = replace(T800, n_plies=len(layup))
    field = PorosityField(material, Vp, distribution=distribution, in_plane_map=in_plane_map)
    mesh = CompositeMesh(field, material, nx=nx, ny=ny, nz=per_ply * len(layup),
                         ply_angles=layup)
    return material, field, mesh


def _solver(model, rule, **kw):
    material, field, mesh = model
    kw.setdefault('failure_criterion', 'max_stress')
    return FESolver(mesh, material, field, ply_angles=LAYUP, strength_porosity=rule, **kw)


def _own(mesh):
    return failure._element_porosity_and_skip(mesh.porosity, mesh.elements, mesh.void_elements)[0]


def _by_hand(mesh):
    """Mean over the ply, element by element, by volume."""
    own, xyz = _own(mesh), mesh.nodes[mesh.elements]
    height = np.ptp(xyz[:, :, 2], axis=1)
    centre = np.round(xyz[:, :, :2].mean(axis=1), 6)
    skipped = set(np.asarray(mesh.void_elements, dtype=int).tolist())
    out = own.copy()
    for e in range(len(own)):
        if e in skipped:
            continue
        same = [k for k in range(len(own)) if k not in skipped
                and mesh.elem_ply_ids[k] == mesh.elem_ply_ids[e]
                and np.array_equal(centre[k], centre[e])]
        out[e] = np.sum(own[same] * height[same]) / np.sum(height[same])
    return out


class TestPlyPorosity:
    @pytest.mark.parametrize('distribution', ['uniform', 'clustered', 'interface'])
    def test_is_the_mean_through_the_ply_at_each_place(self, distribution):
        lumpy = PorosityMap([0.0, 50.0], [0.0, 20.0], [[0.01, 0.05], [0.03, 0.02]])
        mesh = _model(3, distribution, nx=3, ny=2, in_plane_map=lumpy)[2]
        np.testing.assert_allclose(failure.ply_porosity(mesh), _by_hand(mesh), rtol=1e-12)

    def test_leaves_out_void_elements_which_keep_their_own(self):
        mesh = _model(3)[2]
        mesh.void_elements = np.array([0, 5])
        vp = failure.ply_porosity(mesh)
        np.testing.assert_allclose(vp, _by_hand(mesh), rtol=1e-12)
        np.testing.assert_array_equal(vp[[0, 5]], _own(mesh)[[0, 5]])

    def test_one_layer_a_ply_is_each_elements_own(self):
        mesh = _model(1)[2]
        np.testing.assert_array_equal(failure.ply_porosity(mesh), _own(mesh))

    def test_settles_as_the_mesh_is_refined_where_the_peak_keeps_growing(self):
        """Voids at the ply interfaces: the element at the interface reads
        more and more, the ply its own content."""
        meshes = [_model(n, nx=1, ny=1)[2] for n in (4, 8, 16)]
        peak = [_own(m).max() for m in meshes]
        ply = [failure.ply_porosity(m).max() for m in meshes]
        assert peak[0] < peak[1] < peak[2] and peak[2] > 1.05 * peak[0]
        assert np.ptp(ply) < 0.01 * ply[0]
        assert max(ply) < min(peak)


class TestSolver:
    def test_unknown_rule_is_refused(self):
        model = _model(1)
        with pytest.raises(ValueError, match="Unknown strength_porosity 'laminate'"):
            _solver(model, 'laminate')
        assert STRENGTH_POROSITIES == ('element', 'ply')

    @pytest.mark.parametrize('criterion', ['tsai_wu', 'hashin', 'max_stress', 'larc04'])
    def test_reads_the_strengths_of_the_plys_void_content(self, criterion):
        """Every element's index and load factor is that of its own stress on
        a ply with the void content of the whole ply."""
        model = material, field, mesh = _model(4, nx=1, ny=1)
        result = _solver(model, 'ply', failure_criterion=criterion).solve('compression')
        vp = _by_hand(mesh)
        nodes = np.arange(8)[None]
        expected, factors = [], []
        for e, stress in enumerate(result.stress_local):
            here = (stress[None], np.full(8, vp[e]), nodes, material, SHAPE, criterion)
            expected.append(failure.evaluate_failure(*here)[1][0])
            factors.append(failure.first_ply_failure_load_factor(*here))
        np.testing.assert_allclose(result.per_element_failure_index, expected, rtol=1e-9)
        assert result.first_ply_failure_load_factor == pytest.approx(min(factors), rel=1e-9)
        own = _solver(model, 'element', failure_criterion=criterion).solve('compression')
        assert own.first_ply_failure_load_factor != result.first_ply_failure_load_factor

    def test_only_the_failure_quantities_move(self):
        model = _model(4)
        own, ply = (_solver(model, rule).solve('tension') for rule in STRENGTH_POROSITIES)
        np.testing.assert_array_equal(own.stress_local, ply.stress_local)
        np.testing.assert_array_equal(own.displacement, ply.displacement)
        assert own.knockdown == ply.knockdown
        assert not np.array_equal(own.per_element_failure_index, ply.per_element_failure_index)

    @pytest.mark.parametrize('per_ply, distribution', [(1, 'interface'), (4, 'uniform')])
    def test_changes_nothing_where_a_ply_has_one_void_content(self, per_ply, distribution):
        model = _model(per_ply, distribution)
        own, ply = (_solver(model, rule).solve('compression') for rule in STRENGTH_POROSITIES)
        np.testing.assert_array_equal(own.per_element_failure_index,
                                      ply.per_element_failure_index)
        assert own.first_ply_failure_load_factor == ply.first_ply_failure_load_factor

    def test_a_stack_of_two_materials(self):
        """The strengths are each ply's own material's, at its own content."""
        glass = MATERIALS['glass_epoxy']
        stack = PlyStack([T800, glass, glass, T800])
        field = PorosityField(stack, 0.03, distribution='interface')
        mesh = CompositeMesh(field, stack, nx=1, ny=1, nz=16, ply_angles=LAYUP)
        result = FESolver(mesh, stack, field, ply_angles=LAYUP, strength_porosity='ply',
                          failure_criterion='max_stress').solve('tension')
        vp = _by_hand(mesh)
        expected = [failure.evaluate_failure(
            s[None], np.full(8, vp[e]), np.arange(8)[None],
            stack.materials[mesh.elem_material_ids[e]], SHAPE, 'max_stress')[1][0]
            for e, s in enumerate(result.stress_local)]
        np.testing.assert_allclose(result.per_element_failure_index, expected, rtol=1e-9)


class TestOtherAnalyses:
    def test_the_in_plane_state_and_envelope_follow_it(self):
        model = _model(4)
        own, ply = (_solver(model, rule).in_plane() for rule in STRENGTH_POROSITIES)
        load = [100.0, 0.0, 0.0]
        a, b = (r.results(resultants=load) for r in (own, ply))
        assert b.strength_porosity == 'ply' and b.max_failure_index < a.max_failure_index
        small = {'n_directions': 8, 'region': 'all'}
        e_own, e_ply = own.failure_envelope(**small), ply.failure_envelope(**small)
        # The uniaxial point is the load factor of that state.
        assert e_ply.axes['+Nx']['load'] == pytest.approx(
            100.0 * b.first_ply_failure_load_factor, rel=1e-9)
        assert e_ply.axes['+Nx']['load'] > e_own.axes['+Nx']['load']
        assert e_ply.axes['+Nx']['pristine_load'] == e_own.axes['+Nx']['pristine_load']
        assert e_ply.summary()['strength_porosity'] == 'ply'
        assert 'strength_porosity' not in e_own.summary()

    def test_progressive_failure_follows_it(self):
        """The first step is the first-ply failure of the in-plane state, with
        the mesh replaced by one column of elements."""
        model = _model(4)
        paths = {rule: _solver(model, rule).progressive_failure(
            resultants=(1.0, 0.0, 0.0), reference=False) for rule in STRENGTH_POROSITIES}
        envelope = _solver(model, 'ply').in_plane().failure_envelope(
            n_directions=8, region='all', failure_criterion='max_stress')
        thickness = float(model[2].L_z)
        assert paths['ply'].stress[0] * thickness == pytest.approx(
            envelope.axes['+Nx']['load'], rel=1e-6)
        assert paths['ply'].stress[0] > paths['element'].stress[0]
        assert paths['ply'].summary()['strength_porosity'] == 'ply'
        assert 'strength_porosity' not in paths['element'].summary()

    def test_the_export_records_it_only_when_it_is_used(self, tmp_path):
        model = _model(2)
        for rule in STRENGTH_POROSITIES:
            solver = _solver(model, rule)
            result = solver.solve('tension')
            path = tmp_path / f'{rule}.json'
            solver.export_results(result, str(path))
            data = json.loads(path.read_text())
            jsonschema.validate(data, SCHEMA)
            assert data['solver'].get('strength_porosity') == (
                'ply' if rule == 'ply' else None)
            assert result.summary().details['strength_porosity'] == rule
