"""Every result says what it was computed with: the rule of the ply stiffness, the
rule of the strengths and the void shape (#280). A missing stiffness rule is read as
the one before 1.3, so a result that leaves it out is misread."""

import dataclasses
import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from porosity_fe import (
    MATERIALS,
    CompositeMesh,
    Delamination,
    FESolver,
    PorosityField,
    degraded_ply,
    delamination_onset,
    fe_porosity_uncertainty,
    knockdown_decomposition,
    load_results_from_json,
    refinement_study,
    save_fe_uncertainty_to_json,
)

_SCHEMA = Path(__file__).parents[1] / 'validation' / 'schemas' / 'porosity_results_schema.json'


def _validate(doc):
    jsonschema.validate(instance=doc, schema=json.loads(_SCHEMA.read_text(encoding='utf-8')))


MAT = dataclasses.replace(MATERIALS['T800_epoxy'], n_plies=4)
ANGLES = [0, 90, 90, 0]
PENNY = (3.0, 3.0, 0.3)
OTHER = {'porosity_degradation': 'directional', 'strength_degradation': 'stiffness'}


def _solver(shape=None, delaminations=(), **kwargs):
    field = PorosityField(MAT, 0.03, void_shape=shape)
    mesh = CompositeMesh(field, MAT, nx=6, ny=4, nz=4, ply_angles=ANGLES,
                         delaminations=list(delaminations))
    return FESolver(mesh, MAT, field, ply_angles=ANGLES, **kwargs)


class TestFEUncertainty:
    @staticmethod
    def _study(config=None, **kwargs):
        return fe_porosity_uncertainty(
            MAT, 0.03, 'compression', cov=0.4, correlation_length=8.0, n_samples=2, seed=0,
            ply_angles=ANGLES, mesh_res=(6, 4, 4), config=config, **kwargs)

    def test_settings(self, tmp_path):
        study = self._study({'void_shape': 'penny', 'distribution': 'clustered',
                             'cluster_location': 'surface'}, **OTHER)
        assert study.void_shape_radii == PENNY
        save_fe_uncertainty_to_json(study, tmp_path / 'study.json')
        _validate(json.loads((tmp_path / 'study.json').read_text()))
        block = load_results_from_json(tmp_path / 'study.json')['fe_uq']
        assert {k: block[k] for k in OTHER} == OTHER
        assert block['void_shape_radii'] == list(PENNY)
        assert block['through_thickness'] == {'distribution': 'clustered',
                                              'cluster_location': 'surface'}
        assert block['delta_T_K'] is None and 'strength_porosity' not in block

    @pytest.mark.parametrize('given', [{}, {'strength_degradation': None}])
    def test_none_is_the_solver_s_rule(self, given):
        """``None`` was written as the text ``'None'``, which the schema refuses."""
        study = self._study(**given)
        assert study.strength_degradation == 'empirical'
        assert study.porosity_degradation == 'long_voids'
        assert study.void_shape_radii is None and 'void_shape_radii' not in study.summary()
        assert study.through_thickness == {'distribution': 'uniform'}

    def test_a_measured_profile_and_a_temperature_change(self):
        cte = dataclasses.replace(MAT, alpha_1=-0.9e-6, alpha_2=27e-6)
        field = PorosityField.from_profile(cte, [0.01, 0.05, 0.03, 0.02])
        study = fe_porosity_uncertainty(
            cte, 0.03, 'tension', cov=0.4, correlation_length=8.0, n_samples=2, seed=0,
            ply_angles=ANGLES, mesh_res=(6, 4, 4), config={'profile': field.profile},
            delta_T=-100.0)
        block = study.summary()
        assert block['delta_T_K'] == -100.0
        assert block['through_thickness']['distribution'] == 'profile'
        heights, values = field.profile
        np.testing.assert_allclose(block['through_thickness']['heights'], heights)
        np.testing.assert_allclose(block['through_thickness']['Vp'], values)
        json.dumps(block, allow_nan=False)


class TestInPlaneResults:
    @pytest.mark.parametrize('shape, radii', [('penny', PENNY), (None, None)])
    def test_as_the_solve_records_them(self, shape, radii):
        solver = _solver(shape)
        result = solver.in_plane().results(resultants=(-100.0, 0.0, 0.0))
        assert result.void_shape_radii == radii
        solved = solver.solve('compression')
        for name in ('porosity_degradation', 'strength_degradation', 'strength_porosity',
                     'void_shape_radii', 'formulation'):
            assert getattr(result, name) == getattr(solved, name)


class TestRefinementStudy:
    def test_void_shape(self):
        def study(shape):
            return refinement_study(
                MAT, PorosityField(MAT, 0.03, void_shape=shape), 'tension', ply_angles=ANGLES,
                resolutions=[(4, 2, 4), (6, 3, 4), (8, 4, 4)])

        assert study('penny').to_dict()['void_shape_radii'] == list(PENNY)
        assert 'void_shape_radii' not in study(None).to_dict()


class TestDegradedPly:
    def test_rule_and_shape(self):
        ply = degraded_ply(MAT, 0.03, void_shape='penny', porosity_degradation='directional')
        record = ply.to_dict()
        assert record['porosity_degradation'] == 'directional'
        assert record['void_shape_radii'] == list(PENNY)
        default = degraded_ply(MAT, 0.03).to_dict()
        assert default['porosity_degradation'] == 'long_voids'
        assert 'void_shape_radii' not in default


class TestDelaminationOnset:
    def test_the_solve_s_unless_given_others(self, tmp_path):
        solver = _solver('penny')
        result = solver.solve('tension')
        own = delamination_onset(result, solver.mesh, MAT)
        assert (own.porosity_degradation, own.strength_degradation, own.void_shape_radii) == (
            'long_voids', 'empirical', PENNY)
        other = delamination_onset(result, solver.mesh, MAT, void_shape_radii=(1, 1, 1), **OTHER)
        FESolver.export_results(result, tmp_path / 'onset.json', mesh=solver.mesh, onset=other)
        doc = json.loads((tmp_path / 'onset.json').read_text())
        _validate(doc)
        block = doc['delamination_onset']
        assert {k: block[k] for k in OTHER} == OTHER
        assert block['void_shape_radii'] == [1.0, 1.0, 1.0]
        assert doc['solver']['porosity_degradation'] == 'long_voids'


class TestDecompositionTotal:
    """A ``total`` of another model is refused: its parts would not belong to it."""

    CRACK = Delamination.strip(1, x_start=15.0, x_end=35.0)

    @pytest.mark.parametrize('kwargs, name', [
        ({'porosity_degradation': 'isotropic'}, 'porosity_degradation'),
        ({'formulation': 'hex8'}, 'formulation')])
    def test_other_settings(self, kwargs, name):
        solver = _solver(delaminations=[self.CRACK], **kwargs)
        total = solver.solve('compression')
        args = (solver.mesh, MAT, solver.porosity_field, 'compression')
        with pytest.raises(ValueError, match=f'total was solved with {name}='):
            knockdown_decomposition(*args, total=total)
        parts = knockdown_decomposition(*args, total=total, **kwargs)
        assert parts == knockdown_decomposition(*args, **kwargs)

    def test_other_void_shape(self):
        solver = _solver(delaminations=[self.CRACK])
        total = solver.solve('compression')
        with pytest.raises(ValueError, match='total was solved with void_shape_radii='):
            knockdown_decomposition(solver.mesh, MAT, PorosityField(MAT, 0.03, void_shape='penny'),
                                    'compression', total=total)
