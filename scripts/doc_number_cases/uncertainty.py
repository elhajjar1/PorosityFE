"""Numbers of docs/theory/uncertainty.md."""

import dataclasses
import math

import numpy as np
from _strength import PLY, T800
from doc_numbers import Quote, case
from scipy.stats import norm, spearmanr

from porosity_fe import (
    Calibration,
    CompositeMesh,
    FESolver,
    PorosityField,
    fe_porosity_uncertainty,
    propagate_uncertainty,
)
from porosity_fe.fe._load_cases import _interior_element_mask

PAGE = 'docs/theory/uncertainty.md'
INTERIOR = 'interior_first_ply_failure_load_factor'
WHOLE = 'first_ply_failure_load_factor'


@case
def empirical_band():
    """Percentiles of the empirical knockdown and the ranking of its inputs."""
    cov = Calibration.JUDD_WRIGHT_ALPHA_STUDY_COV
    yield Quote(PAGE, 'scatter by {} % (interlaminar shear, transverse tension) to {} % (tension)',
                (100 * cov['ilss'], 100 * cov['tension']))
    assert round(cov['transverse_tension'], 2) == round(cov['ilss'], 2)
    studies, assumed = (propagate_uncertainty(
        0.03, 'T800_epoxy', 'ilss', vp_cov=0.1, coef_cov=scatter, method='lhs',
        seed=0)['knockdown']['percentiles'] for scatter in ('studies', 0.1))
    yield Quote(PAGE, '# p5 {}, p50 {}, p95 {}; with coef_cov=0.1: {}, {}, {}',
                [band[p] for band in (studies, assumed) for p in ('p5', 'p50', 'p95')])
    ranked = propagate_uncertainty(
        0.03, 'T800_epoxy', 'compression', vp_cov=0.2, coef_cov=0.1,
        covs={'sigma_1c': 0.05}, n_samples=400, method='lhs', seed=0)['sensitivity']
    share = {row['input']: row['share'] for row in ranked['knockdown']['ranking']}
    yield Quote(PAGE, 'The ranking gives {} and {} over 400 Latin-hypercube draws',
                (share['Vp'], share['judd_wright_alpha']))
    assert share.get('sigma_1c', 0.0) < 0.005


@case
def delamination_band():
    """Percentiles of the load factor of a double-cantilever beam."""
    ply = dataclasses.replace(T800, G_Ic=0.212, G_IIc=0.774, bk_eta=2.1,
                              t_ply=3.0 / 8, n_plies=8)
    field = PorosityField(ply, 0.0)
    mesh = CompositeMesh.for_dcb(field, ply, crack_length=30.0, length=100.0, width=20.0,
                                 element_length=2.0, ny=2)
    result = FESolver(mesh, ply, field, ply_angles='UD').solve('dcb', applied_load=10.0)
    nominal = result.fracture_load_factor
    yield Quote(PAGE, r'$\lambda_0 = {}$', (nominal,))
    for cov in (0.1, 0.3):
        band = result.fracture_load_factor_uncertainty(
            ply, covs={'G_Ic': cov}, n_samples=4000, method='lhs', seed=0).percentiles
        sigma = math.sqrt(math.log1p(cov * cov))
        yield Quote(PAGE, f'| {cov} | {{}} / {{}} / {{}} | {{}} / {{}} / {{}} |',
                    [band[f'p{p}'] for p in (5, 50, 95)]
                    + [nominal * math.exp(0.5 * sigma * norm.ppf(p / 100)) for p in (5, 50, 95)])


def _peaks(study):
    """Highest void content of the interior and of the other elements, per draw of ``study``."""
    mesh = CompositeMesh(PorosityField(PLY, 0.0), PLY, *study.mesh, ply_angles='QI')
    interior = _interior_element_mask(mesh)
    peaks = []
    for child, peak in zip(np.random.SeedSequence(study.seed).spawn(study.n_samples + 1)[1:],
                           study.inputs['Vp_peak'], strict=True):
        field = PorosityField.random(PLY, study.Vp, cov=0.5, correlation_length=5.0,
                                     length=50.0, width=20.0,
                                     seed=int(child.generate_state(1)[0]))
        assert abs(field.in_plane_map.max - peak) < 1e-12      # the study's own map
        porosity = CompositeMesh(field, PLY, *study.mesh, ply_angles='QI').porosity
        elements = porosity[mesh.elements].mean(axis=1)
        peaks.append((elements[interior].max(), elements[~interior].max()))
    return np.array(peaks).T


@case(slow=True)
def random_fields():
    """First-ply-failure load and stiffness of the quasi-isotropic coupon over 30 random maps."""
    def study(**options):
        return fe_porosity_uncertainty(PLY, 0.03, 'compression', cov=0.5,
                                       correlation_length=5.0, n_samples=30, seed=0, **options)

    def drop(result):
        load = result.samples[INTERIOR]
        return (100 * (1 - load.mean() / result.nominal[INTERIOR]),
                100 * load.std() / load.mean())
    result = study()
    knockdown = result.samples['knockdown']
    yield Quote(PAGE, "averages {} % below the uniform field's, with a CoV of {} %, while the "
                'knockdown spreads by {} %',
                (*drop(result), 100 * np.ptp(knockdown) / result.nominal['knockdown']))
    yield Quote(PAGE, 'The local void content of those draws reaches {} %',
                (100 * result.inputs['Vp_peak'].max(),))
    yield Quote('docs/theory/failure.md', "30 draws average {} % below the uniform field's value, "
                'with local void contents up to {} %',
                (drop(result)[0], 100 * result.inputs['Vp_peak'].max()))
    yield Quote(PAGE, '$R^2$ is {} for the first-ply-failure load of the whole coupon and {} for '
                'that of its interior',
                (result.ranking(WHOLE).r2, result.ranking(INTERIOR).r2))
    interior, edge = _peaks(result)
    yield Quote(PAGE, 'in {} of the {} maps the peak is among those',
                (np.count_nonzero(edge > interior), result.n_samples))
    yield Quote(PAGE, "highest void content of the interior's own elements explains {} of",
                (spearmanr(interior, result.samples[INTERIOR])[0] ** 2,))
    yield Quote(PAGE, 'rise together (rank correlation {} in this study)',
                (spearmanr(result.inputs['Vp_peak'], result.inputs['Vp_spatial_cov'])[0],))
    yield Quote(PAGE, 'the same draws average {} % below with a CoV of {} %',
                drop(study(strength_degradation='stiffness')))
