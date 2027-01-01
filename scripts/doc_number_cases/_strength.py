"""Laminates and solves shared by the cases of the strength pages."""

import dataclasses
from functools import cache

from porosity_fe import MATERIALS, CompositeMesh, FESolver, PorosityField

#: The quasi-isotropic laminate of the pages, [0/45/-45/90]_s.
QI = [0, 45, -45, 90, 90, -45, 45, 0]
T800 = MATERIALS['T800_epoxy']
#: The 8-ply T800/epoxy laminate of the failure and porosity pages.
PLY = dataclasses.replace(T800, n_plies=8)


def solver(material, Vp, angles, res=(30, 10, 8), options=None, **field):
    """An :class:`FESolver` on a coupon of ``res`` elements."""
    pf = PorosityField(material, Vp, **field)
    mesh = CompositeMesh(pf, material, *res, ply_angles=angles)
    return FESolver(mesh, material, pf, ply_angles=angles, **(options or {}))


@cache
def _coupon(loading, Vp, distribution, layers, strength, plane):
    result = solver(PLY, Vp, QI, (*plane, 8 * layers), distribution=distribution).solve(
        loading, strength_degradation=strength)
    return result.interior_first_ply_failure_load_factor * result.knockdown


def load_kept(loading, distribution, layers=1, strength='empirical', plane=(30, 10)):
    """Share of the interior first-ply-failure load the coupon keeps at 3 % voids.

    The coupon is loaded by a strain: the load is the load factor times the
    stiffness knockdown.
    """
    return (_coupon(loading, 0.03, distribution, layers, strength, plane)
            / _coupon(loading, 0.0, 'uniform', layers, 'empirical', plane))


@cache
def _beam(Vp, distribution, layers):
    pf = PorosityField(PLY, Vp, distribution=distribution)
    mesh = CompositeMesh.for_ilss(pf, PLY, nz=8 * layers, ply_angles='UD')
    return FESolver(mesh, PLY, pf, ply_angles='UD').solve(
        'ilss').interior_first_ply_failure_load_factor


def beam_kept(distribution, layers=1):
    """The same of the UD short beam at 3 % voids, which is loaded by a force."""
    return _beam(0.03, distribution, layers) / _beam(0.0, 'uniform', layers)


def path_loads(path, pristine):
    """``(first ply, its share, ultimate, its share)`` of a progressive failure
    against that of the pristine laminate, MPa."""
    return (path.first_ply_stress, path.first_ply_stress / pristine.first_ply_stress,
            path.ultimate_stress, path.ultimate_stress / pristine.ultimate_stress)
