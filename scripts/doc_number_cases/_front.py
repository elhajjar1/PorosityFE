"""Models shared by the cases of the README, "What's new" and the worked example."""

import dataclasses
from functools import cache

from porosity_fe import MATERIALS, CompositeMesh, FESolver, PorosityField

QI = (0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0)
T800 = dataclasses.replace(MATERIALS['T800_epoxy'], n_plies=8)


def coupon(Vp, *, nx=30, ny=10, solver=(), **config):
    """FE solver of the 8-ply quasi-isotropic T800/epoxy coupon at ``Vp``."""
    field = PorosityField(T800, Vp, **config)
    mesh = CompositeMesh(field, T800, nx=nx, ny=ny, nz=8, ply_angles=list(QI))
    return FESolver(mesh, T800, field, ply_angles=list(QI), **dict(solver))


@cache
def _solved(loading, Vp, solver, config):
    result = coupon(Vp, solver=solver, **dict(config)).solve(loading)
    return result.knockdown, result.interior_first_ply_failure_load_factor


def kept(loading, Vp=0.03, solver=(), **config):
    """``(stiffness, first-ply-failure load)`` of the coupon over the pristine one's.

    The coupon is strained, so the load kept is the ratio of the load factors
    times that of the stiffnesses.
    """
    stiffness, factor = _solved(loading, Vp, tuple(sorted(dict(solver).items())),
                                tuple(sorted(config.items())))
    return stiffness, stiffness * factor / _solved(loading, 0.0, (), ())[1]
