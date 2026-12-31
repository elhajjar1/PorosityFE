"""Helpers of the cases of established.md, research.md and empirical.md."""

import dataclasses
import json
import math

import numpy as np
from doc_numbers import REPO

from porosity_fe import MATERIALS, CompositeMesh, FESolver, PorosityField, fit_knockdown

#: The laminate of the snippets of both pages.
ANGLES = [0, 45, -45, 90, 90, -45, 45, 0]
T800 = dataclasses.replace(MATERIALS['T800_epoxy'], n_plies=8)
IM7 = dataclasses.replace(MATERIALS['IM7_8552_epoxy'], n_plies=8, t_ply=0.125)


def solver(material, Vp=0.03, **field):
    """The eight-ply quasi-isotropic coupon of the pages, on their mesh."""
    porosity = PorosityField(material, Vp, **field)
    mesh = CompositeMesh(porosity, material, nx=30, ny=10, nz=8, ply_angles=ANGLES)
    return FESolver(mesh, material, porosity, ply_angles=ANGLES)


def dataset(name):
    return json.loads((REPO / 'validation' / 'datasets' / f'{name}.json').read_text(
        encoding='utf-8'))


def fitted(name, prop, up_to=5.0):
    """The Judd-Wright coefficient of one dataset, over the points up to ``up_to``
    percent voids: a fit, or the line through two points."""
    block = dataset(name)['properties'][prop]
    vp = np.array(block['void_content_pct'])
    kept = np.array(block['normalized_values'])
    low = vp <= up_to
    vp, kept = vp[low] / 100, kept[low]
    if len(vp) > 2:
        return fit_knockdown(vp, kept).coefficient
    return math.log(kept[0] / kept[1]) / (vp[1] - vp[0])
