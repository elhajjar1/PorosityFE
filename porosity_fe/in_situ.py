"""In-situ strengths: a thin ply between others cracks later than on its own.

A matrix crack in a ply held between plies of other angles cannot open
freely: growing it takes more stress the thinner the ply, or the block of
equal plies, is. The transverse tensile and in-plane shear strengths measured
on a unidirectional laminate are then too low for it, and a first-ply-failure
load that uses them is too.

:func:`in_situ_strengths` gives the two strengths of a block from its
thickness, its position and the ply's toughness, by the fracture mechanics of a
slit crack in Davila, Camanho and Rose's LaRC04 report (Pinho et al.,
NASA/TM-2005-213530, section 3.1; Dvorak and Laws's analysis):

* a *thin embedded* block, whose crack spans it (eq. 58, 62):
  ``Y = sqrt(8 G_Ic / (pi t L))`` with ``L = 2 (1 / E2 - nu21**2 / E1)``;
* a *thick embedded* one, whose crack is small beside it, does not depend on
  ``t`` (eq. 47, 56): ``Y = 1.12 sqrt(2)`` times the ply's. The higher of the
  two holds;
* a *surface* block has one neighbour to hold it:
  ``Y = 1.79 sqrt(G_Ic / (pi t L))``, and half the shear energy of the
  embedded one (Camanho et al., 2006), never below the ply's own strength;
* a block that is the whole laminate keeps the ply's strengths.

The shear strength needs the ply's shear non-linearity ``beta`` in
``gamma = tau / G12 + beta tau**3`` (eq. 52). With a linear law the formula
gives 291 MPa for the IM7/8552 ply below, against 130 with its ``beta`` and 92
for the ply on its own, so without ``beta`` the shear strength is left alone.

:func:`in_situ_stack` puts the strengths into a laminate: a
:class:`~porosity_fe.PlyStack` whose plies differ only in them, which every FE
analysis takes in place of the material. The through-thickness strengths stay
the ply's own, and so do the constants of LaRC04 (the misalignment of eq. 141,
the friction and ``g`` of eq. 135), whose criteria take the in-situ ones as in
Table 6 of the report. Its kinking then takes more than the ply's ``X_c``.

**Against published values**: the four in-situ strengths of IM7/8552 in
Camanho, Maimi and Davila (2007, NTRS 20070035071, Table 4), 160.2, 101.4,
130.2 and 107.0 MPa, to 0.1 MPa (with the 0.125 mm ply they imply).
**Against measurements** (AS4/3501-6 [0/90n]s, NASA CR-4472, Fig. 2.10): the 90
degree blocks crack at 97, 77 and 66 MPa for 0.25, 0.51 and 1.02 mm. A
``G_Ic`` of 0.19 N/mm, chosen to give the first, gives 90 for the others by the
rule for thick blocks, 17 and 37 % too high. **Do not count on it for blocks of
more than two or three plies.**

**Porosity** acts on top: each element's strength is the in-situ one times
the knockdown of its mode at the local void content, the same factor as for
the ply on its own. No data say whether it is.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Literal

import numpy as np

from .materials import MaterialProperties
from .ply_stack import PlyStack, stack_angles

#: Positions of a block of equal plies.
IN_SITU_POSITIONS: tuple[str, ...] = ('embedded', 'surface', 'whole')


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) \
            or not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}.")
    return float(value)


def _shear_strength(phi: float, beta: float, G12: float) -> float:
    """Root of ``S**2 / (8 G12) + (3 / 16) beta S**4 = phi / 48`` (eq. 61-62)."""
    return math.sqrt((math.sqrt(1.0 + beta * phi * G12 ** 2) - 1.0) / (3.0 * beta * G12))


def in_situ_strengths(material: MaterialProperties, thickness: float,
                      position: Literal['embedded', 'surface', 'whole'] = 'embedded', *,
                      shear_nonlinearity: float | None = None) -> tuple[float, float]:
    """Transverse tensile and in-plane shear strength (MPa) of a block of
    equal plies in a laminate.

    Parameters
    ----------
    material : MaterialProperties
        The ply, with its unidirectional strengths and ``G_Ic`` (and ``G_IIc``
        for the shear strength), N/mm. The report takes the interlaminar
        values, from DCB and ENF tests, for want of others.
    thickness : float
        Of the block, mm: all the adjacent plies of one angle.
    position : {'embedded', 'surface', 'whole'}
        Between other plies, at a face of the laminate, or all of it.
    shear_nonlinearity : float, optional
        ``beta`` in ``gamma = tau / G12 + beta tau**3``, 1/MPa3 (2.98e-8 for
        IM7/8552). Without it the shear strength is the ply's.

    Raises
    ------
    ValueError
        For an unknown position, a thickness or ``beta`` that is not positive,
        or a material without the toughness it needs.
    """
    if position not in IN_SITU_POSITIONS:
        raise ValueError(f"position must be one of {list(IN_SITU_POSITIONS)}, "
                         f"got {position!r}.")
    t = _positive('thickness', thickness)
    beta = None if shear_nonlinearity is None \
        else _positive('shear_nonlinearity', shear_nonlinearity)
    Y, S = float(material.sigma_2t), float(material.tau_12)
    if position == 'whole':
        return Y, S
    missing = [name for name, needed in (('G_Ic', True), ('G_IIc', beta is not None))
               if needed and getattr(material, name) is None]
    if missing:
        raise ValueError(
            f"In-situ strengths need the toughness {' and '.join(missing)} of the material "
            f"(N/mm): set it from a measured value (dataclasses.replace, or the "
            f"material file).")
    E1, E2, G12 = float(material.E11), float(material.E22), float(material.G12)
    nu21 = float(material.nu12) * E2 / E1
    crack = math.pi * t * 2.0 * (1.0 / E2 - nu21 ** 2 / E1)
    assert material.G_Ic is not None
    if position == 'embedded':
        Y = max(math.sqrt(8.0 * material.G_Ic / crack), 1.12 * math.sqrt(2.0) * Y)
    else:
        Y = max(1.79 * math.sqrt(material.G_Ic / crack), Y)
    if beta is not None:
        assert material.G_IIc is not None
        energy = 48.0 * material.G_IIc / (math.pi * t)
        if position == 'embedded':
            thick = 12.0 * S ** 2 / G12 + 18.0 * beta * S ** 4
            S = _shear_strength(max(energy, thick), beta, G12)
        else:
            S = max(_shear_strength(0.5 * energy, beta, G12), S)
    return Y, S


def _blocks(angles: Sequence[float]) -> list[tuple[int, int]]:
    """``(first, last + 1)`` of each run of adjacent plies of one angle."""
    turn = np.abs(np.diff(np.asarray(angles, dtype=float))) % 180.0
    edges = np.flatnonzero(np.minimum(turn, 180.0 - turn) > 1e-9) + 1
    ends = [0, *edges.tolist(), len(angles)]
    return list(zip(ends[:-1], ends[1:], strict=True))


def _own_ply(material: MaterialProperties) -> MaterialProperties:
    """``material`` without in-situ strengths: the ply on its own."""
    if material.sigma_2t_in_situ is None and material.tau_12_in_situ is None:
        return material
    return dataclasses.replace(material, sigma_2t_in_situ=None, tau_12_in_situ=None)


def _one_ply_material(stack: PlyStack) -> bool:
    """Whether the plies of ``stack`` are of one material but for their in-situ
    strengths."""
    first = _own_ply(stack.materials[0])
    return all(_own_ply(material) == first for material in stack.materials[1:])


def in_situ_stack(material: MaterialProperties | PlyStack,
                  ply_angles: Sequence[float] | str, *,
                  shear_nonlinearity: float | None = None) -> PlyStack:
    """The laminate with every ply at its in-situ strengths.

    Give the result in place of the material to ``PorosityField``,
    ``CompositeMesh`` and ``FESolver``, with the same ``ply_angles``. Its plies
    differ from the originals only in ``sigma_2t_in_situ`` and
    ``tau_12_in_situ``, by :func:`in_situ_strengths` for the block of equal
    angles each is in. Every other strength stays the ply's own, those the
    criteria take for the through-thickness ones included. Plies whose strengths
    come out different are different materials to the stack, so the empirical
    solver refuses it; its laws are fitted to laminates and need no in-situ
    strengths.

    For a measured in-situ strength set the two fields yourself
    (``dataclasses.replace``) and build the :class:`~porosity_fe.PlyStack` from
    the plies.

    Examples
    --------
    >>> import dataclasses
    >>> from porosity_fe import MATERIALS, in_situ_stack
    >>> ply = dataclasses.replace(MATERIALS['IM7_8552_epoxy'], n_plies=4)
    >>> stack = in_situ_stack(ply, [0, 90, 90, 0])
    >>> [round(m.sigma_2t_in_situ) for m in stack.ply_materials], ply.sigma_2t
    ([82, 102, 102, 82], 64.1)
    """
    base = material if isinstance(material, PlyStack) \
        else PlyStack([material] * int(material.n_plies))
    angles = stack_angles(base, ply_angles)
    thickness = base.thicknesses
    plies: list[MaterialProperties] = []
    for first, last in _blocks(angles):
        free = int(first == 0) + int(last == len(angles))
        position: Literal['embedded', 'surface', 'whole'] = \
            'embedded' if free == 0 else 'surface' if free == 1 else 'whole'
        block = float(thickness[first:last].sum())
        for ply in base.ply_materials[first:last]:
            Y, S = in_situ_strengths(ply, block, position,
                                     shear_nonlinearity=shear_nonlinearity)
            changes = {name: value for name, value, own in (
                ('sigma_2t_in_situ', Y, ply.sigma_2t), ('tau_12_in_situ', S, ply.tau_12))
                if value != own}
            plies.append(dataclasses.replace(
                ply, **{'sigma_2t_in_situ': None, 'tau_12_in_situ': None, **changes}))
    return PlyStack(plies, thicknesses=list(thickness))
