"""Matrix cracks between intact plies: what a cracked ply still carries.

A ply that cracks across its fibres does not go slack. Its neighbours load
it again over a short distance from every crack, so it keeps carrying load
between the cracks, and it cracks further, at an ever closer spacing, as the
strain grows. This module gives the stiffness it keeps along the way, for
``matrix_cracking='density'`` of :mod:`porosity_fe.fe.progressive`.

**The law.** In the one-dimensional stress analyses reviewed in Nairn,
*Microcracking, Microcrack-Induced Delamination, and Longitudinal Splitting
of Advanced Composite Structures*, NASA CR-4472 (1992), section 2.2, the
stress between two cracks a distance ``2 a`` apart is
``s (1 - cosh(phi x) / cosh(phi a))``, with ``s`` the stress far from any
crack and lengths in units of the ply group's half thickness ``t``. With
``X = phi a``:

* the ply carries ``s (1 - tanh X / X)`` on average, which is the fraction
  of its modulus it keeps;
* midway, where the next crack forms, it carries ``s (1 - 1 / cosh X)``.

The next crack forms when the stress midway reaches the ply's strength (the
report's eq. 2.49). A ply that first cracks at the strain ``e0`` therefore
has, at the strain ``S e0``, the ``X`` at which ``1 - 1 / cosh X = 1 / S``,
and ``phi`` drops out: **the stiffness kept is a function of the strain
alone**, with no constant to choose. The average stress falls from the
strength to about 0.7 of it within 1.5 times the cracking strain and stays
there (its limit is 2/3).

**The crack density** does need ``phi``: ``1 / (2 a) = phi / (2 X t)``. With
a parabolic displacement through the cracked ply, and through half as much
of its neighbour, ``phi**2 = 3 (G23 / E22) / (1 + G23 / (2 G13))`` for
opening and ``3 (G13 / G12) / (1 + G13 / (2 G23))`` for in-plane shear. That
depth was chosen to match finite-element cells with explicit cracks, not
measurements, and so was leaving out the neighbours' share of the load,
which the one-dimensional analyses put into ``phi`` and the cells hardly
show.

**Against measurements** (the report's Fig. 2.10, AS4/3501-6 [0/90n]s with
``n`` = 1, 2 and 4): one strength per laminate gives the load at each crack
density to about 6 % on average while the density rises 4 to 19 times. That
strength is not one number for the three, it is higher the thinner the ply
(the in-situ effect). The ply strengths used here are the material's own, so
thin plies crack too early unless it carries in-situ ones
(:func:`~porosity_fe.in_situ_stack`).

**What is left out.** Cracks are taken to run across the whole width, at
once. Cracks held closed (compression across the fibres) carry compression
but no shear. There is no delamination growing from the crack tips and no
stress concentration on the neighbours' fibres. The residual stress of a cure
enters only when the analysis is given a ``delta_T``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..ply_stack import element_materials

if TYPE_CHECKING:
    from ..materials import MaterialProperties
    from ..mesh import CompositeMesh
    from ..ply_stack import PlyStack

#: Ratio of the strain from one crack level to the next. A level keeps the
#: stiffness of its end, so a cracked ply carries up to this ratio too little,
#: half as much on average.
LEVEL_RATIO = 1.1

#: Strain, over the one at first cracking, where a cracked ply is taken to
#: carry nothing more. Fibres fail long before.
MAX_STRAIN_RATIO = 10.0

#: Number of crack levels, the uncracked one (0) aside.
N_LEVELS = int(np.ceil(np.log(MAX_STRAIN_RATIO) / np.log(LEVEL_RATIO)))


def spacing_at(strain_ratio: np.ndarray | float) -> np.ndarray:
    """``X = phi a`` of a ply loaded to ``strain_ratio`` (> 1) times the
    strain it first cracked at."""
    ratio = np.asarray(strain_ratio, dtype=float)
    return np.arccosh(ratio / (ratio - 1.0))


def fraction_kept(X: np.ndarray | float) -> np.ndarray:
    """Average over far-field stress of a cracked ply: the fraction of its
    modulus it keeps."""
    x = np.asarray(X, dtype=float)
    return 1.0 - np.tanh(x) / x


def midway_over_average(X: np.ndarray | float) -> np.ndarray:
    """Stress midway between two cracks over the ply's average."""
    x = np.asarray(X, dtype=float)
    return (1.0 - 1.0 / np.cosh(x)) / fraction_kept(x)


def transfer_rates(material: MaterialProperties) -> tuple[float, float]:
    """``phi`` for opening and for in-plane shear (see the module docstring)."""
    G12, G13, G23 = float(material.G12), float(material.G13), float(material.G23)
    opening = 3.0 * (G23 / float(material.E22)) / (1.0 + 0.5 * G23 / G13)
    shear = 3.0 * (G13 / G12) / (1.0 + 0.5 * G13 / G23)
    return float(np.sqrt(opening)), float(np.sqrt(shear))


def group_half_thickness(mesh: CompositeMesh) -> np.ndarray:
    """``(n_elem,)`` thickness (mm) over which each ply takes its load back
    from *one* neighbour of another angle: half its block of equal angles,
    all of it for a block at a surface, ``inf`` where there is no neighbour.
    """
    layers = int(mesh.nz)
    z = np.asarray(mesh.nodes, dtype=float)[:, 2][mesh.elements]
    height = (z[:, 4:].mean(axis=1) - z[:, :4].mean(axis=1)).reshape(layers, -1)
    angle = np.asarray(mesh.ply_angles, dtype=float).reshape(layers, -1)
    turn = np.abs(np.diff(angle, axis=0)) % 180.0
    same = np.minimum(turn, 180.0 - turn) < 1e-9
    below, above = height.copy(), height.copy()
    bottom, top = np.zeros(height.shape, dtype=bool), np.zeros(height.shape, dtype=bool)
    bottom[0] = top[-1] = True
    for k in range(1, layers):
        below[k] += np.where(same[k - 1], below[k - 1], 0.0)
        bottom[k] = same[k - 1] & bottom[k - 1]
    for k in range(layers - 2, -1, -1):
        above[k] += np.where(same[k], above[k + 1], 0.0)
        top[k] = same[k] & top[k + 1]
    block = below + above - height
    half = np.where(bottom | top, block, 0.5 * block)
    return np.where(bottom & top, np.inf, half).ravel()


def next_level(level: np.ndarray, ratio: np.ndarray, last: int = N_LEVELS) -> np.ndarray:
    """The crack level (at most ``last``) of plies at ``level`` whose stress
    midway between the cracks is ``ratio`` (>= 1) times the strength: that of
    the strain they are at, which is ``ratio`` times the one their level lasts
    to."""
    beyond = np.log(np.maximum(ratio, 1.0)) / np.log(LEVEL_RATIO)
    # Just past the end of a level is the next one.
    up = np.maximum(np.ceil(beyond - 1e-9), 1.0)
    return np.minimum(level + up, last).astype(np.intp)


class PlyCracks:
    """The crack levels of a mesh: per element what its level keeps, the
    stress midway between its cracks, and their density.

    Level 0 is uncracked; level ``k`` is the state of a ply loaded to
    ``LEVEL_RATIO ** k`` times the strain it first cracked at.
    """

    def __init__(self, mesh: CompositeMesh, laminate: MaterialProperties | PlyStack) -> None:
        self.half_thickness = group_half_thickness(mesh)
        materials, ids = element_materials(mesh, laminate)
        rates = np.array([transfer_rates(material) for material in materials])
        self._opening = rates[np.asarray(ids, dtype=np.intp), 0]
        self._shear = rates[np.asarray(ids, dtype=np.intp), 1] / self._opening
        self._X = np.append(np.inf, spacing_at(LEVEL_RATIO ** np.arange(1, N_LEVELS + 1)))

    @property
    def supported(self) -> np.ndarray:
        """Elements with a neighbour of another angle to load them again."""
        return np.isfinite(self.half_thickness)

    def state(self, level: np.ndarray, closed: np.ndarray
              ) -> tuple[np.ndarray, np.ndarray]:
        """``(n_elem, 6)`` fractions of ``(E11, E22, E33, G23, G13, G12)``
        each element keeps, and the factors from its average ply stresses to
        the ones midway between its cracks."""
        kept, factor = np.ones((len(level), 6)), np.ones((len(level), 6))
        on = np.flatnonzero(level)
        X = self._X[level[on]]
        shear = X * self._shear[on]
        kept[on, 1] = np.where(closed[on], 1.0, fraction_kept(X))
        factor[on, 1] = np.where(closed[on], 1.0, midway_over_average(X))
        kept[on, 3], factor[on, 3] = fraction_kept(X), midway_over_average(X)
        kept[on, 5], factor[on, 5] = fraction_kept(shear), midway_over_average(shear)
        return kept, factor

    def density(self, level: np.ndarray) -> np.ndarray:
        """``(n_elem,)`` cracks per mm across the fibres."""
        with np.errstate(divide='ignore', invalid='ignore'):
            density = self._opening / (2.0 * self._X[level] * self.half_thickness)
        return np.where(level > 0, density, 0.0)
