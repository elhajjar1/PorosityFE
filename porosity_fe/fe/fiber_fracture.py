"""Fibres that break with a fracture energy: the notched strength of a coupon.

At the edge of a hole the stress in the fibres passes their strength long
before the coupon fails, and the more so the finer the mesh. An element
whose fibres lose their stiffness at once therefore breaks too early, at a
load that falls with the element size and does not know the size of the hole.
Breaking fibres takes energy: this module makes an element take
``G_f`` (N/mm) for every mm2 of fibres broken in it, whatever its size, for
``fiber_fracture_energy=`` of :func:`~porosity_fe.progressive_failure`.

**The law** is the exponential softening of Maimi, Camanho, Mayugo and
Davila, *A Thermodynamically Consistent Damage Model for Advanced
Composites*, NASA/TM-2006-214282 (2006): beyond the strain ``e0`` at which it
reaches the strength ``X``, a ply carries ``X exp(-A (e / e0 - 1))``, with
``A`` such that the energy per volume is ``G_f / l`` for an element ``l`` long
along its fibres (their eq. 38, Bazant's crack band). An element longer than
``2 E G_f / X**2`` (eq. 40) takes more energy than that even when it breaks at
once. Near the hole (within its radius) such an element is refused. Further
out it breaks at once at its strength: the report's alternative, a lower
strength (eq. 41), would decide the strength of a coupon whose splits have
relieved the hole.

**Where the fibres may break.** Only in one band of elements across the net
section, the two columns either side of ``x = L / 2``, which soften together
as one crack. That is a choice, and it is what makes the result converge. A
0 degree ply that softens next to plies that do not is still held by them:
on fine elements its softening is too gentle to gather in one band, it
spreads, every element it spreads to takes the energy of a crack, and the
strength rises without limit. The report notes that lamination theory gives
such diffuse damage. The open-hole tests this is meant for break across the
net section. Matrix failure is free everywhere, as without the energy.

**Against tests** with nothing fitted: IM7/8552 quasi-isotropic laminates in
tension with holes of 2 to 10 mm (Camanho, Maimi and Davila, *Prediction of
size effects in notched laminates using continuum damage mechanics*, 2007,
NTRS 20070035071), 5.2 % off on average with ``matrix_cracking='density'``.
See the failure theory page.

In compression, six IM7/8552 coupons (Lee and Soutis, 2008, and
NASA/TM-20205009618) are 8.0 % off on average with NASA's 61 N/mm and 10 %
with the 106.3 N/mm of Camanho and others.

**What is left out**: porosity's effect on ``G_f`` (it is the energy as
given, at every void content), delamination and splitting at the hole, and
any break away from the net section.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .ply_cracking import LEVEL_RATIO

if TYPE_CHECKING:
    from ..open_hole import OpenHoleMesh

#: Load cases a fibre fracture energy applies to.
FRACTURE_LOADINGS = ('tension', 'compression')

#: Levels of the softening law: up to ``LEVEL_RATIO ** N_LEVELS`` times the
#: strain at the strength.
N_LEVELS = 60

#: Plies whose fibres cross the band at less than this cosine do not break.
_ALONG = 1e-6


def net_section_band(mesh: OpenHoleMesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pairs of in-plane quads either side of the net section, ``(m, 2)``;
    the width of the band each pair makes (mm), its area over its height on
    the net section; and its distance from the hole's edge (mm)."""
    g = mesh.open_hole_geometry
    around = 4 * g.n_circumferential
    ring = np.arange(g.n_radial) * around
    quads, width, distance = [], [], []
    corners = mesh.in_plane_nodes[mesh.in_plane_quads]
    x, y = corners[..., 0], corners[..., 1]
    area = 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1),
                               axis=1))
    for nodes in mesh.net_section_nodes():
        column = int(nodes[0]) % around
        pair = np.column_stack((ring + column - 1, ring + column))
        height = np.abs(np.diff(mesh.in_plane_nodes[nodes][:, 1]))
        quads.append(pair)
        width.append(area[pair].sum(axis=1) / height)
        distance.append(np.cumsum(height) - height)
    return np.concatenate(quads), np.concatenate(width), np.concatenate(distance)


def softening_rate(energy_ratio: np.ndarray) -> np.ndarray:
    """``A`` of the law, for the staircase that follows it.

    ``energy_ratio`` is ``2 E G_f / (l X**2)``, the energy to take over the
    elastic energy at the strength. Level ``k`` is a straight line from the
    origin to the law at ``LEVEL_RATIO ** k`` times the strain at the
    strength, so its peaks fall like the law's and a softening element never
    seems to harden; the energy the steps leave out is made up in ``A``.
    """
    goal = np.asarray(energy_ratio, dtype=float)
    ends = LEVEL_RATIO ** np.arange(N_LEVELS + 1)
    steps = (ends[1:] ** 2 - ends[:-1] ** 2) / ends[1:]

    def taken(A: np.ndarray) -> np.ndarray:
        return 1.0 + (np.exp(-A[..., None] * (ends[1:] - 1.0)) * steps).sum(axis=-1)

    lo, hi = np.full(goal.shape, 1e-9), np.full(goal.shape, 1e6)
    for _ in range(100):
        middle = np.sqrt(lo * hi)
        more = taken(middle) > goal
        lo, hi = np.where(more, middle, lo), np.where(more, hi, middle)
    return np.sqrt(lo * hi)


class FiberBand:
    """The elements whose fibres may break and what each keeps at every level.

    ``strength`` and ``modulus`` are each element's along the fibres, at its
    porosity; ``floor`` is the fraction a ply with no fibres left keeps.
    """

    def __init__(self, mesh: OpenHoleMesh, energy: float, strength: np.ndarray,
                 modulus: np.ndarray, floor: float) -> None:
        pairs, width, distance = net_section_band(mesh)
        n_quads = len(mesh.in_plane_quads)
        layers = np.arange(int(mesh.nz))[:, None, None] * n_quads
        both = (pairs[None] + layers).reshape(-1, 2)
        cosine = np.abs(np.cos(np.radians(np.asarray(mesh.ply_angles, dtype=float)[both[:, 0]])))
        across = cosine > _ALONG
        both, cosine = both[across], cosine[across]
        along = np.tile(width, int(mesh.nz))[across] / cosine
        self.n_elements = mesh.n_elements
        #: ``(n_elem,)`` the other element of each pair, -1 outside the band.
        self.partner = np.full(mesh.n_elements, -1, dtype=np.intp)
        self.partner[both[:, 0]], self.partner[both[:, 1]] = both[:, 1], both[:, 0]
        self.elements = both.ravel()
        length = np.repeat(along, 2)
        ratio = 2.0 * modulus[self.elements] * energy \
            / (length * strength[self.elements] ** 2)
        near = np.repeat(np.tile(distance < mesh.open_hole_geometry.radius,
                                 int(mesh.nz))[across], 2)
        if np.any(ratio[near] <= 1.0):
            longest = float(np.min((ratio * length)[near]))
            raise ValueError(
                f"The elements near the hole are up to {length[near].max():.3g} mm long along "
                f"the fibres; with fiber_fracture_energy={energy:g} N/mm they can be at most "
                f"{longest:.3g} mm. Build the mesh with a narrow band across the net "
                f"section, CompositeMesh.for_open_hole(band_width=...), about 1 mm.")
        #: Strain at which each level ends, over the one at the strength.
        self.levels = ends = LEVEL_RATIO ** np.arange(N_LEVELS + 1)
        A = softening_rate(np.maximum(ratio, 1.0 + 1e-6))
        kept = np.exp(-A[:, None] * (ends - 1.0)) / ends
        kept[ratio <= 1.0, 1:] = 0.0
        self._kept = np.ones((mesh.n_elements, N_LEVELS + 1))
        self._kept[self.elements] = kept
        self._factor = np.zeros((mesh.n_elements, N_LEVELS + 1))
        with np.errstate(divide='ignore'):
            self._factor[self.elements] = 1.0 / (kept * ends)
        #: Levels each element has before its fibres are gone.
        self.last = np.zeros(mesh.n_elements, dtype=np.intp)
        self.last[self.elements] = np.count_nonzero(kept > floor, axis=1) - 1

    def state(self, level: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(n_elem,)`` fraction of ``(E11, G13, G12)`` each element keeps, and
        the factor that takes its fibre stress to its strength where its level
        ends (0 where the fibres cannot break)."""
        rows = np.arange(self.n_elements)
        return self._kept[rows, level], self._factor[rows, level]
