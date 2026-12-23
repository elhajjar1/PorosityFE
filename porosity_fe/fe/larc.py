"""LaRC04 failure criteria: fibre kinking and fracture-plane matrix failure.

The criteria of Pinho, Davila, Camanho, Iannucci and Robinson, *Failure
Models and Criteria for FRP Under In-Plane or Three-Dimensional Stress
States Including Shear Non-Linearity*, NASA/TM-2005-213530 (2005), with a
linear shear law; equation numbers below are that report's. They build on
Davila and Camanho, NASA/TM-2003-212663 (2003, LaRC03).

Fibre compression is the reason to have them here. The other criteria
compare ``sigma_11`` with a compressive strength that porosity has to be
told to lower. LaRC04 takes compressive failure as *kinking*: fibres with a
small initial misalignment ``phi_0`` rotate under load, the rotation puts
shear on the matrix between them, and the ply kinks when that shear reaches
the matrix's strength. The measured compressive strength of the pristine
ply fixes ``phi_0``; after that the compressive strength of a porous ply
follows from its shear strength and shear modulus, with nothing fitted to
compression data.

What is the pristine ply's and what is the element's:

- the misalignment ``phi_0``, the friction coefficients ``eta_L`` and
  ``eta_T`` and the toughness ratio ``g`` are material constants, computed
  once from the pristine ply (:func:`larc04_constants`);
- the shear modulus ``G_12`` is the porous element's, from the stiffness
  the FE model gives it, and the strengths ``X_t``, ``Y_t``, ``Y_c`` and
  ``S_L`` are the porous ones of
  :func:`~porosity_fe.fe.failure.degraded_strengths`, by whichever rule the
  solve uses. The degraded ``X_c`` is **not** used.

Choices where the report leaves one or a 3-D solver needs one:

- **Kink plane.** The report puts it at a principal direction of the
  transverse stresses, which is undefined in the usual case of none (and
  jumps with round-off). Every direction is tried here and the highest
  index governs; the principal ones are among them.
- **Transverse tension in the misaligned frame.** The report then replaces
  the kinking index by the matrix-tension one. Here the kinking index stays,
  without friction, and the matrix-tension one is evaluated beside it in the
  plane of the ply, so neither jumps when that stress changes sign. As in
  the report it counts as fibre failure beyond ``sigma_11 < -X_c / 2`` and
  as matrix failure before. Rotation can turn the stress compressive while
  ``sigma_22`` pulls. The report then drops ``tau_23``, and its index would
  fall as the load grows; here the shears stay, with friction.
- **Matrix failure under biaxial compression.** Beyond ``sigma_11 <
  -Y_c`` the report replaces the matrix criterion by the one in the
  misaligned frame. The higher of the two is used, so the index never drops
  as the load grows, with the fibres misaligned in the plane of the ply or
  through its thickness (the report's two kink planes without transverse
  shear), whichever is worse.
- **Through-thickness stress.** The report's matrix-tension criterion has
  no ``sigma_33`` or ``tau_13``. The interlaminar stresses are checked by
  the same delamination mode as the Hashin criterion of this package.
- **In-situ strengths** are the material's ``sigma_2t_in_situ`` and
  ``tau_12_in_situ`` (:func:`porosity_fe.in_situ_stack`), used in the criteria
  as in the report's Table 6; without them the ply's own strengths are. The
  constants below always take the ply's own (the report's eq. 135 and 141),
  the friction ``eta_L`` too, which its eq. 138 scales with the in-situ one.
- Eq. 139 of the report's summary misprints the transverse traction; its
  Eq. 65 is used.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from ..materials import MaterialProperties

#: Fracture angle of a ply in pure transverse compression, degrees: the
#: value the report recommends without a measured one.
FRACTURE_ANGLE_DEG = 53.0

#: Trial fracture planes and kink planes, before the refinement.
_N_FRACTURE_PLANES = 36
_N_KINK_PLANES = 12

#: Smallest effective strength ``S - eta sigma_n`` on a fracture plane, as a
#: fraction of ``S``: tension on a plane that uses the whole strength up
#: gives a very large index, not a division by zero.
_MIN_STRENGTH_FRACTION = 1e-6


class Larc04Constants(NamedTuple):
    """Constants of the pristine ply (:func:`larc04_constants`)."""

    #: Total misalignment at failure in pure compression, rad (Eq. 141).
    phi_c: float
    #: Initial misalignment, rad (Eqs. 143 and 144).
    phi_0: float
    #: Longitudinal and transverse friction coefficients (Eqs. 136, 138).
    eta_L: float
    eta_T: float
    #: Transverse shear strength over the transverse compressive strength
    #: (Eq. 137).
    ST_over_Yc: float
    #: Toughness ratio ``G_Ic / G_IIc`` (Eq. 45).
    g: float
    #: ``Lambda_23 G_12``: weight of ``tau_23**2`` against ``tau_12**2`` in
    #: matrix tension (Eqs. 25 and 40).
    k23: float


class Larc04Ply(NamedTuple):
    """Properties the criteria read, scalars or arrays over points."""

    Xt: np.ndarray | float
    Xc: np.ndarray | float
    Yt: np.ndarray | float
    Yc: np.ndarray | float
    SL: np.ndarray | float
    ST: np.ndarray | float
    G12: np.ndarray | float
    phi_0: np.ndarray | float
    eta_L: np.ndarray | float
    eta_T: np.ndarray | float
    g: np.ndarray | float
    k23: np.ndarray | float
    Zt: np.ndarray | float
    S13: np.ndarray | float
    S23: np.ndarray | float


def larc04_constants(material: MaterialProperties) -> Larc04Constants:
    """The LaRC04 constants of a pristine ply.

    The initial misalignment is the one that makes the ply kink at its own
    compressive strength ``sigma_1c`` under pure compression.

    Raises
    ------
    ValueError
        When the ply cannot kink at ``sigma_1c``: a compressive strength
        not below the shear modulus, or a shear strength too large a
        fraction of it for Eq. 141 to have a solution.

    Examples
    --------
    >>> import math
    >>> from porosity_fe import MATERIALS
    >>> c = larc04_constants(MATERIALS['T800_epoxy'])
    >>> round(math.degrees(c.phi_0), 2), round(c.eta_L, 3)
    (2.78, 0.304)
    """
    a0 = math.radians(FRACTURE_ANGLE_DEG)
    Xc, Yt, Yc = float(material.sigma_1c), float(material.sigma_2t), float(material.sigma_2c)
    SL, G12 = float(material.tau_12), float(material.G12)
    eta_T = -1.0 / math.tan(2.0 * a0)
    ST_over_Yc = math.cos(a0) * (math.sin(a0) + math.cos(a0) / math.tan(2.0 * a0))
    eta_L = SL * eta_T / (ST_over_Yc * Yc)
    ratio = SL / Xc
    root = 1.0 - 4.0 * (ratio + eta_L) * ratio
    if root < 0.0 or Xc >= G12:
        raise ValueError(
            f"failure_criterion='larc04' cannot take this ply's fibre "
            f"compression as kinking: sigma_1c={Xc:g} MPa must be below "
            f"G12={G12:g} MPa, and tau_12={SL:g} MPa small enough beside it "
            f"(4 (S/X_c + eta_L) S/X_c = {1.0 - root:.3g} must not exceed 1). "
            f"Use 'hashin' or 'max_stress'.")
    phi_c = math.atan((1.0 - math.sqrt(root)) / (2.0 * (ratio + eta_L)))
    nu21 = float(material.nu12) * float(material.E22) / float(material.E11)
    compliance = 2.0 * (1.0 / float(material.E22) - nu21 ** 2 / float(material.E11))
    k23 = compliance * G12
    return Larc04Constants(
        phi_c=phi_c, phi_0=phi_c * (1.0 - Xc / G12), eta_L=eta_L, eta_T=eta_T,
        ST_over_Yc=ST_over_Yc, g=1.12 ** 2 * k23 * (Yt / SL) ** 2, k23=k23)


def larc04_ply(constants: Larc04Constants, strengths: tuple, G12: float,
               interlaminar: tuple = (None, None)) -> Larc04Ply:
    """The criteria's properties of an element, from its degraded strengths
    ``(X_t, X_c, Y_t, Y_c, S_12, S_23)``, its degraded ``G_12`` and the
    optional ``(Z_t, S_13)`` (``None``: ``Y_t`` and ``S_23`` stand in, as in
    the Hashin delamination mode)."""
    Xt, Xc, Yt, Yc, S12, S23 = (float(v) for v in strengths)
    Zt, S13 = interlaminar
    return Larc04Ply(
        Xt=Xt, Xc=Xc, Yt=Yt, Yc=Yc, SL=S12, ST=constants.ST_over_Yc * Yc,
        G12=float(G12), phi_0=constants.phi_0, eta_L=constants.eta_L,
        eta_T=constants.eta_T, g=constants.g, k23=constants.k23,
        Zt=Yt if Zt is None else float(Zt), S13=S23 if S13 is None else float(S13),
        S23=S23)


def kinking_strength(constants: Larc04Constants, SL: float, G12: float) -> float:
    """Compressive strength in MPa of a ply with the misalignment of
    ``constants``, the shear strength ``SL`` and the shear modulus ``G12``.

    The load at which LaRC04 kinks the ply under pure compression: with the
    pristine ``SL`` and ``G12`` it is the pristine ``sigma_1c``, and with a
    porous ply's it is the compressive strength the model predicts for it.

    Examples
    --------
    >>> from porosity_fe import MATERIALS
    >>> t800 = MATERIALS['T800_epoxy']
    >>> c = larc04_constants(t800)
    >>> round(kinking_strength(c, t800.tau_12, t800.G12), 6)
    1500.0
    """
    def excess(s: float) -> float:
        phi = constants.phi_0 * G12 / (G12 - s)
        if phi >= 0.25 * math.pi:
            return math.inf
        return s * (math.sin(phi) * math.cos(phi)
                    - constants.eta_L * math.sin(phi) ** 2) - SL

    lo, hi = 0.0, G12 * (1.0 - 1e-12)
    # The rotated shear grows with the load up to the first kink; march to
    # it, since the friction term can turn the excess down again beyond.
    step = 1e-3 * G12
    s = step
    while s < hi and excess(s) < 0.0:
        lo, s = s, s + step
    hi = min(s, hi)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if excess(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ----------------------------------------------------------------------
# Failure indices
# ----------------------------------------------------------------------

def _refined_maximum(index, n_planes: int, shape: tuple[int, ...]
                     ) -> np.ndarray:
    """Largest ``index(angle)`` over ``[0, pi)`` at every point:
    ``n_planes`` trial angles, then ever narrower parabolas through the
    best. A smooth maximum is found to round-off, one on a corner (where
    friction switches off) to a few 1e-5 of the index."""
    trial = np.pi * np.arange(n_planes) / n_planes
    best = np.full(shape, -np.inf)
    angle = np.zeros(shape)
    for a in trial:
        value = index(a)            # one angle for all points: scalar sines
        better = value > best
        best = np.where(better, value, best)
        angle = np.where(better, a, angle)
    for h in np.pi / n_planes / np.array([1.0, 6.0, 36.0, 216.0]):
        left, right = index(angle - h), index(angle + h)
        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
            curve = left - 2.0 * best + right
            shift = np.where(curve < 0.0, 0.5 * h * (left - right) / curve, 0.0)
        shift = np.where(np.isfinite(shift), np.clip(shift, -h, h), 0.0)
        value = index(angle + shift)
        better = value > best
        best = np.where(better, value, best)
        angle = np.where(better, angle + shift, angle)
    return best


def _fracture_plane_index(s2, s3, t23, t12, t13, ply: Larc04Ply) -> np.ndarray:
    """Mohr-Coulomb matrix index (Eqs. 65 and 81) on the worst plane
    parallel to the fibres."""
    mean, half = 0.5 * (s2 + s3), 0.5 * (s2 - s3)

    def index(a: np.ndarray) -> np.ndarray:
        c2, sn2, c, sn = np.cos(2 * a), np.sin(2 * a), np.cos(a), np.sin(a)
        normal = mean + half * c2 + t23 * sn2
        shear_T = -half * sn2 + t23 * c2
        shear_L = t12 * c + t13 * sn
        res_T = np.maximum(ply.ST - ply.eta_T * normal, _MIN_STRENGTH_FRACTION * ply.ST)
        res_L = np.maximum(ply.SL - ply.eta_L * normal, _MIN_STRENGTH_FRACTION * ply.SL)
        return (shear_T / res_T) ** 2 + (shear_L / res_L) ** 2

    return _refined_maximum(index, _N_FRACTURE_PLANES, np.shape(mean))


def _misaligned(psi, s1, s2, s3, t23, t13, t12, ply: Larc04Ply) -> tuple:
    """Stresses ``(s_2m, s_3, t_1m2m, t_2m3, t_31m)`` in the frame of the
    rotated fibres, for a kink plane at ``psi`` to the 2 axis (Eqs. 104,
    107, 148 and 149)."""
    mean, half = 0.5 * (s2 + s3), 0.5 * (s2 - s3)
    c2, sn2, c, sn = np.cos(2 * psi), np.sin(2 * psi), np.cos(psi), np.sin(psi)
    s2p = mean + half * c2 + t23 * sn2
    s3p = s2 + s3 - s2p
    t12p = t12 * c + t13 * sn
    t23p = -half * sn2 + t23 * c2
    t31p = t13 * c - t12 * sn
    # Rotation under load, linear shear and small angles. No equilibrium
    # (or 45 degrees passed) is failure by instability: held at 45 degrees,
    # where the rotated shear is the largest.
    room = ply.G12 + s1 - s2p
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        turn = (ply.phi_0 * ply.G12 + np.abs(t12p)) / room
    turn = np.where((room > 0.0) & (turn < 0.25 * np.pi), turn, 0.25 * np.pi)
    phi = np.where(t12p < 0.0, -turn, turn)
    cp, sp = np.cos(2 * phi), np.sin(2 * phi)
    s1m = 0.5 * (s1 + s2p) + 0.5 * (s1 - s2p) * cp + t12p * sp
    s2m = s1 + s2p - s1m
    t12m = -0.5 * (s1 - s2p) * sp + t12p * cp
    t23m = t23p * np.cos(phi) - t31p * np.sin(phi)
    t31m = t31p * np.cos(phi) + t23p * np.sin(phi)
    return s2m, s3p, t12m, t23m, t31m


def _tension_index(s2, t23, t12, ply: Larc04Ply) -> np.ndarray:
    """Matrix cracking under transverse tension (Eqs. 40 and 111)."""
    x = s2 / ply.Yt
    return ((1.0 - ply.g) * x + ply.g * x ** 2
            + (ply.k23 * t23 ** 2 + t12 ** 2) / ply.SL ** 2)


def _compression_modes(s: np.ndarray, ply: Larc04Ply
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The indices without a closed form: kinking (``fiber_c``), matrix
    failure on a fracture plane (``matrix_c``) and matrix tension in the
    misaligned frame (part of ``matrix_t``), of the ``(n, 6)`` stresses."""
    n = s.shape[0]
    fiber_c, matrix_c, matrix_t = np.zeros(n), np.zeros(n), np.zeros(n)

    def take(mask: np.ndarray) -> tuple:
        p = Larc04Ply(*(v[mask] if np.ndim(v) else v for v in ply))
        s1, s2, s3, t23, t13, t12 = (s[mask, k] for k in range(6))
        return p, s1, s2, s3, t23, t13, t12

    squeezed = s[:, 1] < 0.0
    if squeezed.any():
        p, s1, s2, s3, t23, t13, t12 = take(squeezed)
        matrix_c[squeezed] = _fracture_plane_index(s2, s3, t23, t12, t13, p)

    compressed = s[:, 0] < 0.0
    if compressed.any():
        p, s1, s2, s3, t23, t13, t12 = take(compressed)

        def index(psi: np.ndarray) -> np.ndarray:
            s2m, _, t12m, _, _ = _misaligned(psi, s1, s2, s3, t23, t13, t12, p)
            return (t12m / (p.SL - p.eta_L * np.minimum(s2m, 0.0))) ** 2

        value = _refined_maximum(index, _N_KINK_PLANES, s1.shape)
        # Transverse tension in the misaligned frame cracks the matrix; the
        # report counts that as kinking beyond half the compressive strength.
        s2m, _, t12m, t23m, _ = _misaligned(np.zeros_like(s1), s1, s2, s3, t23, t13, t12, p)
        closed = np.where(s2 >= 0.0, (p.k23 * t23m ** 2 + t12m ** 2)
                          / (p.SL - p.eta_L * np.minimum(s2m, 0.0)) ** 2, 0.0)
        cracked = np.where(s2m >= 0.0,
                           _tension_index(np.maximum(s2m, 0.0), t23m, t12m, p), closed)
        kinks = s1 < -0.5 * p.Xc
        fiber_c[compressed] = np.maximum(value, np.where(kinks, cracked, 0.0))
        matrix_t[compressed] = np.where(kinks, 0.0, cracked)

        biaxial = (s2 < 0.0) & (s1 < -p.Yc)
        if biaxial.any():
            where = np.flatnonzero(compressed)[biaxial]
            q = Larc04Ply(*(v[biaxial] if np.ndim(v) else v for v in p))
            for psi in (0.0, 0.5 * np.pi):
                s2m, s3p, t12m, t23m, t31m = _misaligned(
                    np.full(where.size, psi), s1[biaxial], s2[biaxial], s3[biaxial],
                    t23[biaxial], t13[biaxial], t12[biaxial], q)
                matrix_c[where] = np.maximum(
                    matrix_c[where], _fracture_plane_index(s2m, s3p, t23m, t12m, t31m, q))
    return fiber_c, matrix_c, matrix_t


def larc04_modes(stress: np.ndarray, ply: Larc04Ply) -> dict[str, np.ndarray]:
    """Failure index of every mode for ``(n, 6)`` ply-local stresses
    ``[11, 22, 33, 23, 13, 12]`` in MPa.

    The keys are those of the Hashin criterion: ``fiber_t`` (Eq. 82),
    ``fiber_c`` (kinking, Eqs. 108 and 111, squared as in the report's
    Table 6), ``matrix_t`` (Eqs. 40 and 111), ``matrix_c`` (Eqs. 81 and
    109), ``delamination`` (the Hashin one of this package), ``shear``
    (zero: every shear is inside a mode) and ``max_fi``. The fields of
    ``ply`` are scalars or ``(n,)`` arrays.
    """
    s = np.asarray(stress, dtype=float)
    s1, s2, s3, t23, t13, t12 = (s[:, k] for k in range(6))
    fiber_c, matrix_c, matrix_t = _compression_modes(s, ply)
    pulled = np.where(s2 >= 0.0, _tension_index(np.maximum(s2, 0.0), t23, t12, ply), 0.0)
    modes = {
        'fiber_t': np.maximum(s1, 0.0) / ply.Xt,
        'fiber_c': fiber_c,
        'matrix_t': np.maximum(np.maximum(pulled, matrix_t), 0.0),
        'matrix_c': matrix_c,
        'shear': np.zeros(s.shape[0]),
        'delamination': (np.maximum(s3, 0.0) / ply.Zt) ** 2
        + (t23 / ply.S23) ** 2 + (t13 / ply.S13) ** 2,
    }
    modes['max_fi'] = np.maximum.reduce(list(modes.values()))
    return modes


# ----------------------------------------------------------------------
# Load factors
# ----------------------------------------------------------------------

#: First step, growth and end of the bracket march, in multiples of the
#: load that brings one stress component to its strength.
_MARCH_START, _MARCH_GROWTH, _MARCH_END = 0.2, 1.5, 1e4
#: Under a pre-stress, a march step with an end above this (square root of
#: the index less 1) is also checked at these fractions of its length.
_NEAR_FAILURE, _INSIDE = -0.4, np.arange(1, 16) / 16.0
_MAX_ITERATIONS = 120
#: Points solved at a time when only the smallest load factor is wanted.
_RANKED = 16
_INDEX_TOLERANCE = 1e-12


def _first_crossing(prestress: np.ndarray, stress: np.ndarray, ply: Larc04Ply,
                    limit: np.ndarray) -> np.ndarray:
    """Smallest ``lam`` in ``[0, limit]`` at which a mode of
    :func:`_compression_modes` reaches 1 on ``prestress + lam stress``;
    ``limit`` where none does.

    The index grows along a ray from the origin, so the bracket is marched
    outwards and closed by a guarded secant. Under a pre-stress it need not:
    ``sigma_11`` or ``sigma_22`` can change sign on the way and switch modes
    on or off, so the march stops on both sides of those points (just after
    the start where the pre-stress has none), and the index can pass over a
    hump, so a step that ends near failure is also checked inside.
    """
    n = stress.shape[0]
    allowable = (ply.Xc, ply.Yc, ply.Yc, ply.ST, ply.SL, ply.SL)
    with np.errstate(divide='ignore'):
        unit = 1.0 / np.maximum.reduce(
            [np.abs(stress[:, k]) / allowable[k] for k in range(6)])
    preloaded = prestress.any(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        flips = -prestress[:, :2] / stress[:, :2]
    flips = np.where(np.isfinite(flips) & (flips > 0.0), flips, np.inf)
    at_start = preloaded[:, None] & (prestress[:, :2] == 0.0) & (stress[:, :2] < 0.0)
    stops = np.column_stack([
        flips * (1.0 - 1e-10), flips * (1.0 + 1e-10),
        np.where(at_start.any(axis=1), 1e-10 * unit, np.inf), limit * (1.0 - 1e-10)])

    def next_stop(at: np.ndarray, which: np.ndarray, proposed: np.ndarray) -> np.ndarray:
        ahead = np.where(stops[which] > at[:, None], stops[which], np.inf).min(axis=1)
        return np.minimum(proposed, ahead)

    def excess(lam: np.ndarray, which: np.ndarray) -> np.ndarray:
        p = Larc04Ply(*(v[which] if np.ndim(v) else v for v in ply))
        state = prestress[which] + lam[:, None] * stress[which]
        return np.sqrt(np.maximum.reduce(_compression_modes(state, p))) - 1.0

    everything = np.arange(n)
    out = np.array(limit, dtype=float)
    lo = np.zeros(n)
    hi = next_stop(lo, everything, _MARCH_START * unit)
    last = stops[:, -1]
    f_lo = excess(lo, everything)
    out[f_lo >= 0.0] = 0.0
    f_hi = np.full(n, np.nan)
    bracketed = np.zeros(n, dtype=bool)
    marching = np.flatnonzero((f_lo < 0.0) & np.isfinite(unit))
    while marching.size:
        value = excess(hi[marching], marching)
        inside = np.flatnonzero(preloaded[marching] & (
            np.maximum(value, f_lo[marching]) > _NEAR_FAILURE))
        if inside.size:
            rows = marching[inside]
            a, b = lo[rows], hi[rows]
            points = a + (b - a) * _INSIDE[:, None]
            f = excess(points.reshape(-1), np.tile(rows, len(_INSIDE))).reshape(points.shape)
            over = f >= 0.0
            hump = over.any(axis=0)
            k, col = np.argmax(over, axis=0)[hump], np.flatnonzero(hump)
            hi[rows[hump]], value[inside[hump]] = points[k, col], f[k, col]
            later = k > 0
            lo[rows[hump][later]] = points[k[later] - 1, col[later]]
            f_lo[rows[hump][later]] = f[k[later] - 1, col[later]]
        crossed = value >= 0.0
        f_hi[marching[crossed]] = value[crossed]
        bracketed[marching[crossed]] = True
        rest, value = marching[~crossed], value[~crossed]
        go_on = (hi[rest] < last[rest]) & (hi[rest] < _MARCH_END * unit[rest])
        rest, value = rest[go_on], value[go_on]
        lo[rest], f_lo[rest] = hi[rest], value
        hi[rest] = next_stop(hi[rest], rest, _MARCH_GROWTH * hi[rest])
        marching = rest

    # Failed just after the start: any load at all switches the mode on.
    at_once = bracketed & at_start.any(axis=1) & (hi <= stops[:, 4])
    out[at_once] = 0.0
    bracketed &= ~at_once
    active = np.flatnonzero(bracketed)
    for step in range(_MAX_ITERATIONS):
        if not active.size:
            break
        a, b, fa, fb = lo[active], hi[active], f_lo[active], f_hi[active]
        with np.errstate(divide='ignore', invalid='ignore'):
            x = (a * fb - b * fa) / (fb - fa)
        middle = 0.5 * (a + b)
        # Every third step halves the bracket, so a jump of the index (a
        # mode that switches on) is closed too.
        x = np.where((step % 3 == 2) | ~np.isfinite(x) | (x <= a) | (x >= b), middle, x)
        fx = excess(x, active)
        up = fx >= 0.0
        hi[active] = np.where(up, x, b)
        f_hi[active] = np.where(up, fx, fb)
        lo[active] = np.where(up, a, x)
        f_lo[active] = np.where(up, fa, fx)
        exact = np.abs(fx) <= _INDEX_TOLERANCE
        hi[active] = np.where(exact, x, hi[active])
        closed = hi[active] - lo[active] <= 1e-13 * hi[active]
        active = active[~(exact | closed)]
    out[bracketed] = hi[bracketed]
    return out


def larc04_load_factors(prestress: np.ndarray, stress: np.ndarray, ply: Larc04Ply,
                        closed_form: np.ndarray, *, minimum_only: bool = False
                        ) -> np.ndarray:
    """First ``lam >= 0`` at which any mode reaches 1 on
    ``prestress + lam stress``, for ``(n, 6)`` stresses.

    ``closed_form`` is the answer of the modes that have one (fibre and
    matrix tension, delamination;
    :func:`~porosity_fe.fe.failure._larc04_point_load_factors` computes
    it); the others are searched numerically below it.

    With ``minimum_only`` just the smallest entry of the answer, and where
    it is, are right: the other entries are upper bounds of their own load
    factor, none below the smallest. Without a pre-stress the index only
    grows along a ray, so a point below 1 at the smallest load factor found
    so far needs no search; an envelope over a random field is many times
    faster for it.
    """
    out = np.array(closed_form, dtype=float)
    if minimum_only and out.size and not np.any(prestress):
        candidates = np.flatnonzero((stress[:, :2] < 0.0).any(axis=1))

        def solve(which: np.ndarray) -> None:
            q = Larc04Ply(*(v[which] if np.ndim(v) else v for v in ply))
            out[which] = np.minimum(out[which], _first_crossing(
                prestress[which], stress[which], q, out[which]))

        if candidates.size:
            # A first load factor to beat: the points a plain comparison of
            # each stress with its strength puts closest to failure.
            allowable = np.column_stack([np.broadcast_to(v, out.shape)[candidates] for v in (
                ply.Xc, ply.Yc, ply.Yc, ply.ST, ply.SL, ply.SL)])
            use = (np.abs(stress[candidates]) / allowable).max(axis=1)
            solve(candidates[np.argsort(use)[-_RANKED:]])
        while candidates.size and math.isfinite(out.min()):
            p = Larc04Ply(*(v[candidates] if np.ndim(v) else v for v in ply))
            index = np.maximum.reduce(_compression_modes(
                float(out.min()) * stress[candidates], p))
            # Those solved already sit at 1 or above it only by round-off.
            above = index > 1.0 + 1e-11
            if not above.any():
                return out
            candidates, index = candidates[above], index[above]
            order = np.argsort(index)
            solve(candidates[order[-_RANKED:]])
            candidates = candidates[order[:-_RANKED]]
        if math.isfinite(out.min()) or not candidates.size:
            return out
    # Kinking and the fracture plane need compression along 1 or 2.
    reachable = ((prestress[:, :2] < 0.0) | (stress[:, :2] < 0.0)).any(axis=1) & (out > 0.0)
    if not reachable.any():
        return out
    # A coupon under a uniform field has a handful of distinct states: solve
    # each once (equal to ten digits, which the answer inherits).
    fields = [np.broadcast_to(v, out.shape)[reachable] for v in ply]
    pre, load, top = prestress[reachable], stress[reachable], out[reachable]
    table = np.column_stack([pre, load, *fields])
    scale = np.abs(table).max(axis=0)
    size = np.concatenate([np.full(6, scale[:12].max()), np.full(6, scale[6:12].max()),
                           scale[12:]])
    key = np.round(table / np.where(size > 0.0, size, 1.0), 11)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    solved = _first_crossing(pre[first], load[first],
                             Larc04Ply(*(f[first] for f in fields)), top[first])
    out[reachable] = np.minimum(solved[inverse], top)
    return out
