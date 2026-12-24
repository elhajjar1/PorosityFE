"""What PorosityFE can do, in two sections: established and research.

Every method of the package is in one of them, by what its answer rests on:

* **established**: its effect of porosity, in the use it is meant for, has been
  compared with tests on porous laminates, it is closer to them than assuming
  that voids do nothing, and it accounts for most of the loss they show (more than
  half); or it is standard theory that makes no further assumption
  about porosity and is checked against an exact solution or a published
  benchmark;
* **research**: everything else. Its effect of porosity rests on an assumption
  that no test here checks, or the tests do not bear it out, or it has only been
  compared with void-free laminates, or its coefficients are placeholders.

A research method may be right. It is not, on its own, a basis for accepting a
part. :data:`METHODS` is the one list the documentation, the README, the web app
and ``porosity-analyze --list-methods`` follow.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

#: What each section means, in the order they are shown.
SECTION_MEANING: dict[str, str] = {
    'established':
        "The effect of voids has been compared with tests on porous laminates, and the method "
        "is closer to them than assuming that voids do nothing and accounts for most of the "
        "loss they show; or it is standard theory that "
        "assumes nothing further about voids and is checked against an exact solution or a "
        "published benchmark.",
    'research':
        "The effect of voids rests on an assumption that no test here checks, or the tests do "
        "not bear it out, or the method has only been compared with void-free laminates, or "
        "its coefficients are placeholders. It may be right, but it is not on its own a basis "
        "for accepting a part.",
}


@dataclass(frozen=True)
class Method:
    """One method and the evidence that puts it in its section.

    Attributes
    ----------
    key : str
        Short identifier.
    title : str
        Name shown to the user.
    section : {'established', 'research'}
    summary : str
        What it gives, in one sentence.
    evidence : str
        What it has been compared with and how far off it was; for a research
        method, what has not been checked.
    limits : str
        Where not to use it.
    entry_points : tuple of str
        Public names, relative to :mod:`porosity_fe` (``'FESolver.in_plane'``).
    options : tuple of str
        Options of ``porosity-analyze``.
    docs : str
        Theory page and section, ``'theory/failure#in-situ-strengths'``.
    """

    key: str
    title: str
    section: Literal['established', 'research']
    summary: str
    evidence: str
    limits: str
    entry_points: tuple[str, ...]
    options: tuple[str, ...] = ()
    docs: str = ''


from .established import ESTABLISHED  # noqa: E402
from .research import RESEARCH  # noqa: E402

#: Every method, the established ones first.
METHODS: tuple[Method, ...] = (*ESTABLISHED, *RESEARCH)


def method(key: str) -> Method:
    """The method called ``key``.

    Raises
    ------
    KeyError
        For a key that is not in :data:`METHODS`.
    """
    for entry in METHODS:
        if entry.key == key:
            return entry
    raise KeyError(f"No method {key!r}; the methods are {[m.key for m in METHODS]}.")
