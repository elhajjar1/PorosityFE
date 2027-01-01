"""FE result export: legacy ASCII VTK, binary VTU / PVD and JSON summaries.

Split out of ``fe/solver.py`` (IMPROVEMENT_PLAN 5.1). The public entry
points are :meth:`FieldResults.to_vtk
<porosity_fe.fe.results.FieldResults.to_vtk>`, :meth:`FieldResults.to_vtu
<porosity_fe.fe.results.FieldResults.to_vtu>` and
:meth:`FESolver.export_results
<porosity_fe.fe.solver.FESolver.export_results>`, which delegate here, and
:func:`write_pvd` for a series of VTU files. All writers are
dependency-free: the files are formatted by hand.
"""

from __future__ import annotations

import base64
import logging
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from xml.sax.saxutils import quoteattr

import numpy as np

from .._types import (
    _DEFAULT_STRENGTH_POROSITY,
    _UNRECORDED_POROSITY_DEGRADATION,
    _UNRECORDED_STRENGTH_DEGRADATION,
    recorded_strength_porosity,
    recorded_void_shape,
)
from ..io import FORMAT_FE_FIELDS, _dumps_json, _finite_or_none, _wrap_envelope
from ..mesh import CompositeMesh
from .element import _DEFAULT_FORMULATION
from .recovery import NodalAverage, extrapolate_to_nodes

if TYPE_CHECKING:
    from ..open_hole import OpenHoleAnalysis
    from ..uq import FractureLoadFactorBand
    from .buckling import BucklingResult
    from .decomposition import KnockdownDecomposition
    from .growth import GrowthResult
    from .interlaminar import DelaminationOnset
    from .results import FieldResults
    from .short_beam import ShortBeamShear

logger = logging.getLogger("porosity_fe_analysis")

#: Names of the six Voigt components ``[11, 22, 33, 23, 13, 12]`` in the
#: global frame, as written to VTK / VTU.
_STRESS_NAMES = ("sigma_xx", "sigma_yy", "sigma_zz",
                 "tau_yz", "tau_xz", "tau_xy")
_STRAIN_NAMES = ("eps_xx", "eps_yy", "eps_zz",
                 "gamma_yz", "gamma_xz", "gamma_xy")

#: ``VTK_HEXAHEDRON`` cell type.
_VTK_HEXAHEDRON = 12


def _von_mises(sig: np.ndarray) -> np.ndarray:
    """Von Mises stress of ``(..., 6)`` Voigt stress ``[11, 22, 33, 23, 13, 12]``."""
    sxx, syy, szz = sig[..., 0], sig[..., 1], sig[..., 2]
    tyz, txz, txy = sig[..., 3], sig[..., 4], sig[..., 5]
    return np.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * (tyz ** 2 + txz ** 2 + txy ** 2)
    )


def _checked_geometry(results: FieldResults, mesh: CompositeMesh,
                      writer: str) -> tuple[np.ndarray, np.ndarray]:
    """Nodes ``(N, 3)`` and hex connectivity ``(E, 8)``, checked against ``results``."""
    nodes = np.asarray(mesh.nodes, dtype=float)
    elements = np.asarray(mesh.elements, dtype=np.int64)
    if elements.shape[1] != 8:
        raise ValueError(
            f"{writer} only supports 8-node hexahedra; got connectivity "
            f"of width {elements.shape[1]}."
        )
    if results.displacement is not None and \
            results.displacement.shape[0] != nodes.shape[0]:
        raise ValueError(
            f"displacement has {results.displacement.shape[0]} rows but the "
            f"mesh has {nodes.shape[0]} nodes; results do not match this mesh."
        )
    return nodes, elements


def _point_fields(results: FieldResults,
                  mesh: CompositeMesh) -> list[tuple[str, np.ndarray]]:
    """Per-node arrays shared by the VTK and VTU writers, in write order.

    ``displacement`` is ``(N, 3)``; the scalars are ``(N,)`` and are
    dropped when their length does not match the node count.
    """
    n_nodes = np.asarray(mesh.nodes).shape[0]
    fields: list[tuple[str, np.ndarray]] = []
    if results.displacement is not None:
        fields.append(("displacement",
                       np.asarray(results.displacement, dtype=float)))
    for name, attr in (("porosity", "porosity"),
                       ("stiffness_reduction", "stiffness_reduction"),
                       ("ply_id", "ply_ids")):
        values = getattr(mesh, attr, None)
        if values is None:
            continue
        arr = np.asarray(values, dtype=float).ravel()
        if arr.shape[0] == n_nodes:
            fields.append((name, arr))
    return fields


def _front_point_fields(results: FieldResults,
                        mesh: CompositeMesh) -> list[tuple[str, np.ndarray]]:
    """Energy release rates of the delamination front as ``(N,)`` point data.

    ``G_I``, ``G_II``, ``G_III`` and ``G_T`` (N/mm) at the original and the
    duplicate node of every front pair, ``NaN`` at every other node; empty
    without a front. VTU only: binary VTK XML stores ``NaN``, which legacy
    ASCII readers do not parse reliably.
    """
    front = getattr(results, 'crack_front', None)
    n_nodes = np.asarray(mesh.nodes).shape[0]
    if front is None or len(front) == 0 or int(np.max(front.duplicate)) >= n_nodes:
        return []
    fields = []
    for name in ('G_I', 'G_II', 'G_III', 'G_T'):
        values = np.full(n_nodes, np.nan, dtype=float)
        rates = np.asarray(getattr(front, name), dtype=float)
        values[front.node] = rates
        values[front.duplicate] = rates
        fields.append((name, values))
    return fields


def _onset_point_fields(onset: DelaminationOnset | None,
                        mesh: CompositeMesh) -> list[tuple[str, np.ndarray]]:
    """The stress-based onset index of ``onset`` as ``(N,)`` point data.

    ``onset_index`` at every evaluated interface node (both nodes of a
    duplicated pair), ``NaN`` at every other node; empty without ``onset``.
    VTU only, like :func:`_front_point_fields`.
    """
    if onset is None:
        return []
    n_nodes = np.asarray(mesh.nodes).shape[0]
    node = np.asarray(onset.node, dtype=np.intp)
    if node.size and int(node.max()) >= n_nodes:
        raise ValueError(
            f"onset has interface node {int(node.max())} but the mesh has "
            f"{n_nodes} nodes; pass the onset of these results on this mesh.")
    values = np.full(n_nodes, np.nan, dtype=float)
    ok = np.asarray(onset.evaluated, dtype=bool)
    values[node[ok]] = np.asarray(onset.index, dtype=float)[ok]
    pairs = getattr(mesh, 'interface_node_pairs', None)
    if pairs is not None:
        originals, duplicates = pairs()
        if originals.size:
            values[duplicates] = values[originals]
    return [("onset_index", values)]


def _fracture_block(results: FieldResults) -> dict | None:
    """The ``fracture`` block of the JSON export, or ``None`` without a
    delaminated node pair.

    Finite values only: an undefined or infinite value is ``null`` (no
    toughness data, no front, ``psi`` where ``G_T = 0``, an infinite
    critical load factor). ``toughness_knockdown`` describes the porosity
    law of the toughness and ``toughness_uncalibrated`` flags its
    placeholder coefficients (both ``null`` without toughness data).
    """
    contact = getattr(results, 'crack_contact', None)
    front = getattr(results, 'crack_front', None)
    if contact is None and front is None:
        return None
    row = None if front is None else front.governing
    return {
        'crack_contact': contact,
        'contact_iterations': results.contact_iterations,
        'contact_pairs': results.contact_pairs,
        'contact_converged': results.contact_converged,
        'load_factor_basis': str(results.load_factor_basis),
        'fracture_load_factor': _finite_or_none(results.fracture_load_factor),
        'governing_node': results.fracture_governing_node,
        'interior_fracture_load_factor': _finite_or_none(
            getattr(results, 'interior_fracture_load_factor', None)),
        'interior_governing_node': getattr(results, 'interior_fracture_governing_node', None),
        'governing_psi': (None if row is None
                          else _finite_or_none(front.psi[row])),  # type: ignore[union-attr]
        'governing_G_T_N_per_mm': (None if row is None
                                   else _finite_or_none(front.G_T[row])),  # type: ignore[union-attr]
        'toughness_knockdown': (
            None if front is None or front.toughness_knockdown is None
            else front.toughness_knockdown.describe()),
        'toughness_uncalibrated': (
            None if front is None else front.toughness_uncalibrated),
        'n_front_nodes': 0 if front is None else len(front),
        'front': None if front is None else front.to_dict(),
    }


def _cell_fields(results: FieldResults,
                 mesh: CompositeMesh) -> list[tuple[str, np.ndarray]]:
    """Per-element ``(E,)`` scalars shared by the VTK and VTU writers, in write order.

    Gauss-point stress and strain are reduced by their mean; arrays whose
    length does not match the element count are dropped.
    """
    elements = np.asarray(mesh.elements, dtype=np.int64)
    n_elem = elements.shape[0]
    sig = np.mean(results.stress_global, axis=1)
    eps = np.mean(results.strain_global, axis=1)

    candidates: list[tuple[str, object]] = [("von_mises", _von_mises(sig))]
    candidates += [(name, sig[:, i]) for i, name in enumerate(_STRESS_NAMES)]
    candidates += [(name, eps[:, i]) for i, name in enumerate(_STRAIN_NAMES)]
    if results.per_element_failure_index is not None:
        # 'failure_index' is the criterion's index; 'tsai_wu_index' is the
        # legacy name of the same array, written whatever the criterion.
        candidates.append(("failure_index", results.per_element_failure_index))
        candidates.append(("tsai_wu_index", results.per_element_failure_index))
    for mode, values in (getattr(results, 'per_element_mode_failure_index', None)
                         or {}).items():
        candidates.append((f"failure_index_{mode}", values))
    # Element-averaged nodal porosity over the 8 corner nodes.
    if getattr(mesh, 'porosity', None) is not None:
        candidates.append(("Vp_elem", np.mean(
            np.asarray(mesh.porosity, dtype=float)[elements], axis=1)))
    if getattr(mesh, 'elem_ply_ids', None) is not None:
        candidates.append(("ply_id", mesh.elem_ply_ids))
    if getattr(mesh, 'ply_angles', None) is not None:
        candidates.append(("ply_angle_deg", mesh.ply_angles))
    if getattr(mesh, 'ply_stack', None) is not None:
        candidates.append(("material_id", mesh.elem_material_ids))
    if getattr(mesh, 'void_elements', None) is not None:
        is_void = np.zeros(n_elem, dtype=float)
        void_idx = np.asarray(mesh.void_elements, dtype=np.int64).ravel()
        if void_idx.size:
            is_void[void_idx] = 1.0
        candidates.append(("is_void", is_void))
    # Thermal residual stress (the part that does not scale with the
    # mechanical load), Gauss-point mean, ply axes.
    residual = getattr(results, 'residual_stress_local', None)
    if residual is not None:
        res = np.mean(np.asarray(residual, dtype=float), axis=1)
        candidates += [("residual_sigma_11_local", res[:, 0]),
                       ("residual_sigma_22_local", res[:, 1]),
                       ("residual_tau_12_local", res[:, 5])]
    # Knockdown is NaN for loading='thermal' (no stiffness measure); legacy
    # ASCII VTK readers do not reliably parse 'nan', so it is left out.
    if np.isfinite(results.knockdown):
        candidates.append(
            ("knockdown", np.full(n_elem, float(results.knockdown), dtype=float)))

    fields = []
    for name, values in candidates:
        arr = np.asarray(values, dtype=float).ravel()
        if arr.shape[0] == n_elem:
            fields.append((name, arr))
    return fields


def write_vtk(results: FieldResults, mesh: CompositeMesh,
              filename: str | os.PathLike) -> None:
    """Write ``results`` on ``mesh`` as legacy ASCII VTK; see :meth:`FieldResults.to_vtk`."""
    filename = Path(filename)
    nodes, elements = _checked_geometry(results, mesh, "to_vtk")
    n_nodes = nodes.shape[0]
    n_elem = elements.shape[0]

    def _fmt(values) -> str:
        return "\n".join(repr(float(v)) for v in np.asarray(values).ravel())

    def _fmt_xyz(rows) -> str:
        return "\n".join(
            f"{float(r[0])!r} {float(r[1])!r} {float(r[2])!r}"
            for r in rows
        )

    lines = [
        "# vtk DataFile Version 3.0",
        "PorosityFE results (hex mesh + per-element fields)",
        "ASCII",
        "DATASET UNSTRUCTURED_GRID",
        f"POINTS {n_nodes} float",
    ]
    lines.append(_fmt_xyz(nodes))

    # CELLS: each line is "8 n0 n1 ... n7"; total size = n_elem * 9.
    lines.append(f"CELLS {n_elem} {n_elem * 9}")
    lines.append(
        "\n".join(
            "8 " + " ".join(str(int(i)) for i in conn) for conn in elements
        )
    )
    lines.append(f"CELL_TYPES {n_elem}")
    lines.append("\n".join(str(_VTK_HEXAHEDRON) for _ in range(n_elem)))

    # ---- POINT_DATA ----
    lines.append(f"POINT_DATA {n_nodes}")
    for name, arr in _point_fields(results, mesh):
        if arr.ndim == 2:
            lines.append(f"VECTORS {name} float")
            lines.append(_fmt_xyz(arr))
        else:
            lines.append(f"SCALARS {name} float 1")
            lines.append("LOOKUP_TABLE default")
            lines.append(_fmt(arr))

    # ---- CELL_DATA ----
    lines.append(f"CELL_DATA {n_elem}")
    for name, arr in _cell_fields(results, mesh):
        lines.append(f"SCALARS {name} float 1")
        lines.append("LOOKUP_TABLE default")
        lines.append(_fmt(arr))

    with open(filename, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))
        f.write("\n")
    logger.info("Saved FE results (VTK): %s", filename)


#: VTK XML type names of the dtypes the VTU writer emits.
_VTU_TYPES = {
    np.dtype('<f8'): "Float64",
    np.dtype('<f4'): "Float32",
    np.dtype('<i8'): "Int64",
    np.dtype('u1'): "UInt8",
}
#: Byte-count header before every binary block (``header_type="UInt64"``).
_VTU_HEADER = np.dtype('<u8')


def _vtu_array(values: np.ndarray, dtype: str) -> np.ndarray:
    """Contiguous little-endian copy of ``values`` as ``dtype``."""
    return np.ascontiguousarray(np.asarray(values).astype(np.dtype(dtype)))


def write_vtu(results: FieldResults, mesh: CompositeMesh,
              filename: str | os.PathLike, *,
              precision: Literal['float64', 'float32'] = 'float64',
              encoding: Literal['raw', 'base64'] = 'raw',
              nodal: bool = True,
              exploded: bool = False,
              average: NodalAverage = 'ply',
              onset: DelaminationOnset | None = None) -> None:
    """Write ``results`` on ``mesh`` as binary VTK XML; see :meth:`FieldResults.to_vtu`."""
    if precision not in ('float64', 'float32'):
        raise ValueError(
            f"precision must be 'float64' or 'float32', got {precision!r}.")
    if encoding not in ('raw', 'base64'):
        raise ValueError(
            f"encoding must be 'raw' or 'base64', got {encoding!r}.")
    filename = Path(filename)
    nodes, elements = _checked_geometry(results, mesh, "to_vtu")
    n_elem = elements.shape[0]
    fdt = '<f8' if precision == 'float64' else '<f4'

    point_fields = _point_fields(results, mesh)
    point_fields += _front_point_fields(results, mesh)
    point_fields += _onset_point_fields(onset, mesh)
    if nodal:
        s_nodal, s_corner = extrapolate_to_nodes(
            results.stress_global, mesh, average=average)
        e_nodal, e_corner = extrapolate_to_nodes(
            results.strain_global, mesh, average=average)
        if exploded:
            s_pts = s_corner.reshape(-1, 6)
            e_pts = e_corner.reshape(-1, 6)
        else:
            s_pts, e_pts = s_nodal, e_nodal
        point_fields.append(("von_mises_nodal", _von_mises(s_pts)))
        point_fields += [(f"{name}_nodal", s_pts[:, i])
                         for i, name in enumerate(_STRESS_NAMES)]
        point_fields += [(f"{name}_nodal", e_pts[:, i])
                         for i, name in enumerate(_STRAIN_NAMES)]

    corners = elements.ravel()
    if exploded:
        # Eight private points per cell: per-node mesh fields are gathered,
        # recovered fields come from the per-element corner values.
        points = nodes[corners]
        connectivity = np.arange(corners.size, dtype=np.int64)
        point_fields = [
            (name, arr if arr.shape[0] == corners.size else arr[corners])
            for name, arr in point_fields
        ]
    else:
        points = nodes
        connectivity = corners

    # (section, name, array, components), section in Points / Cells /
    # PointData / CellData.
    arrays: list[tuple[str, str, np.ndarray, int]] = [
        ("Points", "Points", _vtu_array(points, fdt), 3),
        ("Cells", "connectivity", _vtu_array(connectivity, '<i8'), 1),
        ("Cells", "offsets",
         _vtu_array(8 * np.arange(1, n_elem + 1), '<i8'), 1),
        ("Cells", "types",
         _vtu_array(np.full(n_elem, _VTK_HEXAHEDRON), 'u1'), 1),
    ]
    for name, arr in point_fields:
        ncomp = 1 if arr.ndim == 1 else arr.shape[1]
        arrays.append(("PointData", name, _vtu_array(arr, fdt), ncomp))
    if exploded:
        arrays.append(("PointData", "node_id", _vtu_array(corners, '<i8'), 1))
    for name, arr in _cell_fields(results, mesh):
        arrays.append(("CellData", name, _vtu_array(arr, fdt), 1))

    offsets: list[int] = []
    offset = 0
    for _, _, arr, _ in arrays:
        offsets.append(offset)
        offset += _VTU_HEADER.itemsize + arr.nbytes

    def _data_array(i: int) -> str:
        _, name, arr, ncomp = arrays[i]
        attrs = f'type="{_VTU_TYPES[arr.dtype]}" Name={quoteattr(name)}'
        if ncomp > 1:  # VTK's convention: omitted for scalars
            attrs += f' NumberOfComponents="{ncomp}"'
        if encoding == 'raw':
            return (f'<DataArray {attrs} format="appended" '
                    f'offset="{offsets[i]}"/>')
        # Uncompressed inline binary: base64 of (UInt64 byte count + data).
        payload = np.array(arr.nbytes, dtype=_VTU_HEADER).tobytes() + arr.tobytes()
        return (f'<DataArray {attrs} format="binary">'
                f'{base64.b64encode(payload).decode("ascii")}</DataArray>')

    xml = [
        '<?xml version="1.0"?>',
        '<VTKFile type="UnstructuredGrid" version="1.0" '
        'byte_order="LittleEndian" header_type="UInt64">',
        '<UnstructuredGrid>',
        f'<Piece NumberOfPoints="{points.shape[0]}" NumberOfCells="{n_elem}">',
    ]
    for section in ("Points", "Cells", "PointData", "CellData"):
        xml.append(f'<{section}>')
        xml += [_data_array(i) for i, a in enumerate(arrays) if a[0] == section]
        xml.append(f'</{section}>')
    xml += ['</Piece>', '</UnstructuredGrid>']

    with open(filename, 'wb') as f:
        if encoding == 'raw':
            # Appended raw data: offsets count from the byte after "_".
            xml.append('<AppendedData encoding="raw">')
            f.write(("\n".join(xml) + "\n_").encode("ascii"))
            for _, _, arr, _ in arrays:
                f.write(np.array(arr.nbytes, dtype=_VTU_HEADER).tobytes())
                f.write(arr.tobytes())
            f.write(b"\n</AppendedData>\n</VTKFile>\n")
        else:
            xml.append('</VTKFile>')
            f.write(("\n".join(xml) + "\n").encode("ascii"))
    logger.info("Saved FE results (VTU): %s", filename)


def write_pvd(filename: str | os.PathLike,
              files: Sequence[str | os.PathLike],
              timesteps: Iterable[float] | None = None) -> None:
    """Write a ParaView collection (``.pvd``) that groups VTU files into a series.

    Use it to step through several results in ParaView, for example one
    :meth:`FieldResults.to_vtu <porosity_fe.FieldResults.to_vtu>` file per
    porosity level or load case, with the porosity (or any other value) as
    the "time" axis.

    Parameters
    ----------
    filename : str or os.PathLike
        Output ``.pvd`` path.
    files : sequence of str or os.PathLike
        The dataset files, in series order. Paths are written relative to
        the ``.pvd`` file's directory where possible, so the folder can be
        moved as a whole.
    timesteps : iterable of float, optional
        One value per file (for example ``Vp`` as a fraction). Defaults to
        ``0, 1, 2, ...``.

    Raises
    ------
    ValueError
        If ``timesteps`` does not have one finite value per file.

    Examples
    --------
    One file per porosity level, stepped through by ``Vp``:

    >>> paths = []
    >>> for vp, mesh, result in solves:            # doctest: +SKIP
    ...     path = f"vp_{vp:.3f}.vtu"              # your own FE solves
    ...     result.to_vtu(mesh, path)
    ...     paths.append(path)
    >>> write_pvd("sweep.pvd", paths,              # doctest: +SKIP
    ...           timesteps=[vp for vp, _, _ in solves])
    """
    filename = Path(filename)
    paths = [Path(p) for p in files]
    steps = [float(t) for t in (range(len(paths)) if timesteps is None
                                else timesteps)]
    if len(steps) != len(paths) or not all(np.isfinite(steps)):
        raise ValueError(
            f"timesteps must give one finite value per file: got "
            f"{len(steps)} values for {len(paths)} files."
        )
    base = filename.resolve().parent
    rows = []
    for step, path in zip(steps, paths, strict=True):
        try:
            rel = Path(os.path.relpath(path.resolve(), base)).as_posix()
        except ValueError:  # on another drive (Windows): keep it absolute
            rel = path.resolve().as_posix()
        rows.append(f'<DataSet timestep="{step!r}" group="" part="0" '
                    f'file={quoteattr(rel)}/>')
    text = "\n".join([
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="1.0" byte_order="LittleEndian">',
        '<Collection>',
        *rows,
        '</Collection>',
        '</VTKFile>',
    ]) + "\n"
    filename.write_text(text, encoding="utf-8")
    logger.info("Saved VTU series (PVD): %s", filename)


def export_results(field_results: FieldResults,
                   filename: str | os.PathLike,
                   fmt: str = 'json',
                   mesh: CompositeMesh | None = None,
                   include_raw: bool = False, *,
                   onset: DelaminationOnset | None = None,
                   knockdown_decomposition: KnockdownDecomposition | None = None,
                   fracture_uncertainty: FractureLoadFactorBand | None = None,
                   buckling: BucklingResult | None = None,
                   buckling_reference: BucklingResult | None = None,
                   growth: GrowthResult | None = None,
                   open_hole: OpenHoleAnalysis | None = None,
                   open_hole_criteria: dict[str, float] | None = None,
                   short_beam: ShortBeamShear | None = None,
                   ) -> None:
    """Export FE results as JSON, VTK or VTU; see :meth:`FESolver.export_results`."""
    fmt = str(fmt).lower()
    filename = Path(filename)
    if fmt in ('vtk', 'vtu'):
        if mesh is None:
            raise ValueError(
                f"export_results(fmt={fmt!r}) requires the `mesh` argument "
                "(pass the CompositeMesh used by the solver)."
            )
        if fmt == 'vtk':
            field_results.to_vtk(mesh, filename)
        elif onset is None:
            field_results.to_vtu(mesh, filename)
        else:
            field_results.to_vtu(mesh, filename, onset=onset)
        return
    if fmt != 'json':
        raise ValueError(
            f"Unknown export format {fmt!r}. Use 'json', 'vtk' or 'vtu'."
        )

    def _array_stats(arr: np.ndarray) -> dict:
        """Compute summary statistics for an array."""
        return {
            'min': float(np.min(arr)),
            'max': float(np.max(arr)),
            'mean': float(np.mean(arr)),
            'std': float(np.std(arr)),
        }

    mode_maxima = getattr(field_results, 'failure_mode_maxima', None)
    results_data = {
        'displacement': {
            'n_nodes': int(field_results.displacement.shape[0]),
            'ux': _array_stats(field_results.displacement[:, 0]),
            'uy': _array_stats(field_results.displacement[:, 1]),
            'uz': _array_stats(field_results.displacement[:, 2]),
        },
        'stress_global': {
            'n_elements': int(field_results.stress_global.shape[0]),
            'n_gauss_points': int(field_results.stress_global.shape[1]),
            'sigma_11': _array_stats(field_results.stress_global[:, :, 0]),
            'sigma_22': _array_stats(field_results.stress_global[:, :, 1]),
            'sigma_33': _array_stats(field_results.stress_global[:, :, 2]),
            'tau_23': _array_stats(field_results.stress_global[:, :, 3]),
            'tau_13': _array_stats(field_results.stress_global[:, :, 4]),
            'tau_12': _array_stats(field_results.stress_global[:, :, 5]),
        },
        'stress_local': {
            'sigma_11': _array_stats(field_results.stress_local[:, :, 0]),
            'sigma_22': _array_stats(field_results.stress_local[:, :, 1]),
            'sigma_33': _array_stats(field_results.stress_local[:, :, 2]),
            'tau_23': _array_stats(field_results.stress_local[:, :, 3]),
            'tau_13': _array_stats(field_results.stress_local[:, :, 4]),
            'tau_12': _array_stats(field_results.stress_local[:, :, 5]),
        },
        'strain_global': {
            'eps_11': _array_stats(field_results.strain_global[:, :, 0]),
            'eps_22': _array_stats(field_results.strain_global[:, :, 1]),
            'gamma_12': _array_stats(field_results.strain_global[:, :, 5]),
        },
        'failure': {
            'max_tsai_wu_index': float(field_results.max_failure_index),
            'max_failure_index': float(field_results.max_failure_index),
            'criterion': str(getattr(field_results,
                                      'failure_criterion', 'tsai_wu')),
            # A per-mode entry is null when the criterion does not
            # separate that mode (Tsai-Wu: all but 'max_fi', NaN in
            # FieldResults); 'max_fi' is always a number.
            'mode_indices': (
                {k: (float(v) if k == 'max_fi' else _finite_or_none(v))
                 for k, v in field_results.failure_mode_indices.items()}
                if field_results.failure_mode_indices is not None
                else None
            ),
            # Each mode's maximum over the model (Hashin, max-stress);
            # null for Tsai-Wu, which does not separate modes.
            'mode_maxima': (
                {k: _finite_or_none(v) for k, v in mode_maxima.items()}
                if mode_maxima is not None else None
            ),
            # null when the solve has no stiffness measure
            # (loading='thermal'; NaN in FieldResults).
            'knockdown_factor': _finite_or_none(field_results.knockdown),
            'first_ply_failure_load_factor': _finite_or_none(
                field_results.first_ply_failure_load_factor),
            'load_factor_basis': str(getattr(field_results, 'load_factor_basis',
                                             'mechanical')),
            'interior_max_failure_index': _finite_or_none(
                getattr(field_results, 'interior_max_failure_index', None)),
            'interior_first_ply_failure_load_factor': _finite_or_none(
                getattr(field_results,
                        'interior_first_ply_failure_load_factor', None)),
        },
    }
    delta_T = getattr(field_results, 'delta_T', None)
    if delta_T is not None:
        residual = field_results.residual_stress_local
        cte = field_results.cte_local
        results_data['thermal'] = {
            'delta_T_K': float(delta_T),
            'alpha_local_per_K': (None if cte is None
                                  else [float(a) for a in cte]),
            'load_factor_basis': field_results.load_factor_basis,
            'residual_max_failure_index': _finite_or_none(
                field_results.residual_max_failure_index),
            'interior_max_failure_index': _finite_or_none(
                field_results.interior_max_failure_index),
            'residual_stress_local': (None if residual is None else {
                'sigma_11': _array_stats(residual[:, :, 0]),
                'sigma_22': _array_stats(residual[:, :, 1]),
                'tau_12': _array_stats(residual[:, :, 5]),
            }),
        }
    fracture = _fracture_block(field_results)
    if fracture is not None:
        results_data['fracture'] = fracture
    # Opt-in post-processing blocks: written only when passed, so the
    # default export is unchanged.
    if onset is not None:
        results_data['delamination_onset'] = onset.summary()
    if knockdown_decomposition is not None:
        results_data['knockdown_decomposition'] = knockdown_decomposition.summary()
    if fracture_uncertainty is not None:
        results_data['fracture_uncertainty'] = fracture_uncertainty.summary()
    if buckling is not None:
        results_data['buckling'] = buckling.summary(buckling_reference)
    if growth is not None:
        results_data['delamination_growth'] = growth.summary()
    stack = getattr(mesh, 'ply_stack', None)
    if stack is not None:
        from ..materials import MATERIALS
        results_data['ply_stack'] = stack.to_dict(MATERIALS)
    if open_hole is not None:
        results_data['open_hole'] = open_hole.summary(**(open_hole_criteria or {}))
    if short_beam is not None:
        results_data['short_beam'] = short_beam.summary()
    results_data['solver'] = {
        'formulation': str(getattr(field_results, 'formulation',
                                  _DEFAULT_FORMULATION)),
        # Schema 1.3, additive: a file without it was solved with
        # 'isotropic', which load_results_from_json fills in.
        'porosity_degradation': str(getattr(field_results, 'porosity_degradation',
                                            _UNRECORDED_POROSITY_DEGRADATION)),
        # Schema 1.3, additive, as porosity_degradation: the rule of the
        # degraded ply strengths ('stiffness' in a file without it).
        'strength_degradation': str(getattr(field_results, 'strength_degradation',
                                            _UNRECORDED_STRENGTH_DEGRADATION)),
        # Schema 1.3, additive: only when it is not the element's own.
        **recorded_strength_porosity(getattr(field_results, 'strength_porosity',
                                             _DEFAULT_STRENGTH_POROSITY)),
        # Schema 1.3, additive: only when the field was given one.
        **recorded_void_shape(getattr(field_results, 'void_shape_radii', None)),
    }
    if field_results.reaction_forces is not None:
        results_data['stiffness'] = {
            'effective_modulus_MPa': (
                float(field_results.effective_modulus)
                if field_results.effective_modulus is not None else None),
            'reaction_force_sum_N': [
                float(v) for v in np.sum(field_results.reaction_forces, axis=0)],
        }
        compliance = getattr(field_results, 'load_point_compliance', None)
        if compliance is not None:
            # Fracture tests only, so the other exports are unchanged.
            results_data['stiffness']['load_point_compliance_mm_per_N'] = \
                _finite_or_none(compliance)

    output = _wrap_envelope(FORMAT_FE_FIELDS, None, results_data)
    if delta_T is not None:
        # The load-case input that, with the software versions, reproduces
        # a thermal or combined solve.
        output['provenance']['delta_T_K'] = float(delta_T)
    arrays: dict[str, np.ndarray] = {}
    if include_raw:
        # Sidecar file path lives next to the JSON so users see them
        # together; ``np.savez`` will append ``.npz`` if missing.
        npz_path = filename.with_name(filename.name + ".npz")
        arrays = {
            'displacement': np.asarray(field_results.displacement),
            'stress_global': np.asarray(field_results.stress_global),
            'stress_local': np.asarray(field_results.stress_local),
            'strain_global': np.asarray(field_results.strain_global),
            'strain_local': np.asarray(field_results.strain_local),
        }
        if field_results.per_element_failure_index is not None:
            arrays['per_element_failure_index'] = np.asarray(
                field_results.per_element_failure_index)
        if getattr(field_results, 'residual_stress_local', None) is not None:
            arrays['residual_stress_local'] = np.asarray(
                field_results.residual_stress_local)
        output['raw_sidecar'] = npz_path.name
    # Standard JSON only (null, never NaN): a non-finite value that is not
    # mapped to null above raises here, naming its location, before either
    # file is written.
    text = _dumps_json(output)
    if include_raw:
        np.savez(npz_path, **arrays)
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(text)
    logger.info("Saved FE results: %s", filename)
