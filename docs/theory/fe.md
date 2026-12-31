# Finite-element model

{class}`~porosity_fe.FESolver` solves a linear static problem on a
structured hexahedral mesh of the specimen, with stiffness degraded
element by element from the local porosity.

## Mesh and elements

{class}`~porosity_fe.CompositeMesh` divides the specimen, a coupon of
`length=` $\times$ `width=` (default $50 \times 20$ mm) by the laminate
thickness, optionally graded along $x$ by `x_grid=`, into
$n_x \times n_y \times n_z$ eight-node hexahedra (default production
resolution $30 \times 10 \times n_\text{plies}$, one element layer per ply,
with $n_z$ capped at 48: a thicker laminate gets the largest $n_z \le 48$
whose element layers each lie within plies of one angle, so a blocked layup
keeps its stacking sequence, or 48 with a warning). Each element gets the ply angle of
the ply containing its centroid; a centroid on a ply interface takes the
ply above. The porosity field is sampled at every node. Elements whose
centroid lies inside a discrete void are flagged as void elements. The
total element count is capped at $10^6$. An explicit delamination
(`delaminations=`) duplicates the node plane of its ply interface and
appends the copies after the structured nodes; see {doc}`delamination`.

```{warning}
An element layer that spans several plies takes only one of their angles,
so unless $n_z$ is a multiple of the ply count the FE laminate is not the
requested one. $n_z = 12$, the production default before it became the
ply count, does not resolve the 24-ply presets: for the T800/epoxy QI
laminate it models $[90/{-45}/45/0]_3$, which keeps the angle fractions but
not the stacking sequence or symmetry (pristine $E_x$ 1.6 % below CLT;
$n_z = 24$ is within 0.5 %). Bending, interlaminar stresses and failure
indices are more sensitive to the sequence than the membrane stiffness is
(see "Production resolution" below). Above 48 plies the default $n_z$ is
the largest value up to 48 whose element layers each hold plies of one
angle (40 for 60 plies in blocks of 6), and stays at 48 with a warning only
when there is none; pass `mesh_res` (or build the mesh) with
$n_z = n_\text{plies}$ to resolve every ply.
{meth}`~porosity_fe.CompositeMesh.layup_discrepancies` lists the
differences, and {class}`~porosity_fe.FESolver` logs them as a warning.
```

Elements use trilinear shape functions, enriched by default with
condensed incompatible modes (see below), and $2 \times 2 \times 2$ Gauss
quadrature ({class}`~porosity_fe.Hex8Element` is the reference
implementation; assembly runs on batched arrays). At each Gauss point:

1. $V_p$ is interpolated from the element's nodes, then clamped to
   $[0, 0.99]$.
2. The degraded ply stiffness is computed from $V_p$
   ({doc}`micromechanics`), by default for voids that thicken the ply. Give the
   plies the thickness of the porous laminate. `porosity_degradation='isotropic'`
   is for voids that replace resin, `'directional'` keeps the directions of flat
   voids (opt-in).
3. The stiffness is rotated into the ply angle.

Void elements get a near-zero isotropic stiffness.

## Element formulations

`FESolver(..., formulation=...)` selects the element:

| `formulation` | Element | Use |
|---|---|---|
| `'hex8i'` (default) | trilinear brick plus nine incompatible modes, condensed per element | every mode; required for bending (`ilss`), coarse in-plane meshes and transverse shear stresses |
| `'hex8'` | the plain trilinear brick, full $2 \times 2 \times 2$ Gauss | the element of the results from before `'hex8i'` became the default (later changes, such as the `interface` renormalization and the diagonal-pivot LU, move them as they move `'hex8i'`) |

**Shear locking.** A fully integrated trilinear brick cannot bend without
also shearing: in a bent element, the transverse shear strain at the Gauss
points picks up a spurious term proportional to the curvature, so the
element is too stiff in bending and reports too much transverse shear
stress. The error depends on the element length along the span, $\Delta x$,
relative to the laminate thickness $h$, *not* on the number of elements
through the thickness. For a beam of one material it grows as

$$
\frac{E_\text{bend}^\text{hex8}}{E_\text{bend}} - 1
\approx \frac{G_{13}}{E_{11}} \left(\frac{\Delta x}{h}\right)^2
\approx 0.032 \left(\frac{\Delta x}{h}\right)^2
\quad \text{(T800/epoxy)}.
$$

Composites lock about ten times more than steel at the same
$\Delta x / h$ because $E_{11} / G_{13} \approx 31$. Pure bending of a UD
T800 beam ($50 \times 20 \times 2$ mm, uniform moment) gives:

| Mesh | $\Delta x / h$ | $E_\text{bend} / E_{11}$, `hex8` | `hex8i` |
|---|---|---|---|
| $4 \times 2 \times 2$ | 6.25 | 2.265 | 1.002 |
| $8 \times 4 \times 2$ | 3.13 | 1.323 | 1.002 |
| $16 \times 4 \times 2$ | 1.56 | 1.087 | 1.002 |
| $16 \times 4 \times 8$ | 1.56 | 1.084 | 1.001 |
| $64 \times 4 \times 8$ | 0.39 | 1.010 | 1.001 |

The production mesh has $\Delta x / h = 0.38$ on the default 24-ply
laminate, so the bending stiffness error is only about 0.5 %. The
Gauss-point transverse shear stress is affected far more: in a
three-point bend of a UD beam ($50 \times 20 \times 2$ mm) at
$\Delta x / h = 1.56$, `hex8` reports about twice the beam-theory peak
$0.75\,|P| / (b h)$ at the Gauss points near mid-span, while its
element-mean shear is correct.

**Incompatible modes (`'hex8i'`).** Each displacement component is
enriched with the three bubble functions
$P_m = 1 - \xi_m^2$ ($\xi_m \in \{\xi, \eta, \zeta\}$), the Wilson-Taylor
element (equivalent to the enhanced-assumed-strain EAS-9 brick on
parallelepiped elements):

$$
\boldsymbol\varepsilon = \mathbf B \mathbf u_e + \mathbf G \boldsymbol\alpha,
\qquad
\frac{\partial P_m}{\partial \mathbf x} =
\frac{\det \mathbf J_0}{\det \mathbf J}\,
\mathbf J_0^{-1} \frac{\partial P_m}{\partial \boldsymbol\xi},
$$

with $\mathbf J_0$ the Jacobian at the element centre. Taylor's scaling
makes every mode carry zero mean strain over the element, so the element
passes the patch test on distorted meshes. The nine internal amplitudes
$\boldsymbol\alpha$ belong to one element and are condensed out exactly:

$$
\boldsymbol\alpha = \mathbf H \mathbf u_e,\quad
\mathbf H = -\mathbf K_{\alpha\alpha}^{-1} \mathbf K_{\alpha u},
\qquad
\mathbf K_e = \sum_g \mathbf B_\text{eff}^\mathsf T \mathbf C\,
\mathbf B_\text{eff} \det \mathbf J\, w
= \mathbf K_{uu} - \mathbf K_{u\alpha} \mathbf K_{\alpha\alpha}^{-1}
\mathbf K_{\alpha u},
$$

with $\mathbf B_\text{eff} = \mathbf B + \mathbf G \mathbf H$. The batched
assembly stores $\mathbf B_\text{eff}$ in place of $\mathbf B$, so strain
and stress recovery, failure evaluation and export are unchanged, and the
global $\mathbf K$ has the same size and sparsity. The element has exactly
the six rigid-body zero-energy modes.

**Why `'hex8i'` is the default.** It is what `ilss` and any
bending-dominated case need, as do meshes with $\Delta x / h$ not small and
any result that depends on the transverse shear stresses ($\tau_{13}$,
$\tau_{23}$), such as the ILSS failure index and first-ply-failure load
factor; in membrane loading it agrees with `'hex8'`. Changing the
production geometry (T800 QI, uniform $V_p$ of 3 % and 6 %, midplane
clustered and interface penny voids at 3 %) from `'hex8'` to `'hex8i'`:

| Quantity | $30 \times 10 \times 12$ | $30 \times 10 \times 24$ |
|---|---|---|
| compression, tension, shear knockdown | within $10^{-4}$ | within $10^{-4}$ |
| compression maximum failure index | $-13$ to $-14$ % | $-8$ to $-12$ % |

The compression maximum failure index sits at the constrained corners. On
the default ASTM D2344 specimen of the same cases ($24 \times 8 \times 24$,
element length $h/4$; see [Short-beam shear](#short-beam-shear-ilss)) the
ILSS knockdown moves by $-0.0001$ to $+0.0003$, the peak
$\lvert\tau_{13}\rvert$ drops by 32 to 35 % (the parasitic Gauss-point
shear of `'hex8'`), the domain first-ply-failure load factor falls by 6 to
7 % and the interior one rises by 1.4 to 1.6 %; the mid-plane shear at the
quarter span changes by 0.2 %. The elements are short there, so locking
costs little stiffness.
Assembly costs more, because the condensation runs once per assembly (cached with
$\mathbf K$): about $+0.1$ s at 3,600 elements and $+0.2$ s at 7,200. A
first solve on a new mesh assembles twice (the porous model and the
pristine reference), so it takes a few percent longer (0 to 7 % measured
on the production meshes); repeat solves and memory are unchanged. The stiffness and pristine-reference caches are
keyed on the formulation (each LU factorization belongs to one assembled
$\mathbf K$), and `FieldResults.formulation` and the JSON export
(`solver.formulation`) record it. Pass `formulation='hex8'` for the element
of the results from before the change; changes made since (the `interface`
renormalization, the diagonal-pivot LU) move those results too, so they
are not reproduced bit for bit.

## Boundary conditions

| Mode | Control | Constraints |
|---|---|---|
| `compression`, `tension` | displacement | $u_x = 0$ on $x_\text{min}$, $u_x = \varepsilon L_x$ on $x_\text{max}$, $u_y = 0$ on $y_\text{min}$, one corner fixed in $z$ |
| `shear` | displacement | $u_x = \tfrac{\gamma}{2} y$, $u_y = \tfrac{\gamma}{2} x$ on the four $x$ and $y$ faces; one corner fixed in $z$ |
| `ilss` | force | ASTM D2344 short beam on the {meth}`CompositeMesh.for_ilss <porosity_fe.CompositeMesh.for_ilss>` specimen: the `flexure_3pt` rollers $4h$ apart, `applied_load` as a uniform pressure over the loading-nose contact band at mid-span; see [Short-beam shear](#short-beam-shear-ilss) |
| `flexure_3pt` | force | roller supports: $u_z = 0$ on the bottom-face node lines at the two supports, plus $u_x$ at one node and $u_y$ at two (no horizontal reaction); `applied_load` as a consistent line load across the top face at mid-span; see [Flexure](#flexure) |
| `flexure_4pt` | force | the same rollers; half of `applied_load` on each of two top-face lines `load_span` apart, centred on mid-span |
| `thermal` | temperature change `delta_T` | statically determinate 3-2-1 supports on $z_\text{min}$ only, so the laminate is free; see {doc}`thermal` |
| `dcb` | force | double-cantilever beam on the {meth}`CompositeMesh.for_dcb <porosity_fe.CompositeMesh.for_dcb>` specimen: $\lvert P\rvert$ up on the top face and down on the bottom face at the hinge line, six statically determinate constraints at the far end; see {doc}`delamination` |
| `enf` | force | end-notched flexure on the {meth}`CompositeMesh.for_enf <porosity_fe.CompositeMesh.for_enf>` specimen: the `flexure_3pt` rollers at its supports, `applied_load` at mid-span, crack-face contact |
| `mmb` | force | mixed-mode bending on the {meth}`CompositeMesh.for_mmb <porosity_fe.CompositeMesh.for_mmb>` specimen: rollers under the lower arm's hinge and at the far end, the lever's hinge and saddle forces for the lever load `applied_load` |

Prescribed displacements are imposed exactly by eliminating the
constrained degrees of freedom. With $f$ the free and $c$ the constrained
set, and $\bar{\mathbf u}_c$ the prescribed values, the solver solves

$$
\mathbf K_{ff}\, \mathbf u_f = \mathbf F_f - \mathbf K_{fc}\, \bar{\mathbf u}_c,
\qquad \mathbf u_c = \bar{\mathbf u}_c ,
$$

so the boundary values hold to the last bit. The reported reactions are
$\mathbf R_c = \mathbf K_{cf} \mathbf u_f + \mathbf K_{cc} \bar{\mathbf u}_c - \mathbf F_c$
at the constrained degrees of freedom and zero elsewhere; a load applied at
a supported node goes into that support's reaction. $\mathbf K_{ff}$ keeps
the conditioning of the physical stiffness: on the production mesh its
diagonal ratio is about 31 (T800/epoxy QI, compression), where the penalty
method used before (a spring of $10^6 \max_i K_{ii}$ on each constrained
degree of freedom) gives $3.2 \times 10^7$ and left a boundary slack of
about $10^{-8}$ of the displacement.

The reduction is one affine map, $\mathbf u = \mathbf T \mathbf u_r + \mathbf g$,
with the reduced system $\mathbf T^\mathsf{T} \mathbf K \mathbf T\, \mathbf u_r
= \mathbf T^\mathsf{T} (\mathbf F - \mathbf K \mathbf g)$. For prescribed
values alone $\mathbf T$ selects the free degrees of freedom, which gives the
system above (computed by slicing, as before). The same map also takes
master-slave ties $u_s = u_m + c$, chained or ending on a prescribed degree of
freedom. A delaminated mesh ties the bonded part of each duplicated
interface, in every loading mode ({doc}`delamination`); without a
delamination no loading mode uses ties. The periodic unit cell that checks
the Mori-Tanaka void model does too ({doc}`micromechanics`).

$\mathbf K_{ff}$ is solved by sparse LU or by conjugate gradients; see
[Linear solvers and memory](#linear-solvers-and-memory).

```{note}
Before the ASTM D2344 rework, `ilss` was a three-point bend of whatever
coupon the mesh was, with both bottom end edges pinned in $x, y, z$: on
the 50 mm coupon a span of 11.4 thicknesses, mostly flexure, and a tied
arch (horizontal reaction about $4P$, deflection about half the simply
supported one). The closest model now is `'flexure_3pt'` on
`CompositeMesh.for_flexure(field, material, span=50.0, width=20.0,
overhang=0.0)`, on rollers instead of pinned edges.
```

## Linear solvers and memory

The default solve is a sparse LU factorization of $\mathbf K_{ff}$
(SuperLU, {func}`scipy.sparse.linalg.splu`). $\mathbf K_{ff}$ is symmetric
positive definite, so it is factorized with the symmetric `MMD_AT_PLUS_A`
fill-reducing ordering and diagonal pivots (`SymmetricMode`,
`diag_pivot_thresh = 0`), which is stable for an SPD matrix and keeps the
ordering's fill. A solver keeps the factorizations of the last two sets of
constrained degrees of freedom (about 320 MB each on the production mesh),
so load cases that share supports, or two that alternate, factorize once;
all are rebuilt when the mesh, material or porosity change. The
knockdown's pristine reference is solved before the porous model and
freed, so one factorization is alive at a time (two with crack-face
contact).

Jacobi-preconditioned conjugate gradients (`solver='cg'`) agree with the
direct solve to about $10^{-8}$ at the default `rtol = 1e-9` and need no
fill-in, which pays off above roughly 40,000 degrees of freedom; the
pristine reference is then solved by CG too, so nothing is factorized.
MINRES (`solver='minres'`) is deprecated and will be removed in 2.0; it
emits a `DeprecationWarning`. CG covers every case, and MINRES, a residual
minimizer, is less accurate at the same tolerance: on the production mesh
its displacements are $4 \times 10^{-7}$ to $2 \times 10^{-6}$ from the
direct solve in compression and shear (CG: $5 \times 10^{-9}$ to
$10^{-8}$). Until then it still works, warm-restarted until its true
residual meets `rtol`.

**Memory budget.** Before each factorization the solver estimates its
size, $12$ bytes per entry of about $8\, n_\text{dof}^{1.5}$ entries, and
adds what the solve already holds: 0.15 GB for the interpreter, 30 kB per
element of assembly arrays, and the factorizations it keeps, at their
actual size. When the sum exceeds `FESolver(max_memory_gb=...)` (default
80 % of physical memory, or of a Linux container's cgroup memory limit when
that is smaller; `math.inf` turns the check off), the kept
factorizations, which only save time, are freed first, least recently used
first, until the new one fits. When it would not fit even with none kept,
the solver raises a `ValueError` with the estimate, before SuperLU
allocates anything and without freeing them, instead of failing late with
a `MemoryError` or a swap storm.
{func}`~porosity_fe.refinement_study` plans its levels with the same
model. The whole estimate was 1.0 to 1.3 times the measured peak on the
production coupons. Its factor part is 0.97 to 1.04 times the actual
factor on the coupons and the ILSS specimen; the flexure and fracture
specimens fill less, and there it is 1.2 to 1.7 times the factor.

**Orderings.** Measured on the production systems (single thread,
factor entries and factorization time; the coupon and specimens are
AS4/3501-6 at 3 % clustered porosity, the fracture specimens those of
{doc}`delamination`):

| System | DOFs | `MMD_AT_PLUS_A`, diagonal pivots (default) | `MMD_AT_PLUS_A`, threshold 1 (before) | `COLAMD` | `MMD_ATA` | nested dissection |
|---|---|---|---|---|---|---|
| coupon $30 \times 10 \times 24$, compression | 24,249 | 32.3 M, 7.6 s | 32.3 M, 7.6 s | 53.4 M, 17.9 s | 42.7 M, 12.2 s | 37.8 M, 7.5 s |
| `flexure_3pt` specimen | 25,708 | 27.1 M, 5.4 s | 27.1 M, 5.2 s | 26.0 M, 6.6 s | 35.2 M, 8.1 s | 33.6 M, 5.4 s |
| `ilss` specimen | 16,854 | 18.0 M, 3.2 s | 18.0 M, 3.2 s | 19.6 M, 5.1 s | 21.4 M, 4.0 s | 18.8 M, 3.1 s |
| DCB, 12 layers | 28,440 | 26.7 M, 3.9 s | 31.6 M, 5.6 s | 22.1 M, 4.4 s | 32.6 M, 5.9 s | 24.4 M, 3.1 s |
| ENF, 12 layers | 10,903 | 5.75 M, 0.61 s | 6.04 M, 0.70 s | 5.78 M, 0.82 s | 7.71 M, 1.00 s | 7.15 M, 0.67 s |
| MMB, 12 layers | 10,889 | 6.35 M, 0.64 s | 6.61 M, 0.77 s | 6.49 M, 0.97 s | 8.50 M, 1.11 s | 7.64 M, 0.78 s |
| coupon $45 \times 15 \times 24$ | 53,249 | 99.9 M, 35.2 s | 99.9 M, 35.3 s | | | 98.3 M, 24.3 s |
| single-leg-bending beam, 32 layers, $n_y = 8$ | 71,745 | 123.1 M, 39.2 s | 125.4 M, 41.0 s | | | 146.9 M, 42.1 s |

With SuperLU's default pivot threshold of 1 the factorization took an
off-diagonal pivot wherever a diagonal was not the largest entry of its
column, which broke the ordering's fill: on the slender DCB arms 251 such
pivots, 31.6 M entries and 5.6 s instead of 26.7 M and 3.9 s (46 pivots on
the ENF, 8 on the flexure specimen, none on the coupon or the ILSS
specimen). `COLAMD` and
`MMD_ATA`, SuperLU's orderings for unsymmetric matrices, fill the coupon
1.65 and 1.3 times as much (`COLAMD` is 17 % below the default on the DCB). A geometric nested dissection of the node grid
(separators by median planes, factorized in that order) is close to
`MMD_AT_PLUS_A` and 30 % faster on the $45 \times 15 \times 24$ coupon,
but fills the $30 \times 10 \times 24$ coupon 17 % more and the 32-layer
single-leg-bending beam 19 % more; no ordering is better on every system,
so `MMD_AT_PLUS_A` stays. A Cholesky factorization (CHOLMOD) would hold
about half the entries, but its Python binding, scikit-sparse, ships only
as source that needs SuiteSparse built on every platform, so it is not an
option of the package.

## Stiffness knockdown

The FE `knockdown` compares the structural stiffness of the porous model
with a pristine reference solve of the same mesh, loading and supports,
with zero porosity, no void elements and, on a delaminated mesh, every
interface node pair bonded ({doc}`delamination`):

$$
KD_\text{FE} = \frac{\mathcal S_\text{porous}}{\mathcal S_\text{pristine}},
\qquad
\mathcal S =
\begin{cases}
\mathbf u^\mathsf T \mathbf K \mathbf u / \varepsilon^2 & \text{compression, tension, shear} \\
P^2 / \mathbf u^\mathsf T \mathbf K \mathbf u & \text{ILSS, flexure}.
\end{cases}
$$

For the displacement-controlled modes $\mathcal S$ is the effective
modulus times the volume, so $KD_\text{FE}$ is the ratio of $E_x$ (or
$G_{xy}$ for shear). For ILSS and flexure it is the ratio of beam
stiffnesses (inverse compliances). The pristine solve is cached by mesh
geometry (for flexure and ILSS also by the support and load lines), so a
porosity sweep on one mesh pays for it once. A ratio above 1 is not
clipped; a warning is logged. `effective_modulus` reports
$\mathbf u^\mathsf T \mathbf K \mathbf u / (\varepsilon^2 V)$ for the
displacement-controlled modes and the flexural modulus for the flexure
modes (below); for ILSS it is `None` (see
[Short-beam shear](#short-beam-shear-ilss)).

$KD_\text{FE}$ is a *stiffness* knockdown. Strength enters through the
failure criteria on {doc}`failure`.

## Flexure

`loading='flexure_3pt'` and `'flexure_4pt'` model the flexure tests of
ASTM D7264 (polymer-matrix composites; procedure A three-point,
procedure B four-point with the load span half the support span) and
ASTM D790 (three-point). Both are force controlled by `applied_load`.

**Geometry.** {meth}`CompositeMesh.for_flexure <porosity_fe.CompositeMesh.for_flexure>`
builds the specimen and records the support and load lines as
{attr}`~porosity_fe.CompositeMesh.flexure_geometry`
({class}`~porosity_fe.FlexureGeometry`). Its defaults follow D7264: a
support span $L$ of 32 laminate thicknesses (`span_to_thickness`; D7264
also allows 16, 20, 40 and 60, D790 uses 16 by default and 32 to 60 for
high-modulus composites), a 13 mm width, 10 % of the span overhanging each
support, and a four-point load span of $L/2$ (loads at the quarter
points). Every ply gets its own element layer ($n_z$ = ply count), and the
element length is at most $\min(h, 20 h / n_z)$, which keeps the aspect
ratio at or below 20 and $\Delta x / h \le 1$. $n_x$ is chosen so that the
supports, mid-span and the four-point load lines fall on node lines. For
the 24-ply T800 preset this gives a 140.5 mm span and $48 \times 4 \times 24$
elements (18,375 degrees of freedom). `nx=` sets the element count along
the length instead (even, so mid-span is a node line): the span keeps its
length and gets the most elements that leave each overhang at least 10 %
of it, two fewer when that puts the four-point load lines on node lines,
and the overhangs take the rest. Solving both procedures takes
about 3 to 4 s on a pristine mesh and 7 to 8 s on a porous one, which
adds the pristine reference solves (four cores); the two procedures share
the supports and so the factorization. On a mesh without
`flexure_geometry` the supports are the two bottom end edges. The web
app offers both procedures as FE-only loading modes on this specimen
(with $n_z$ from its mesh setting), and its mesh-convergence check refines
the specimen.

**Supports and loads.**
{meth}`BoundaryHandler.roller_supports <porosity_fe.BoundaryHandler.roller_supports>`
holds $u_z = 0$ along each support line of the bottom face. Three more
constraints remove the in-plane rigid-body motions: $u_x$ at the
mid-width node of the first support and $u_y$ at the mid-width nodes of
both. They are statically determinate in the plane, so the supports
exert no horizontal reaction (below $2 \times 10^{-9}$ N at
$P = 100$ N) and the beam shortens and contracts across its width
freely. {meth}`BoundaryHandler.line_load <porosity_fe.BoundaryHandler.line_load>`
applies each load across the top face with consistent nodal forces:
trapezoidal weights across the width (the edge nodes carry half an
interior share, where equal shares would give them more) and the linear
shape functions along $x$, so a load between two node lines is shared in
proportion to the distance. `load_width` spreads it as a uniform pressure
over a band instead of a line.

**Flexural modulus.** `effective_modulus` is the modulus $E_f$ that
Timoshenko beam theory needs to reproduce the mid-span deflection
$\delta$, with the transverse shear deflection taken out:

$$
\frac{\delta}{P} = \frac{a\,(3L^2 - 4a^2)}{48\,E_f I} + \frac{a}{2\,b\,K_s},
\qquad I = \frac{b h^3}{12},
$$

with $a$ the shear span ($L/2$ for three-point loading, $(L - L_\text{load})/2$
for four-point), $b$ the width and $h$ the thickness. Without the shear
term these are the D790 / D7264 formulas $E_f = L^3 m / (4 b h^3)$ and,
for $a = L/4$, $E_f = 0.17\,L^3 m / (b h^3)$, with $m = P / \delta$.
$\delta$ is the width-averaged mid-thickness deflection at mid-span minus
its mean over the two support lines, which removes the local indentation
at the supports. $K_s$ is the laminate transverse shear stiffness per unit
width. Equilibrium gives the transverse shear stresses of the
lamination-theory bending stresses of a narrow beam ($N = 0$,
$M_y = M_{xy} = 0$), per unit shear force $V$:

$$
\mathbf t(z) = \begin{pmatrix} \tau_{yz} \\ \tau_{xz} \end{pmatrix} \Big/ V
= -\int_{-h/2}^{z} \begin{pmatrix} s_{xy} \\ s_{x} \end{pmatrix} \mathrm dz',
\qquad
\mathbf s(z) = \bar{\mathbf Q}(z)\,(\boldsymbol\varepsilon^0 + z\,\boldsymbol\kappa),
$$

with $(\boldsymbol\varepsilon^0, \boldsymbol\kappa)$ the mid-plane strains
and curvatures per unit $M_x$ from the inverse $ABD$ matrix. Equating
their complementary energy to $V^2 / (2 K_s)$ gives

$$
\frac{1}{K_s} = \int_{-h/2}^{h/2} \mathbf t^\mathsf T\, \mathbf S(z)\, \mathbf t\, \mathrm dz,
$$

with $\mathbf S$ the inverse of each layer's transverse shear stiffness
block. The layer stiffnesses are those of the model: the element layers'
porosity-degraded, rotated $\mathbf C$, averaged over the span. For one
orthotropic material $K_s = \tfrac56 G_{13} h$. At 32:1 transverse shear is
1.6 % (QI) to 3.6 % (UD) of the T800 deflection, so the correction is small
and its uncertainty smaller still. The D7264 and D790 moduli omit it and
read lower by that fraction. The model compares with the
classical-lamination-theory modulus
$E_f = 12 / (h^3 d_{11})$, $d = D^{-1}$
({func}`~porosity_fe.compute_degraded_clt_flexural_modulus`). On the
default D7264 meshes of the 24-ply T800 preset (`'hex8i'`, uniform
spherical porosity):

| Laminate | $V_p$ | $E_f / E_f^\text{CLT}$, 3-point | 4-point | knockdown | $E_f / E_{f,0}$ | CLT $D_{11}^*$ ratio |
|---|---|---|---|---|---|---|
| UD | 0 | 1.0015 | 1.0010 | 1 | 1 | 1 |
| UD | 0.05 | 1.0015 | 1.0010 | 0.9959 | 0.9993 | 0.9993 |
| QI | 0 | 0.9888 | 0.9884 | 1 | 1 | 1 |
| QI | 0.05 | 0.9876 | 0.9872 | 0.9869 | 0.9882 | 0.9894 |
| $[0/90/0/90]_{s3}$ | 0 | 1.0012 | 1.0008 | 1 | 1 | 1 |

The knockdown is a compliance ratio, so it also carries the shear
deflection, which degrades faster with porosity than the bending stiffness
($K_s$ drops about 8.5 % at $V_p = 0.05$); it sits a little below the bending
stiffness ratio, which the modulus ratio $E_f / E_{f,0}$ follows.

The QI shortfall is the free edge, not the mesh or the shear correction.
Near the free edges of the $\pm 45°$ plies the in-plane stresses relax
and interlaminar stresses appear, over a band about one thickness wide,
so the deficit shrinks with the width-to-thickness ratio $b/h$: QI
3-point $E_f / E_f^\text{CLT}$ is 0.963 at $b = h$, 0.989 at the D7264
13 mm ($b \approx 3h$) and 0.996 at $b \approx 6h$, while the cross-ply
laminate stays at 1.001 at every width. Refining the mesh to
$102 \times 8 \times 24$ moves the QI value by 0.2 %.

**Checks.** The UD three-point mid-span deflection matches Timoshenko
beam theory ($E_{11}$, $G_{13}$, $\kappa = 5/6$) to 0.2 % at 32:1
and 0.7 % at 16:1 (one element layer per ply), where shear is 13 % of the deflection. In shorter
beams the FE deflection falls further below it (2.6 % at 8:1), because
the load and supports restrain the warping of the cross-sections, so the
shear-corrected modulus reads slightly high there (0.6 % for the
cross-ply at 16:1). Prefer 32:1 for moduli. In the four-point inner span
the section shear force is zero (below $10^{-9}$ of $P/2$) and the
bending stress is uniform along $x$ to 0.1 %. The element-level
$\tau_{xz}$ there is not zero in a QI laminate: free-edge interlaminar
shear reaches about a third of the shear-span beam value.

**Element formulation.** The plain `'hex8'` brick locks in bending
(see [Element formulations](#element-formulations)), so it reads the
flexural modulus high, increasingly so as the elements lengthen:

| $\Delta x / h$ (mesh) | UD `hex8i` | UD `hex8` | QI `hex8i` | QI `hex8` |
|---|---|---|---|---|
| 0.5 ($78 \times 6 \times 24$) | 1.0011 | 1.0099 | 0.9875 | 1.0087 |
| 0.8 ($48 \times 4 \times 24$, default) | 1.0015 | 1.0235 | 0.9888 | 1.0396 |
| 2.0 ($20 \times 2 \times 24$) | 1.0047 | 1.1387 | 0.9988 | 1.2885 |

(three-point $E_f / E_f^\text{CLT}$; the coarse QI row has only two
elements across the width, which under-resolves the free-edge band.)

**Peak stresses.** Line loads and line supports are singular, so the
stresses right under them grow with refinement. At 32:1 first-ply failure
is governed by the bending stress next to the load line, and the effect
is small: the three-point first-ply-failure load of the QI preset is
585, 582 and 580 N at element lengths of 3.5, 2.2 and 1.1 mm, and 588 to
581 N with the load spread over a 2 mm band (`load_width=2.0`). Shorter
spans concentrate more of the failure index under the load; use a band
there.

**Interior region.** The interior failure quantities of the flexure modes
leave out the contact zones and the side faces: an element is interior
when its centroid lies between the supports, at least `interior_margin`
(default $h/2$) from both side faces and, measured in the $x$-$z$ plane,
at least that far from each support line on the bottom face and from each
load band on the top face
({func}`porosity_fe.fe.flexure.interior_element_mask`). Only a half-disc
around each contact line goes, not the whole cross-section as in the
short-beam region: in three-point bending the bending stress peaks at
mid-span, so the tension face under the load must stay in. On the default
specimen of the 24-ply T800 QI laminate ($V_p = 0.03$) the interior
maximum failure index is 0.993 of the domain maximum in both procedures;
dropping whole cross-sections within $h/2$ of the load would leave 0.949
in three-point bending. The rest is the free-edge band of the QI
laminate (about one thickness wide, see above), where the bottom-ply
stress rises toward the side faces. The margin keeps the edge itself out;
refining across the width resolves more of the band's tail, so the
interior maximum creeps up by about half a percent per level: 0.1241,
0.1257, 0.1263 and 0.1269 at $P = 100$ N, three-point, on
$48 \times 4$, $72 \times 6$, $96 \times 8$ and $120 \times 10$ (all
$\times 24$), and 0.0616, 0.0621, 0.0623 and 0.0625 four-point. A side
margin of $h$ instead of $h/2$ does not converge faster (the value jumps
whenever a column of elements crosses the margin), so the flexure default
matches the short-beam one.

## Short-beam shear (ILSS)

`loading='ilss'` is the short-beam-strength test of ASTM D2344/D2344M,
force controlled by `applied_load`. Its outputs are the stiffness
knockdown, the failure quantities and, from
{func}`~porosity_fe.short_beam_shear`, the D2344 apparent interlaminar
shear next to the FE stresses.

**Specimen.** {meth}`CompositeMesh.for_ilss <porosity_fe.CompositeMesh.for_ilss>`
builds it with the D2344 proportions in laminate thicknesses $h$: support
span $4h$, length $6h$, width $2h$ (`span_to_thickness`,
`length_to_thickness`, `width_to_thickness`; ISO 14130 uses 5, 10 and 5).
It is built on `for_flexure`, so the supports and mid-span are node lines,
and it records them as {attr}`~porosity_fe.CompositeMesh.ilss_geometry`.
Every ply gets its own element layer and the in-plane element length is
$h/4$ by default: $24 \times 8 \times n_\text{plies}$ elements, for the
24-ply T800 preset a $26.4 \times 8.8 \times 4.39$ mm specimen on a 17.6 mm
span (16,875 degrees of freedom; a first solve with the pristine reference
takes about 8.5 s, a repeat 0.6 s, against 17 s and 0.9 s for the former
bend of the $30 \times 10 \times 24$ coupon).

**No size effect.** Two geometrically similar beams give the same strength here, because the
first failure depends on the stress alone. In tests thicker beams are weaker: Hao et al.
(2025)[^hao] took unidirectional S-glass/epoxy from 6 to 20 mm at a constant span to thickness of 4 and
the shear strength fell from 77.5 to 65.3 MPa (16 %), as a weakest-link law with a Weibull
modulus of 21 describes. Do not carry a strength from one thickness to another, and compare
porous and sound coupons of the same thickness. The paper gives one bound for the voids of all its
laminates (below 2 %) and no value for each, so it is not in the validation database.

[^hao]: Hao, Z., Wang, X., Ke, H., Wei, G., Kardomateas, G., Liu, L. (2025). Experimental and numerical investigation on the size effect of interlaminar shear strength for thick composites. Composite Structures 353, 118710, doi:10.1016/j.compstruct.2024.118710.

**Supports and loading nose.** The supports (3 mm cylinders in D2344) are
the rollers of `flexure_3pt` ([Flexure](#flexure)): no horizontal reaction
(below $10^{-11}$ N at $P = 10$ N). The loading nose (a 6 mm cylinder) is a
uniform pressure over a band across the top face at mid-span, with
consistent nodal forces. A line load would be singular, with a
logarithmically divergent compliance, so refinement would not converge.
The default band is the Hertz contact width of the nose at the pristine
short-beam strength, the load per unit width
$q = P/b = \tfrac43 \tau_\text{ilss} h$ that D2344 relates to the
strength:

$$
w = 2a = 2\sqrt{\frac{4 q R}{\pi E^*}},
\qquad E^* = \frac{E_{33}}{1 - \nu_{23}^2},
$$

with $R$ the nose radius (`nose_radius`, 3 mm) and a rigid nose. That is
0.77 mm ($0.18h$) for the T800 preset and 0.42 to 0.70 mm for the other
presets. It is an estimate (the laminate is stiffer in plane than
$E_{33}$, which narrows the contact; damage under the nose near failure
widens it); `load_width` sets it explicitly. On the default mesh the band
is narrower than an element, so it loads the nearest node lines. Its width
matters little: $w = 0$, 0.77 and 2.2 mm give knockdowns of 0.9295, 0.9314
and 0.9339 at uniform $V_p = 0.06$.

**Beam theory is approximate at four thicknesses.** D2344 reports the
short-beam strength $F_\text{sbs} = 0.75\,P_\text{max}/(b h)$, the peak of
the parabolic beam-theory shear profile for the shear force $P/2$. The FE
section shear force is $P/2$ (to $10^{-5}$), but the profile has not settled
into the parabola: the width-averaged mid-plane $\tau_{xz}$ half-way
between a support and the nose is below the formula, and approaches it as
the span grows (pristine 24-ply T800, `short_beam_shear(...).midplane_shear`
over `apparent_shear`):

| span / $h$ | UD | QI |
|---|---|---|
| 4 (D2344) | 0.908 | 0.915 |
| 8 | 0.980 | 0.961 |
| 16 | 0.997 | 0.968 |

The QI limit is its lamination-theory profile; the measurement reads the
element means next to the mid-plane, $1 - \tfrac43 (\Delta z/h)^2 = 0.998$
of an exact parabola here. At 4:1 the value is mesh-converged: element
lengths $h/4$, $h/6$ and $h/8$ give 0.908, 0.909 and 0.910 for UD. Porosity
moves it a little (0.908 at uniform $V_p = 0.06$, 0.898 for midplane
clustering, QI). Next to the nose and the supports the contact stresses
dominate.

**Interior region.** The line supports and the nose concentrate stress, so
the domain maximum failure index and first-ply-failure load factor sit in
the contact zones and depend on the mesh. For `ilss` the interior
quantities use the two shear spans instead of the lateral margin of the
axial modes: elements at least `interior_margin` (default $h/2$) from both
support lines, from the edges of the loading band and from the side faces,
with the overhangs left out
({func}`porosity_fe.fe.short_beam.interior_element_mask`). On the QI
preset the interior first ply to fail is a 90° ply near the bottom face
under transverse tension, at the edge of the region nearest the nose, where
the bending moment peaks; the interior load factor moves by a few percent
with the mesh (373, 403 and 389 at uniform $V_p = 0.03$ for element
lengths $h/4$, $h/6$ and $h/8$; see also "Mesh convergence") because the
region's edge falls on different element centroids. With Hashin,
delamination governs on the default mesh.

**Outputs.** {func}`~porosity_fe.short_beam_shear` returns a
{class}`~porosity_fe.ShortBeamShear`: the D2344 formula at the applied load
(`apparent_shear`), the FE mid-plane shear at the quarter-span points
(`midplane_shear`) and its interior Gauss-point peak, the first-ply-failure
loads (domain and interior) and the short-beam strengths D2344 would report
at them ($0.75 \times$ load $/ (b h)$). `effective_modulus` is `None`: at
this span about half the deflection is shear and the contact indentation
is not negligible, so a flexural modulus would mostly measure the shear
correction (use `flexure_3pt` on a `for_flexure` specimen).

**Other meshes raise.** `'ilss'` on a mesh without `ilss_geometry` (the
production coupon, a `for_flexure` specimen) raises a `ValueError` that
says how to build the specimen, before anything is assembled. Snapping the
supports to node lines of the coupon would give a different test: on the
$30 \times 10$ production coupon the nearest node lines make the span
$4.17h$ and the knockdown at uniform $V_p = 0.06$ 0.9359 instead of 0.9314
(6 % of the stiffness loss), and the snapped span would change with the
mesh. To run the test on another mesh, set `mesh.ilss_geometry` to a
{class}`~porosity_fe.FlexureGeometry` with the supports on node lines. The
app, the examples and {func}`~porosity_fe.refinement_study` build the
specimen themselves.

**Result change.** T800 QI, the four production cases, from the former
pinned bend of the $30 \times 10 \times 24$ coupon to the D2344 specimen:

| Case | knockdown | first-ply-failure load factor (interior), $P = 10$ N | apparent $F_\text{sbs}$ at interior first-ply failure (MPa) |
|---|---|---|---|
| uniform $V_p = 0.03$ | 0.9812 → 0.9654 | 174 (383) → 248 (373) | 32.7 → 72.6 |
| uniform $V_p = 0.06$ | 0.9625 → 0.9314 | 169 (376) → 243 (370) | 32.1 → 72.0 |
| midplane clustered 0.03 | 0.9829 → 0.9666 | 178 (386) → 252 (371) | 32.9 → 72.2 |
| interface penny 0.03 | 0.9573 → 0.9202 | 173 (374) → 249 (378) | 31.9 → 73.5 |

The interface row predates the renormalization of the `interface` profile
to its requested volume average (delamination plan 0.4), which lowered the
porosity the FE sees in that case: on the D2344 specimen today it gives a
knockdown of 0.9307, a first-ply-failure load factor of 249 (378), and an
apparent $F_\text{sbs}$ of 73.4 MPa.

The short beam is shear dominated, and porosity degrades the transverse
shear stiffness faster than the fibre-dominated bending stiffness, so the
knockdown drops by 0.016 to 0.037. The old bend failed first at its pinned
edges and load line, far below the shear the specimen carries now; the
peak $\lvert\tau_{13}\rvert$ goes from about $5.9$ to $1.5$ times
$0.75 P / (b h)$.

## Open-hole coupons

{meth}`CompositeMesh.for_open_hole <porosity_fe.CompositeMesh.for_open_hole>`
meshes the open-hole tension and compression coupons (ASTM D5766, D6484: 36 mm
wide with a 6 mm hole) around the hole, and returns an
{class}`~porosity_fe.OpenHoleMesh`:

- a ring of elements maps the circle to a square of the coupon's width. Each
  of the $4 n_c$ angular divisions runs on a straight line from the hole to
  the point at the same fraction of the square's side;
- the rings widen outward geometrically, the first a quarter as wide as the
  elements are long around the hole, since the peak at the edge is steep;
- rectangular end blocks share the square's sides, their columns lengthening
  by 1.25 away from the hole up to 18 element-layer thicknesses;
- the in-plane mesh is extruded through the plies like the coupon's.

Every per-node and per-element array is the coupon's, so porosity sampling,
ply angles, discrete voids, the
`'compression'` and `'tension'` loads (the end faces are planar) and the
failure metrics run unchanged; a random porosity map of the coupon's size lines
up with it. The default model is $3W$ long between the grips. Delaminations,
the interface traction recovery and the grid plots need the rectangular grid
and refuse it. `band_width=` replaces the columns next to the net section, which
fan out from the hole, by two of constant width; the strength of the coupon
({doc}`failure`, "Strength of a coupon with a hole") needs that.

{func}`~porosity_fe.open_hole_analysis` reads a solve. The far-field stress
$\sigma_\infty$ is the end reaction over the gross section $W h$. The
laminate-average axial stress along the net section, $\bar\sigma_{xx}(d)$ at
distance $d$ from the hole edge, comes from the recovered stresses, averaged
over each element layer and then through the thickness, on the two
ligaments. It gives:

- the stress concentration $K_T = \bar\sigma_{xx}(0)/\sigma_\infty$ (gross)
  and its net-section value $K_T (1 - D/W)$;
- the reference: Lekhnitskii's orthotropic infinite-plate value from the
  pristine laminate's in-plane constants (lamination theory),
  $K_T^\infty = 1 + \sqrt{2(\sqrt{E_x/E_y} - \nu_{xy}) + E_x/G_{xy}}$, with
  Tan's finite-width correction
  ({func}`~porosity_fe.orthotropic_stress_concentration`). For an in-plane
  isotropic laminate it is Heywood's $(2 + (1-\lambda)^3)/(1-\lambda)$,
  $\lambda = D/W$: 3.094 at $W/D = 6$;
- the notched-to-unnotched strength ratios of Whitney and Nuismer (1974),
  by the point-stress criterion $1/(\bar\sigma_{xx}(d_0)/\sigma_\infty)$ and
  the average-stress criterion $a_0 / \int_0^{a_0} \bar\sigma_{xx}/\sigma_\infty\,dd$.
  The characteristic distances $d_0$ and $a_0$ are the material's, fitted to
  notched tests (about 1 mm and 4 mm in their data); none ships.
  `notched_strength(unnotched, d0=...)` multiplies by the unnotched laminate
  strength you give.

Porosity enters through the degraded stiffness of every element. A void-rich
ring at the hole is softer and sheds load, so the peak stress drops, but its
strength is degraded too and it fails first: 6 % voids within 5 mm of the
hole's centre lower $K_T$ and the first-ply failure load against the same
average spread evenly (`tests/test_open_hole.py`). With
{func}`~porosity_fe.fe_porosity_uncertainty` (`open_hole=`) the random voids
at the edge spread the failure load further than on the plain coupon: nearly
twice the CoV on an 8-ply QI coupon (0.61 % against 0.35 % with the defaults
before 1.3.0), while $K_T$
barely moves.

**Verification.** The isotropic plate gives 3.045 against Heywood's 3.094
(−1.6 %) on the default mesh, and the 8-ply QI laminate gives 3.067 (−0.9 %).
An orthotropic peak is steeper and converges from below. The 4-ply cross-ply
($K_T^\text{ref}$ = 5.49) gives 5.07, 5.25 and 5.488 on 12 × 16, 16 × 20 and
32 × 24 ($n_c \times n_r$) meshes, and a UD laminate (7.39) 6.4 on the
default mesh. The stress a millimetre from the edge, which the notch
criteria read, has converged on every mesh: the point-stress factor at 1 mm
varies by under 1 %. Refine $n_c$ and $n_r$ for an orthotropic $K_T$.

**Cost.** One sparse factorization of the extruded mesh: about 6 s for an
8-ply laminate and a minute (2 GB) for 24 plies on the default mesh, against
a few seconds for the plain production coupon. The outer ring's corners and
the end blocks of thin plies are longer than 20 element-layer thicknesses,
which the mesh-quality check reports; the incompatible-mode bricks are not
sensitive to it.

## Hybrid laminates

A {class}`~porosity_fe.PlyStack` lists the material and the thickness of every
ply, bottom to top: carbon with glass face plies, thin plies inside thick ones,
or one material in plies of several thicknesses. It replaces the single
{class}`~porosity_fe.MaterialProperties` (one material, one `t_ply`, `n_plies`
plies) where the FE path takes a material:

```python
stack = PlyStack([glass, carbon, carbon, carbon, carbon, glass],
                 thicknesses=[0.2, 0.125, 0.125, 0.125, 0.125, 0.2])
pf = PorosityField(stack, 0.02)
mesh = CompositeMesh(pf, stack, nx=30, ny=10, nz=6, ply_angles=[0, 45, -45, -45, 45, 0])
result = FESolver(mesh, stack, pf).solve('tension')
```

{func}`~porosity_fe.parse_ply_stack` reads the same stack from text,
`"glass_epoxy@0.2, T700_epoxy*4@0.125, glass_epoxy@0.2"`, as the command line's
`--plies` and the app's "Hybrid laminate (FE)" panel do. The angles stay
`ply_angles=`, tiled to the plies.

**Mesh.** The node layers follow the plies: node layer $k$ sits at
$k\,n/n_z$ in ply units (as for one material) and is mapped linearly through
each ply's thickness, so with $n_z$ a multiple of the ply count $n$ every
interface is a node layer and each ply is cut into $n_z/n$ element layers of
its own thickness. An element layer that would span plies of two materials is
refused. `elem_material_ids` gives each element's material.

**What each element takes.** Its own ply's stiffness and porosity
micromechanics (the Mori-Tanaka degradation of its constituents), its
strengths (every failure criterion and the first-ply failure load factor),
and its CTEs for a thermal load; a thermal solve needs the CTEs of every
material. The porosity field is the laminate's: `Vp` is the average over the
whole thickness, and the `'interface'` profile puts a Gaussian at each
interface of the stack with $\sigma = 0.35$ times the thinner of its two
plies.

**Interfaces between two materials.** The interface traction is continuous,
so it is checked against both plies: at a crack-front node the VCCT critical
load factor is evaluated with each side's toughness and the side that reaches
it first governs (its $G_c$ and $\lambda_c$ are reported), and the
stress-based onset criteria take the higher index of the two sides' strengths.
An interface between plies of one material is that material's. A toughness
measured on the mixed interface itself can be lower than either side's: set
it on both materials to use it.

**Elsewhere.** {func}`~porosity_fe.compute_degraded_clt_moduli`,
{func}`~porosity_fe.compute_clt_effective_modulus`,
{func}`~porosity_fe.compute_degraded_clt_flexural_modulus` and
{func}`~porosity_fe.obrien_edge_delamination` take a stack (lamination theory
with every ply's stiffness and thickness), as do the open-hole reference,
{func}`~porosity_fe.refinement_study` and
{func}`~porosity_fe.fe_porosity_uncertainty` (its porosity scatters, not its
materials). The empirical solver takes a stack of one material, weighting
its plies by thickness in the layup scaling, and refuses a hybrid: its laws
knock down one material's strength, calibrated on single-material laminates,
and a hybrid laminate has no such strength. The mode ratio of an MMB lever
is beam theory of one material: a stack gives `lever_length`.
{func}`~porosity_fe.material_cards` writes one material's plies and refuses a
stack: write the cards of each of its materials. The JSON export
of a solve on a stack has a `ply_stack` block, and the VTU a `material_id`
cell field.

**Verification** (`tests/test_hybrid_laminate.py`). A stack of identical plies
gives the single material's results to round-off (mechanical, thermal,
failure and fracture). The FE modulus of a unidirectional carbon/glass
hybrid equals lamination theory to $10^{-6}$, porous or not, and a cross-ply
of thick and thin plies to $2 \times 10^{-4}$; a hybrid quasi-isotropic
laminate is 0.7 % below it on a 20 mm wide coupon, the free-edge effect,
which halves each time the width doubles (0.4 % for one material). The fibre
stress splits between carbon and glass plies in the ratio of their $E_{11}$
(iso-strain), the cure residual stress of a glass/carbon/carbon/glass
laminate matches lamination theory to 0.1 % along the fibres, and at a
crack between plies of two toughnesses the critical load factor is the weaker
material's.

## Linear buckling

{meth}`FESolver.buckling <porosity_fe.FESolver.buckling>` (also
{func}`~porosity_fe.linear_buckling`) is an eigenvalue buckling analysis of
the `compression` or `shear` coupon. The prebuckling state is the linear
solve of the load case; its Gauss-point stress $\boldsymbol\sigma$ gives the
geometric (initial-stress) stiffness

$$
K_{G,\,(3a+i)(3b+j)} = \delta_{ij} \sum_g
\frac{\partial N_a}{\partial x_k}\,\sigma_{kl}\,\frac{\partial N_b}{\partial x_l}\,
\det J\, w_g ,
$$

assembled from the trilinear shape functions for both element formulations.
The load factors $\lambda$ are the eigenvalues of
$(\mathbf K + \lambda \mathbf K_G)\,\boldsymbol\phi = 0$ on the free degrees of
freedom of the same supports (and the bonded ties of a delaminated mesh),
solved as $-\mathbf K_G \boldsymbol\phi = \mu \mathbf K \boldsymbol\phi$ with
$\lambda = 1/\mu$ for the largest $\mu$, on the cached factorization of the
prebuckling solve. The applied strain times the first factor is the
critical strain; times the effective modulus, the critical stress.

The compression supports hold each end face straight ($u_x$ uniform over
it) and pin one corner in $z$, so the coupon is a column clamped against
rotation at both ends with the far end free to sway:
$P_\text{cr} = \pi^2 EI / L^2$. A 1 mm UD AS4/3501-6 strip on the 50 mm
coupon (40 x 4 x 8 elements) buckles within 0.4 % of that load with
Timoshenko's shear correction, and the mode shape correlates with
$1 - \cos(\pi x / L)$ to better than 0.999; the critical strain converges
from above with `nx`.

Porosity lowers the buckling load through the degraded stiffness of each
element, so the FE path sees where the voids are. On an 8-ply cross-ply
strip with 4 % voids the critical load keeps 91.8 % of the void-free value
with the voids clustered at the surfaces, 95.6 % with uniform voids and
98.5 % with them at the mid-plane: the bending stiffness loses most where the
voids are near the surfaces. The two strips have the same thickness. A part
that is thicker *because* of its voids does not buckle earlier than it would
have without them.

With an explicit {class}`~porosity_fe.Delamination` a thin sublaminate can
buckle first. Two 0.125 mm plies over a 20 mm through-width delamination of
a 16-ply UD strip buckle at a critical strain of $4.9 \times 10^{-4}$, 4 %
below the clamped-plate estimate $\pi^2 t^2 / (3 a^2)$ (the base laminate
is not rigid), against $1.28 \times 10^{-3}$ for the intact strip. The
eigenproblem has no crack-face contact, so a mode whose faces would close
is not physical: {attr}`BucklingResult.interpenetration
<porosity_fe.BucklingResult.interpenetration>` gives, per mode, how far the
delaminated faces still close when the mode is oriented to open them most
(0 for the sublaminate mode above, 0.81 for the next one, which would push
the sublaminate into the base laminate).

The analysis is linear: no imperfection, no post-buckling path, no
thermal residual stress (`delta_T` is refused), and no growth of the
delamination it buckles. `porosity-analyze --buckling` and the app's
Results tab (Linear buckling) run it against the void-free laminate.

## Combined in-plane loading and failure envelopes

`solve` loads the coupon one way at a time.
{meth}`FESolver.in_plane <porosity_fe.FESolver.in_plane>` (also
{func}`~porosity_fe.in_plane_response`) strains it in its plane by any
combination. The nodes of all four lateral faces follow the affine
displacement of a laminate strain $(\varepsilon_x, \varepsilon_y,
\gamma_{xy})$ through the thickness,

$$
u = \varepsilon_x x + \tfrac12 \gamma_{xy}\, y, \qquad
v = \tfrac12 \gamma_{xy}\, x + \varepsilon_y y,
$$

with $w$ and the top and bottom faces free
({meth}`BoundaryHandler.in_plane_bcs
<porosity_fe.BoundaryHandler.in_plane_bcs>`). Pure shear is the `shear` load
case, with the same prescribed degrees of freedom.

The problem is linear and the three strain components prescribe the same
degrees of freedom, so three solves on one factorization give every
combination by superposition. The {class}`~porosity_fe.InPlaneResponse`
they return holds:

- **The in-plane stiffness** $\mathbf A$ of the model in N/mm,
  $(N_x, N_y, N_{xy}) = \mathbf A\,(\varepsilon_x, \varepsilon_y,
  \gamma_{xy})$, from the strain energy of the unit solutions,
  $A_{ij} = \mathbf u_i^\mathsf{T} \mathbf K\, \mathbf u_j / (L_x L_y)$;
  the same for the laminate without porosity; the engineering constants
  $E_x$, $E_y$, $G_{xy}$, $\nu_{xy}$ of both; and the strain of any
  stress resultants.
- **One combination** (`results(strain=...)` or `results(resultants=...)`):
  a {class}`~porosity_fe.FieldResults` like a solve's, with the
  displacement, stresses, failure index and first-ply-failure load factor.
  Uniaxial stress along $x$ is `resultants=(Nx, 0, 0)`.
- **The first-ply-failure envelope** over a plane of resultants
  (`failure_envelope(('Nx', 'Ny'))`, also `('Nx', 'Nxy')` and
  `('Ny', 'Nxy')`, with the third resultant held at a fixed value):
  along each direction the two resultants grow in proportion until the
  criterion is first met, for the model and for the pristine laminate.
  The {class}`~porosity_fe.FailureEnvelope` gives the outline, the
  retention (porous over pristine) along each direction, the ply and the
  mode that fail first, and the four uniaxial points.

```python
response = solver.in_plane()
response.engineering_constants()            # Ex, Ey, Gxy (MPa), nu_xy
biaxial = response.results(resultants=(200.0, 100.0, 0.0))     # N/mm
envelope = response.failure_envelope(('Nx', 'Ny'))
envelope.axes['-Nx']                        # load, pristine_load, retention
FEVisualizer.plot_failure_envelope(envelope, 'envelope.png')
```

**What the model is.** A piece of laminate under a uniform in-plane
strain, held flat at its edges. When the porosity does not vary in the
plane the solution is the uniform strain itself: every ply carries its
reduced stiffness times the laminate strain, with no through-thickness
stress, and $\mathbf A$ is the lamination-theory matrix of the plies'
degraded stiffnesses (checked to $10^{-10}$ for five layups, a laminate
that is not symmetric and a hybrid stack). The FE path then adds only its
3-D failure criteria. It adds something when the porosity varies in the
plane (a {class}`~porosity_fe.PorosityMap`, a random field, discrete voids)
or with a hole ({meth}`CompositeMesh.for_open_hole
<porosity_fe.CompositeMesh.for_open_hole>`). The directions of an envelope
are the four uniaxial ones and the rest spaced evenly along the pristine
outline, so a long thin envelope (a unidirectional ply's) has points along
its whole length.

On the production mesh of the 8-ply quasi-isotropic T800/epoxy coupon at
3 % voids (Tsai-Wu, interior elements), the first-ply-failure load over
the pristine laminate's is:

| Void field, strength rule | $+N_x$ | $-N_x$ | $+N_{xy}$ |
|---|---|---|---|
| Uniform, `strength_degradation='stiffness'` | 1.024 | 0.990 | 1.008 |
| Uniform | 0.865 | 0.805 | 0.835 |
| Clustered at the midplane | 0.764 | 0.948 | 0.788 |

The first row is the stiffness heuristic, the default before 1.3.0
({doc}`failure`): the matrix softens more than its strengths fall, so
under a given load the transverse plies carry less and the first ply
fails a little *later* than in the pristine laminate. The other two use the
default, calibrated rule. The last row is the distribution at work: the
clustered voids sit in the 90° plies at the midplane, whose transverse
cracking is the first failure in tension along $x$.

**With a residual stress.** `solver.in_plane(delta_T=-125.0)`, or
`failure_envelope(..., delta_T=...)`, puts the residual stress of that
temperature change ({doc}`thermal`) under every state. It is the residual
stress of the same piece of laminate, held flat and free of resultants. One more
solve on the same factorization, with the lateral faces held, gives the thermal
load $\mathbf F$ of a unit change; the laminate strain that takes the
resultants away is its thermal expansion,

$$
\bar{\boldsymbol\alpha} = \mathbf A^{-1}\,
\mathbf u_i^\mathsf{T} \mathbf F / (L_x L_y)
$$

(`response.thermal_expansion()`). Where porosity does not vary in the plane
both are lamination theory's, to $10^{-9}$. The load acts on top of the
residual stress, which stays; strains are measured from the cooled laminate.
`residual_failure_index` is the failure index of the residual stress alone: at
1 the laminate cracks unloaded and the envelope is a point, with a warning.

**Voids cost more under a residual stress.** They lower the strength across the
fibres but hardly the residual stress, so they take the same amount from a
smaller margin. AS4/3501-6 $[0/45/-45/90]_s$ in tension at 3 % uniform voids,
maximum stress, $\Delta T = -125$ K:

| | No voids, N/mm | 3 % voids, N/mm | Retention |
|---|---|---|---|
| Load alone | 338 | 297 | 0.878 |
| With the residual stress | 153 | 118 | 0.771 |

The residual stress across the fibres is 31 MPa without voids and 28 MPa with
them, against strengths of 57 and 47 MPa.

**Limits.**

- The envelope is of first-ply failure, the load at which the criterion
  is first met at one point. A multidirectional laminate carries more
  after its first ply cracks, so the outline is not its strength.
  `FESolver.ultimate_envelope` follows the failures to the ultimate load
  ({doc}`failure`, "Progressive failure").
- The edges are gripped, so there is no free edge, no free-edge
  interlaminar stress and no curvature of a laminate that is not symmetric.
- No delamination (a mesh with one is refused), and no residual stress unless
  you give a `delta_T`.
- The limits of the calibrated strength rule apply
  ({doc}`failure`, "Calibrated strengths"), the dependence on where the
  voids are above all.

The JSON export is `save_failure_envelope_to_json` (format
`porosity-fe.failure-envelope`), the CLI `porosity-analyze --envelope
Nx-Ny`, and the app's Results tab has the panel "First-ply-failure
envelope (FE)".

## Stress recovery and export

{class}`~porosity_fe.FieldResults` stores stress and strain at the eight
Gauss points of every element. The Gauss points lie at
$\pm 1/\sqrt{3}$ of the element half-width, so they under-read a field
that peaks on a surface, and the element mean under-reads it further. In
pure bending of a UD beam with one element through each half of the
thickness, the element mean of the surface $\sigma_{xx}$ is 0.50 of
$E_{11}\kappa h/2$ and the largest Gauss-point value is 0.80.

{func}`~porosity_fe.extrapolate_to_nodes` (also
{meth}`FieldResults.nodal_stress <porosity_fe.FieldResults.nodal_stress>`
and {meth}`~porosity_fe.FieldResults.nodal_strain`) recovers nodal values
in two steps:

1. **Extrapolation.** The eight Gauss-point values $\mathbf v_g$ of an
   element are treated as samples of a trilinear field. The corner values
   follow from $\mathbf v_n = \mathbf N_g^{-1}\mathbf v_g$, where
   $(\mathbf N_g)_{ij} = N_j(\boldsymbol\xi_i)$ holds the shape functions
   at the Gauss points. The matrix acts in natural coordinates, so it is
   the same for every element, and it recovers any field linear in $x$,
   $y$ and $z$ exactly.
2. **Averaging.** Laminate stresses jump at ply interfaces, so the corner
   values of neighbouring elements are averaged only within the same ply
   (`average='ply'`, the default); void elements form their own groups.
   The per-element corner values keep the jump. A field stored once per
   node takes, at an interface, the average over the ply above, which is
   the convention `CompositeMesh.ply_ids` uses. `average='all'` averages
   over every element at the node and smears the jump. It is only right
   for a field that is continuous across elements.

| UD pure bending, 16 x 4 x $n_z$ | element mean | Gauss-point max | recovered nodal |
|---|---|---|---|
| $n_z = 2$ | 0.504 | 0.80 | 1.023 |
| $n_z = 4$ | 0.756 | 0.91 | 1.018 |
| $n_z = 8$ | 0.883 | 0.96 | 1.016 |

The values are the largest surface $\sigma_{xx}$ over the mid-span
region, as a ratio to the beam-theory value, for a 50 x 20 x 2 mm beam.
The excess over 1 is not discretization error but the beam's width: the
beam is ten times wider than thick, so it bends partly as a plate and its
free edges read highest. Across the width the recovered value ranges
from 1.001 to 1.016 at $n_z = 8$, and a beam as wide as it is thick gives
1.002–1.003. Peaks at
supports, load points and constrained corners are singular. Recovered
values there grow with refinement just as the Gauss-point values do.

To evaluate a failure criterion at the nodes, apply it to the unaveraged
corner stresses (`average='none'`) in the ply frame (`frame='local'`).
Do not extrapolate the failure index itself: the criteria are nonlinear
in stress.

{meth}`FieldResults.to_vtu <porosity_fe.FieldResults.to_vtu>` writes the
mesh, the {meth}`~porosity_fe.FieldResults.to_vtk` cell fields and the
recovered nodal stress and strain (point arrays `sigma_xx_nodal` …
`gamma_xy_nodal`, `von_mises_nodal`) as binary VTK XML. The data are
stored as `Float64` by default (`Float32` optional), as an appended raw
block or as inline base64. With `exploded=True` each cell gets its own
eight points, so ParaView shows the interface jumps without
interpolating across them. {func}`~porosity_fe.write_pvd` groups several
files into a series. The legacy ASCII {meth}`~porosity_fe.FieldResults.to_vtk`
is unchanged.

## Mesh convergence

{func}`~porosity_fe.refinement_study` solves one load case on a sequence of
refined meshes and reports which results have converged:

```python
from porosity_fe import MATERIALS, refinement_study

study = refinement_study(MATERIALS["T800_epoxy"], 0.03, "compression",
                         porosity_config={"distribution": "clustered"})
print(study.summary())          # tables and notes; study.to_dict() for JSON
```

The web app's Results tab runs the same study on the analysis mesh
("Mesh convergence check": two or three in-plane levels, $n_z$ fixed).

**What is refined.** By default the levels are $30 \times 10 \times
n_\text{plies}$ refined in plane by the factors 1, 1.5 and 2, with $n_z$
held at one element layer per ply. Three reasons:

- An $n_z$ that does not resolve the plies analyzes a different laminate
  (see the warning under "Mesh and elements"), so a study that crosses
  such values measures ply aliasing, not discretization error. The study
  refuses those levels unless `allow_unresolved_layup=True`.
- The element's bending error is set by $\Delta x / h$, not by $n_z$
  ("Element formulations"), and one `'hex8i'` element per ply is already
  fine through the thickness: on the production geometry below, doubling
  $n_z$ to 48 at $30 \times 10$ moves the compression knockdown by
  $4 \times 10^{-5}$ and the interior failure index by 0.3 %.
- Cost. The sparse LU fill grows as about $8\, n_\text{dof}^{1.5}$, so
  every refined axis is expensive.

`refine='all'` also scales $n_z$, rounded to whole multiples of the ply
count, and `resolutions=` takes explicit levels. For `ilss` every level
is an ASTM D2344 specimen (`CompositeMesh.for_ilss`, default base
$24 \times 8 \times n_\text{plies}$) whose $n_x$ is a multiple of 6, so
the supports and mid-span stay on node lines; the interior margin is the
short-beam default $h/2$. For `flexure_3pt` and `flexure_4pt` every level
is an ASTM D7264 specimen (`CompositeMesh.for_flexure` with the level's
`nx`, default base the specimen's own mesh, $48 \times 4 \times 24$ for the
24-ply presets) whose $n_x$ is even; the span is the same on every level,
only the unloaded overhangs can change length by part of an element, and
the interior margin is again $h/2$. For `dcb`, `enf` and `mmb` every
level is the fracture specimen (`CompositeMesh.for_dcb`, `for_enf`,
`for_mmb`, with the builder's dimensions from `specimen=`) on a uniform
grid along $x$ whose $n_x$ is a multiple of the smallest count that puts
the loads, supports and crack tip on node lines (5, 10 and 4 for the
default specimens; default base elements of half the specimen thickness),
and the study adds the load-point compliance and the critical load factor
of the front (`fracture_load_factor`, the minimum over the front nodes) to
the reported quantities.
The interior quantities use one `interior_margin` for every level (by
default the coarsest level's $\max(h, 2\Delta x, 2\Delta y)$); the
solver's own default shrinks with the elements, which would let the
interior region creep into the edge singularity.

**Metrics.** Each quantity gets the relative change from level to level,
measured against the finer value; for the knockdown it is measured
against the stiffness loss $1 - KD$, since $KD$ close to 1 would make any
mesh look converged. The three finest levels, with values $f_3, f_2, f_1$
(coarse to fine) at element sizes $h_3 > h_2 > h_1$ (the geometric mean
element length over the refined axes), are classified:

| Behavior | Condition | Error estimate of $f_1$ |
|---|---|---|
| mesh-independent | both changes below `tol / 10` | 0 |
| monotone | changes of one sign, $p > 0$ below | Roache's GCI |
| non-monotone | the changes alternate in sign | larger of the last two changes |
| diverging | changes of one sign that do not shrink ($p \le 0$) | none (unbounded) |

The observed order $p$ solves

$$
\frac{f_3 - f_2}{f_2 - f_1} = \frac{r_{32}^{\,p} - 1}{1 - r_{21}^{-p}},
\qquad r_{32} = \frac{h_3}{h_2},\; r_{21} = \frac{h_2}{h_1},
$$

which reduces to $p = \ln\!\big[(f_3 - f_2)/(f_2 - f_1)\big] / \ln r$ for
equal ratios. The right side grows with $p$ from $\ln r_{32} / \ln r_{21}$,
so a smaller ratio of changes means the changes do not shrink faster than
$\ln h$: diverging. For a monotone sequence the Richardson extrapolate and
the grid convergence index of the finest level are

$$
f_\text{ext} = f_1 + \frac{f_1 - f_2}{r_{21}^{\,p} - 1},
\qquad
\mathrm{GCI} = \frac{1.25\, \lvert (f_1 - f_2)/f_1 \rvert}{r_{21}^{\,p} - 1}.
$$

The extrapolate is reported only for $p \ge 0.5$; below that the
correction is too large to trust. A quantity is converged when its error
estimate is at most `tol` (default 1 %). It is `'mesh-dependent'` when it
is not converged, its last change exceeds `tol`, and it diverges or
converges with $p < 0.5$: it keeps moving at a rate no practical
refinement settles, which is what a stress singularity looks like.
Three levels cannot always tell a singularity from meshes still too
coarse for the asymptotic trend; when the interior counterpart converges,
the singular reading is the right one.

**What converges and what does not.** The failure indices and load factors
of the tables below, and of the short-beam comparison above, were computed
with `strength_degradation='stiffness'`, the default before 1.3.0
({doc}`failure`), and everything with voids in the verification tables of this page
with `porosity_degradation='isotropic'`, the default before 1.3.0 too
({doc}`micromechanics`). Today's defaults change their level (the compression
knockdown below is 0.960 with them, not 0.992), not how they converge. T800/epoxy QI (24 plies,
$h = 4.39$ mm), midplane-clustered $V_p = 0.03$, `'hex8i'`, Tsai-Wu,
default study ($n_z = 24$, interior margin 4.39 mm; wall times on a 4-core
Linux machine). Compression at
$\varepsilon = -1$ %:

| Quantity | $30 \times 10$ | $45 \times 15$ | $60 \times 20$ | Study |
|---|---|---|---|---|
| knockdown | 0.992437 | 0.992410 | 0.992393 | changes 0.36 %, 0.22 % of $1 - KD$, $p = 0.38$: not converged at 1 % ($KD \pm 1.8 \times 10^{-4}$) |
| effective modulus (MPa) | 60,803 | 60,765 | 60,738 | changes below 0.1 %: converged |
| maximum failure index | 1.229 | 1.388 | 1.739 | +11 %, +20 %: diverging, mesh-dependent |
| interior maximum failure index | 1.195 | 1.145 | 1.133 | $p = 3.2$, extrapolate 1.126, GCI 0.8 %: converged |
| first-ply-failure load factor | 0.873 | 0.836 | 0.731 | diverging, mesh-dependent |
| interior first-ply-failure load factor | 0.890 | 0.916 | 0.922 | $p = 3.1$, extrapolate 0.926, GCI 0.6 %: converged |
| wall time (s) | 15 | 63 | 252 | |
| peak memory, estimated / measured (GB) | 0.76 / 0.76 | 1.9 / 1.5 | 3.9 / 3.4 | |

The domain maximum sits at the gripped corners, where the stress is
singular; it grows faster with each refinement and has no mesh-converged
value. The interior values converge from above, so a coarse mesh is
conservative for them here. The knockdown and modulus barely move: they are
integrals of the field.

ILSS at $P = -10$ N, on the D2344 specimen
([Short-beam shear](#short-beam-shear-ilss); default base
$24 \times 8 \times 24$, interior margin $h/2 = 2.2$ mm around the supports
and the loading band and from the side faces):

| Quantity | $24 \times 8$ | $36 \times 12$ | $48 \times 16$ | Study |
|---|---|---|---|---|
| knockdown | 0.96657 | 0.96720 | 0.96750 | changes −1.9 %, −0.92 % of $1 - KD$, $p = 1.1$, extrapolate 0.96828, GCI 3 %: not converged at 1 % ($KD \pm 0.001$) |
| maximum failure index ($10^{-3}$) | 2.588 | 2.450 | 2.885 | non-monotone, not converged |
| interior maximum failure index ($10^{-3}$) | 1.652 | 1.486 | 1.551 | non-monotone, 4.2 %: not converged |
| first-ply-failure load factor | 251.8 | 272.6 | 229.5 | non-monotone, not converged |
| interior first-ply-failure load factor | 371.2 | 401.8 | 387.3 | non-monotone, 3.7 %: not converged |
| wall time (s) | 8.6 | 41 | 123 | |

The loading band takes the load-line singularity out of the problem, but
the supports stay line supports, whose indentation compliance converges
slowly, so the knockdown still moves by about $3 \times 10^{-4}$ per level
(0.0017 between the default mesh and the extrapolate, 5 % of the stiffness
loss). The domain extremes sit under the nose and at the supports. The
interior region no longer contains a singularity, but its governing
element is a 90° ply near the bottom face at the edge of the region next
to the nose, where the bending moment peaks; which centroid falls just
outside the margin changes with the mesh, so the interior values move by
about 4 % without a trend. Read them as values to about ±5 %. (On the
former pinned bend of the coupon the interior first-ply-failure load
factor fell from 385 to 323 over the same kind of study, diverging.)

Three- and four-point flexure at $P = -10$ N, on the D7264 specimen
([Flexure](#flexure); default base $48 \times 4 \times 24$, interior margin
$h/2 = 2.2$ mm around the support and load lines and from the side faces;
about two minutes per procedure):

| Quantity | $48 \times 4$ | $72 \times 6$ | $96 \times 8$ | Study |
|---|---|---|---|---|
| 3-point flexural modulus (MPa) | 65,157 | 65,075 | 65,042 | changes below 0.13 %: converged |
| 3-point maximum failure index ($10^{-3}$) | 11.645 | 11.718 | 11.769 | $p \approx 0$: not converged |
| 3-point interior maximum failure index ($10^{-3}$) | 11.564 | 11.718 | 11.769 | $p = 2.1$, extrapolate 11.831, GCI 0.7 %: converged |
| 3-point interior first-ply-failure load factor | 58.76 | 58.32 | 58.09 | $p = 0.8$, GCI 1.9 %: not converged |
| 4-point flexural modulus (MPa) | 65,132 | 65,055 | 65,024 | changes below 0.12 %: converged |
| 4-point interior maximum failure index ($10^{-3}$) | 5.929 | 5.989 | 6.003 | $p = 3.2$, extrapolate 6.012, GCI 0.2 %: converged |
| 4-point interior first-ply-failure load factor | 113.94 | 113.70 | 113.57 | $p = 0.85$, GCI 0.5 %: converged |

The knockdown moves by about $2 \times 10^{-5}$ in both procedures (0.992039,
0.992032, 0.992016 three-point), 0.2 % of the stiffness loss and below the
tolerance; the study still reports it as not converged because its
second change is larger than its first. Beyond the coarsest level the
domain and interior maxima coincide: the peak is on the tension face
near mid-span (three-point) or between the load lines (four-point),
inside the region, and the domain maximum on the coarsest mesh is the
element beside the side face. The three-point interior load factor still
drifts by about 0.4 % per level; read it to about ±2 %.

Thermal residual stress (AS4/3501-6 QI, $h = 3$ mm,
$\Delta T = -157$ K, the compression meshes): the domain maximum failure index grows
at the free edges (0.735, 0.776, 0.801: mesh-dependent), and the interior
one is non-monotone (0.685, 0.706, 0.669: not converged). These meshes
have elements 13 to 7 ply thicknesses long, where `'hex8i'` carries an
oscillation in from the free edges ({doc}`thermal`, "Caveats").

**Reading the report.** `summary()` prints the levels, then one row per
quantity with the last change, behavior, observed order, extrapolate, GCI
and verdict, then notes: which domain extremes to replace by their
interior counterparts, the knockdown error in $KD$ itself, and that with
`refine='in_plane'` the extrapolate is the limit at the fixed $n_z$.
Every field is also on {class}`~porosity_fe.RefinementStudy`,
{class}`~porosity_fe.RefinementLevel` and
{class}`~porosity_fe.QuantityConvergence`.

**Production resolution.** The production default is
$30 \times 10 \times n_\text{plies}$, one element layer per ply ($n_z$
capped at 48). It was $30 \times 10 \times 12$, which does not resolve the
24-ply presets: in-plane refinement at $n_z = 12$ converges the compression
interior failure index (1.477, 1.472, 1.472), but to the value of a
different laminate:

| T800 QI, $V_p = 0.03$ clustered | $30 \times 10 \times 12$ | $30 \times 10 \times 24$ | $60 \times 20 \times 24$ (extrapolate) |
|---|---|---|---|
| compression knockdown | 0.99218 | 0.99244 | 0.99239 |
| compression interior maximum failure index | 1.477 | 1.195 | 1.133 (1.126) |
| compression maximum failure index | 2.13 | 1.23 | 1.74 (mesh-dependent) |
| first compression solve, incl. pristine reference | 4.7 s | 14.5 s | 252 s |

One element layer per ply at the production in-plane size puts the
knockdown within $2 \times 10^{-4}$ of the finest mesh and the interior
failure index 6 % above its extrapolate, at three times the cost of
$n_z = 12$; $45 \times 15 \times n_\text{plies}$ brings the interior index
within 2 % (one minute, 1.5 GB). Read failure from the interior
quantities: the domain maximum is mesh-dependent at every resolution.
(`ilss` does not use this mesh: it solves the short-beam specimen, whose
default resolution is discussed above.)

**Cost and guards.** Levels are solved coarse to fine and each is released
before the next is built. Each level's pristine reference is solved before
its porous model is assembled, so only one factorization is alive at a
time (at $45 \times 15 \times 24$ the peak is 1.5 GB instead of 2.9 GB).
Before solving, the study refuses a level above `max_elements` (default
the $10^6$ mesh cap) or one whose estimated peak memory exceeds
`max_memory_gb` (default 80 % of physical memory, or of the container's
memory limit, where the platform reports it), and the error lists the estimate of every level. The
estimate is $0.15\ \text{GB} + 30\ \text{kB}$ per element plus 12 bytes
per LU nonzero; it was 1.0 to 1.3 times the measured peak on meshes from
$20 \times 8 \times 24$ to $60 \times 20 \times 24$. Each level's solver
checks every factorization against the same budget (see [Linear solvers
and memory](#linear-solvers-and-memory)). With `solver='cg'` the
compression study above gives the same values to the printed digits, and
since the knockdown's pristine reference follows the solver a CG study
factorizes nothing: measured together on one machine, 159 s and a 1.4 GB
peak instead of 444 s and 3.4 GB. (Before #228 the reference was always
factorized directly, so a CG study peaked like the direct one.)
