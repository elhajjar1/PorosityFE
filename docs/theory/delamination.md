# Delamination

A {class}`~porosity_fe.Delamination` is an explicit interlaminar crack: a
zero-thickness, traction-free surface at one ply interface, with a planform
in $x$-$y$. It is a defect separate from porosity. The porosity field stays
an input of its own, and a delamination neither adds nor removes voids.

The FE model represents the crack and solves the delaminated laminate with
the same linear solver as every other load case. The crack faces are kept
from interpenetrating by frictionless contact. Along the crack front the
solve reports the energy release rates $G_\text{I}$, $G_\text{II}$ and
$G_\text{III}$ by the virtual crack closure technique (VCCT). When the
material has interlaminar toughness data, it also reports the critical load
factor at which the delamination starts to grow, from the
Benzeggagh-Kenane mixed-mode criterion, with the toughness knocked down by
the porosity at the crack plane
([Porosity and toughness](#porosity-and-toughness)). Delamination
*initiation* from an intact interface is screened by stress-based
criteria instead: the Hashin delamination mode at the ply Gauss points,
and the Brewer-Lagace criterion on the interface tractions with O'Brien's
free-edge energy release rate ({doc}`failure`, section "Interlaminar
stresses and delamination onset").

```python
import dataclasses

from porosity_fe import (MATERIALS, CompositeMesh, Delamination, FESolver,
                         PorosityField)

# Of the presets only IM7_8552_epoxy carries toughness. For illustration,
# the IM7/8552 values of the table under "Toughness data" on the T800
# preset (24 plies); use values measured for your material (N/mm).
mat = dataclasses.replace(MATERIALS['T800_epoxy'],
                          G_Ic=0.212, G_IIc=0.774, bk_eta=2.1)
pf = PorosityField(mat, 0.02)
crack = Delamination.ellipse(11, center=(25.0, 10.0), half_size=(6.0, 4.0))
mesh = CompositeMesh(pf, mat, nx=30, ny=10, nz=24, delaminations=[crack])
result = FESolver(mesh, mat, pf).solve('compression')

front = result.crack_front              # one row per front node
front.G_T, front.psi                    # N/mm, mode mixity
front.Vp, front.G_c                     # porosity at the crack, its toughness
front.toughness_uncalibrated            # True: the placeholder knockdown law
result.fracture_load_factor             # growth at this multiple of the load
result.contact_pairs                    # crack-face pairs in contact
```

## Crack representation

Interface $k$ lies between ply $k$ and ply $k + 1$, counted from the bottom
face ($z = 0$) from 0, so an $n$-ply laminate has interfaces 0 to $n - 2$
and its mid-plane is $k = n/2 - 1$. A delamination needs every interface on
a node layer, so $n_z$ must be a multiple of $n_\text{plies}$; interface $k$
is then node layer $(k + 1)\, n_z / n_\text{plies}$.

For every interface with at least one delamination, {class}`~porosity_fe.CompositeMesh`
duplicates the whole node plane of the interface once:

- The copies are appended after the $N_0 = (n_x + 1)(n_y + 1)(n_z + 1)$
  structured nodes ({attr}`~porosity_fe.CompositeMesh.n_structured_nodes`),
  interfaces in increasing order and each plane in structured order, so
  the structured node ids do not change.
- The bottom face of the element layer above the interface is rewired to
  the copies. The original node now belongs to the elements below the
  interface and its duplicate to the elements above.
- Every per-node array (`porosity`, `stiffness_reduction`, `ply_ids`) is
  extended with the original's values. Element arrays (void elements, ply
  ids and angles) are unchanged, since rewiring moves no element centroid.

The duplication runs at the end of
{meth}`~porosity_fe.CompositeMesh.generate_mesh`, so it survives the
builders that resize the plate and generate again
({meth}`~porosity_fe.CompositeMesh.for_flexure`,
{meth}`~porosity_fe.CompositeMesh.for_ilss` and the fracture specimens of
[Fracture specimens](#fracture-specimens)), and the delaminations are
checked against the final plate. The assembled stiffness is that of two
sublaminates that share nothing at the interface. It does not depend on the
size or shape of the delamination: that enters only through the ties
below. This is decision D1 of the delamination plan; zero-thickness
interface elements, needed only for cohesive zones, can be added later on
the same duplicated nodes.

Helpers that work on the structured grid (the flexural-modulus deflection,
{meth}`~porosity_fe.CompositeMesh.mid_y_section_indices`, the section
plots of {class}`~porosity_fe.FEVisualizer`) read the first $N_0$ nodes:
on a delaminated interface they see the face below the crack.

## Planform and bonded ties

A delamination covers an open planform region:

| `shape` | Region |
|---|---|
| `'strip'` | $x_\text{start} < x < x_\text{end}$, the full width (a specimen insert) |
| `'rectangle'` | $\lvert x - x_c\rvert < a_x$ and $\lvert y - y_c\rvert < a_y$ |
| `'ellipse'` | $\left(\frac{x - x_c}{a_x}\right)^2 + \left(\frac{y - y_c}{a_y}\right)^2 < 1$ |

A duplicated node pair whose node lies strictly inside a delamination of
its interface is *delaminated*: its two nodes are the two crack faces and
move independently. Every other pair is *bonded*. A node on the boundary of
the region stays bonded; the bonded nodes next to delaminated ones are the
crack front. A strip or rectangle edge that lies on (or beyond) an edge of
the plate is not a front, though: the crack runs out to that free edge, and
the nodes on the plate edge inside the planform are delaminated too, so a
strip from $x_\text{start} = 0$ opens at the end of the specimen. Several
delaminations at one interface act as their union. On the structured grid a
curved front is a staircase of nodes. The crack tip is at the first bonded
nodes, so a boundary between two node lines acts at the next node line
outside the region: the modelled crack is up to one element larger than
the planform. A boundary on a node line is modelled exactly.

The solver bonds each bonded pair with master-slave ties on all three
displacement components,
$\mathbf u_\text{duplicate} = \mathbf u_\text{original}$
({meth}`~porosity_fe.CompositeMesh.bonded_ties`). They go into the same
affine reduction as the prescribed displacements
([Boundary conditions](fe.md#boundary-conditions)):
$\mathbf u = \mathbf T \mathbf u_r + \mathbf g$, solved as
$\mathbf T^\mathsf T \mathbf K \mathbf T\, \mathbf u_r = \mathbf T^\mathsf T (\mathbf F - \mathbf K \mathbf g)$,
directly or by conjugate gradients. With every pair bonded,
$\mathbf T^\mathsf T \mathbf K \mathbf T$ is the free-DOF stiffness of the
mesh without the delamination, up to the order of the floating-point
sums, so the solution is the undelaminated one.

Growing a crack changes only the ties. Replacing
{attr}`~porosity_fe.CompositeMesh.delaminations` by others at the same
interfaces keeps the mesh and the assembled $\mathbf K$; the sparse LU
cache and the cached thermal solution are keyed on the tie set, so the next
solve factorizes the new reduced system without reassembly. A delamination
at a new interface needs {meth}`~porosity_fe.CompositeMesh.generate_mesh`
again. {meth}`~porosity_fe.CompositeMesh.crack_front_pairs` lists the
bonded pairs on the front: those with a delaminated pair among their eight
in-plane neighbours, i.e. in a shared element face. The virtual crack
closure technique reads their tie forces
([Energy release rates](#energy-release-rates-vcct)).

## Boundary conditions

The face and line builders of {class}`~porosity_fe.BoundaryHandler`
prescribe the original nodes and the delaminated duplicates they select.
They leave out the bonded duplicates, which follow their originals through
the ties; prescribing them too would constrain one degree of freedom twice.
The rule applies to every loading mode: the compression, tension and shear
faces, the roller supports and line loads of flexure and ILSS, and the
3-2-1 supports of the thermal solve. A strip from $x = 0$ under compression
therefore holds both crack faces at $u_x = 0$ on $x_\text{min}$.

At a converged solve the residual $(\mathbf K \mathbf u - \mathbf F)$ of a
tied duplicate is the force its tie carries. The reported reactions fold it
onto the original, so a supported original reports the reaction of the
whole bonded node and a bonded duplicate reports zero; a delaminated
duplicate on a face has its own reaction.

Nodal recovery ({func}`~porosity_fe.extrapolate_to_nodes`) averages a
bonded pair as one node and reports the result at both. A delaminated pair
reports the face below the crack at the original and the face above at the
duplicate.

## Knockdown reference

The knockdown's pristine reference
([Stiffness knockdown](fe.md#stiffness-knockdown)) is free of porosity,
voids *and* delamination: it is solved on the same mesh with every
duplicated pair bonded (plan decision D6). So
$KD_\text{FE} = \mathcal S_\text{porous, delaminated} / \mathcal S_\text{pristine, bonded}$,
and a delamination alone, without porosity, gives a knockdown below 1. The
reference cache is keyed on the tie set the reference uses (every pair
bonded), so cracks of different sizes at the same interfaces share one
reference, and it never shares an entry with a solve of other ties.

{func}`~porosity_fe.knockdown_decomposition` splits the knockdown by
defect, so the user sees which one drives the loss. Against the same
reference it reports

- $KD_\text{total}$, the solve of the mesh as given;
- $KD_\text{porosity}$, the same porosity and voids with every duplicated
  pair bonded;
- $KD_\text{delamination}$, the same delamination with no porosity or voids,

as a {class}`~porosity_fe.KnockdownDecomposition` (with `dominant`, the
defect whose knockdown alone is the lower). The two variants are shallow
copies of the mesh, so they share its nodes, elements and reference; it
takes up to two more solves, so {meth}`FESolver.solve
<porosity_fe.FESolver.solve>` never runs it, and a variant equal to the mesh
itself (no delaminated pair, or no porosity) is not solved again. The two
defects need not combine multiplicatively, though on the 1 mm thick
short-beam specimen of the tests (8-ply AS4/3501-6, uniform 3 % porosity, a
2 mm strip at the mid-plane) they nearly do: $KD_\text{total} = 0.689$
against $0.904 \times 0.753 = 0.681$. Under in-plane load, in a linear
static analysis (which does not buckle), an embedded delamination costs
almost no stiffness; its effect is in the fracture load factor and in the
buckling load of {meth}`FESolver.buckling <porosity_fe.FESolver.buckling>`
instead.

```python
parts = knockdown_decomposition(mesh, mat, pf, 'compression', total=result)
parts.total, parts.porosity_only, parts.delamination_only, parts.dominant
```

## Crack-face contact

A linear solve lets the two faces of a delaminated pair pass through each
other: under bending, compression or shear the laminate then comes out too
compliant and the opening-mode energy release rate is spurious. The solve
therefore enforces frictionless contact with zero initial gap
({meth}`FESolver.solve(..., crack_contact=True) <porosity_fe.FESolver.solve>`,
the default; plan decision D7). The normal opening of a delaminated pair is
$g = u_z(\text{duplicate}) - u_z(\text{original})$: the interface normal is
$+z$ and the duplicate is the upper face. A primal-dual active set finds the
pairs in contact:

1. Solve with the bonded ties plus, for every active pair, a normal-only tie
   $u_z(\text{duplicate}) = u_z(\text{original})$. It is a tie on the $z$
   degree of freedom alone, so the faces slide freely. When the duplicate's
   $u_z$ is prescribed, the original follows it instead; a pair with both
   prescribed is left out.
2. Add every inactive pair with $g < -\varepsilon \max\lvert u\rvert$, and
   release every active pair whose contact force is tensile,
   $p < -\varepsilon \max\lvert r\rvert$, with $p$ the residual
   $(\mathbf K \mathbf u - \mathbf F)$ of the tied degree of freedom: the
   force the lower face exerts on the upper one, compressive positive.
   $\varepsilon = 10^{-9}$ for the direct solver, $100\,\text{rtol}$ for
   conjugate gradients.
3. Repeat until the set does not change: at most 30 solves, with a warning
   (and `contact_converged = False`) if it still changes. A set that comes
   back stops the loop early, also with `contact_converged = False`: with a
   thermal prestress the thermal part is solved on the 3-2-1 support and the
   mechanical part on the load case's, so no single set may satisfy both
   conditions (a pair penetrates when free and pulls when tied). The result
   is then the solve of the cycle's set with the fewest pairs in contact, so
   it does not depend on the iteration cap.

Only the ties change between solves; $\mathbf K$ is assembled once. Every new
active set is a new reduced matrix $\mathbf T^\mathsf T \mathbf K \mathbf T$,
so it is factorized again. The first solve (no pair active) uses the
solver's LU cache, like a solve without contact. Every later set is
factorized in a separate one-entry cache, so the intermediate sets never
evict the load cases' factorizations and at most one factorization more is
alive. The set a load case settles on is the warm start of its next solve on
the same solver (same prescribed degrees of freedom, bonded ties and load
parts), so repeating a solve or rescaling its load takes one solve.

The results record `crack_contact`, `contact_iterations` (the solves of the
loop), `contact_pairs` and `contact_converged`.
{attr}`~porosity_fe.FieldResults.interface_forces` holds the force every
duplicated pair transmits: the tie force of a bonded pair, the normal contact
force of a pair in contact, zero for an open pair.

**Load scaling.** Under proportional mechanical loading from a zero gap, the
contact problem is positively homogeneous: scaling every prescribed
displacement and force by $\lambda > 0$ scales the solution by $\lambda$, with
the same pairs in contact. The energy release rates then grow as
$\lambda^2$, which the linear load factor below relies on (the tests check
it: twice the load gives the same contact pairs and half the factor). With
a thermal prestress, the contact is that of the total state at the applied
load (residual plus mechanical), and both the thermal unit solve and the
mechanical solve take its active set, so the two still superpose. That set
is not invariant when only the mechanical part is scaled, $\mathbf u_T +
\lambda \mathbf u_M$: the load factor keeps the applied state's set for every
$\lambda$. This is an approximation, exact when no pair changes status
between $\lambda = 1$ and $\lambda_c$. A thermal load alone
(`loading='thermal'`) is proportional in `delta_T`, so its set is invariant.

## Energy release rates (VCCT)

The front nodes are the bonded pairs with a delaminated pair among their
eight in-plane neighbours
({meth}`~porosity_fe.CompositeMesh.crack_front_pairs`). For each front node
$p$:

- **The pair behind**, $q$, is the delaminated neighbour most aligned with
  the mean direction from the node's delaminated edge-sharing neighbours to
  $p$ (from its delaminated diagonal neighbours when it has no edge-sharing
  one). On a straight front it is the neighbour straight behind; at a corner
  of a staircase front it is the diagonal one.
- **The local frame**: $x' = (\mathbf x_p - \mathbf x_q) / \lvert \mathbf
  x_p - \mathbf x_q\rvert$ is the in-plane growth direction, the outward
  normal of the delaminated region: exactly $\pm x$ on a front across the
  width, one of eight grid directions on a staircase. $y' = +z$ is the
  interface normal and $z' = x' \times y'$ runs along the front.
- **$\Delta a$ and $b$**: $\Delta a = \lvert \mathbf x_p - \mathbf
  x_q\rvert$, the element length along $x'$, and $b = A_p / \Delta a$, with
  $A_p$ the node's tributary (dual) cell of the interface on the structured
  grid: half the spacing to each neighbour along $x$ times the same along
  $y$. So $b$ is halved at a plate edge and $A_p$ quartered at a plate
  corner. On a straight front $\Delta a\, b = \Delta x\, \Delta y$, Krueger's
  area with the half width at the edges, and $\sum G_T\, b\, \Delta a$ over
  the front is the closure work of the whole front.
- **Force and opening**: $\mathbf F'$ is the force the tie exerts on the
  upper face (the duplicate) at $p$, the residual $(\mathbf K \mathbf u -
  \mathbf F)$ at the duplicate's degrees of freedom, read before the tie
  forces are folded onto the originals for the reactions.
  $\boldsymbol\Delta'$ is the opening at $q$, upper minus lower face. Both
  are rotated into the frame.

The 8-node brick formulas (Krueger 2004) are then

$$
G_\text{I} = -\frac{F'_y \Delta'_y}{2 \Delta a\, b}, \qquad
G_\text{II} = -\frac{F'_x \Delta'_x}{2 \Delta a\, b}, \qquad
G_\text{III} = -\frac{F'_z \Delta'_z}{2 \Delta a\, b},
$$

$G_T = G_\text{I} + G_\text{II} + G_\text{III}$ and $\psi = (G_\text{II} +
G_\text{III}) / G_T$. In an opening double-cantilever beam the tie holds the
upper face down ($F'_y < 0$) while the faces behind open ($\Delta'_y > 0$),
so $G_\text{I} > 0$. A negative mode I product is set to zero: the faces
behind are closed, and a pair in contact has $\Delta'_y = 0$. The shear
products keep their sign. At a single node they can be negative where the
local field is not self-similar: across the width of a multidirectional
laminate the mode III product changes sign, for instance. Only signed values
make $\sum G_T\, b\, \Delta a$ the energy the extension releases. Zeroing
the negative ones over-predicted $G$ on a QI short-beam specimen with a
mid-plane crack in the shear span: the ratio to the centred compliance
derivative was 1.041 and 1.070 at 0.55 and 0.37 mm elements, against 0.989
and 0.995 signed. The growth criterion takes $\psi$ and the mode III share
clipped to $[0, 1]$, so a negative shear product lowers the node's $G_T$
without inverting its mode mix. $G_T$ does not depend on the frame (it is the dot
product $-\mathbf F' \cdot \boldsymbol\Delta' / (2 \Delta a\, b)$); on a
staircase front only the choice of $q$ matters for it, while the split
between $G_\text{II}$ and $G_\text{III}$ follows the quantized $x'$. At an
interface between plies of different orientation the split depends on
$\Delta a$ (the oscillatory bimaterial singularity) while $G_T$ converges,
so $G_T$ is the quantity to compare (plan decision D5).

{attr}`FieldResults.crack_front <porosity_fe.FieldResults.crack_front>` is
a {class}`~porosity_fe.CrackFront` table with one row per front node.
{func}`~porosity_fe.vcct_energy_release_rates` builds it from a displacement
field and the interface forces
({meth}`FieldResults.energy_release_rates <porosity_fe.FieldResults.energy_release_rates>`
recomputes it from a result), or from the full $\mathbf K \mathbf u -
\mathbf F$ of a solve of your own boundary conditions.

## Growth criterion and load factor

The mixed-mode toughness is Benzeggagh and Kenane's (1996), with Reeder's
(2006; NASA NTRS 20060048260, which interpolates linearly between the mode II
and mode III toughness) term for a separate mode III toughness
({func}`~porosity_fe.critical_energy_release_rate`):

$$
G_c = G_{Ic} + (G_{IIc} - G_{Ic})\, \psi^\eta
      + (G_{IIIc} - G_{IIc}) \frac{G_\text{III}}{G_\text{II} + G_\text{III}}\, \psi^\eta ,
$$

plain B-K when $G_{IIIc} = G_{IIc}$, which is the default. It gives
$G_{Ic}$ at $\psi = 0$, $G_{IIc}$ in pure mode II and $G_{IIIc}$ in pure mode
III. The inputs are the optional {class}`~porosity_fe.MaterialProperties`
fields `G_Ic`, `G_IIc`, `G_IIIc` (default `G_IIc`) and `bk_eta`, in N/mm. Of
the presets only `IM7_8552_epoxy` sets them (see
[Toughness data](#toughness-data)). Without them the
solve still reports the energy release rates, logs one INFO line, and the
load factor is `None`. Each pure-mode toughness is the material's, knocked
down by the porosity at the front node
([Porosity and toughness](#porosity-and-toughness)); $\eta$ does not
change.

**Mechanical load.** Every energy release rate scales with $\lambda^2$ and
$\psi$ does not change, so node $i$ starts to grow at

$$
\lambda_{c,i} = \sqrt{G_c(\psi_i) / G_{T,i}}
$$

($\infty$ where $G_T = 0$). The smallest over the front is
{attr}`~porosity_fe.FieldResults.fracture_load_factor`, at the node
{attr}`~porosity_fe.FieldResults.fracture_governing_node`
(`summary().details` adds its $\psi$ and $G_T$). It multiplies the load named
by `load_factor_basis`: the applied load, or `delta_T` for
`loading='thermal'`.

At a lateral face (the side face of a fracture specimen, the edge of a
coupon that a delamination reaches) the energy release rate is mesh
dependent, and the plain minimum usually sits there. The **interior**
factor {attr}`~porosity_fe.FieldResults.interior_fracture_load_factor`, at
{attr}`~porosity_fe.FieldResults.interior_fracture_governing_node`, is the
minimum over the front nodes at least the lateral margin from every lateral
face: `FESolver.solve(interior_margin=...)`, by default
$\max(h, 2\,\text{element widths})$ in each in-plane direction, the margin of
the interior failure index. On the ENF benchmark mesh the minimum (148.3,
at $y = 0$) and the interior value (153.1) differ by 3 %, and the interior
value is within 0.4 % of the mid-width one (153.8). It is `None` without an
interior front node (two elements across a specimen's width leave none) and
$\infty$ when no interior node is driven. `refinement_study` reports it as an
interior extremum.

**Thermal prestress** (a mechanical load with `delta_T`, basis
`'mechanical_with_residual'`). The front state is
$\mathbf F' = \mathbf F'_T + \lambda \mathbf F'_M$,
$\boldsymbol\Delta' = \boldsymbol\Delta'_T + \lambda \boldsymbol\Delta'_M$,
so each mode's closure work is quadratic in $\lambda$ and the mix changes
with it. $\lambda_c$ is the smallest positive root of
$G_T(\lambda) = G_c(\psi(\lambda))$ at each node
({func}`~porosity_fe.fracture_load_factors` with `prestress=`): bracketed on
a geometric grid of 12 % steps around the mechanical estimate and refined
with `scipy.optimize.brentq`. It is 0 where the residual state alone reaches
$G_c$ and $\infty$ where the load releases no energy. The contact set of the
applied state is held for every $\lambda$ (see
[Crack-face contact](#crack-face-contact)).

## Growth by node release

$\lambda_c$ is where growth starts. {func}`~porosity_fe.delamination_growth`
and {func}`~porosity_fe.fatigue_delamination_growth` (also
{meth}`FESolver.delamination_growth <porosity_fe.FESolver.delamination_growth>`
and {meth}`FESolver.fatigue_delamination_growth
<porosity_fe.FESolver.fatigue_delamination_growth>`) carry on from there:
they release front pairs, solve the grown crack, and repeat. A released pair
is a duplicated node pair untied on top of the delaminations,
{attr}`CompositeMesh.released_pairs <porosity_fe.CompositeMesh.released_pairs>`.
It changes only the ties, so every step reuses the assembled stiffness and
factorizes the new constrained system once (and once per contact iteration).
The pristine reference of the knockdown and the decomposition keep every
pair bonded. The analyses put the mesh back as they found it and return the
released set, which assigned to the mesh gives the grown crack:

```python
from porosity_fe import ParisLaw, delamination_growth, fatigue_delamination_growth

growth = delamination_growth(solver, 'dcb', max_steps=20, applied_load=10.0)
growth.crack_lengths, growth.critical_load       # the propagation envelope
growth.unstable('displacement')                  # steps that run on

# Fatigue: the applied load is the cyclic peak; C and m are yours.
law = ParisLaw(C=0.05, m=6.0, threshold=0.1)     # mm/cycle; illustration only
fatigue = fatigue_delamination_growth(solver, 'dcb', law, applied_load=40.0)
fatigue.cycles, fatigue.crack_lengths

mesh.released_pairs = growth.released_pairs      # the grown crack, to solve
```

**Quasi-static.** Each configuration is solved under the applied load and
its front evaluated (energy release rates, toughness at each node's
porosity, $\lambda_c$). The front nodes within `release_tolerance` (0.1 %)
of the smallest $\lambda_c$ release together, the governing node and its
mirror image on a symmetric front. Row $k$ of the
{class}`~porosity_fe.GrowthResult` is the crack after $k$ releases, with its
critical load factor $\lambda_k$, the crack area grown (the sum of the
released nodes' tributary areas $\Delta a\,b$), the governing node's
$G_T$, $G_c$, $\psi$ and $V_p$, and the load-point compliance (fracture
specimens) or effective modulus (strain-controlled load cases). The critical
load $\lambda_k P$, displacement $\lambda_k C_k P$ or strain
$\lambda_k \varepsilon$ against the crack is the propagation envelope of
linear elastic fracture mechanics. Under a monotonic load the crack grows
along it while the critical level rises; where the next crack's level is
lower the step is unstable (`unstable(control)`), the crack runs on at the
level reached, and `envelope(control)`, the running maximum, is what a test
would record. A straight front across a plane-strain specimen releases a
node line per step. A three-dimensional front releases its most loaded
nodes first, so between two straight positions it is a staircase whose
critical load dips (the nodes beside a released one carry more): those
steps are unstable, and the line grows at the load that started it. This is
the sawtooth of Krueger's three-dimensional VCCT propagation benchmarks
(NASA/TM-2008-215123).

**Fatigue.** The applied load is the peak of a constant-amplitude cycle.
At front node $i$ the rate is the Paris law normalized by the node's
toughness ({class}`~porosity_fe.ParisLaw`),

$$
\frac{da}{dN}\bigg|_i = C \left(\frac{G_{T,i}}{G_{c,i}}\right)^{m}
\quad\text{for } \frac{G_{T,i}}{G_{c,i}} \ge \text{threshold},
\qquad 0 \text{ below it,}
$$

with $G_{c,i}$ the mixed-mode toughness at the node's mixity and porosity.
Node $i$ grows its element length in $\Delta N_i = \Delta a_i\,(1 - d_i) /
(da/dN)_i$ cycles, $d_i$ the share of it grown already. The node with the
smallest $\Delta N_i$ releases (with those within the tolerance), the
cycles advance by it, every other front node adds $\Delta N\,(da/dN)_i /
\Delta a_i$ to its share (a linear accumulation over the element length),
and the grown crack is solved. The analysis stops with `'static'` when the
peak reaches the static toughness of a front node ($\lambda_c \le 1$: the
crack grows on the first cycle) and with `'arrested'` when every node is
below the threshold. Normalizing by $G_c$ makes the porosity speed the
growth through the toughness at the front alone, at the same $C$ and $m$.
**No Paris coefficients ship**: they depend on the material, the stress
ratio $R$ and the mode mixity of the tests that fitted them, the rate here
depends on $G_\text{max}$ only, and what porosity does to $C$ and $m$ is open:
Carraro et al. (2015) found the growth curves of a porous laminate unchanged, Hakim
et al. (2017) half the energy release rate at which growth starts after $10^6$
cycles.

**Verification** (`tests/test_delamination_growth.py`):

- Releasing the front line of a strip gives the solve of the strip one
  element longer to round-off, and every row of a plane-strain DCB growth
  equals a fresh solve of that crack length (no difference at the rows
  checked, $\lambda$ and compliance).
- The DCB of Krueger's benchmark material (2h = 3 mm, B = 25 mm, 8 element
  layers, 1 mm elements) grown from 30 to 40 mm keeps $P_c\,(a + \chi h)$
  constant within 0.14 %, the corrected beam theory, and at 0.8 % above
  its level $B\sqrt{G_{Ic} E_{11} h^3/12}$ ($\chi h$ = 2.9 mm). It grows
  stably under displacement control and unstably under load control.
- The ENF grows unstably under displacement control from $a/L = 0.5$ and
  stably from $a/L = 0.8$, either side of beam theory's $a/L =
  3^{-1/3} = 0.69$, with crack-face contact at every step.
- A band of 4 % voids ahead of a DCB crack lowers the critical load by 14 %
  once the front enters it (by 2 % with the toughness knockdown switched
  off: that is the stiffness), and shortens the fatigue steps in it.
- Fatigue on a straight front gives $\Delta N = \Delta a / (C\,(P/P_c)^{2m})$
  with $P_c$ from the quasi-static analysis, to round-off. On a
  three-dimensional front the carried shares grow the same area in about
  two-thirds of the cycles needed with the shares dropped at every release.

**Limits.** Linear elastic between releases: no cohesive zone, no R-curve
(the toughness of a node is its initiation value, knocked down by its
porosity), no geometric nonlinearity, so neither the large rotation of a
long DCB arm nor buckling-driven growth. The crack advances by whole
elements: the result is resolved to the element length at the front, and
the virtual crack closure assumes equal elements on both sides of it, so
mesh the region the crack grows into with equal elements (a fracture
specimen's `nx`; the default graded specimen has six equal elements ahead
of the insert). Every step is a full solve. A step that would cut the
interface through, or leave part of the model unsupported, stops the
analysis with `'separated'`.

## Outputs and exports

- {class}`~porosity_fe.FieldResults`: `crack_front`, `fracture_load_factor`,
  `fracture_governing_node`, `interior_fracture_load_factor`,
  `interior_fracture_governing_node`, `interface_forces`, `crack_contact`,
  `contact_iterations`, `contact_pairs` and `contact_converged`, all `None`
  without a delaminated pair (`interface_forces` is an array whenever the
  mesh has duplicated interface nodes, all of them bonded included); `summary().details` carries them, with
  `toughness_knockdown` (a description of the porosity-toughness law) and
  `toughness_uncalibrated`, which the front table holds as
  `crack_front.toughness_knockdown` and `crack_front.toughness_uncalibrated`.
- JSON ({meth}`FESolver.export_results <porosity_fe.FESolver.export_results>`,
  schema 1.3): a `fracture` block with the contact counts, the load factor,
  the governing node, its $\psi$ and $G_T$, `toughness_knockdown` and
  `toughness_uncalibrated`, and the front table (one array per column,
  unit-suffixed keys such as `G_T_N_per_mm`; `Vp` is the porosity at the
  crack plane). Undefined or infinite values are `null`. A mesh without a
  delaminated pair writes no block.
- VTU ({meth}`FieldResults.to_vtu <porosity_fe.FieldResults.to_vtu>`): point
  data `G_I`, `G_II`, `G_III` and `G_T` at both nodes of every front pair,
  `NaN` elsewhere. The legacy ASCII VTK leaves them out, since its readers do
  not parse `NaN` reliably.
- On request, never by default: `FESolver.export_results(...,
  knockdown_decomposition=parts)` adds a `knockdown_decomposition` block,
  and `onset=onset` (a {class}`~porosity_fe.DelaminationOnset`) a
  `delamination_onset` block to the JSON and the point field `onset_index`
  to the VTU ({doc}`failure`, "Interlaminar stresses and delamination
  onset"), and `fracture_uncertainty=band` (a
  {class}`~porosity_fe.FractureLoadFactorBand`) a `fracture_uncertainty`
  block: the band on $\lambda_c$ from toughness scatter
  ({doc}`uncertainty`, "Delamination load factor"), and `growth=growth` (a
  {class}`~porosity_fe.GrowthResult`) a `delamination_growth` block: one
  entry per crack of a [growth analysis](#growth-by-node-release).

### In the app, the CLI and the NCR

- The web app's sidebar takes an explicit delamination (an NDI indication:
  interface, planform, position and full size in mm on the FE mesh), the
  toughness (`G_Ic`, `G_IIc`, optionally `G_IIIc`, and $\eta$; of the
  presets only `IM7_8552_epoxy` has them) and the porosity knockdown of the toughness (the placeholder
  exponential law, none, or your `b_I`, `b_II`). The Research tab's
  **Defects** block shows the front table and $G_T$ and $\psi$ along the
  front, the fracture load factor with the governing node and its mode
  mixity, the knockdown decomposition, and a warning whenever
  `toughness_uncalibrated` is true. An opt-in $\lambda_c$ uncertainty
  band takes CoVs for $G_{Ic}$, $G_{IIc}$, $\eta$, $b_\text{I}$ and
  $b_\text{II}$ and shows p5, p50 and p95, a histogram and the share of
  draws below a factor you enter ({doc}`uncertainty`). The `dcb`, `enf` and `mmb` loading
  modes solve the [fracture specimens](#fracture-specimens) for test
  planning (the crack length and the MMB mode ratio, which sets the lever
  by {func}`~porosity_fe.mmb_lever_length`, are inputs) and report the
  compliance and the critical load $P_c = \lambda_c P$ at mid-width. The
  Research tab's **Delamination growth (FE)** panel grows the analysis'
  crack on demand, quasi-statically or by a Paris law with your
  coefficients under a peak given as a fraction of the static critical
  load, with a table and a plot of the critical load (or the crack against
  the cycles).
- `porosity-analyze --delamination SPEC` adds an FE screening of the
  coupon at each porosity level, written to `porosity_delamination_<Vp>.json`
  with the `fracture` and `knockdown_decomposition` blocks ({doc}`../cli`);
  `--delam-growth STEPS` grows it and adds the `delamination_growth` block,
  by a Paris law with `--paris C M [THRESHOLD]` and `--fatigue-peak`.
- The NCR summary (`porosity_fe.reporting`) takes the indication types
  porosity, delamination and combined. A delamination gets a fracture
  assessment (`assess_delamination`): $\lambda_c$ against the required load
  factor the user enters (both multiples of the analysis load), the margin
  of safety, and the criteria and MRB actions that apply. It gets **no
  recommended disposition path**: no published acceptance numbers exist,
  so the MRB dispositions it. For a combined indication the recommended
  path is the porosity's and covers the porosity only.

## Verification

- **Fully bonded equivalence.** A mesh with two duplicated interfaces and
  every pair bonded (a strip between two node lines contains no node)
  reproduces the undelaminated solution in compression, tension, shear,
  `thermal`, tension with `delta_T`, `flexure_3pt` and `ilss`, with both
  element formulations: displacements, stresses, reactions, knockdown,
  effective modulus, failure indices and load factors agree within
  $5 \times 10^{-11}$ relative (`tests/test_delamination.py`).
- **Double-cantilever beam compliance.** A 16-ply UD T800/epoxy beam,
  60 x 4 mm, with 1 mm elements, a mid-plane strip from the loaded end, the
  hinge lines of the two arms opened by $\pm\delta$ and the far end clamped.
  With $h$ the arm thickness, root-rotation-corrected beam theory gives
  $C = 8 (a + \chi h)^3 / (E_{11} b h^3)$ and
  $G = 12 P^2 (a + \chi h)^2 / (E_{11} b^2 h^3)$, with
  $\chi = \sqrt{\frac{E_{11}}{11 G_{13}}\left(3 - 2\left(\frac{\Gamma}{1 + \Gamma}\right)^2\right)}$
  and $\Gamma = 1.18 \sqrt{E_{11} E_{22}} / G_{13}$ ($\chi h = 2.87$ mm).
  At $a = 21$ mm the FE compliance is 0.983 of $C$, and the energy release
  rate from the compliance derivative over a one-element growth,
  $G = \frac{P^2}{2b} \frac{\Delta C}{\Delta a} = 0.311$ N/mm
  (311 J/m²), is 0.989 of the beam-theory $G$ at the mean crack length,
  21.5 mm. Uncorrected beam theory ($\chi = 0$) gives 0.245 N/mm there.

The fracture-mechanics checks (`tests/test_vcct.py`, measured values;
"centred" is the difference over one element either side of $a$, which
estimates the derivative at $a$ like VCCT, while the one-element forward
difference is centred half an element ahead):

| Check | Model | Reference | Measured | Test tolerance |
|---|---|---|---|---|
| DCB $G_\text{I}$ | the beam above, $a = 21$ mm | $\frac{P^2}{2b}\frac{dC}{da}$, one-element forward / centred | 0.959 / 0.9991 (width average 0.2986 N/mm) | 5 % / 0.5 % |
| DCB $G_\text{I}$ | same | corrected beam theory at $a$ | 0.988 | 3 % |
| DCB mode purity | same | $G_\text{II} = G_\text{III} = 0$ | $G_\text{II}/G_\text{I}$, $G_\text{III}/G_\text{I} < 10^{-24}$ | $10^{-3}$ |
| Crack closure identity | one-element extension, fixed grips | $U(a) - U(a + \Delta a)$ | $2 \times 10^{-12}$ relative | $10^{-9}$ |
| Energy balance | $\sum G_T\, b\, \Delta a$ (one-step VCCT) | $[U(a - \Delta a) - U(a + \Delta a)] / 2$ | 0.9938 (1.085 against the forward extension alone) | 2 % |
| Width, no Poisson coupling | $\nu = 0$, 4 mm wide, 5 front nodes | uniform | spread $1.7 \times 10^{-12}$ | $10^{-6}$ |
| Width, T800 | 20 mm wide, 2 mm elements | uniform away from the edges | 1.031 to 1.043 of the mean from 4 to 16 mm (1.2 % spread); 0.736 at the free edges | 2 % |
| Convergence | $a = 20$ mm, $\Delta a$ = 2, 1, 0.5 (0.25) mm | corrected beam theory | 0.9792, 0.9878, 0.9931 (0.9961) | monotone, 1 % at 0.5 mm |
| Single-leg $\psi$ | upper arm loaded, $a = 21$ mm | Williams with root rotation ($\chi h$ in mode I, $0.42\,\chi h$ in mode II, attributed to Wang and Williams 1992; that citation is not checked against the paper): 0.3936; $3/7 = 0.4286$ for a long crack | 0.3897 (0.990) | 5 % |
| Single-leg $G_T$ | same | centred / forward compliance derivative | 0.9991 / 0.957 | 5 % |
| ENF $G_\text{II}$ | three-point bend, span 50 mm, 0.96 mm elements, $a = 15.4$ mm (0.6 of the half span), with contact | centred / forward compliance derivative | 0.9983 / 0.943; $G_\text{II}$ is 99.5 % of $G_T$ | 2 % |
| ENF contact | same | $G_\text{I} = 0$, no penetration | $G_\text{I} \le 1.1 \times 10^{-6}\, G_T$; least opening 0; 15 pairs in contact after 4 solves | $10^{-4}\, G_T$ |
| ENF without contact | same, `crack_contact=False` | | the faces overlap by up to 0.86 mm (deflection 0.63 mm); compliance 1.49 times | a visible overlap |
| Load scaling | ENF at twice the load | $\lambda_c / 2$ | ratio 0.5 to $10^{-9}$, the same 15 pairs, 1 solve (warm start) | $10^{-9}$ |
| Thermal $\lambda_c$ | cross-ply $[0/90/0/90]_s$ AS4/3501-6, 0/90 interface, $\Delta T = -100$ K, no contact | root of $G_T(\lambda) = G_c(\psi(\lambda))$ from the separate thermal and mechanical solves | identical; 0.2148 against 0.2771 without the residual state | $10^{-10}$ |
| QI shear front | QI short-beam specimen, mid-plane crack in the shear span, $48 \times 4 \times 24$, no contact | centred compliance derivative | 0.989 (0.995 at $72 \times 4$); the mode III product changes sign across the width (1.041 / 1.070 if negative products are zeroed) | 2 % |
| Penny crack | isotropic block, quarter model, $4a \times 4a \times 8a$, $h = a/8$, remote tension | $G = (1 - \nu^2) K_I^2 / E$, $K_I = 2\sigma\sqrt{a/\pi}$ | front mean 1.061 at the nominal $a$, 1.003 at the mean front radius (1.058 $a$); 0.785 to 1.434 around the front | 10 % / 5 % |

The penny crack's front nodes lie between $a$ and $a + \sqrt 2\, h$ from
the centre: the modelled crack is the staircase, larger than the circle, and
the closed form scales with $a$. Outside the test suite, the same model
gave a front mean of 1.131, 1.061, 1.046 and 1.035 of the closed form at the
nominal radius for $h = a/4$, $a/8$, $a/12$ and $a/16$ (1.032, 1.003, 1.010
and 1.003 at the mean front radius), and 1.038 (0.981) with the block
enlarged to $6a \times 6a \times 12a$ at $h = a/8$. The node-to-node scatter
around the staircase does not shrink with refinement (0.73 to 1.43 at
$h = a/16$); the front average converges.

## Fracture specimens

{meth}`~porosity_fe.CompositeMesh.for_dcb`,
{meth}`~porosity_fe.CompositeMesh.for_enf` and
{meth}`~porosity_fe.CompositeMesh.for_mmb` build the specimens of the three
interlaminar fracture tests (plan phase 3), and the loading modes `'dcb'`,
`'enf'` and `'mmb'` of {meth}`FESolver.solve <porosity_fe.FESolver.solve>`
load them:

```python
import dataclasses

from porosity_fe import (MATERIALS, CompositeMesh, FESolver, PorosityField,
                         compliance_calibration)

# Illustration only: the IM7/8552 toughness of the table below on the T800
# ply; use values measured for your material (N/mm).
mat = dataclasses.replace(MATERIALS['T800_epoxy'],
                          G_Ic=0.212, G_IIc=0.774, bk_eta=2.1)
pf = PorosityField(mat, 0.0)
mesh = CompositeMesh.for_mmb(pf, mat, mode_ratio=0.5)     # ASTM D6671 defaults
result = FESolver(mesh, mat, pf).solve('mmb', applied_load=-100.0)

result.fracture_load_factor * 100.0     # onset lever load, N
result.load_point_compliance            # lever-point compliance, mm/N
result.crack_front.psi                  # FE mode mix along the front
```

Each builder places the insert as a through-width
{class}`~porosity_fe.Delamination` strip at the mid-plane (or `interface=`)
from the loaded end, open there, and records a
{class}`~porosity_fe.FractureSpecimenGeometry` as
`mesh.fracture_geometry`. The loading mode must match it (another mesh
raises before anything is assembled). Every load and support acts along
$z$ on a node line across the full width, with consistent nodal weights
({meth}`BoundaryHandler.line_load <porosity_fe.BoundaryHandler.line_load>`);
`applied_load` is $P$:

| Test | Builder defaults (plan's reading of the standard) | Loads | Supports |
|---|---|---|---|
| DCB, mode I (ASTM D5528) | 125 mm long from the load line, 25 mm wide, $a_0 = 50$ mm | $\lvert P\rvert$ on the top face (upper arm, $+z$) and on the bottom face (lower arm, $-z$) at $x = 0$; the sign of `applied_load` is ignored | six statically determinate constraints at the far end, which carry no load |
| ENF, mode II (ASTM D7905) | span $2L = 100$ mm, $a_0 = 30$ mm from the support, 25 mm wide, no overhang | $P$ on the top face at mid-span | rollers on the bottom face at the supports ({meth}`~porosity_fe.BoundaryHandler.roller_supports`); crack-face contact |
| MMB, modes I and II (ASTM D6671) | $L = 50$ mm, $a_0 = 25$ mm, 25 mm wide, lever for $G_\text{II}/G_T = 0.5$ | the lever's forces: $-P c / L$ on the top face at $x = 0$ (the upper arm's hinge) and $P (c + L)/L$ on the top face at mid-span (the saddle) | rollers on the bottom face under the lower arm's hinge ($x = 0$) and at $x = 2L$ |

The ASTM texts were not available, so **check every default dimension
against the purchased standard**. The benchmarks below use the NASA specimens instead. The DCB
hinge line is the specimen end, so $a_0$ is measured from the load line as
in D5528 and the end block or hinge beyond it is not modelled; the
standard ENF specimen overhangs its supports, which carry no load and are
left out by default (`overhang=`).

**MMB lever.** The lever is a rigid bar hinged to the upper arm at the
cracked end, resting on the saddle at mid-span, loaded by $P$ at the lever
length $c$ beyond it. It is statically determinate, so its forces follow
from its equilibrium, and in a linear analysis applying them is exact
({meth}`FractureSpecimenGeometry.mmb_loads <porosity_fe.FractureSpecimenGeometry.mmb_loads>`):
hinge $-Pc/L$, saddle $P(c + L)/L$, and the specimen's support reactions
$-P(L - c)/(2L)$ under the lower arm's hinge and $-P(c + L)/(2L)$ at the far
end ($z$ components; $P < 0$ presses the lever down and the hinge opens the
crack). Reeder and Crews' superposition splits this into a DCB part,
opening loads $P_\text{I} = P(3c - L)/(4L)$ (in magnitude) on the two
arms, and an ENF part, a mid-span load $P_\text{II} = P(c + L)/L$ whose
end reaction the two arms share (Reeder 1992, NASA TM-104210: the hinge
load opens the delamination as in the DCB test, the fulcrum load bends the
specimen as in the ENF test). For unidirectional arms of thickness $h$ and the crack at
the mid-plane, beam theory with the crack-length corrections of the DCB
($\chi h$, the correction of the DCB checks under [Verification](#verification))
and of the ENF ($0.42\,\chi h$, as the single-leg check; attributed to Wang
and Williams 1992, not checked against the paper) gives

$$
G_\text{I} = \frac{12 P_\text{I}^2 (a + \chi h)^2}{b^2 h^3 E_{11}}, \qquad
G_\text{II} = \frac{9 P_\text{II}^2 (a + 0.42 \chi h)^2}{16\, b^2 h^3 E_{11}}, \qquad
\frac{G_\text{I}}{G_\text{II}} = \frac{4}{3} \left(\frac{3c - L}{c + L}\right)^2 \beta^2,
\quad \beta = \frac{a + \chi h}{a + 0.42 \chi h}.
$$

With $\beta = 1$ this is the uncorrected relation; its leading coefficients,
$36c^2 - 24cL + 4L^2$ and $3c^2 + 6cL + 3L^2$ over $64 L^2 b E_{11} I$, are
those of Reeder (1992), NASA TM-104210, Eq. (1), whose correction terms are
not legible in the copy available here. {func}`~porosity_fe.mmb_mode_ratio`
evaluates the ratio and {func}`~porosity_fe.mmb_lever_length` inverts it,
$c = L (2\beta + \sqrt{3r}) / (6\beta - \sqrt{3r})$ with
$r = G_\text{I}/G_\text{II}$; pure mode II needs $c = L/3$. On the NASA
MMB specimen (IM7/8552, $2h = 4.5$, $2L = 100.8$, $a_0 = 25.4$ mm) it gives
91.96, 40.90 and 27.02 mm for $G_\text{II}/G_T = 0.2$, 0.5 and 0.8, where
Krueger used 92.9, 41.3 and 27.3 mm, set from the experimental study's
specimens (NASA/CR-2012-217562, Figs. 3 and 4): 1.0 to 1.1 % longer. At
Krueger's lever lengths the FE mode mix at mid-width is 0.986 and 0.994 of
this beam theory's in plane strain and 0.96 to 0.98 in the
three-dimensional specimen (whose centre is slightly more mode I); always
read the FE value, {attr}`CrackFront.psi <porosity_fe.CrackFront.psi>`.

**Mesh.** By default the in-plane mesh is graded towards the front (plan
decision D5): six elements of exactly `element_length` (default $2h/4$)
on each side of the crack tip, so the elements either side of the front
are equal, as VCCT needs, then lengths growing by 25 % per element up to
`max_element_length` (default $\min(2h, 20 \cdot 2h / n_z)$, as
{meth}`~porosity_fe.CompositeMesh.for_flexure`); the hinges, supports, load
lines and the tip are node lines. The node lines are
{attr}`CompositeMesh.x_grid <porosity_fe.CompositeMesh.x_grid>`; `None`
(every other mesh) keeps them evenly spaced, and the structured helpers
read the node coordinates, so they work on either. `nx=` gives a uniform
grid instead, which must put the key positions on node lines (the builders
name the multiple). `nz` must be a multiple of the ply count; for a
unidirectional laminate the ply count only sets the element layers.
`plane_strain=True` holds $u_y = 0$ at every node: the counterpart of a
two-dimensional plane-strain model, with the same fields across the width
for a unidirectional laminate.

**Outputs.** The usual {class}`~porosity_fe.FieldResults`, with the
front table, the critical load factor (when the material has toughness)
and the load-point compliance
{attr}`~porosity_fe.FieldResults.load_point_compliance`
$C = \mathbf F \cdot \mathbf u / P^2$: the opening of the DCB's hinge
lines, the ENF's mid-span deflection or the MMB lever point's displacement
per unit load, the displacement that does work with $P$. `effective_modulus`
is `None`. The knockdown keeps the reference rule of the other modes, the
compliance of the bonded, pore-free specimen under the same loads over the
solved one's; for the DCB that is a small number, since its bonded
counterpart hardly opens. {attr}`~porosity_fe.FieldResults.fracture_load_factor`
is the minimum over the front: in the three-dimensional ENF and MMB it
sits at the free side faces, where $G_\text{II}$ peaks and depends on the
mesh, so read {attr}`~porosity_fe.FieldResults.interior_fracture_load_factor`
or the front table for the value at mid-width, which is what the NASA
reports quote (their $y/B = 0$).

**Data reduction.** {func}`~porosity_fe.compliance_calibration` fits the
compliance from specimens at several crack lengths as the standards do,
and gives $G = \frac{P^2}{2b} \frac{dC}{da}$ of the fit: D5528 modified
beam theory ($C^{1/3} = m(a + \Delta)$, so $G = 3P\delta / (2b(a +
\Delta))$), D5528 compliance calibration (Berry's $C = a^n / H$,
$G = nP\delta/(2ba)$) and the D7905 cubic fit ($C = A + m a^3$,
$G = 3 m P^2 a^2 / (2b)$). On the NASA DCB (6 layers) at $a$ = 26 to
34 mm the first two give $G$ at 30 mm at 0.9993 and 0.9994 of the
width-averaged VCCT, with a modified-beam-theory correction $\Delta$ =
2.67 mm (the beam-theory $\chi h$ is 2.90 mm); on the ENF in plane strain
at $a_0 \pm 5.08$ mm the cubic fit gives 0.9970
(`tests/test_fracture_specimens.py`).

### NASA benchmarks

Krueger's benchmark specimens, each with the report's material, geometry
and toughness, solved at a load $P$ and scaled by the critical load factor
at mid-width: the onset load $\lambda_c P$ (and the critical opening for
the DCB, whose critical load the report only plots). Materials:

| Specimen | Elastic constants | Toughness, N/mm | Geometry, mm | Reference onset |
|---|---|---|---|---|
| DCB [0]24 | T300/1076, NASA/TM-2008-215123 Table 1 | $G_{Ic} = 0.1703$ (T300/914C, section 5.1 and Fig. 2a) | $B = 25$, $2h = 3$, $2L = 150$, $a = 30$ (Fig. 3a) | $\delta_\text{crit}/2 = 0.75$ mm at $a = 30$ mm (section 5.2.1), from a three-dimensional C3D8I model |
| ENF [0]24 | IM7/8552, NASA/CR-2011-217305 Table I | $G_{IIc} = 0.78$, $G_{Ic} = 0.21$, $\eta = 2.57$ (Table II) | $B = 25.4$, $2h = 4.5$, $2L = 101.6$, $a_0 = 25.4$ (Fig. 1) | $Q_\text{crit} = 1526$ N, $w_\text{crit} = 1.42$ mm (section 6.3), from two-dimensional plane-strain CPE4I models |
| MMB [0]24 | IM7/8552, NASA/CR-2012-217562 Table I | $G_{Ic} = 0.212$, $G_{IIc} = 0.774$, $\eta = 2.1$ (Table II) | $b = 25.4$, $2h = 4.5$, $2L = 100.8$, $a_0 = 25.4$ (Fig. 1); $c = 41.3$ and 27.3 (Fig. 4) | $P_\text{crit} = 385$ N, $w_\text{crit} = 1.34$ mm at $G_\text{II}/G_T = 0.5$; 751 N, 1.65 mm at 0.8 (sections 5.3, 5.4), from two-dimensional plane-strain CPE4I models |

The reports' models are geometrically nonlinear and those here linear; the
ENF and MMB references are two-dimensional, so they are compared with the
specimens in plane strain (`plane_strain=True`) and with the
three-dimensional specimens at mid-width. Measured with 12 element layers
(six per arm; Krueger used three) and the default graded mesh, as in the
tests; the time is one solve including the knockdown's pristine reference
on a shared 4-core machine:

| Benchmark | Model | Measured | Reference | Difference | Mesh ($n_x \times n_y \times n_z$) | Time |
|---|---|---|---|---|---|---|
| DCB | 3-D, mid-width | $\delta_\text{crit}/2$ = 0.7289 mm ($P_\text{crit}$ = 61.25 N) | 0.75 mm | −2.8 % | 64 × 10 × 12 | 14 s |
| DCB | plane strain | 0.7427 mm (62.54 N) | 0.75 mm | −1.0 % | 64 × 1 × 12 | 0.4 s |
| ENF | plane strain | $Q_\text{crit}$ = 1523.0 N | 1526 N | −0.2 % | 38 × 1 × 12 | 0.2 s |
| ENF | 3-D, mid-width | 1537.6 N | 1526 N | +0.8 % | 38 × 6 × 12 | 5 s |
| MMB, $c = 41.3$ | plane strain | $P_\text{crit}$ = 383.5 N | 385 N | −0.4 % | 38 × 1 × 12 | 0.2 s |
| MMB, $c = 41.3$ | 3-D, mid-width | 377.0 N | 385 N | −2.1 % | 38 × 6 × 12 | 2.2 s |
| MMB, $c = 27.3$ | plane strain | 738.0 N | 751 N | −1.7 % | 38 × 1 × 12 | 0.2 s |
| MMB, $c = 27.3$ | 3-D, mid-width | 732.0 N | 751 N | −2.5 % | 38 × 6 × 12 | 2.3 s |

All are within the 3 % target. The critical displacements, which also
depend on the load-point indentation under a line load (a singularity that
grows slowly with refinement), come out at $w_\text{crit}$ = 1.373 mm
(plane strain) and 1.396 mm (3-D) for the ENF against 1.42, and 1.347 and
1.631 mm (plane strain) and 1.332 and 1.628 mm (3-D) for the MMB against
1.34 and 1.65. The FE mode mix of the MMB at mid-width is 0.487 and 0.788
in plane strain and 0.475 and 0.778 in 3-D, below the nominal 0.5 and 0.8,
as Krueger reports for his models (the ratios reach the targets only after
about 20 mm of growth, CR-2012-217562 section 5.1.1).

**Mesh study** (the same specimens; Δa the element length at the front,
"max" the largest element length, mm):

| Benchmark | Model | 6 layers | 12 layers | 24 layers | 12 layers, finer in plane |
|---|---|---|---|---|---|
| DCB $\delta_\text{crit}/2$, mm | plane strain | 0.7396 | 0.7427 | 0.7439 | 0.7465 (Δa 0.25, max 1) |
| DCB $\delta_\text{crit}/2$, mm | 3-D | 0.7260 | 0.7289 | 0.7302 | 0.7317 (Δa 0.375, max 1.5, $n_y$ 18) |
| ENF $Q_\text{crit}$, N | plane strain | 1543.8 | 1523.0 | 1513.2 | 1522.4 (Δa 0.5, max 1) |
| ENF $Q_\text{crit}$, N | 3-D | 1559.2 | 1537.6 | 1527.3 | 1536.4 (Δa 0.5, max 2.25, $n_y$ 12) |
| MMB 0.5 $P_\text{crit}$, N | plane strain | 385.1 | 383.5 | 382.9 | 382.5 (Δa 0.5, max 1) |
| MMB 0.5 $P_\text{crit}$, N | 3-D | 378.5 | 377.0 | 375.8 | 375.4 (Δa 0.5, max 2.25, $n_y$ 12) |
| MMB 0.8 $P_\text{crit}$, N | plane strain | 744.4 | 738.0 | 735.2 | 736.9 (Δa 0.5, max 1) |
| MMB 0.8 $P_\text{crit}$, N | 3-D | 738.2 | 732.0 | 728.6 | 730.2 (Δa 0.5, max 2.25, $n_y$ 12) |

**Mesh guidance.** The in-plane mesh matters little for these
unidirectional specimens (refining the front from $2h/4$ to 0.5 mm or
less and the largest elements to 1 to 2.25 mm moves the onset loads by
0.4 % or less and the DCB opening by 0.5 %), but the element layers through the
arms do: from 6 to 24 layers the ENF onset load falls by 2.0 % (plane
strain) and the MMB's by 0.6 and 1.2 %, while the DCB opening rises by
0.6 %. Use at least six elements per arm and compare $\lambda_c$ at two
resolutions. Krueger's 2-D models had three per arm; the 6-layer
plane-strain values here are within 1.2 % of his (ENF +1.2 %, MMB 0.0 %
and −0.9 %). The three-dimensional mid-width values differ from plane
strain by 0.8 to 1.9 %: the energy release rate varies across the width
(the DCB's is 1.04 times its width average at mid-width), and Krueger also
reports higher 3-D failure indices than 2-D across the MMB's width
(CR-2012-217562, section 5.1.2); the finest 3-D MMB at 0.8 is 3.0 % below
the 2-D reference. In the 3-D ENF the side-face nodes read the lowest
$\lambda_c$, and that front minimum is not converged (1500 to 1464 N as
the mesh is refined); the mid-width value is.

**Single-leg bending** (`POROSITY_FE_FRACTURE_BENCH=1`). The fourth
benchmark of NASA/TM-2008-215123 is a multidirectional single-leg-bending
specimen: C12K/R6376 (Table 1; $G_{Ic} = 0.3405$, $G_{IIc} = 1.2859$ N/mm,
$\eta = 3.39$, Fig. 2b), the D±30 layup
$[\pm 30/0/{-30}/0/30/0_4/30/0/{-30}/0/{-30}/30 \,/\, {-30}/30/0/30/0/{-30}/0_4/{-30}/0/30/0/\mp 30]$
(section 2) delaminated at the mid-plane, a $+30/-30$ interface;
$B = 25.4$, $t_1 = t_2 = 2.032$, $2L = 177.8$, $a = 34.29$ mm (Fig. 3b).
It is the ENF builder's beam (32 layers, one per ply, default graded mesh,
$n_y = 8$, 73,440 degrees of freedom) supported under the upper arm at the
cracked end, the lower arm free, and at the far end, and loaded at
mid-span (Fig. 9; there is no single-leg loading mode, the test sets the
supports). The reference is the critical centre deflection
$w_\text{crit} = 3.23$ mm (section 5.6.1). Measured: 3.361 mm, **+4.0 %**,
within the 5 % target, with $P_\text{crit}$ = 313.9 N (plotted only, Fig.
45) and $G_\text{II}/G_T$ = 0.351 at mid-width, rising above 0.9 at the
side faces, as in the report's Fig. 42. The report's FE model figures
(the SLB models of Figs. 9 and 10) label the arms $t_1 = t_2 = 2.0$ and $a = 34.0$ mm; with
those the deflection is 3.457 mm (+7.0 %), so the comparison holds only to
the specimen dimensions of Fig. 3. It is not a mesh effect: the element
length at the front from 1.0 to 0.375 mm changes $w_\text{crit}$ by
0.05 % (with the model figures' dimensions; 0.06 % from 1.016 to 0.5 mm
with Fig. 3's), and mirroring the layup (reading the stacking sequence from
the other face) changes nothing at mid-width. What is left is
the model: the report's analysis is geometrically nonlinear, and its plies
away from the delamination are smeared by the rule of mixtures, which,
the report notes, does not represent their full bending stiffness; at a
$+30/-30$ interface the mode split also depends on $\Delta a$, which the
report sets to about three ply thicknesses.

## Toughness data

The `IM7_8552_epoxy` preset carries the IM7/8552 set of Krueger,
NASA/CR-2011-217305, Table II ($G_{Ic}$ = 0.21, $G_{IIc}$ = $G_{IIIc}$ =
0.78 N/mm, $\eta$ = 2.57), with that report's elastic constants (Table I);
no other preset carries toughness. Sourced values from the delamination plan's
literature brief (N/mm; [P] read in the primary source, [S] from a
secondary source, [NV] not verified):

| Material | $G_{Ic}$ | $G_{IIc}$ | B-K $\eta$ | Source |
|---|---|---|---|---|
| IM7/8552 (benchmark reference) | 0.212 | 0.774 | 2.1 | Krueger, NASA/CR-2012-217562 [P] |
| IM7/8552 (the `IM7_8552_epoxy` preset; ENF benchmark) | 0.21 | 0.78 ($G_{IIIc}$ 0.78) | 2.57 | Krueger, NASA/CR-2011-217305, Table II [P] |
| IM7/8552 | 0.206 (fatigue precracked) to 0.237 (insert) | 0.739 to 0.807 (precracked) | | Czabaj and Ratcliffe 2013, doi:10.1016/j.compscitech.2013.09.008; O'Brien et al., NASA/TM-2010-216838 [P] |
| AS4/3501-6 | 0.077 to 0.091 | 0.54 to 0.71 | NV | Reeder 1992, NASA TM-104210 [P] |
| AS4/PEEK (APC-2) | 0.969 | 1.719 | 2.284 | Camanho and Dávila, NASA/TM-2002-211737 [P] (Reeder: 0.78 to 0.84 / 1.16 to 1.25) |
| E-glass/epoxy (M10) | 0.118 | 2.906 | 2.6 [S] | Kenane and Benzeggagh 1997, doi:10.1016/S0266-3538(97)00021-3 [P] |
| IM7/8551-7 | 0.61 to 0.63 (initiation) | NV | NV | Naik, Crews and Shivakumar, NASA TM-101677 [P] |
| T300/934 | about 0.088 | NV | NV | Funk and Deaton, NASA TP-2950 [P] |
| T700/EPON 828 | 0.52 (at 1.49 % voids) | NV | NV | Hakim et al. 2017, doi:10.4236/msa.2017.82011 [P] |
| T800H/3900-2 | 0.564 (initiation) | NV | NV | Zhang and Fox 2007, doi:10.1080/10426910701385432 [P, abstract] |
| T800S/M21, HTA/EHkF420 | NV | NV | NV | No verified values found |
| T300/914C (DCB benchmark) | 0.1703 | 0.4936 | 1.62 | Krueger, NASA/TM-2008-215123 [P] |
| C12K/R6376 (SLB benchmark) | 0.3405 | 1.286 | 3.39 | Krueger, NASA/TM-2008-215123 [P] |

Use precracked or initiation values as the base that the porosity
knockdown applies to; values measured from the insert run high.

## Porosity and toughness

Voids at the crack plane lower the interlaminar toughness. The toughness at
each front node is the material's pristine value times a porosity factor
for each mode ({class}`~porosity_fe.ToughnessKnockdown`):

$$
G_{Ic}(V_p) = G_{Ic}\, f_\text{I}(V_p), \qquad
G_{IIc}(V_p) = G_{IIc}\, f_\text{II}(V_p), \qquad
G_{IIIc}(V_p) = G_{IIIc}\, f_\text{III}(V_p),
$$

and the B-K criterion above takes these, with $\eta$ unchanged. The law
lives outside {class}`~porosity_fe.MaterialProperties`, which holds the
pristine toughness, and is chosen per solve:
{meth}`FESolver.solve(..., toughness_knockdown=...) <porosity_fe.FESolver.solve>`,
and the same keyword on {func}`~porosity_fe.fracture_load_factors` and
{func}`~porosity_fe.critical_energy_release_rate`.
{func}`~porosity_fe.toughness_knockdown_factor` evaluates the factor without
FE, for screening, and so do the empirical modes `mode_I_toughness` and
`mode_II_toughness` of {class}`~porosity_fe.EmpiricalSolver`
(`toughness_knockdown=` on the solver), at the specimen-average $V_p$, with
the uncertainty and sensitivity helpers of the empirical path
({doc}`empirical`, "Toughness modes"). No empirical strength mode uses it.

| `toughness_knockdown` | $f(V_p)$ |
|---|---|
| `'exponential'` (default) | $e^{-b V_p}$ with the placeholders $b_\text{I} = 6.2$, $b_\text{II} = b_\text{III} = 14$ |
| `ToughnessKnockdown(b_I=..., b_II=..., b_III=...)` | $e^{-b V_p}$ with your coefficients; one left `None` keeps its placeholder |
| `ToughnessKnockdown('linear', b_I=..., b_II=...)` | $\max(1 - b V_p, 0)$; it has no placeholder, so both are required |
| a callable `f(Vp, mode)` | your factor at each `Vp` (a float) and `mode` (`'I'`, `'II'` or `'III'`) |
| `None` or `'none'` | 1, the pristine toughness |

$b$ is per unit $V_p$ (a fraction) and must be finite and $\ge 0$. Mode III
follows mode II unless `b_III` is given. Every law gives $0 \le f \le 1$ and
$f(0) = 1$: the toughness never rises with porosity, and a callable value
outside $[0, 1]$ raises. Without porosity at the front, $G_c$ and
$\lambda_c$ are exactly the pristine ones, whatever the law.

**Local porosity.** $V_p$ at a front node (`CrackFront.Vp`) is the porosity
field at the crack plane: the mean of
{attr}`CompositeMesh.porosity <porosity_fe.CompositeMesh.porosity>` at the
pair's original and duplicate node, which hold the same value, the field
sampled at the interface node. This is where the porosity *distribution*
matters for delamination: interface-clustered voids lower the toughness
where the crack runs. On the end-notched flexure beam of
`tests/test_toughness.py` (16 UD plies of T800/epoxy with the IM7/8552
toughness of the table above, a mid-plane crack, 2 % mean porosity, pure
mode II at the front):

| Porosity field | $V_p$ at the front | $G_c$ (N/mm) | $\lambda_c$ |
|---|---|---|---|
| `'uniform'`, no knockdown (`None`) | 0.020 | 0.774 | 3.125 |
| `'uniform'` | 0.020 | 0.585 | 2.717 |
| `'interface'` (Gaussians at every ply interface) | 0.025 | 0.544 | 2.622 |
| `'clustered'` at the mid-plane | 0.048 | 0.395 | 2.217 |

The front reads the porosity field itself on the crack plane
({meth}`CompositeMesh.field_porosity <porosity_fe.CompositeMesh.field_porosity>`),
not the stiffness field the mesh scales so the FE volume average of the
`'interface'` profile is the requested $V_p$ (plan item 0.4), so the local
$V_p$ of that profile, $1.2$ to $1.35\,V_p$ on an interface (the fewer plies,
the higher), does not depend on the mesh. A discrete {class}`~porosity_fe.VoidGeometry` that
contains a front node sets $V_p = 1$ there, far beyond the data.

**Calibration status: uncalibrated.** No published $G_c(V_p)$ relation
exists. About ten studies measured both, and they disagree (Mehdikhani et
al. 2019, doi:10.1177/0021998318772152): initiation $G_{Ic}$ falls or does
not change, $G_{IIc}$ falls, and propagation $G_{Ic}$ can *rise* through
fibre and ply bridging and multiple crack planes. The placeholders are
two-point estimates $b = -\ln(G_c / G_{c,\text{ref}}) / \Delta V_p$ ([P] read
in the primary source, [S] from a secondary source):

| Study | Material | $V_p$ | Finding | $b$ |
|---|---|---|---|---|
| Hakim et al. 2017 [P], doi:10.4236/msa.2017.82011 | T700/EPON 828 UD, DCB | 1.49, 1.77, 3.43 % | static $G_{Ic}$ 0.52, 0.44, 0.45 N/mm (Table 1) | 7.45 from the end points (4.39 by least squares over all three) |
| Olivier et al. 2007 [P], ICCM16 (open access, Zenodo record 15414374) | T700GC/M21 $[0]_{16}$, DCB (ISO 15024, Berry's method) | 0.1, 5.09, 15.7 % (15.3 % in Fig. 8) | "a void content of 5% induces a decrease by about 22% in GIC" (§4.3). The R-curves of Fig. 8 (to 140 mm of crack), read from the PDF's vector graphics, are flat within their scatter, with means 0.348, 0.266 and 0.072 N/mm: propagation values, as Carraro et al. 2015 cite them | 4.97 from the text; 5.37 from Fig. 8 (10.4 at 15.3 %, beyond the 5 % range) |
| Agius and Fox 2015 [P, abstract], doi:10.1016/j.compositesa.2015.02.023 | out-of-autoclave prepreg, not named in the abstract | < 0.3 / 1.5 % | $G_{IIc}$ 21 % higher for the low-void laminates | 12.7 to 15.9 for a low-void value of 0 to 0.3 %; 14.1 at 0.15 % |
| Carraro, Maragoni and Quaresimin 2015 [P], doi:10.1179/2055035914Y.0000000004 (CC BY 4.0, University of Padua IRIS copy) | STS40 NCF/EC157, DCB from an aluminium film insert | 0 / 1.9 % (0/0 interface), 0 / 1.23 % (−45/−45), void area fraction on the specimen edges | R-curves of Figs. 15 and 18, digitized: initiation 0.320 to 0.281 kJ/m² (0°) and 0.589 to 0.798 (−45°); plateau 0.549 to 0.727 and 1.353 to 2.173, from ply bridging and secondary cracks at the voids | 0°: 6.8 (initiation), −14.7 (propagation); −45°: −24.6, −38.5 |
| Asp and Brandt 1997 [P], ICCM-11 (open access, Zenodo record 15409117) | HTA/6376C, $[0_{12}//(\pm 5/0_4)_s]$, DCB, ENF, MMB | void-free / 0.9 % (1.4 % at the crack plane) | Table 1: mode I initiation unchanged (229.0 to 239.8 J/m²), propagation maximum +74 % (253.4 to 441.4) from ply-split bridging; mode II −8 % (883.1 to 811.3); mixed mode initiation −20 % | mode I −5.1 (initiation), −62 (propagation); mode II 9.4 |
| Russell and Street 1982 [P], ICCM-IV (open access, Zenodo record 15403101) | AS1/3501-6 $[0]_{24}$, DCB and three-point ENF-type | standard / 2.1 % | Tables I, II: mode I initiation 126 to 132 J/m², stabilized 218 and 218; mode II initiation 452 to 504; void method and baseline not stated | mode I −2.2 (initiation), 0 (propagation); mode II −5.2 |
| Vorobyev et al. 2020 [P], Akust. Zh. 66:148, doi:10.31857/S0320791920020161 | Carbon Wrap tape / EPOLAM 2040 UD, infused, DCB (ASTM D5528) | 0.41, 1.12, 5.23 % (ASTM D3171) | Table 3: static $G_{Ic}$ 0.25, 0.13, 0.11 kJ/m², read as initiation; the reduced vacuum also changes the compaction | 18.6 |

$b_\text{I} = 6.2$ is the mean of 4.97 and 7.45, and $b_\text{II} = 14$ the
Agius and Fox estimate at the midpoint of its low-void range, rounded. Mode
III has no data. Olivier's Fig. 8 gives 5.37, near the 4.97 of its text.

**Fit against the bundled data.** A least-squares fit of
$\ln(G_c / G_{c0})$ against $\Delta V_p$ through the origin, per mode and
stage over the bundled datasets (the right-hand column above, per study):

| Mode | Stage | Studies | $b$ |
|---|---|---|---|
| I | initiation | Asp and Brandt, Carraro (two interfaces), Russell and Street, Vorobyev | 12.2 |
| I | propagation | Asp and Brandt, Carraro (two interfaces), Olivier, Russell and Street | −0.8 |
| I | not stated | Hakim | 8.5 |
| II | initiation | Asp and Brandt, Russell and Street | −2.9 |
| II | not stated | Agius and Fox | 15.9 |

The studies contradict each other. A negative $b$ is a toughness that
rises with voids, which the law cannot express ($f \le 1$). The
per-study values run from −62 (the R-curve rise of Asp and Brandt) to
+18.6 (Vorobyev), and the mode I initiation fit rests on one study,
Vorobyev's; without it, the initiation values rise. With Carraro's two
interfaces the pooled mode I propagation fit turns negative (toughness
rising with voids). Six studies cover mode I and three mode II, but they
do not agree on a sign, so the placeholders are kept and stay flagged uncalibrated.
Choosing a $b$ for design is a judgement on which studies resemble the
material at hand. Every result that a placeholder changes is flagged:
`crack_front.toughness_uncalibrated` (and the same key in
`summary().details` and the JSON `fracture` block) is `True` when the law
uses a placeholder and some front node has $V_p > 0$, and the first such
use logs one INFO line per process. `toughness_knockdown` describes the law
in every case. The empirical toughness modes carry the same key in
`FailureResult.details`, by the same rule at the specimen-average $V_p$.

**Validation.** `validate_porosity` runs the bundled toughness datasets
(`hakim_2017`, `agius_fox_2015`, `olivier_2007`, `asp_brandt_1997`,
`russell_street_1982`, `vorobyev_2020`, `carraro_2015_0deg`,
`carraro_2015_45deg`) through the law, normalized to each baseline group
of the same stage, and reports them in a section of their own, apart from
the strength and modulus MAE: 22.50 % property-weighted, 25.40 %
point-weighted over 10 entries and 16 points. Each baseline point,
normalized to 1 and so predicted exactly, is left out. Per entry: Hakim
9.30 %, Agius and Fox 2.29 %, Olivier 4.07 %, Asp and Brandt 27.70 % (mode
I) and 4.04 % (mode II), Russell and Street 14.20 % and 33.16 %, Vorobyev
76.29 %, Carraro 16.97 % (0°) and 36.94 % (−45°). `olivier_2007`
holds the 0.1 and 5.09 % series of Fig. 8; the 15.3 % series is beyond the
schema's 15 % and the law's 5 % range, and is given in the dataset's notes. The placeholders come in part from
the same studies, so this is a consistency check, not an independent
validation. Hakim's 1.77 % and 3.43 % groups have about the same $G_{Ic}$,
which no monotone law follows.

**Limits.**

- Conservative by construction: the law ignores the rise of mode I
  propagation toughness with voids. VCCT with the load factor is a
  growth-onset criterion, so the pristine values should be initiation or
  precracked ones (see [Toughness data](#toughness-data)).
- The data span $V_p \le 0.05$; beyond it the law extrapolates.
- One porosity per front node, the field at the interface. Void size,
  shape and position relative to the crack plane are not modelled, though
  they matter: voids on the crack plane ease growth, voids off it deflect
  the crack and add bridging (Carraro et al. 2015). Hakim et al. measured
  more porosity in the layers around the insert than the specimen average.
- The coefficients are uncertain. {func}`~porosity_fe.fracture_load_factor_uncertainty`
  (and `FieldResults.fracture_load_factor_uncertainty`) puts a band on
  $\lambda_c$ from scatter in $b_\text{I}$, $b_\text{II}$, $b_\text{III}$
  and the pristine toughness, re-evaluated on the one solve; nothing
  scatters unless named ({doc}`uncertainty`, "Delamination load
  factor"). The spread of the estimates above is disagreement between
  studies, not measured scatter.

## Limitations

- Linear elastic fracture mechanics: $\lambda_c$ is the load at which growth
  *starts*. The [growth analyses](#growth-by-node-release) release nodes on
  the same linear model: no R-curve or cohesive zone, and growth is
  resolved to the element length. $\lambda_c$ takes no buckling into
  account. The linear
  buckling analysis ({meth}`FESolver.buckling
  <porosity_fe.FESolver.buckling>`, the FE theory page) gives the load at
  which a sublaminate buckles, separately; the growth that buckling drives
  (compression after impact) is not modelled.
- The crack size is quantized to node lines, and a planform front is a
  staircase whose nodes lie up to one diagonal element outside the
  planform. On a staircase $G$ scatters from node to node (0.79 to 1.43 of
  the closed form around the penny crack at $h = a/8$), so read the front
  average, or refine; $G_\text{II}$ and $G_\text{III}$ are split along one of
  eight grid directions.
- Where the front meets a free edge, the edge node reads a lower $G$ (0.74
  of the mean on the 20 mm UD beam) that depends on the mesh, the corner
  singularity of the free surface.
- At an interface between plies of different orientation the mode split
  depends on $\Delta a$; compare $G_T$.
- Contact is frictionless, node to node on the matching duplicated nodes
  (small sliding), from a zero gap. With a thermal prestress the load factor
  holds the contact set of the applied state.
- Only the `IM7_8552_epoxy` preset has toughness data. The porosity
  knockdown of the toughness has
  uncalibrated placeholder coefficients and ignores the rise of mode I
  propagation toughness with voids
  ([Porosity and toughness](#porosity-and-toughness)).
- The fracture specimens are linear; the NASA benchmark models are
  geometrically nonlinear, and their MMB lever rotates with the specimen.
  The default specimen dimensions are a reading of ASTM D5528, D7905 and
  D6671 that was not checked against the standards. The multidirectional
  single-leg-bending benchmark is matched to 4 % with the report's
  specimen dimensions but only to 7 % with those its FE model figures
  label (see the benchmark notes), and there is no single-leg loading mode.
- The stresses at the front are singular, so stresses and failure indices
  next to it depend on the mesh.
