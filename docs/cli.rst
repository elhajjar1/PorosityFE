Command-line tools
==================

Installing the package puts two commands on ``PATH``
(``[project.scripts]`` in ``pyproject.toml``). The option tables below are
generated from the argument parsers themselves, so they match the installed
version.

``--vp`` takes a void **fraction** (``--vp 0.02`` means 2 %), like the
Python API (``Vp=0.02``); ``--vp-pct`` takes percent (``--vp-pct 2``).

porosity-analyze
----------------

Runs the empirical analysis over one or more porosity levels and the six
standard porosity configurations (:data:`porosity_fe.POROSITY_CONFIGS`),
and writes JSON results; ``--plots`` adds PNG figures and ``--uq`` an
uncertainty band. Exit code ``0`` on success, ``2`` on invalid input or an
output that cannot be written, ``3`` on a failed analysis.

``--material-file PATH`` analyses the material of a JSON file instead of a
preset: one written by :func:`~porosity_fe.save_material_to_json`, or a bare
JSON object of the :class:`~porosity_fe.MaterialProperties` fields (MPa,
mm, fractions). The name stored in the file, or the file's own, labels the
run. It replaces ``--material`` and applies to every option below.

``--list-methods`` prints what the tool can do in its two sections,
:doc:`established` and :doc:`research`, with the evidence for each method. In
``--help`` the option groups of research methods are marked ``[research]``. A few
options of the unmarked group of the finite-element solve are research too:
``--plies``, ``--in-situ``, ``--fe-criterion larc04`` and ``--strength-degradation
stiffness``. ``--porosity-degradation`` and ``--void-aspect`` stand in the group of
the delamination screening, but set the stiffness of every FE analysis, which is an
established method (its ``directional`` rule is not).

The laminate and the scope of a run are options:

- ``--layup SPEC`` and ``--t-ply MM`` set the laminate: ``'QI'`` (the
  default), ``'UD'``, or laminate notation such as ``'[0/45/-45/90]_2s'``
  (the ply angles in degrees; an explicit layup sets the ply count). ``MM`` is
  the ply thickness of the porous laminate, voids included. They
  apply to the sweep and to every option below, and each configuration
  entry of the JSON records its ``laminate`` (``ply_angles``, ``n_plies``,
  ``t_ply_mm``).
- ``--configs NAME [NAME ...]`` analyses only the named configurations.
- ``--fe LOADING`` adds an FE solve of every analysed configuration at
  each porosity level (``compression``, ``tension``, ``shear`` on the
  production coupon mesh; ``ilss`` on the ASTM D2344 short beam;
  ``flexure_3pt`` / ``flexure_4pt`` on the ASTM D7264 specimen), written
  to ``porosity_fe_<loading>_<config>_<Vp>.json`` with one summary line.
  The FE strengths are first-ply-failure loads (:doc:`theory/failure`).
- ``--strength-degradation {empirical,stiffness}`` sets the rule that
  degrades the FE ply strengths, with ``--fe``, ``--fe-uq``,
  ``--delamination``, ``--material-cards``, ``--envelope`` or
  ``--progressive``. ``empirical`` (default) puts each ply strength on the
  calibrated Judd-Wright law of its mode at the element's void content;
  ``stiffness`` is the uncalibrated heuristic that was the default before
  1.3.0 (:doc:`theory/failure`, "Degraded strengths"). Only the failure
  indices, the first-ply-failure load factors and the strengths on a card
  change (in the ``--buckling`` files of the same run too; a buckling load does
  not depend on it); the JSON records the rule (``solver.strength_degradation``, or
  ``fe_uq.strength_degradation``), and the summary line names it when it is
  not the default.
- ``--fe-criterion CRITERION`` sets the failure criterion of ``--fe`` and
  ``--fe-uq``: ``tsai_wu`` (default), ``hashin``, ``max_stress`` or
  ``larc04``. ``larc04`` takes fibre compression as kinking, so the
  compressive strength of a porous ply follows from its shear strength and
  stiffness (:doc:`theory/failure`, "LaRC04"). The JSON records it
  (``failure.criterion``, or ``fe_uq.failure_criterion``).
- ``--required-knockdown R`` adds the allowable porosity of the laminate:
  the largest void content at which each strength mode still retains the
  fraction ``R`` of its pristine strength, for the three laws, with the
  governing one (:meth:`~porosity_fe.EmpiricalSolver.allowable_porosity`).
  It is printed and written to ``porosity_allowable.json``. It does not
  depend on ``--vp`` or the configurations.
- ``--buckling LOADING`` (``compression`` or ``shear``) adds a linear
  buckling analysis (:meth:`~porosity_fe.FESolver.buckling`) of every
  analysed configuration at each porosity level on the production coupon,
  and one of the void-free laminate: each writes
  ``porosity_buckling_<loading>_<config>_<Vp>.json``, the FE export of the
  prebuckling solve with a ``buckling`` block (load factors, critical
  strain and stress, the void-free reference and the knockdown of the
  critical stress). ``--porosity-degradation`` and ``--void-aspect`` apply.
- ``--envelope PLANE`` (``Nx-Ny``, ``Nx-Nxy`` or ``Ny-Nxy``) adds the
  first-ply-failure envelope of every analysed configuration at each
  porosity level under combined in-plane loading
  (:meth:`~porosity_fe.FESolver.failure_envelope`), beside the void-free
  laminate's: all four edges of the production coupon follow the laminate
  strain, and three FE solves give every load direction. Each writes
  ``porosity_envelope_<plane>_<config>_<Vp>.json`` (the outline, the
  retention along each direction, the governing ply and mode, the four
  uniaxial points and the in-plane stiffness) and, with ``--plots``, a
  ``.png`` of the two outlines. ``--envelope-directions N`` sets the number
  of load directions (default 72) and ``--envelope-criterion`` the failure
  criterion (``tsai_wu`` by default, ``hashin``, ``max_stress`` or
  ``larc04``); ``--porosity-degradation``,
  ``--strength-degradation``, ``--layup`` and ``--plies`` apply. The summary
  line gives the four uniaxial loads in N/mm with their retention. First-ply
  failure is not the strength of a multidirectional laminate; see
  :doc:`theory/fe` (Combined in-plane loading and failure envelopes).
- ``--progressive LOAD`` follows the ply failures after the first one to the
  ultimate load of every analysed configuration at each porosity level
  (:meth:`~porosity_fe.FESolver.progressive_failure`), beside the void-free
  laminate's. ``tension``, ``compression`` and ``shear`` follow one load path;
  ``Nx-Ny``, ``Nx-Nxy`` and ``Ny-Nxy`` give the envelope of ultimate loads.
  All four edges follow the laminate strain. Each writes
  ``porosity_progressive_<load>_<config>_<Vp>.json`` and, with ``--plots``, a
  ``.png``. ``--progressive-criterion`` is ``max_stress`` (default),
  ``hashin`` or ``larc04``; ``--progressive-matrix FRACTION`` is the stiffness
  a cracked ply keeps (default 0.001, an assumption: try 0.2 as well), and
  ``--progressive-cracking density`` works it out from the crack density
  instead. ``--porosity-degradation``, ``--strength-degradation``, ``--layup``
  and ``--plies`` apply. See :doc:`theory/failure`, "Progressive failure".
- ``--in-situ [BETA]`` uses in-situ strengths in the FE path and in
  ``--material-cards``: a ply held between others cracks later than on its own.
  The cards then have one material per strength, and each says which of its
  strengths are in-situ ones. The material needs a ``G_Ic``;
  the shear strength is raised only with ``BETA``, the ply's shear
  non-linearity in 1/MPa\ :sup:`3`, and a ``G_IIc``. See
  :doc:`theory/failure`, "In-situ strengths".
- ``--delta-t K`` puts the residual stress of a temperature change from the
  stress-free state (negative for a cool-down) under every load of
  ``--envelope`` and ``--progressive`` (the solves of ``--fe`` do not take it).
  It needs a material with thermal
  expansion coefficients and is never inferred.
- ``--cycles N`` adds the S-N fatigue factor and ``--service-temperature
  T`` / ``--moisture M`` the hygrothermal one (they need a dry
  glass-transition temperature: ``--tg-dry``, or a ``--material-file``
  that sets ``T_g_dry``). Each level writes ``porosity_durability_<Vp>.json``
  (format ``porosity-fe.durability``): every strength mode and law with the
  porosity knockdown, the fatigue and environment factors and their
  product. ``--required-knockdown`` then holds at the same conditions and
  records them. ``--mean-stress goodman`` corrects the S-N curve to
  ``--stress-ratio R`` (tension, shear, ILSS and transverse tension,
  ``0 <= R <= 1``) and ``--compression-stress-ratio R`` (``R >= 1``), and
  ``--fatigue-porosity-slope K`` makes the slope ``b (1 + K Vp)``; see
  :doc:`theory/fatigue_environment`.
- ``--material-cards FORMAT`` (``abaqus`` or ``nastran``) writes the
  porosity-degraded ply properties of every analysed configuration at each
  porosity level as solver material cards
  (:func:`~porosity_fe.material_cards`): one material per distinct ply
  void content (and in-situ strength, with ``--in-situ``), with the ply table, in
  ``porosity_cards_<config>_<Vp>.inp`` (Abaqus keywords) or ``.bdf``
  (Nastran bulk data). ``--card-element solid`` writes them for solid
  elements (``*ELASTIC, TYPE=ENGINEERING CONSTANTS`` or ``MAT9``) instead
  of shells (``TYPE=LAMINA`` with ``*FAIL STRESS``, or ``MAT8``), and
  ``--porosity-degradation`` selects the stiffness mapping. The strengths
  carry the same rule as the FE failure indices
  (``--strength-degradation``); the card header says which.

.. code-block:: bash

   porosity-analyze --vp 0.02 --layup "[0/45/-45/90]_2s" --t-ply 0.2 \
       --configs uniform_spherical interface_penny \
       --fe compression --required-knockdown 0.9

``--delamination SPEC`` adds an opt-in FE delamination screening at each
porosity level: the production coupon (the laminate of ``--layup``) with the
delamination, solved under ``--delam-loading`` with the porosity of
``--delam-config``, and its knockdown split into porosity-only and
delamination-only parts (:func:`~porosity_fe.knockdown_decomposition`;
three FE solves per level). Each level writes
``porosity_delamination_<Vp>.json``, the FE JSON export with the
``fracture`` block (energy release rates along the front, the fracture
load factor, the toughness law and its ``toughness_uncalibrated`` flag) and
the ``knockdown_decomposition`` block, and prints one summary line.
``SPEC`` is ``strip:K:X_START:X_END``, ``rectangle:K:XC:YC:LX:WY`` or
``ellipse:K:XC:YC:LX:WY``: the interface ``K`` (between ply ``K`` and
``K + 1`` from the bottom, 0-based) and lengths in mm on the 50 x 20 mm
coupon, the full sizes ``LX`` and ``WY`` of an NDI indication. Of the
presets only ``IM7_8552_epoxy`` carries interlaminar toughness; for the
others the fracture load factor needs ``--toughness`` (N/mm).

``--porosity-degradation`` says what the voids do to the stiffness of a ply
(``FESolver(porosity_degradation=)``; see :doc:`theory/micromechanics`). With
the default, ``long_voids``, they are long, run along the fibres and thicken it, and
``--t-ply`` is the ply thickness of
the porous laminate, voids included. ``diluted`` puts them in the resin between the
fibres instead, and thickens the ply too. ``isotropic``, the default before 1.3.0, is
for the thickness of a void-free one. ``directional`` is opt-in and uncalibrated:
flat voids (such as those of the configuration ``interface_penny``) weaken the
out-of-plane stiffness more than the in-plane one; for
spherical voids it is ``isotropic``. The ply strengths do not depend on the option,
except with ``--strength-degradation stiffness``, where ``directional`` weakens the
interlaminar strengths too. The option applies to every FE solve of the run
(``--fe``, ``--fe-uq``, ``--envelope``, ``--progressive``, ``--buckling``,
``--delamination``) and to ``--material-cards``, and is refused without any of them.
It is recorded in the ``solver`` block of the JSON, or in the study's own block
(``fe_uq``, ``failure_envelope``, ``progressive_failure``), and in the header of a card.
The other options of the screening are refused without ``--delamination``.

``--void-aspect RATIO`` is the width of the voids over their height, as seen in a
section across the fibres. It reaches every configuration that does not name
another void shape, ``uniform_flat`` and the clustered ones. Without it
``uniform_flat`` has 3, and the clustered ones the shape the stiffness rule was
checked with: 3 for ``long_voids``, round voids for the others. It acts in the
solves of ``--fe``, ``--fe-uq``, ``--buckling``,
``--envelope``, ``--progressive`` and ``--delamination`` and in ``--material-cards``;
a run without any of them refuses it, because the empirical laws do not know the shape,
and so does a run whose only solve is a screening of a configuration with another shape.

``--delam-growth STEPS`` grows the screening's delamination by node release,
at most ``STEPS`` steps, each one FE solve of the grown crack
(:meth:`~porosity_fe.FESolver.delamination_growth`), and adds a
``delamination_growth`` block to the JSON: the critical load factor, strain
and stress of each crack against the area grown. With ``--paris C M
[THRESHOLD]`` the growth is fatigue instead, by the Paris law ``da/dN = C
(G_max / G_c)^m`` with your coefficients (``C`` in mm per cycle; none ship),
under a cyclic peak that is ``--fatigue-peak`` (a fraction between 0 and 1)
of the delamination's static critical load; the block then has the cycles to
each crack. Both need toughness data (see :doc:`theory/delamination`,
"Growth by node release").

.. code-block:: bash

   porosity-analyze --vp 0.02 --delamination ellipse:11:25:10:12:8 \
       --toughness 0.212 0.774 2.1 --delam-growth 10 \
       --paris 0.05 6 --fatigue-peak 0.5

.. code-block:: bash

   porosity-analyze --vp 0.02 --delamination ellipse:11:25:10:12:8 \
       --toughness 0.212 0.774 2.1

``--fe-uq LOADING`` (``compression``, ``tension`` or ``shear``) adds an FE
uncertainty study of every configuration at each level: ``--fe-uq-samples``
FE solves (default 20) of the production coupon, each with its own seeded
random in-plane map of void content of the same average
(:func:`~porosity_fe.fe_porosity_uncertainty`). ``--porosity-cov`` sets the
point-to-point CoV and ``--correlation-length`` the correlation length (mm).
Both are required, since they describe the part. ``--seed`` seeds the maps
(default 0, so a repeat run gives the same study).
Each study writes ``porosity_fe_uq_<loading>_<config>_<Vp>.json`` (format
``porosity-fe.fe-uq``): the statistics of the stiffness knockdown and the
first-ply-failure load factors against the uniform field's, and the ranking
of the inputs that drive them. ``--uq`` results now also rank their scattered
inputs (``sensitivity``), and the summary line names the input that drives
each mode's failure stress. The ``--uq-...`` options need ``--uq``.

.. code-block:: bash

   porosity-analyze --vp 0.03 --fe-uq compression --porosity-cov 0.5 \
       --correlation-length 5 --fe-uq-samples 30 --seed 1

``--open-hole DIAMETER`` runs ``--fe compression`` / ``tension`` (and
``--fe-uq``) on the open-hole coupon of ASTM D5766 / D6484
(:meth:`~porosity_fe.CompositeMesh.for_open_hole`; ``--open-hole-width``,
default 36 mm, three widths long). The FE JSON gains an ``open_hole`` block,
and the summary line gives the stress concentration against Lekhnitskii's
orthotropic plate with Tan's finite-width correction. With ``--fe`` and
``--point-stress-distance D0`` (mm, the material's, no default) the block and
the line add the Whitney-Nuismer point-stress factor (see :doc:`theory/fe`,
"Open-hole coupons"). ``--fiber-fracture-energy G`` (N/mm, in the sense of the
load; measured, no default) adds the strength of the coupon with its hole
beside the void-free one's, by progressive failure with crack densities, in
``porosity_open_hole_strength_<load>_<config>_<Vp>.json``. It takes minutes for
a few plies: give one repeat of a repeated layup. Its mesh reads 5 to 7 % (in
compression up to 10 %) above
the converged strength (see :doc:`theory/failure`, "Strength of a coupon with a
hole").

.. code-block:: bash

   porosity-analyze --vp 0.03 --layup "[0/45/-45/90]_s" --fe tension \
       --open-hole 6 --point-stress-distance 1

``--plies SPEC`` gives the FE solve a hybrid laminate (a
:class:`~porosity_fe.PlyStack`): comma-separated blocks
``NAME[*COUNT][@MM]``, bottom ply first, each ``COUNT`` plies of the preset
``NAME`` (or of the ``--material-file`` material, by its name) ``MM`` thick
(default the material's ply thickness). ``--layup`` gives the angles, tiled
to the plies. The run is FE only, ``--fe``, ``--fe-uq``, ``--envelope`` and/or
``--progressive`` (and, for plies of one material that differ in thickness only,
``--material-cards``; with ``--open-hole`` if wanted): there is no empirical sweep, whose laws knock
down one material's strength, and the single-material options
(``--material``, ``--t-ply``, ``--required-knockdown``, ``--uq``,
``--plots``, ``--buckling``, ``--delamination``, the
fatigue and environment options) are refused. The FE JSON gains a
``ply_stack`` block (see :doc:`theory/fe`, "Hybrid laminates").

.. code-block:: bash

   porosity-analyze --vp 0.02 --plies "glass_epoxy@0.2,T700_epoxy*6,glass_epoxy@0.2" \
       --layup "[0/45/-45/90]_s" --fe tension

.. argparse::
   :module: porosity_fe.cli
   :func: _build_arg_parser
   :prog: porosity-analyze

validate_porosity
-----------------

Runs every bundled experimental dataset (``validation/datasets/*.json``)
through the empirical pipeline and writes ``validation_master_report.png``
and ``validation_detail_report.md``. The run summary prints the
property-weighted and point-weighted mean absolute error of the strength
and modulus datasets. The interlaminar toughness datasets (``G_Ic``,
``G_IIc`` blocks) go through the porosity-toughness law instead
(:func:`~porosity_fe.toughness_knockdown_factor`, uncalibrated placeholder
coefficients) and are reported apart: their own summary lines, and their
own section of ``validation_detail_report.md`` with the test stage and
starter crack of each entry. They never enter the headline MAE or the PNG
(see :doc:`theory/delamination`, "Porosity and toughness").

The run also writes parity figures, predicted against measured with one
panel per property: ``validation_parity_strength_modulus.png`` and
``validation_parity_toughness.png`` (and ``validation_parity_fe.png`` with
``--fe``). Every scored data point is a dot coloured by its void content;
the line is 1:1, perfect agreement, and the band ±10 % of the measured
value. Each panel gives its MAE by point and averaged by dataset, the share
of points inside the band and the dataset that is furthest off. The detail
report lists the figures; ``--no-parity-plots`` skips them. In Python,
``validation.validate_all.generate_parity_plots`` writes them and
``parity_points`` returns the plotted pairs. A standalone
executable of this command is built from ``ValidatePorosity.spec`` with
PyInstaller and attached to each GitHub release.

``--fe`` also runs the FE solver against the strength and modulus
datasets, one analysis per data point of the test each property comes from
(about a minute for the bundled datasets). It prints the FE mean absolute
error, overall and for the moduli and the strengths beside the empirical
pipeline's, and adds an "FE path" section to
``validation_detail_report.md``. The headline MAE and the PNG do not
change. Over the bundled datasets the FE moduli are off by 6.4 %, as
laminate theory is, and the FE strengths by 12.3 %, about
the empirical pipeline's 12.7 %. Both use the same strength coefficients, so
this shows that the FE path reproduces them and is not an independent check;
the report says so.

``--fe-strength stiffness`` (with ``--fe``) runs the FE solver with the
uncalibrated strength heuristic that was the default before 1.3.0
(``FESolver(strength_degradation='stiffness')``; :doc:`theory/failure`,
"Stiffness heuristic"). Its strengths are off by 21.2 %; the moduli do not
change.

The tension, compression and shear strengths of ``--fe`` are the ultimate loads of the
laminates, which is what the tests measured: progressive failure after the first ply,
with gripped edges (a research method, :doc:`theory/failure`). The interlaminar shear strength is the
first-ply-failure load of the short beam. ``--fe-first-ply`` compares the coupon strengths with
the load at which the first ply fails instead. That takes the tension error from 8.9 % to
12.5 % and all the strengths to 12.9 %, because a laminate with plies across the load
survives that failure. ``--fe-ultimate`` names the default.

``--fe-criterion`` (with ``--fe``) sets the failure criterion: by default maximum stress for
the ultimate loads and Tsai-Wu for the first-ply failures. Tsai-Wu does not say which mode
fails, so ``--fe-criterion tsai_wu`` needs ``--fe-first-ply``. ``--fe-criterion larc04`` predicts the four
compression datasets to 12.9 % from the shear law, with no coefficient
fitted to compression data (:doc:`theory/failure`, "LaRC04").

Exit codes: ``0`` when the report was written (datasets that failed to
load are listed as ``[ERROR]`` in the summary), ``2`` when the datasets
directory or the validation module could not be found.

.. argparse::
   :module: validate_porosity_cli
   :func: _build_arg_parser
   :prog: validate_porosity
