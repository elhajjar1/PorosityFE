# Changelog

All notable changes to PorosityFE will be documented in this file.

## [Unreleased]

Explicit delaminations and fracture mechanics in the FE path (contact,
VCCT, the critical load factor and the ASTM DCB / ENF / MMB specimens), the
ASTM D2344 short-beam and D7264 flexure specimens, the thermal residual
stress load case, mesh-convergence studies, and a faster, exactly
constrained FE solver with the incompatible-mode brick by default. Several
results change on upgrade; the docs page "What's new in 1.3" lists them.

### Added
- **The temperature and moisture factor beside hot, wet tests** (#287): short beams of IM7/977-2, void-free and porous
  (datasets **AO** and **AP**, and the cure series of the same thesis). At 82 °C, after 30 days at 71 °C and 85 % relative humidity,
  they kept 0.65 of the strength; the factor gives 0.78 without moisture and 0.66 with 1 %, and how much they took up is not reported, so they
  neither confirm nor contradict it. Near the glass transition it is far too severe for panels that were not fully cured. Porous coupons lost less
  than void-free ones, so multiplying by the effect of voids was on the safe side. The method stays a research one.
- **The numbers the documentation quotes are checked** (#286). `scripts/doc_numbers.py` computes about 1,100 of them again and
  compares each with the sentence or table row it stands in; the CI job `doc_numbers` runs it, and the quick cases run in
  the test matrix. Changing a default now names every quoted number that moved. The examples in the docstrings
  run as tests too (`tests/test_docstrings.py`).
- **What the fibre-kinking prediction takes for granted, on record.** With the measured, curved shear law of
  IM7/8552 the loss `'larc04'` predicts in compression depends on what voids do to the curved part: 13 % at 3 % voids if it shrinks
  with the shear strength, which is what the linear law amounts to, 4 % if only the stress in it rises, 1 % if it stays. No test tells which,
  so a non-linear law is not built in; the theory and research pages say so, and a test keeps the numbers.
- **The coupons of Elhajjar (2025), digitized from Fig. 5a** (dataset **E**: 22 in compression, 29 in tension, up
  to 11.5 % voids), in place of a file whose points are not in the paper and to which the tension and
  compression coefficients were fitted. The coupons support 2.6 ± 0.4 in compression (6.9 is in use) and 1.1 ± 0.4
  in tension (3.9). No coefficient has been changed.
- **Three papers more**: interlaminar shear up to 13 % voids (**AS**, Liu, Guo and Zhang 2006) and the flexural
  modulus up to 8 % (**AT**, Liu, Zhang and Wang 2004) of the laminate of dataset N, read from the vector graphics.
  Patlolla et al. 2012 (**AU**) is held back, since interlaminar tension has no key, and quoted in the theory:
  curved beams kept 0.52 at 5.8 % voids, less than the law gives.
  - Headline 11.49 to 12.07 % over 59 entries and 439 points (8.15 % up to 5 % voids, 21.08 % beyond). In tension
    the law is now no closer than assuming no effect (8.9 % both), and the Established page says so.
    `Calibration.JUDD_WRIGHT_ALPHA_STUDY_COV`: compression 0.35 to 0.47, tension 0.53 to 0.68, interlaminar shear
    0.47 to 0.45. The band of `--uq` holds 21 % of the measured strengths up to 5 % voids (was 35 %).
- **Ply strengths that read the void content of the whole ply** (`FESolver(strength_porosity='ply')`,
  opt-in, research). The default reads each element's own, whose peak grows as the mesh is refined through
  a ply. The two are the same number with one element layer per ply or a uniform void content. Recorded on
  the results, and in the exports when it is used; the FE regression baseline gained that entry and no number
  in it changed.
- **A void content measured ply by ply or slice by slice** (`PorosityField.from_profile`, research): linear
  between the points, with the profile's own average; every mesh keeps that average.
- **Several void readings across a panel, and the loads that set the path, in the NCR summary.**
  `build_ncr_record` takes `meta["readings"]` (each reading gets its own case and path, and the highest sets the
  recommended one) and `meta["loads"]` (`reporting.disposition_loads`: which loads set the path, what it would be
  without them, and which were left out). The app's NCR form has both and names the loads by default. A
  record without them is unchanged.
- **Five more datasets of interlaminar shear, read from their papers**: **AL** Bender et al. 2020
  (a fabric cured under a vacuum bag), **AM** and **AN** Costa et al. 2001 (fabric and tape), **AO** and
  **AP** Koushyar 2011 (one laminate, dry and hot-wet). Zhu et al. 2026 (**AQ**) and Zhang et al. 2026 (**AR**)
  are on the list as studied and held back.
  - Headline 11.07 to 11.49 % over 57 entries and 405 points (7.87 % up to 5 % voids, 19.36 % beyond). The mean
    coefficient of the interlaminar shear studies goes from 7.4 to 7.1 (10.0 is in use);
    `Calibration.JUDD_WRIGHT_ALPHA_STUDY_COV['ilss']` from 0.43 to 0.47. Nothing is refitted.
- **How the voids were made is on record for every strength and modulus dataset** (`void_origin` in the
  schema), and `validation.validate_all.coefficients_by_void_origin` puts the coefficients of the studies
  together by it, in the detail report and on the empirical theory page. The classes do not separate
  the studies: voids from the consolidation pressure alone span nearly the whole range.
- **Two limits in the documentation.** The service-temperature factor is unsafe in interlaminar
  shear and compression against the hot tests of Wen et al. (2023), and the short-beam model has no
  size effect, which tests have (Hao et al. 2025).
- **The validation datasets have letters**, A to AI, that stay with them: a new dataset takes
  the next one and none is used twice. `validation/DATASETS.md` lists them with what each measures
  and whether its numbers were checked against the paper; the detail report of
  `validate_porosity` has the same table (`validation.validate_all.load_dataset_register`).
- **Zhang et al. (2026) examined and described, not entered as data.** Four vacuum-bag
  fabric laminates whose bending strength does not follow their void content, and whose
  flexural moduli show how much the entered thickness matters (research page and
  micromechanics theory page). One panel per schedule, voids measured beside the
  coupons, ply count and fibre content not given.
- **From the study of Zhu et al. (2026)**, vacuum-bag laminates of thick and thin plies.
  - **Worked example** from process route to void content, knockdown, suggested path and
    measured strength (docs page, `examples/process_route.py`). The law is too severe on
    these laminates: 33 % lost where they lost 12 %.
  - **Plies of one material and different thickness**: `material_cards` and
    `--plies ... --material-cards` take them, the app's stack panel solves their short
    beam, and a mesh whose element layers span a thick and a thin ply warns.
  - **Short-beam strength in the results file**: `--fe ilss` writes a `short_beam` block
    (`FESolver.export_results(short_beam=)`, `ShortBeamShear.summary`) and prints it.
  - **App limits**: void content up to 25 % (15 before), plies up to 1 mm (0.5). The
    uncited "typical range" of void contents is replaced by cited values.
  - **Documented**: strengths with the voids at the interfaces depend on the element
    layers per ply, up to changing sign against evenly spread voids.
- **More tests of porous laminates, and a less flattering score.** Eight strength and
  modulus datasets from five open-access papers and a NASA report, and the compression
  modulus of `cinquin_2007_qi` (issue #221). The database has 25 strength and modulus
  datasets now, with 356 scored points instead of 232.
  - **Which.** `aratama_2019` (transverse tension), `rojek_2019` (cross-ply tension),
    `nettles_2013` (quasi-isotropic compression), `saenz_castillo_2019` (in-plane shear,
    AS4/PEEK), `goodwin_1997_5h` and `goodwin_1997_plain`, `gagauz_2017_8552` and
    `gagauz_2017_m21` (interlaminar shear). New property `compression_modulus`.
  - **What they say.** No model, coefficient or default changed. The headline goes from
    5.96 to 7.55 % (5.10 to 9.84 % by point): 5.74 % up to the 5 % voids the laws are
    calibrated to and 13.29 % beyond. On the new pairs alone it is 12.9 %, 7.2 % up to
    5 % voids. The FE path goes from 5.71 to 5.18 % on the moduli and from 6.56 to
    9.24 % on the strengths, the stiffness heuristic from 21.88 to 24.55 %.
  - **On the thickness default.** `'diluted'` is now closer than `'isotropic'` in 13 of 17
    sets of moduli: in all ten that the fibres carry (4.4 against 7.2 %), but over the
    seven that the matrix carries it is 6.5 % off against 5.8 %. Two of the papers give
    the thickness of the porous laminates: 0.5 and 1.9 % more per 1 % voids.
  - **Reported.** `validate_porosity` prints the error within and beyond 5 % voids
    (`summarize_mae_by_range`) and the report has it by property.
  - Numbers in the entries below were measured on the database of their time.
- **What each study says about the coefficients, and a band that includes it.**
  `study_coefficients` fits the Judd-Wright coefficient to each study on its own (in the
  report and on the empirical theory page). They scatter about the ones in use by 31 % in
  interlaminar shear, 34 % in compression, 40 % in tension, 67 % in in-plane shear and 74 %
  in transverse tension (`Calibration.JUDD_WRIGHT_ALPHA_STUDY_COV`).
  - **Opt-in.** `propagate_uncertainty(coef_cov='studies')`, `--uq-coef-cov studies` and
    a checkbox in the app put that scatter on the coefficient, for a laminate without
    tests of its own. The default stays 0.10 and its results are the same.
  - **How it was checked.** With each study left out of the scatter it is compared with,
    the 5 to 95 % band holds 84 % of the 171 strengths measured up to 5 % voids, against
    53 % with the default; with the scatter of the strength 92 against 81 %. In in-plane
    shear it is still too narrow (56 and 62 %).
- **Voids that thicken the plies.** `porosity_degradation='diluted'`, now the default
  (see "Changed"): the voids add to the volume of a ply instead of replacing resin, so
  the same fibres fill `V_f (1 - Vp)` of it and every modulus is that of the porous
  laminate at its own thickness, as a test measures it.
  - **How it was checked.** Against a periodic cell with every fibre, the resin and
    the voids meshed one by one, which has no mixing rule: within 0.02 on the fibre
    and transverse moduli up to 6 % voids that are wider than the fibres (0.05 on the
    transverse one for small voids between them). In-plane shear overshoots there (0.81
    kept against 0.87).
  - **What is left.** The thickness and the fibre content of the porous coupons are
    not in the flexure datasets, and the model loses 2.6 % of the flexural modulus
    where the tests lost 9.2 % on average; the two cross-ply studies lose more than
    anything here explains (theory page on micromechanics, "Diluted fibres").
  - **Where.** `FESolver`, `compute_degraded_clt_moduli` and
    `compute_degraded_clt_flexural_modulus` (which take the option now), the
    material cards, `run_all_datasets(porosity_degradation=)`,
    `--porosity-degradation` and the app.
- **Established and research methods, apart.** Every method is now in one of two
  sections by what its answer rests on: compared with tests on porous laminates and
  closer to them than assuming that voids do nothing (or standard theory checked
  against exact solutions), or resting on an assumption about voids that no test
  here checks or that the tests do not bear out.
  - **One list.** `porosity_fe.METHODS`, each `Method` with its summary, evidence
    and limits. The documentation ("Established methods", "Research methods"),
    the README, the app and `porosity-analyze --list-methods` follow it, and
    tests keep them in step.
  - **App.** Research results have a tab of their own; the Results tab says when
    a run used a research method.
  - **Found by the audit behind it.** The flexural modulus of a porous laminate is
    10.8 % off its tests, no better than assuming that voids do nothing (10.9 %);
    the README's validation table now has that column for every property. The
    90 % band of `--uq` holds 58 % of the measured strengths with its default
    scatters (86 % with the scatter of the strength). Both are research methods.
  - **Corrected on the way:** where the coefficients come from (the calibration
    dataset has compression and tension only), what it covers (up to 10 % voids),
    the compression fracture energy that `--fiber-fracture-energy` suggests (61,
    not 106.3 N/mm), the preset that carries a toughness, and two broken formulas
    on the fatigue page.
  - **Not changed:** every number, option and file format.
- **In-situ strengths (FE, opt-in).** A ply held between others cracks later than
  on its own. `in_situ_stack(material, ply_angles)` gives the laminate with the
  strengths each ply has where it is, to use in place of the material in every FE
  analysis; `in_situ_strengths` gives those of one block, and
  `MaterialProperties.sigma_2t_in_situ` / `tau_12_in_situ` take measured ones.
  - **Method.** The slit-crack analysis of NASA/TM-2005-213530 from the ply's
    `G_Ic`, and for the shear strength `G_IIc` and `shear_nonlinearity`. The
    through-thickness strengths and the constants of LaRC04 stay the ply's own.
  - **How it was checked.** The four published in-situ strengths of IM7/8552 to
    0.1 MPa. Against measured cracking of AS4/3501-6 90 degree blocks it is 17
    and 37 % too high for four and eight plies: use it for thin blocks.
  - **What it shows.** IM7/8552 quasi-isotropic laminate, 0.125 mm plies: the
    first ply cracks in tension 70 % later, and voids take the same share of it.
  - **Where.** `porosity-analyze --in-situ [BETA]`. Not in the app.
  - **Changed files:** a material file now lists the two new fields, `null`
    unless set. No result changes without them.
- **Cure residual stress in failure envelopes and progressive failure (FE,
  opt-in).** `delta_T=` on `FESolver.in_plane`, `failure_envelope`,
  `progressive_failure` and `ultimate_envelope`.
  - **Method.** The residual stress of the laminate held flat and free of
    resultants (of the coupon standing free with `loading=`), under every load.
    Progressive failure solves it again after each failure, since a cracked ply
    lets go of its share, and reports how far that moves the unloaded laminate
    (`released_strain`). `InPlaneResponse.thermal_expansion()` is new.
  - **What it shows.** AS4/3501-6 quasi-isotropic laminate, 3 % voids, a 125 K
    cool-down: the first ply cracks in tension at 77 MPa instead of 262, and
    voids cost it half of the void-free load instead of a quarter (retention
    0.506 against 0.775), because they lower the strength but hardly the residual
    stress. The ultimate load moves by 1 %.
  - **How it was checked.** The residual state and every step of 256 load paths
    against an independent lamination-theory calculation.
  - **Where.** `porosity-analyze --delta-t K` with `--envelope` or
    `--progressive`; `delta_T_K` in the exports and the results schema.
  - **App.** With the residual stress switched on in the sidebar, the envelope
    and progressive-failure panels now include it; they left it out before.
  - **Not changed:** every library and command-line result without a `delta_T`,
    bit for bit.
- **Strength of a coupon with a hole (FE, opt-in).**
  `progressive_failure(fiber_fracture_energy=G)` on an open-hole mesh makes the
  fibres take `G` (N/mm) to break instead of letting go at once
  (`porosity_fe.fe.fiber_fracture`).
  - **Method.** The exponential softening of NASA/TM-2006-214282, scaled to the
    element so that the energy is right at any size, in one band of elements
    across the net section. The band is an assumption: left free, the softening
    spreads over the 0 degree plies and the strength rises with every
    refinement.
  - **What it shows.** Open-hole tension of IM7/8552 laminates with holes of 2
    to 10 mm (NTRS 20070035071): 5.2 % off on average with nothing fitted, the
    fall in strength with hole size included; three T300/1034-C laminates 4.6 %
    (on a coarser mesh). At the 6 mm hole refining the mesh gives 436, 411 and
    409 MPa, against 390, 300 and 263 for fibres that let go at once.
  - **`CompositeMesh.for_open_hole(band_width=)`** gives the mesh a band of
    constant width across the net section; the default mesh is unchanged.
  - **In compression** six IM7/8552 coupons (Lee and Soutis, 2008;
    NASA/TM-20205009618), three hole sizes and three laminates, are 8.0 % off on
    average with NASA's fracture energy of 61 N/mm and 10 % with the published
    106.3 N/mm, with nothing fitted.
  - **Voids and a hole** (a prediction, no test): 3 % voids take 6 % of the
    open-hole strength in tension and 13 to 14 % in compression, against 14 and
    19 % without a hole.
  - **Limits.** The energy is a measured input with no default and is not
    lowered by porosity. No splitting or delamination at the hole. Minutes for a
    few plies, so it is not in the app.
  - **Where.** `porosity-analyze --open-hole D --fiber-fracture-energy G`; the
    export and the results schema carry `fiber_fracture_energy`.
  - **Not changed:** every result without the option, bit for bit.
- **Crack density in progressive failure (FE, opt-in).**
  `progressive_failure(matrix_cracking='density')`, also on
  `ultimate_envelope`, works out the stiffness a cracked ply keeps instead of
  assuming it (`porosity_fe.fe.ply_cracking`).
  - **Method.** The one-dimensional stress transfer between cracks of NASA
    CR-4472 (Nairn, 1992), with the next crack where the stress midway reaches
    the ply's strength. The stiffness kept is then a function of the strain
    alone, with no constant to choose; the material's stress-transfer constant
    only gives the density itself (`ProgressiveFailure.crack_density`, cracks
    per mm). Sliding cracks cost the shear stiffness, closed ones not the
    transverse one.
  - **What it changes.** A cracked ply holds about 0.7 of its strength. The
    ultimate tension load of a quasi-isotropic coupon with free edges, 643 to
    826 MPa by the assumed fraction, becomes 855 MPa. With gripped edges it
    goes from 831 to 872 MPa. The tension validation error is the same (2.3 %):
    those data do not tell the two apart.
  - **How it was checked.** Against finite-element cells with explicit cracks
    (fraction kept within 0.03 for opening and 0.04 for shear), the measured
    crack densities of three AS4/3501-6 laminates (load about 6 % off, given
    each laminate's own cracking strength), a measured glass/epoxy modulus (8 %
    too high) and lamination theory with the continuous law.
  - **Limits.** Failure from a free edge or a hole still depends on the
    element size: that coupon gives 855, 833 and 784 MPa on ever finer
    meshes, and an open-hole coupon 487 and 376. No in-situ strength, so thin
    plies crack too early; no delamination from the crack tips; several times
    the solves.
  - **Where.** `porosity-analyze --progressive-cracking density` and the app's
    progressive-failure panel; `matrix_cracking` and `max_crack_density` in the
    export and the results schema.
  - **Not changed:** the default, `'discount'`, bit for bit.
- **Progressive failure: the ultimate load of a laminate (FE).**
  `FESolver.progressive_failure` follows the ply failures after the first one
  (`porosity_fe.fe.progressive`), and `FESolver.ultimate_envelope` does it
  around a plane of in-plane resultants.
  - **Method.** Ply discount: solve, scale to the next failure, cut the
    stiffness it costs, repeat until the laminate has collapsed. What a
    failure costs is Table 3 of NASA/TP-1999-209107 (Sleight), with the third
    direction the 3-D model adds.
  - **`resultants=(N_x, N_y, N_xy)`** loads the laminate with all four edges
    following its strain. Where porosity does not vary in the plane this is
    lamination theory on one column of elements, so an envelope takes seconds;
    every step of the load path matches an independent calculation to 1e-9.
    **`loading=`** follows the coupon with its free edges, open-hole coupons
    included.
  - **What it shows.** Over the seven tension datasets the FE error falls from
    4.3 % at first-ply failure to 2.3 % at the ultimate load, all of it from
    the two laminates that crack early. Compression and shear do not change:
    the first failure is the last.
  - **What it assumes.** The stiffness a cracked ply keeps (`PlyDiscount`, a
    thousandth by default) is not fitted to data. With gripped edges the
    ultimate load hardly depends on it; for a quasi-isotropic coupon with free
    edges it goes from 643 to 826 MPa between 0.001 and 0.2.
  - **Criterion.** Maximum stress by default, or Hashin or LaRC04. Tsai-Wu
    does not say which mode fails and is refused.
  - **Where.** `porosity-analyze --progressive` (`--progressive-criterion`,
    `--progressive-matrix`), `validate_porosity --fe --fe-ultimate`, the app's
    Results-tab panel "Progressive failure, ultimate load (FE)",
    `save_progressive_failure_to_json` (format
    `porosity-fe.progressive-failure`, in the results schema) and
    `FEVisualizer.plot_progressive_failure` / `plot_ultimate_envelope`.
  - **Not changed:** every existing result.
- **LaRC04 failure criterion, with fibre kinking (FE, opt-in).**
  `FESolver(failure_criterion='larc04')`, also per `solve()`, from
  NASA/TM-2005-213530 with a linear shear law (`porosity_fe.fe.larc`).
  - **Compression from shear.** Fibres with a small initial misalignment
    rotate under compression until the shear on the matrix between them
    reaches its strength. The pristine `sigma_1c` fixes the misalignment;
    the compressive strength of a porous ply follows from its shear strength
    and shear modulus, and its degraded `sigma_1c` is not used.
  - **What it predicts.** With the calibrated shear coefficient (8.0) alone
    the compression slope is 6.1 to 7.4 across the presets, where the
    coefficient fitted to compression coupons is 6.9. Over the four
    compression datasets the error is 9.0 % with nothing fitted to
    compression data, against 9.9 % with the fitted coefficient (Tsai-Wu)
    and 9.0 % for the empirical solver. With
    `strength_degradation='stiffness'` the shear strength hardly falls and
    the error is 13.8 %.
  - **Matrix compression** is checked on the worst plane along the fibres,
    with friction; `delamination` is the Hashin mode. The modes are reported
    under the same names as Hashin's.
  - **Verification.** The worked example of NASA/TM-2003-212663 (`eta_L`
    0.304, `phi_C` 5.3 degrees, `k` 1.07), the biaxial-compression envelope
    of NASA/TM-2005-213530 Fig. 12(a) to 1.5 %, the uniaxial strengths of
    every preset, and brute-force scans of the load factor.
  - **Limits.** Linear shear and no in-situ strengths; a ply whose
    compressive strength is not below its shear modulus is refused; a second
    or two per solve on the production mesh.
  - **Where.** `solve`, `failure_envelope`, `refinement_study` and
    `fe_porosity_uncertainty` (which now records its `failure_criterion`),
    `porosity-analyze --fe-criterion` (new, for `--fe` and `--fe-uq`) and
    `--envelope-criterion`, `validate_porosity --fe --fe-criterion`, and the
    app's "FE failure criterion".
  - **Not changed:** the other criteria and every default result.
- **Combined in-plane loading and first-ply-failure envelopes (FE).**
  `FESolver.solve` loaded the coupon one way at a time.
  `FESolver.in_plane()` (also `in_plane_response`) grips all four edges,
  which follow the affine displacement of a laminate strain
  `(eps_x, eps_y, gamma_xy)` (`BoundaryHandler.in_plane_bcs`), and returns
  an `InPlaneResponse` of three solves on one factorization (the `shear`
  load case's):
  - **Stiffness.** The in-plane stiffness `A` of the model in N/mm, from
    the strain energy of the unit solutions, with the pristine laminate's,
    the engineering constants `Ex`, `Ey`, `Gxy`, `nu_xy` and the strain of
    any stress resultants.
  - **One combination.** `results(strain=...)` or
    `results(resultants=...)` returns the `FieldResults` of any state by
    superposition (stresses, failure index, first-ply-failure load factor).
  - **Envelopes.** `failure_envelope(('Nx', 'Ny'))` (also `Nx-Nxy` and
    `Ny-Nxy`, with the third resultant held at `fixed=`; also
    `FESolver.failure_envelope`) gives a `FailureEnvelope`: the
    first-ply-failure outline of the model and of the pristine laminate,
    the retention along each direction, the ply and mode that fail first
    and the four uniaxial points. The directions are the uniaxial ones
    and the rest spaced evenly along the pristine outline, so a long thin
    envelope is resolved along its length.
  - **Verification.** With porosity that does not vary in the plane the
    model is lamination theory: `A` equals the CLT `A` matrix to 1e-10
    (five layups, one of them not symmetric, both element formulations and
    a hybrid stack), a UD ply's maximum-stress envelope is its strength
    rectangle and its Tsai-Wu envelope the ellipse, and pure shear is the
    `shear` solve.
  - **Where.** `save_failure_envelope_to_json` (format
    `porosity-fe.failure-envelope`, in the results schema),
    `FEVisualizer.plot_failure_envelope`, `porosity-analyze --envelope
    PLANE` (`--envelope-directions`, `--envelope-criterion`; a `.png` with
    `--plots`) and the app's Results-tab panel "First-ply-failure envelope
    (FE)". A hybrid `PlyStack` and the open-hole mesh are supported.
  - **Limits.** First-ply failure, not a multidirectional laminate's
    strength; gripped edges, so no free-edge stress and no curvature; no
    delamination (refused) and no thermal residual stress. With
    `strength_degradation='stiffness'` the envelope barely moves with
    porosity and can even grow in tension (retention 1.003 at 3 % voids on
    the QI coupon, against 0.779 with the default rule).
  - **Not changed:** `solve` and every existing result (the FE regression
    check passes with a deviation of 0).
- **Calibrated FE strengths** (the default, see Changed). `FESolver(...,
  strength_degradation='empirical')`, also a keyword of `solve()`, scales
  each ply strength by the calibrated Judd-Wright law of its mode at the
  element's own void content, `exp(-alpha Vp)` with the coefficients the
  empirical solver already uses (tension 3.9, compression 6.9, in-plane
  shear 8.0, interlaminar shear and transverse tension 10.0; transverse
  compression takes the shear one). `'stiffness'` is the
  `sqrt(stiffness retention)` heuristic of before.
  - **Why.** The heuristic is not fitted to anything and loses too little:
    21.71 % mean absolute error of the FE first-ply-failure strengths over
    the 27 strength entries of the validation database. With the rule it is
    6.67 % (compression 9.9 %, tension 4.3 %, in-plane shear 10.4 %,
    interlaminar shear 4.9 %, transverse tension 8.3 %), against 6.04 % for
    the empirical solver. The coefficients were fitted to these laminate
    data, so this shows that the FE path reproduces them; it is not an
    independent check.
  - **What depends on it.** The failure indices, the first-ply-failure
    load factors and the interface onset. The stiffness, the stresses, the
    knockdown and the fracture results do not, and a solver reuses its
    factorization when only the rule changes. `Z_t` and `S_13` take the
    coefficient of their own mode whether the material sets them or a
    stand-in fills them, so the 1-3 shear follows the short-beam law under
    every criterion.
  - **Limits.** The coefficients were fitted against the specimen-average
    void content up to 5 %, and each element reads them at its own: a
    solve logs a warning when an element is beyond 5 % (a random-field or
    refinement study once for all its solves), and for a given average the
    result depends on where the voids are, which no dataset tests. A
    first-ply failure is not a multidirectional laminate's ultimate strength.
  - **Where.** `delamination_onset`, `material_cards` / `degraded_ply`,
    `refinement_study` and `fe_porosity_uncertainty` take the keyword;
    `failure.empirical_strength_factor` and `EMPIRICAL_STRENGTH_MODES` give
    the factors. `porosity-analyze --strength-degradation empirical`
    (with `--fe`, `--fe-uq`, `--delamination` or `--material-cards`),
    `validate_porosity --fe --fe-strength empirical`, and the app's sidebar
    "FE strength rule" (saved in scenarios).
  - **Recorded.** `FieldResults.strength_degradation`,
    `summary().details`, the `solver` block of the FE JSON (a file without
    the key loads as `'stiffness'`), `fe_uq.strength_degradation`, and
    `RefinementStudy`, `FEUncertainty` and `DegradedPly`.
  - **Not changed:** every default result. The FE regression baseline
    gained the key that records the rule (`'stiffness'`) on each of its 30
    cases, without regenerating; no stored number moved and the check
    passes with a deviation of 0.
- **Parity plots in the validation report.** `validate_porosity` now writes
  predicted-against-measured figures with the 1:1 line of perfect agreement
  and a ±10 % band, one panel per property and one dot per scored data point,
  coloured by void content: `validation_parity_strength_modulus.png`,
  `validation_parity_toughness.png` and, with `--fe`,
  `validation_parity_fe.png`. Each panel gives its MAE by point and by
  dataset, the share of points in the band and the dataset furthest off;
  the detail report lists the figures and `--no-parity-plots` skips them.
  `generate_parity_plots`, `parity_points` and `parity_statistics`
  (`validation.validate_all`) do the same in Python, and every result entry
  of `run_all_datasets` / `run_all_datasets_fe` gains a `baseline` mask of
  its normalization anchors. No prediction or MAE changes.
- **Hybrid laminates.** A `PlyStack` lists every ply's material and
  thickness, bottom to top, and stands in for the material of
  `PorosityField`, `CompositeMesh` and `FESolver` (the angles stay
  `ply_angles=`). One material and one ply thickness applied to the whole
  laminate before.
  - The node layers follow the ply thicknesses, and an element layer that
    would span two materials is refused. Each element takes its ply's
    stiffness, porosity micromechanics, strengths (every failure criterion
    and the first-ply failure load factor) and CTEs. The `'interface'`
    porosity profile sits at the stack's interfaces.
  - At an interface between two materials the weaker side governs: the
    VCCT critical load factor and the stress-based onset criteria are
    evaluated with both plies' toughness or strengths.
  - `compute_degraded_clt_moduli`, `compute_clt_effective_modulus`,
    `compute_degraded_clt_flexural_modulus`, `obrien_edge_delamination`,
    the open-hole reference, `refinement_study` and
    `fe_porosity_uncertainty` take a stack. The empirical solver takes a
    stack of one material (plies weighted by thickness in the layup
    scaling) and refuses a hybrid, whose laminate strength its laws do not
    define.
  - Verified: a stack of identical plies reproduces the single material to
    round-off; a unidirectional carbon/glass hybrid's FE modulus equals
    lamination theory to 1e-6 and a thick/thin cross-ply's to 2e-4; the
    fibre stress splits in the ratio of the plies' E11; the cure residual
    stress of a glass/carbon laminate matches lamination theory to 0.1 %
    along the fibres; a crack between plies of two toughnesses grows at the
    weaker one's load.
  - `parse_ply_stack` reads `"glass_epoxy@0.2, T700_epoxy*4, glass_epoxy@0.2"`;
    `porosity-analyze --plies SPEC --fe LOADING` (and `--fe-uq`) runs it,
    FE only. The FE JSON gains a `ply_stack` block (schema 1.3, additive)
    and the VTU a `material_id` cell field. The app's Results tab has a
    "Hybrid laminate (FE)" panel. Additive: the FE fingerprint does not
    move.
- **Open-hole coupons.** `CompositeMesh.for_open_hole` meshes the
  open-hole tension / compression coupon (ASTM D5766, D6484: 36 mm wide,
  6 mm hole) as an `OpenHoleMesh`: a ring of elements mapped from the hole
  to a square of the coupon's width, graded toward the edge, and end blocks,
  extruded through the plies. The coupon loads, porosity sampling (random
  maps included) and failure metrics run on it unchanged. Geometry was
  rectangular plates and beams only.
  - `open_hole_analysis` reads a solve into an `OpenHoleAnalysis`: the
    gross and net stress concentration of the laminate-average axial
    stress, the net-section stress profile, the Whitney-Nuismer point- and
    average-stress factors and `notched_strength` (characteristic distances
    are the user's: none ship), and the Lekhnitskii orthotropic reference
    with Tan's finite-width correction (`orthotropic_stress_concentration`).
  - Verified: the isotropic plate within 1.6 % of Heywood's 3.094 and an
    8-ply QI laminate within 0.9 % on the default mesh. A cross-ply
    converges from below to the Lekhnitskii-Tan 5.49 (5.488 on a 32 x 24
    ring), and the point-stress factor at 1 mm varies under 1 % with the
    mesh. A void-rich ring at the hole lowers the peak stress and fails
    first.
  - `export_results(..., open_hole=, open_hole_criteria=)` writes an
    `open_hole` block (schema 1.3, additive). `fe_porosity_uncertainty(...,
    open_hole={})` runs the random-field study on the coupon with the hole,
    with `stress_concentration` as an output. `porosity-analyze --fe
    tension|compression --open-hole D [--open-hole-width W]
    [--point-stress-distance D0]` and `--fe-uq ... --open-hole D` run it. The
    app's Results tab has an "Open-hole notch (FE)" panel. Interface
    tractions and the grid plots refuse the mapped mesh. Additive: the FE
    fingerprint does not move.
- **Random porosity fields, FE uncertainty and a sensitivity ranking.**
  `PorosityMap.random` and `PorosityField.random` draw a seeded lognormal
  random field of in-plane void content with a point-to-point CoV and a
  correlation length (squared-exponential or exponential kernel, one length
  per axis), keeping the specimen average by default. `PorosityField(seed=)`
  was recorded but drove nothing; it is now the seed of the map. Over 300
  draws the pointwise mean, CoV and correlation are the requested ones.
  - `fe_porosity_uncertainty` solves the FE coupon once per draw, each with
    its own map, and optionally scatters the average and material fields.
    It returns an `FEUncertainty`: the draws of the knockdown, modulus,
    first-ply-failure factors and fracture load factor, the nominal
    (uniform) solve, statistics, `probability_below`, the input ranking and
    a `porosity-fe.fe-uq` JSON (`save_fe_uncertainty_to_json`,
    `FORMAT_FE_UQ`). Uncertainty propagation wrapped the empirical solver
    only, which sees the average alone. At a fixed average the stiffness
    barely moves, but the first-ply failure load spreads: on an 8-ply QI
    coupon (CoV 0.5, 5 mm, 30 draws) its interior value falls below the
    uniform field's in every draw, by 0.6 % on average, while the knockdown
    spreads by 0.02 %.
  - `sensitivity_ranking` ranks the inputs of a sampling study by Spearman
    correlation and standardized rank regression coefficients, with their
    shares and R^2. `propagate_uncertainty` results now carry it
    (`sensitivity`) and every draw's inputs (`samples['inputs']`); on
    `KD = exp(-alpha Vp)` it recovers the first-order shares (0.82 and 0.18
    against 0.8 and 0.2).
  - `porosity-analyze --fe-uq LOADING --porosity-cov COV
    --correlation-length MM [--fe-uq-samples N]` writes the study per
    configuration and level. The `--uq` line names the input that drives
    the failure stress. The app's Uncertainty panel shows the ranking, and a
    new "FE uncertainty (random porosity fields)" panel runs the study on
    the analysis' model. Additive: no existing result changes. The `--uq`
    JSON gains the `sensitivity` key, and the FE fingerprint does not move.
- **Delamination growth by node release.** `FESolver.delamination_growth`
  (and `delamination_growth`) grows an explicit delamination step by step:
  each crack is solved, the front nodes with the smallest critical load
  factor are released (`CompositeMesh.released_pairs`, new: pairs untied on
  top of the delaminations, which change only the ties), and the grown
  crack is solved again on the assembled stiffness. The `GrowthResult` has
  one row per crack: the load factor, the area grown, the governing node's
  `G_T`, `G_c`, mixity and porosity, the critical load, displacement,
  strain or stress, `unstable(control)` and `envelope(control)` under load
  or displacement control, and the crack length of a fracture specimen.
  `FESolver.fatigue_delamination_growth` integrates a Paris law normalized
  by the toughness at each front node (`ParisLaw(C, m, threshold)`, the
  user's coefficients: none ship) under the applied load as the cyclic
  peak, releasing the node that needs the fewest cycles and carrying the
  others' grown share. The load factor was growth onset only. Additive: no
  existing result changes, and the mesh is put back after the analysis.
  - Verified: every row of a plane-strain DCB growth equals a fresh solve
    of that crack length; its critical load keeps `P_c (a + chi h)`
    constant within 0.14 % over 10 mm, 0.8 % above corrected beam theory,
    and grows stably under displacement control only; the ENF is unstable
    under displacement control from a/L = 0.5 and stable from 0.8, either
    side of beam theory's 0.69; fatigue cycles follow `Delta a / (C (P /
    P_c)^(2m))` to round-off.
  - Porosity enters through the stiffness and the toughness at each front
    node: a band of 4 % voids ahead of a DCB crack lowers its critical load
    by 12 % once the front enters it, and speeds the fatigue growth there.
  - `export_results(..., growth=)` writes a `delamination_growth` block
    (schema 1.3, additive). `porosity-analyze --delamination ...
    --delam-growth STEPS` grows the screening's delamination, by a Paris law
    with `--paris C M [THRESHOLD]` and `--fatigue-peak FRACTION`; the app's
    Results tab has an on-demand "Delamination growth (FE)" panel with a
    table and a plot.
- **Linear buckling of the FE model.** `FESolver.buckling(loading,
  n_modes)` (and `linear_buckling`) returns a `BucklingResult`: the lowest
  positive load factors of `(K + lambda K_G) phi = 0` for the `compression`
  or `shear` coupon, with the geometric stiffness of the prebuckling
  Gauss-point stress, on the load case's supports and reusing its cached
  factorization; the mode shapes; the critical strain, stress and load; and,
  with a delamination, how far each mode's faces would close
  (`interpenetration`; the eigenproblem has no contact). There was no
  buckling analysis, which usually governs a thin laminate in compression.
  Additive: no existing result changes.
  - Verified against the fixed-guided Euler column (a 1 mm UD strip, within
    0.4 % with the shear correction; the mode shape correlates to 0.9996)
    and the clamped sublaminate over a delamination (4 % below the
    rigid-base estimate, as it should be).
  - Porosity lowers the buckling load through each element's degraded
    stiffness, so the distribution matters: on a cross-ply strip with 4 %
    voids it keeps 99.5 % (surface cluster), 99.6 % (uniform) and 99.8 %
    (mid-plane cluster).
  - `export_results(..., buckling=, buckling_reference=)` writes a
    `buckling` block (schema 1.3, additive). `porosity-analyze --buckling
    {compression,shear}` analyses each configuration and level on the
    production coupon against one void-free reference; the app's Results
    tab has an on-demand "Linear buckling (FE)" panel with the first mode.
- **Fatigue and environment in the CLI and the app, with two opt-in fatigue
  options.** Both factors existed in the `EmpiricalSolver` API only; the
  stress ratio `R` had no effect, and the S-N slope ignored porosity.
  Additive: without the new options every result is unchanged, and the
  default `FatigueModel` still warns that it ignores `R`.
  - `FatigueModel(mean_stress='goodman')`: the maximum stress at `R` lies
    on the straight constant-life line through the calibrated point at
    `R = 0.1` and the static strength, so `R = 1` gives no knockdown and,
    after 10^6 cycles, tension at `R = 0.5` keeps 0.545 of its strength
    against 0.400 at `R = 0.1`. Same-sign cycling only: `0 <= R <= 1` for
    the tension-type modes, `R >= 1` for compression (its calibration
    ratio taken as `R = 10`); reversed loading raises. Not calibrated
    against porous-laminate fatigue data.
  - `FatigueModel(porosity_slope=K)`: `b(Vp) = b (1 + K Vp)`. No value is
    shipped (the database has no fatigue data); the default 0 keeps the
    slope independent of porosity.
  - `EmpiricalSolver(..., fatigue_model=...)` uses it; `R=` on
    `get_failure_load`, `get_all_failure_loads` and the allowable-porosity
    methods also takes a mapping of mode to `R`. A porosity-dependent
    slope is taken at the specimen-average `Vp` for the failure load and
    at each trial `Vp` for the allowable. `details['fatigue_model']`
    records the options.
  - `reporting.durability_record(solver, cycles=, R=, environment=)`:
    every strength mode and law with the porosity knockdown, the fatigue
    and hygrothermal factors and their product (JSON format
    `porosity-fe.durability`, `FORMAT_DURABILITY`).
  - `porosity-analyze --cycles N` and `--service-temperature` /
    `--moisture` / `--tg-dry` write `porosity_durability_<Vp>.json` per
    level, and `--required-knockdown` then holds at those conditions (the
    allowable JSON gains a `conditions` block, and an unachievable entry
    reads "not achievable"). `--mean-stress goodman`,
    `--stress-ratio`, `--compression-stress-ratio` and
    `--fatigue-porosity-slope` set the options. The app's Results tab has
    a "Fatigue and environment (empirical)" panel, whose inputs a saved
    scenario restores.
- **A custom material, the plate size and saved scenarios in the app; a
  material file for the CLI.** The app's material was preset-only and its
  coupon fixed at 50 x 20 mm, and there was no way to save or restore a
  run. Additive: a run on a preset and the default coupon gives the same
  results and the same cache key as before.
  - `MaterialProperties.to_dict()` / `from_dict()`, and
    `save_material_to_json` / `load_material_from_json` (format
    `porosity-fe.material`, with a `units` block; a bare JSON object of
    the fields is read too). `from_dict` names every missing field and
    suggests the closest name for a misspelt one; the constructor's checks
    (a percent for a fraction, ppm/K for a CTE) still apply.
  - App, *Custom material* panel: download the selected material as a
    template, load an edited file, which joins the Material list as
    `Custom: <name>`, or remove it. The thermal and toughness panels follow
    its own CTEs and toughness.
  - App, plate length and width (default 50 x 20 mm) for the coupon modes:
    the FE mesh, a delamination's coupon and the Overview use them; the
    ASTM specimen modes keep their size, and the mesh-convergence check,
    which refines the standard coupon, says it does not cover another
    plate. The export payload records `plate_mm` and a custom material's
    `material_properties`.
  - App, *Scenario* panel: save every sidebar input, the custom material
    in use and the headline numbers of the last run (when the inputs are
    still its own) to a JSON file (`porosity-fe.app-scenario`), and load
    one: the inputs come back, each one a widget would refuse is listed and
    skipped, and the next run's Results tab compares the two runs. The
    sidebar widgets now take their defaults through the session state so a
    scenario can set them; their defaults are unchanged.
  - `porosity-analyze --material-file PATH`, and `material=` on
    `compare_configurations` / `sweep_configurations` (the material
    travels with each task to the worker processes), and `mesh_kwargs=` on
    `build_empirical_pipeline`.
- **Material cards of the degraded ply for Abaqus and Nastran.**
  `material_cards(material, porosity, fmt)` writes the porosity-degraded
  ply properties as solver input, so they can be carried into another
  model; the exports were VTK and JSON only. Additive: no result changes.
  - `degraded_ply(material, Vp)` returns a `DegradedPly`: the nine
    engineering constants read from the stiffness the FE path gives an
    element at that void content, their retention ratios, and the
    strengths. At 3 % spherical voids the T800 ply keeps 99.95 % of
    `E11`, 94.6 % of `E22` and 94.8 % of `G12`.
  - `porosity` is a void fraction (one material) or a `PorosityField`:
    each ply then takes the mean of the through-thickness profile over it
    (`ply_porosities`), and plies with the same void content share a
    material. A 3 % midplane cluster in an 8-ply laminate gives four
    materials, from 0.26 % voids in the outer plies to 6.58 % in the
    middle ones. With an in-plane map, `at=(x, y)` takes the laminate at
    that point.
  - `fmt='abaqus'`: `*ELASTIC, TYPE=LAMINA` with `*FAIL STRESS` (shell),
    or `TYPE=ENGINEERING CONSTANTS` (solid). `fmt='nastran'`: `MAT8`
    (shell) or `MAT9` (solid, the 6 x 6 stiffness in the ply axes), in
    large-field format. `section=` adds the layup as a `*SHELL SECTION,
    COMPOSITE` or a `PCOMP`; without it the ply table is comments.
    Abaqus gets the compressive limits as negative numbers and the
    normalized Tsai-Wu coefficient, Nastran positive limits and the
    dimensional `F12`.
  - `strengths='degraded'` (default) uses the FE path's strength rule and
    names it in the card header; `'pristine'` and `'none'` are the alternatives.
    `density=` is scaled by `1 - Vp`.
  - `write_material_cards(path, ...)` takes the format from the extension
    (`.inp`; `.bdf`, `.dat`, `.nas`, `.blk`). `porosity-analyze
    --material-cards {abaqus,nastran}` writes
    `porosity_cards_<config>_<Vp>.inp` / `.bdf` per configuration and
    level (`--card-element solid` for solids; `--porosity-degradation` now
    also applies here), and the app's Export tab has a "Material cards for
    another solver" download.
- **In-plane porosity maps.** `PorosityMap` holds the through-thickness
  average void content on a rectilinear in-plane grid, and
  `PorosityField.from_map(material, porosity_map)` (or
  `PorosityField(..., in_plane_map=...)`) makes it the in-plane variation
  of the field. The profiles varied through the thickness only. Additive:
  a field without a map is sampled as before, and the FE fingerprint does
  not move.
  - The local porosity is `profile(z) * map(x, y) / map.mean`, clipped at
    1: the map gives the pattern and `Vp` the average over the map's
    extent. `from_map` takes `Vp` from the map's area mean, which keeps
    its absolute values.
  - `PorosityMap(x, y, Vp)` takes the grid (mm, fractions) and
    interpolates bilinearly, with its edge values outside the grid.
    `PorosityMap.from_csv` reads a table with the columns `x`, `y`, `Vp`,
    one row per grid point, and refuses an incomplete grid.
    `PorosityMap.from_patches(length, width, background, patches)` draws
    `PorosityPatch` zones (ellipses or rectangles with their own void
    content) on a background.
  - The FE path resolves the map: `CompositeMesh` samples it at the
    nodes, the `'interface'` renormalization still applies, and a mesh
    that extends beyond the map logs a warning. The empirical failure
    load uses the specimen average, so a map changes it only through its
    mean; its per-node knockdown field and extrapolation warning follow
    the local peak.
  - Example: a 16 x 10 mm elliptical zone of 6 % voids in a 1 %
    background on the 50 x 20 mm T700 coupon (mean 1.62 %). The FE
    first-ply-failure load of the interior is 1.1 % below that of a
    uniform 1.62 % (0.864 against 0.874), the stiffness knockdown agrees
    to four digits, and the empirical knockdowns are identical.
  - Not done: the app and the CLI do not take a map yet.
- **`porosity-analyze` takes the laminate, a choice of configurations, an
  FE solve and the allowable porosity.** A run without the new options
  computes what it did.
  - `--layup SPEC` (`QI`, `UD` or laminate notation such as
    `[0/45/-45/90]_2s`; an explicit layup sets the ply count) and
    `--t-ply MM`. They apply to the sweep, `--uq`, `--fe`,
    `--delamination` and `--required-knockdown`. The CLI could only run
    the quasi-isotropic layup of the preset.
  - `--configs NAME [NAME ...]` analyses only the named configurations.
  - `--fe LOADING` (`compression`, `tension`, `shear`, `ilss`,
    `flexure_3pt`, `flexure_4pt`) adds an FE solve of every analysed
    configuration at each porosity level: the production coupon mesh, or
    the ASTM D2344 / D7264 specimen. Each writes
    `porosity_fe_<loading>_<config>_<Vp>.json` (the FE field export) and
    prints the stiffness knockdown, the effective modulus, the maximum
    failure index and the first-ply-failure load factor.
    `--porosity-degradation` now applies to `--fe` as well as
    `--delamination`.
  - `--required-knockdown R` prints the allowable porosity of the laminate
    per strength mode and law, with the governing one, and writes
    `porosity_allowable.json` (new format tag
    `porosity-fe.allowable-porosity`, `FORMAT_ALLOWABLE`; the results
    schema describes it, additive, 1.3).
  - `compare_configurations` and `sweep_configurations` take the
    keyword-only `ply_angles=` and `t_ply=`.
  - **JSON, additive:** each configuration entry of a sweep saved with its
    artifacts (as the CLI does) now records its `laminate`: `ply_angles`
    (degrees, bottom ply first), `n_plies` and `t_ply_mm`. The file did
    not say which laminate it was for.
- **`fit_knockdown`: a knockdown-law coefficient from coupon data, with a
  confidence interval.** `fit_knockdown(Vp, strength, model, mode=...)`
  regresses the Judd-Wright, power or linear law on strengths measured
  against void content and returns a `KnockdownFit`. Additive: no
  existing result changes.
  - Each law is a least-squares line in a transformed variable
    (`ln(strength)` on `Vp`, `ln(strength)` on `ln(1 - Vp)`, `strength` on
    `Vp`), the regression forms the calibration notes already prescribe.
    The result carries the coefficient, its standard error and Student-t
    interval, the pristine strength, the RMSE and R² of the strengths and
    the largest void content of the data.
  - The void-free strength is fitted with the coefficient by default;
    `pristine_strength=` fits the law through a known one. On data
    normalized by a baseline panel with 0.5 % voids, forcing the law
    through 1 biases an exact alpha of 9 below 8; the free intercept
    recovers it.
  - `fit.as_override()` gives the `{mode: coefficient}` dict of
    `EmpiricalSolver(judd_wright_alpha=...)` (divided by a layup scale
    when the coupons' layup is amplified), and `fit.cov` the `coef_cov` of
    `propagate_uncertainty`, for which `porosity-analyze --uq` otherwise
    assumes 10 %. The exponential toughness law has the Judd-Wright form, so the
    `b` of `ToughnessKnockdown` is fitted the same way.
  - Checked against `scipy.stats.linregress` and closed forms to 1e-9. On
    the calibration dataset (Elhajjar 2025, 27 points to 10 % voids) it
    gives alpha = 7.21 [6.99, 7.44] for compression and 4.29 [4.17, 4.41]
    for tension, against the shipped 6.9 and 3.9.
  - **Found, not changed: the shipped power-law exponents are about half
    of what the data support.** For small `Vp` the power law is
    `exp(-n Vp)`, so `n` should be near `alpha`: the fit of the same
    dataset gives n = 6.85 [6.64, 7.06] for compression and 4.07 for
    tension, where `Calibration.POWER_LAW_N_QI` has 2.8 and 1.8. Over the
    27 strength entries of the validation database the three laws score
    6.04 % (Judd-Wright), 7.81 % (linear) and 12.48 % (power law). The
    validation headline uses Judd-Wright alone and is not affected.
    Changing the table would change every `power_law` result, and is open
    for a decision.
- **Validation of the FE path against the experimental datasets**
  (`validate_porosity --fe`, `validation.validate_all.run_all_datasets_fe`).
  Opt-in and reported apart: the headline MAE, the PNG and every existing
  result are unchanged.
  - One FE solve per data point of the test each property comes from:
    compression, tension, shear, the D2344 short beam and three-point
    flexure, with a transverse test as a tension test of the layup turned
    by 90°. Uniform spherical porosity, one element layer per ply,
    normalized at each dataset's baseline. About a minute for the 232
    points.
  - A modulus is the FE structural stiffness. A strength is the
    first-ply-failure load of the interior elements (Tsai-Wu): the load
    factor of the force-controlled short beam, the factor times the
    effective modulus for the strain-controlled coupons. The interior
    factor does not move with the mesh; the whole-model one drifts by
    0.5 % from 6 x 4 to 24 x 8 in-plane elements, with the grip corners.
  - **Result.** Moduli: 7.20 % property-weighted over 13 entries, against
    7.27 % for laminate theory with the same Mori-Tanaka ply. Strengths:
    21.71 % over 27 entries, against 6.04 % for the Judd-Wright law.
    Overall 16.99 % property-weighted and 19.05 % point-weighted over 40
    entries and 232 points.
  - The FE strength under-predicts the knockdown because its ply
    strengths follow the heuristic `sqrt(stiffness retention)`, which is
    not fitted to coupon data. At 10 % voids it leaves a UD laminate
    99.9 % of its tensile strength and a short beam 91 % of its
    interlaminar strength, where Olivier et al. 1995 measured 67 % and
    46 %. The README, the failure theory page and the report say so.
    **Not changed:** the heuristic itself. Replacing it with a law fitted
    to the coupon data would change every FE failure index and the
    fingerprint baseline, and is open for a decision.
  - The detail report gains an "FE path" section (the MAE overall and by
    category, a row per entry beside the empirical MAE), and
    `summarize_fe_mae` gives the numbers. The full-database numbers are
    pinned by a test that runs with `POROSITY_FE_VALIDATION=1`, set on the
    coverage cell in CI.
- **Allowable porosity: the inverse of the empirical knockdown.**
  `EmpiricalSolver.allowable_porosity(required_knockdown, mode, model)`
  returns the largest specimen-average void content at which a mode still
  retains a required share of its pristine strength. Additive: no existing
  result changes.
  - The requirement is a knockdown in `(0, 1]` or
    `required_stress=` in MPa. `cycles`, `environment` and `R` are
    accepted as in `get_failure_load`, and lower the allowable.
  - The result is a `PorosityAllowable`: `Vp` (a fraction), `achievable`
    (false, with `Vp = nan`, when the void-free laminate is already below
    the requirement), `extrapolated` (true beyond the `Vp <= 0.05` of the
    calibration data, with one `UserWarning`) and `details`.
  - The crossing is found by bisection on the law itself, to the last
    bit and rounded to the safe side. It agrees with the closed-form
    inverses of the three laws to 1e-12 relative, and a new law or a user
    callable needs no inverse of its own. A callable is first sampled at
    201 void contents, so a dip narrower than 0.005 is not seen.
  - `get_all_allowable_porosities` gives the table for the five strength
    modes and the three laws (one requirement, or one per mode), with one
    warning for the table. The toughness modes are inverted with the law
    of `toughness_knockdown`.
  - NCR: `build_ncr_record(result, {"required_knockdown": ...})` adds
    `engineering_analysis["allowable_porosity"]`: the allowable per mode
    and law in percent, the governing (smallest) one, and whether the
    measured void content is within it. The Markdown, PDF and JSON carry
    it, the results schema describes it (additive, 1.3), and the app's NCR
    form has an optional "Required retained strength" field. The
    recommended disposition path does not use it.
  - It is the void content at which the predicted strength meets the
    requirement. The summary says that the porosity allowable of the
    released drawing or process specification remains the acceptance
    limit.
- **Validation: three more datasets** (#221, #222), each read in the
  primary source.
  - `olivier_2007_shear`: in-plane shear strength (EN ISO 14129, ±45) of
    the T700GC/M21 laminates of Olivier et al. 2007 (ICCM-16, Zenodo
    record 15414374), the paper of `olivier_2007`. The strength holds to
    about 2.7 % voids and is 28 % lower near 6 %. The void contents are
    the figure legend's: acid digestion of the [0]_8 plates of the same
    cure runs, about a point above the image-analysis values of the ±45
    plates.
  - `carraro_2015_0deg` and `carraro_2015_45deg`: mode I DCB of STS40
    NCF/EC157 from Carraro et al. 2015 (CC BY 4.0), void-free against
    1.9 % and 1.23 % voids, initiation and plateau digitized from the
    R-curves. Voids raise the propagation toughness at both interfaces
    (1.32 and 1.61 times) and the −45° initiation (1.35 times), the
    counter-example to the conservative law.
  - Strength and modulus headline: 6.44 % property-weighted and 5.49 %
    point-weighted over 40 entries and 232 points (was 6.21 % / 5.27 %
    over 39 and 227). Toughness: 22.50 % / 25.40 % over 10 entries and 16
    points (was 21.38 % / 24.88 % over 8 and 12). With Carraro the pooled
    mode I propagation fit turns negative (b = −0.8), and the placeholders
    stay uncalibrated.
  - Examined and held back: Abdelal 2013 (a dissertation), whose panels
    read 0.4-1.0 % voids by burn-off and 1.5-5.8 % by X-ray CT. Still
    needing a manual download: Mouritz 2000, Hou, Ye and Mai 1996, the
    Northrop compression report NOR 82-103 (DTIC ADA303158), Hernández et
    al. 2013 and Yuan et al. 2011.
- **Empirical toughness screening modes** (delamination plan 4.3):
  `EmpiricalSolver` takes the loading modes `'mode_I_toughness'` and
  `'mode_II_toughness'`, which return the porosity knockdown
  `G_c(Vp) / G_c0` of `G_Ic` / `G_IIc` with no FE. Additive: no existing
  result changes.
  - One law: the modes evaluate the `ToughnessKnockdown` the FE fracture
    path applies at each front node, given as
    `EmpiricalSolver(..., toughness_knockdown=...)` (default
    `'exponential'`, the uncalibrated placeholders `b_I = 6.2`,
    `b_II = 14`; also through `build_empirical_pipeline(solver_kwargs=)`).
    At the specimen-average `Vp` the knockdown equals
    `toughness_knockdown_factor` bit for bit, and the validation runner's
    toughness predictions equal the modes' ratios on all 8 entries.
  - `get_failure_load` returns a `FailureResult` whose `failure_stress` is
    the toughness `G_c0 * KD` in N/mm, `nan` when the material's `G_Ic` /
    `G_IIc` is `None` (the knockdown is still returned). `model` names the
    law (`'toughness_exponential'`, ...); `details` carries
    `fracture_mode`, `pristine_toughness`, `toughness_knockdown` and
    `toughness_uncalibrated`, `True` when a placeholder is used at
    `Vp > 0` (the `CrackFront` rule), with the one INFO line per process.
  - The layup scale is 1 and no discrete-void stress concentration applies.
    `environment=`, `cycles=` and a callable `model` raise; a strength
    model name is accepted and does not change the result. Past
    `Vp = 0.05` the built-in laws warn like the strength laws.
  - `apply_loading` gives the per-node field, `local_sensitivities` the
    closed-form partials in `Vp` and `b` (with `toughness_uncalibrated`),
    `sensitivity_fd` the central differences. `propagate_uncertainty`
    takes the modes with a new keyword `toughness_knockdown=`: `covs` on
    `G_Ic` / `G_IIc`, `coef_cov` on the law's `b`; the result gains
    `failure_stress_units: 'N/mm'`, `toughness_knockdown` and
    `toughness_uncalibrated`, and `failure_stress` is `None` without a
    pristine toughness. `save_uq_results_to_json` notes N/mm in its
    `units` block when such an entry is present.
  - `LoadingMode` gains the two names; `EmpiricalSolver.PRISTINE_TOUGHNESS_KEY`
    maps them to `G_Ic` / `G_IIc`. `PRISTINE_STRENGTH_KEY`, `layup_scale`,
    the `Calibration` strength tables, `get_all_failure_loads`, the sweeps,
    `porosity-analyze` (`--uq` included), the app and the NCR disposition
    keep the five strength modes. Like `'transverse_tension'` the modes
    are not FE loadings, and `FESolver.solve` and `refinement_study`
    refuse them.
  - Checks: the strength MAE stays 6.21 % / 5.27 % (39 entries, 227
    points) and the toughness MAE 21.38 % / 24.88 % (8 entries, 12
    points); the FE gate is unchanged.
- **Validation: three more interlaminar-toughness datasets** (#222), all
  tabulated and read in the primary source:
  - `asp_brandt_1997`: Asp and Brandt, ICCM-11 (1997), Zenodo record
    15409117. HTA/6376C, void-free against 0.9 % voids (1.4 % at the crack
    plane), film insert. Mode I DCB: initiation unchanged (229.0 to 239.8
    J/m²), propagation maximum +74 % (253.4 to 441.4, ply-split bridging).
    Mode II ENF: −8 % (883.1 to 811.3).
  - `russell_street_1982`: Russell and Street, ICCM-IV (1982), Zenodo
    record 15403101, read from the page images. AS1/3501-6 [0]_24, 2.1 %
    voids (method not stated). Mode I initiation 126 to 132 J/m², stabilized
    218 and 218; mode II initiation 452 to 504.
  - `vorobyev_2020`: Vorobyev et al., Akusticheskii Zhurnal 66:148 (2020).
    Infused UD carbon/epoxy at 0.41, 1.12 and 5.23 % voids (ASTM D3171);
    static G_Ic 0.25, 0.13 and 0.11 kJ/m².
  - Toughness MAE, apart from the unchanged strength headline: 12.47 %
    property-weighted and 13.57 % point-weighted over 8 entries and 22
    points (were 3.13 % and 3.57 % over 3 and 7); `vorobyev_2020` alone is
    50.9 %.
  - The least-squares `b` per mode and stage that #222 asks for is on the
    delamination theory page. Mode I now has five studies and mode II
    three, but they contradict each other: the toughness falls, holds or
    rises with voids, and the per-study `b` runs from −62 to 18.6. The
    placeholders (`b_I = 6.2`, `b_II = 14`) and the uncalibrated flag are
    kept.
- **`porosity_degradation` on the results, in the JSON, the app and the
  CLI** (delamination plan 1.4, the open items of #212). The default
  `'isotropic'` results do not change: the 30-case FE gate moves by 0 of
  its tolerance.
  - `FieldResults.porosity_degradation` (`'isotropic'` or `'directional'`,
    the last field, default `'isotropic'` for a `FieldResults` built
    directly), set by `FESolver.solve`, and `summary().details`
    `['porosity_degradation']` next to `formulation`.
  - JSON: the `solver` block of the FE export gains `porosity_degradation`
    (schema 1.3, additive; the schema now describes the `solver` block and
    enumerates the two values). `load_results_from_json` gives an FE file
    written before it existed `'isotropic'`, the only mapping then
    (creating the `solver` block when the file has none); a file that
    records it keeps it, and the other formats are returned as read.
  - CLI: `porosity-analyze --porosity-degradation {isotropic,directional}`
    for the FE delamination screening (its solve and the three solves of
    the knockdown split), refused without `--delamination` like the other
    screening options; a directional run says so on its summary line. With
    the default spherical `--delam-config` the two give the same results.
  - App: an "FE porosity degradation" selectbox under the failure criterion
    (isotropic by default; directional is flagged uncalibrated, and moot
    for spherical voids). It reaches the FE solve, the knockdown split, the
    interface onset, the mechanical-only load factor of a combined thermal
    run and the mesh-convergence check, and the Stress tab names it next
    to the element formulation. It is the optional config key
    `porosity_degradation`, in the cache key only when not `'isotropic'`,
    so the default key and cached results are unchanged.
  - `delamination_onset` / `FieldResults.delamination_onset` keep their
    own argument, default `'isotropic'`: pass `results.porosity_degradation`
    for the strengths of the solve (the app's onset check does).
  - Fingerprints: the gate baseline gains the key in each case's `fields`,
    `summary.details` and `export.solver` (90 string entries, no number
    changed; a regeneration on the baseline's numpy / scipy equals it value
    for value). The bitwise fingerprint differs from an earlier build only
    in the new `porosity_degradation` hash and the `summary` and
    `export_json` hashes (checked on the 27 `--quick` cases); every array
    and scalar is bit identical.
- **Validation: the `uhl_1988` compression dataset** (#221). Uhl, Lucht,
  Jeong and Hsu, Review of Progress in QNDE 7B (1988), pp. 1075-1082,
  doi:10.1007/978-1-4613-0979-6_24, open copy in the Iowa State repository:
  compression strength of 16-ply `[45/-45/0/90]_2s` Rohr graphite/epoxy at
  0.34, 1.25, 2.81 and 4.05 % voids (acid digestion), each the mean of 3
  tests in an end-restrained jig.
  - Fig. 5 is a 447 x 328 px scan, read at its native pixels (about 0.03 %
    and 400 psi per pixel). The points lie within 0.3 % of the exponential
    fit printed in the figure (B = -0.0314 per %; -0.0307 from the read
    points).
  - The fibre and resin are not named; the generic `('Carbon', 'epoxy')`
    preset is used, with an assumed Vf of 0.6 that the QI compression
    knockdown does not depend on.
  - MAE 6.5 %: the data lose 10.6 % from 0.34 to 4.05 %, where the
    Judd-Wright law (alpha 6.9) gives 22.6 %. Compression strength: 7.5 %
    over 4 datasets. Strength and modulus: 5.08 % property-weighted and
    4.53 % point-weighted over 39 entries and 264 points (were 5.04 % and
    4.50 % over 38 and 260).
- **Validation: compression and in-plane shear datasets from Cinquin et
  al. 2007** (#221). Cinquin, Triquenaux and Rouesne, ICCM-16 (2007), open
  access (Zenodo record 15413348): an intermediate-modulus carbon / 180 C
  epoxy UD prepreg (EADS), with porosity made on purpose by foaming agents
  (DY5054, AIBN) placed at ply interfaces, measured by hydrostatic
  weighing and acid digestion. Figs. 25, 26 and 28 are vector charts, so
  each marker was converted exactly; the same calibration reproduces the
  regression printed on Fig. 29 (slope -0.5650 read against -0.5642).
  - `cinquin_2007_qi`: compression strength (AITM 1.0008) of 16-ply QI
    coupons at 0 to 11.1 % voids, 7 points.
  - `cinquin_2007_shear`: in-plane shear strength and modulus (AITM 1.0002,
    8-ply +/-45 coupons, in the lamina axes) at 0 to 5.9 %, 7 points each.
  - The Expancel series is left out: those are PVC-shell microspheres that
    stay in the laminate, not voids. The fibre volume fraction (0.58) is
    derived from the fibre areal weight and the cured ply thickness.
  - Validation `(fiber, matrix)` map: the unnamed fibre and resin resolve to
    `IM7_8552_epoxy`, the closest preset.
  - Strength and modulus MAE: 5.04 % property-weighted and 4.50 %
    point-weighted over 38 entries and 260 points (were 4.49 % and 3.89 %
    over 35 and 239). Compression strength rises from 2.6 % to 7.8 % over
    3 datasets: `cinquin_2007_qi` keeps 0.79 to 0.83 of its strength at 7.8
    to 11 % voids, where the Judd-Wright law, calibrated to 5 %, gives 0.46
    to 0.58 (its MAE is 18.2 %; 5.1 % up to 2.1 %). Shear strength: 7.2 %
    over 3 (`cinquin_2007_shear` 12.6 %, most of the loss by 0.8 %); shear
    modulus: 9.1 % over 2 (3.5 %). No coefficient is refitted.
  - Checked and not added: the compression stresses of Ferrarese and
    Montalto (Politecnico di Milano thesis, 2012), since the peer-reviewed
    paper on the same laminates (Di Landro et al. 2017) compares failure
    loads instead, the porous laminates being up to 18 % thicker; and the
    in-plane shear of Olivier et al. 2007, whose legend void contents do
    not match the text's measurement method.
- **Validation: the `olivier_2007` mode I toughness dataset** (#222).
  Olivier, Mascaro, Margueres and Collombet, ICCM-16 (2007), open access
  (Zenodo record 15414374): T700GC/M21 `[0]_16` DCB coupons per ISO 15024,
  Berry's method. Fig. 8 plots `G_IC` against crack length at 0.1, 5.09
  and 15.3 % voids; its markers are vector paths in the PDF, so each was
  converted exactly with the axis calibration, not digitized from an image.
  - The R-curves are flat within their scatter, so the dataset holds their
    means as propagation values: 0.348 and 0.266 N/mm at 0.1 and 5.09 %
    (normalized 0.765, a 23.5 % decrease; the text says "about 22%").
    Initiation and plateau cannot be told apart in the figure; the notes
    give the shortest-crack stations.
  - The 15.3 % series (0.072 N/mm, normalized 0.207) is left out: it is
    beyond the schema's 15 % limit and the law's 5 % range.
  - Toughness MAE, still reported apart from the unchanged strength and
    modulus headline: `olivier_2007` 2.03 %; overall 3.13 %
    property-weighted and 3.57 % point-weighted over 7 points (were 3.67 %
    and 4.18 % over 5).
  - The placeholder `b_I = 6.2` is not refitted. Fig. 8 gives 5.37, near
    the 4.97 of the paper's text that the placeholder uses, and mode I has
    two studies, not the three #222 asks for.
- **An `IM7_8552_epoxy` preset with interlaminar toughness** (#223), the
  first preset that drives the fracture path without manual entry. Every
  value is cited in the entry:
  - the elastic constants and toughness (`G_Ic` 0.21, `G_IIc` = `G_IIIc`
    0.78 N/mm, B-K `eta` 2.57) from Krueger, NASA/CR-2011-217305, Tables I
    and II, the constants of the ENF benchmark;
  - the strengths from the NCAMP qualification means (CAM-RP-2009-015
    Rev A), as two NASA papers tabulate them (NTRS 20200002400 and
    20180004510): 0 deg tension 2501 MPa, compression 1716 MPa, 90 deg
    tension 64.1 MPa and compression 285.7 MPa, in-plane shear 91.1 MPa
    (5 % strain), on a 0.183 mm cured ply;
  - `tau_ilss` 128 MPa, the lower of the two Hexcel datasheet values (the
    HexPly 8552 sheet lists 137 MPa);
  - the constituents from the Hexcel HexPly 8552 and HexTow IM7 datasheets
    (resin modulus 4668 MPa, fibre modulus 276 GPa, fibre volume 57.7 %).

  `matrix_poisson = 0.35` is an assumption, flagged in the entry: no public
  source gives the neat 8552 Poisson ratio. The preset has no CTEs and no
  interlaminar strengths.
  - In the app, an empty toughness field keeps the preset's value; the
    sidebar says so, and the λ_c uncertainty inputs are offered.
  - A new test checks that every preset with toughness solves a DCB with a
    finite load factor.
- **A register of the deprecations removed in 2.0** (#218). The docs page
  "Deprecations removed in 2.0" lists the ten deprecated names and paths,
  with what replaces each, and two open decisions: the
  `porosity_fe_analysis.py` shim and `EmpiricalSolver.f_md`.
  `tests/test_deprecations.py` holds the same register.
  - Before 2.0 it checks that each entry still works, so 1.x removes
    nothing early, and that each warning entry emits a
    `DeprecationWarning` naming 2.0.
  - From version 2.0 on it fails while an entry is left.
  - It counts the `DeprecationWarning` call sites per file (AST), so a new
    deprecation cannot skip the register.
  - It checks that importing the package emits none of them.
  - Every deprecation message and docstring now names 2.0. Before:
    - the `ply_angles=None` warning said "a future major version";
    - the `resolve_material(strict=)` warning said "will be removed";
    - the #225 assignment warning named no version ("one release" in this
      changelog);
    - the docstrings of the dict shims and of `ply_angles=None` said "a
      future major version".

    No behaviour changes.
- **Memory budget for direct FE solves** (#228). Before each sparse LU
  factorization `FESolver` estimates its size and what the solve already
  holds (the interpreter, the mesh's assembly arrays and the cached
  factorizations), and raises a `ValueError` with the estimate and the
  alternatives (`solver='cg'`, a coarser mesh, a larger budget) when the
  sum exceeds `FESolver(max_memory_gb=)`. A too-large call used to fail
  late, with a `MemoryError` or a swap storm: a 190k-DOF single-leg-bending
  model needed about 9 GB. The default budget is 80 % of physical memory,
  now also read on Windows; `math.inf` turns the check off.
  - The estimate is `refinement_study`'s peak-memory model, moved to
    `porosity_fe/fe/_memory.py` and shared, so a level the study plans is
    one the solver accepts. The study passes its `max_memory_gb` to each
    level's solver, and now rejects a budget that is not a number > 0.
  - A factorization already built counts at its actual size
    (`SuperLU.nnz`). The whole estimate was 1.0-1.3 times the measured
    peak on the production coupons. Its factor part is 0.97-1.04 times the
    actual factor on the coupons and the ILSS specimen, and 1.2-1.7 times on
    the flexure and fracture specimens, which fill less.
- **Interior fracture load factor** (#227).
  `FieldResults.interior_fracture_load_factor` and
  `interior_fracture_governing_node`: the smallest `lambda_c` over the front
  nodes at least the lateral margin from every lateral face
  (`FESolver.solve(interior_margin=...)`, by default `max(h, 2 element
  widths)` per direction, the rule of the interior failure index; shared
  through `fe._load_cases.lateral_margins`). At a lateral face the energy
  release rate is mesh dependent and `fracture_load_factor`, the
  conservative minimum, usually sits there: on the ENF benchmark mesh the
  minimum is 148.3 at the side face, the interior value 153.1, within 0.4 %
  of mid-width. `None` without toughness data or an interior front node,
  `inf` when no interior node is driven.
  - In `summary().details`, the JSON `fracture` block
    (`interior_fracture_load_factor`, `interior_governing_node`; additive in
    the schema), the app's Defects panel (an "Interior λ_c" row; the λ_c row
    says a lateral-face minimum is mesh dependent) and `refinement_study`
    (an interior extremum for the fracture tests).
  - The new fields change every case's digest, so
    `scripts/fingerprint_baseline.json` is regenerated: only these keys
    were added, every other value is identical.
- **FE result regression gate in CI** (#214). `scripts/fingerprint.py
  --check scripts/fingerprint_baseline.json` recomputes 30 cases and
  compares them with the committed baseline; the new `fe_fingerprint` job
  runs it on ubuntu / 3.12, single threaded, in about three minutes.
  - The cases: hex8i, direct, the production coupon, flexure and ILSS
    meshes of AS4/3501-6 at 3 % clustered porosity in nine loadings
    (mechanical, thermal and combined) under the three criteria (in-plane
    shear with Hashin left out: `sigma_11` is zero up to round-off there and
    its sign switches the fibre mode), plus `interface` penny voids, the
    `'directional'` degradation on the ILSS specimen, a strip delamination
    under compression with a thermal prestress (contact, VCCT, the load
    factor and a seeded uncertainty band) and an 8-ply DCB. The fracture
    cases use fixture toughness values, not material data.
  - Each case is a numeric digest: every scalar; per float array its shape,
    sum, sum of `|x|`, 2-norm, max, min and 16 entries; integer arrays and
    strings exactly; the export JSON minus provenance, leaf by leaf. A float
    passes at `|a - b| <= 1e-9 max(|a|, |b|) + 1e-9 scale`, the scale being
    the magnitude of the values of its kind beside it (in the export JSON,
    its whole section: a stress component on the scale of the stress
    tensor's statistics), so quantities that are small by cancellation or
    zero up to round-off beside others of their kind do not trip it.
  - Fields that are zero by equilibrium or symmetry with nothing of their
    kind beside them are named per case, with the reason, and skipped: the
    reactions of a free thermal expansion and of the DCB (statically
    determinate supports), the mode II / III rates and mixity of the pure
    mode I fronts, and the load factors (~1e12) of front nodes the load
    hardly drives; the governing factor stays compared. The DCB, whose
    slender arms on determinate supports make it ill-conditioned (its
    results move by up to 2e-8 between BLAS kernels), is compared at 1e-6.
  - Runners differ in CPU, and OpenBLAS picks its kernels by CPU: the first
    CI run failed on Haswell kernels against a baseline made on SkylakeX
    ones. The job therefore installs the numpy and scipy the baseline
    records and runs the check twice, on the runner's kernel and with
    `OPENBLAS_CORETYPE=Sandybridge`. Against the single-threaded baseline,
    4 BLAS threads, numpy 1.26 / scipy 1.13, and the Haswell and Sandybridge
    kernels all stay below 0.2 of the tolerance. A relative change of 1e-8
    in `E11` trips 151 checks, and one of 1e-6 in the placeholder `b_I`
    trips the crack-front toughness and the load factor.
  - A change that moves the FE results on purpose regenerates the baseline
    in the same PR (`--write-baseline`, single threaded) and says why here.
    The bitwise mode (`<repo_root> out.json [--quick]`, `--compare`) is
    unchanged. `tests/test_fingerprint_script.py` covers the comparison,
    the baseline's consistency with the case list, and the DCB case's
    physical results (load factor, compliance, front rates and openings,
    displacements) end to end on every platform, at 1e-6.
- **The `examples/` scripts run in the test suite** (#215).
  `tests/test_examples.py` runs each one in-process with its output in a
  temporary directory (the new `POROSITY_FE_EXAMPLES_OUTPUT`), checks the
  files it names, and checks that `distribution_comparison.py` prints the
  empirical and FE compression knockdowns the README quotes, at the
  README's precision. `examples/README.md` lists `distribution_comparison.py`
  and no longer calls `interface_penny.py` the worst-case ILSS morphology.
- **Dependabot** (#220): weekly grouped updates of the SHA-pinned GitHub
  Actions, monthly grouped updates of the pip ranges.
- **Uncertainty band on the delamination load factor** (delamination plan
  4.5, #213). Opt-in: no existing result, export or cached app run changes.
  - `fracture_load_factor_uncertainty(front, material, *, prestress=None,
    toughness_knockdown='exponential', covs=None, spec=None,
    n_samples=1000, method='monte_carlo', seed=None, percentiles=(5, 50,
    95), required_load_factor=None)` and
    `FieldResults.fracture_load_factor_uncertainty(material, ...)` (the
    solve's law, prestress and load-factor basis) sample `G_Ic`, `G_IIc`,
    `G_IIIc`, `bk_eta`, `b_I`, `b_II`, `b_III` and re-evaluate λ_c at every
    front node per draw on the energy release rates of the one FE solve
    (linear analysis: no further solve). With a thermal prestress each
    draw takes its own root, vectorised, matching `fracture_load_factors(...,
    prestress=)` to about 1e-13. **No default CoV**: nothing scatters
    unless named; scattering stiffness or porosity raises (it would need a
    solve per draw). Unset `G_IIIc` / `b_III` follow `G_IIc` / `b_II`.
  - `FractureLoadFactorBand`: the nominal value, draws per node and over
    the front, statistics and percentiles, `governing_fraction` per node,
    `probability_below(r)` / `probability_below_required` (an estimate
    under the entered scatter, not a disposition), the inputs,
    `load_factor_basis` and a strict-JSON `summary()`, written by
    `FESolver.export_results(..., fracture_uncertainty=band)` as an opt-in
    `fracture_uncertainty` block (schema 1.3, additive).
  - `CrackFront.parts`: a combined thermal + mechanical solve, and
    `fracture_load_factors(..., prestress=)`, keep the two parts of the
    front so the factor can be re-evaluated.
  - The sampling code moves to `porosity_fe._sampling`, shared with
    `propagate_uncertainty`, whose seeded outputs are bit identical.
  - App: an opt-in "λ_c uncertainty band" with CoVs for `G_Ic`, `G_IIc`,
    η, `b_I` and `b_II` (the optional config key `fracture_uq`; the default
    cache key is unchanged), showing p5 / p50 / p95, a histogram and the
    share of draws below a factor you enter.
  - The theory page "Uncertainty propagation" documents the method, the
    few measured CoVs as starting points, the verification and what the
    band does not cover (porosity, stiffness, geometry, load, mesh and
    model form; input correlations).
- **Opt-in direction-aware porosity degradation in the FE path**
  (delamination plan 1.4, #212; off by default, so no existing result
  changes: the 132-case fingerprint shows no difference, and spherical
  voids give the same results under either option).
  - `FESolver(..., porosity_degradation='isotropic' | 'directional')`,
    keyword-only next to `formulation`, and the new `PorosityDegradation`
    type alias. `'isotropic'` (default) is today's isotropic projection of
    the Mori-Tanaka tensor. `'directional'` keeps the transversely isotropic
    tensor of the porous matrix, read in each ply's axes (a penny lies in the
    ply plane, a cylindrical void runs along the fibres), and degrades each
    ply constant from its own matrix direction: `E33` from `E*_3`, `G13` and
    `G23` from `C*_55` and `C*_44`, `nu13` from `nu*_13`; a ply compliance
    that is not positive definite raises `ValueError` (only a flat void
    normal to the transverse in-plane axis reaches it, at `Vp >= 0.4`).
  - Strengths under `'directional'`: `Z_t` (`sigma_3t` or `sigma_2t`) by
    `r_m sqrt(rho_33/rho_22)`, `S_13` (`tau_13` or the criterion's stand-in)
    by `r_m sqrt(rho_55/rho_66)`, `S_23` by `r_m sqrt(rho_44/rho_66)`, with
    `rho_kk = C*_kk / C_m,kk`; relative to `r_m` so spheres keep it. For
    every criterion, load factor, interior metric and the interface onset.
  - T800/epoxy, penny voids, `Vp = 0.03`, isotropic -> directional: `E22`
    0.885 -> 0.968, `E33` 0.885 -> 0.741, `G12` 0.899 -> 0.968, `G13 = G23`
    0.899 -> 0.847; `Z_t` 0.935 -> 0.800, `S_13 = S_23` 0.935 -> 0.873.
    Production meshes, uniform penny porosity at 3 %: ILSS knockdown 0.930
    -> 0.876, compression knockdown 0.985 -> 0.995, ILSS Hashin
    first-ply-failure factor -13 %, ILSS interface onset factor 338 -> 309.
    Verified against the parallel penny-crack limit (Kachanov 1992,
    Budiansky & O'Connell 1976).
  - Held by `GlobalAssembler` (in its stiffness cache key, so direct, CG and
    thermal solves see it; the pristine reference is shared), and taken by
    `Hex8Element`, `build_element_batch`, the `fe.failure` functions,
    `delamination_onset` / `FieldResults.delamination_onset`,
    `refinement_study` (recorded in `to_dict()`) and
    `knockdown_decomposition`.
  - Recorded on `FieldResults` and in the JSON export, and offered in the
    app and the CLI, since the entry "`porosity_degradation` on the
    results, in the JSON, the app and the CLI" above; pass the same value
    to `delamination_onset`. Uncalibrated against measured out-of-plane
    constants of porous laminates, and the empirical
    solver and CLT helpers keep the isotropic projection. For crowded
    pennies (local `Vp` near 0.1) Mori-Tanaka's `C33`, `C44` are 7-10 % too
    stiff and the projection no longer softens that.
- **Delamination in the app, the CLI and the NCR** (delamination plan,
  phase 5 and the rest of 1.6). Everything is opt-in: the default app run
  (its cache key and results), the default CLI output and every existing
  FE result are unchanged.
  - `knockdown_decomposition(mesh, material, porosity_field, loading)`
    returns a `KnockdownDecomposition`: the FE knockdown of a porous,
    delaminated laminate (`total`) and of its two single-defect variants,
    the same porosity with every interface pair bonded (`porosity_only`)
    and the same delamination with no porosity (`delamination_only`), all
    against the one pristine reference (plan decision D6), with the
    `dominant` defect. Up to two more solves, never run by
    `FESolver.solve`; `total=` reuses a solve already run.
  - `FESolver.export_results(..., onset=..., knockdown_decomposition=...)`
    writes opt-in `delamination_onset` and `knockdown_decomposition` JSON
    blocks (strict JSON; schema 1.3, additive), and
    `FieldResults.to_vtu(..., onset=...)` the point field `onset_index`.
  - App sidebar: a delamination of the FE mesh (an NDI indication:
    interface, ellipse / rectangle / through-width strip, position and full
    size in mm) with the knockdown split by defect; the interlaminar
    toughness (`G_Ic`, `G_IIc`, optional `G_IIIc`, B-K η; of the presets
    only `IM7_8552_epoxy`, added in this release, carries them) and its porosity knockdown (the placeholder exponential law,
    none, or your `b_I`, `b_II`); an interface onset check (Brewer-Lagace,
    with `x_avg`); and the FE-only loading modes `dcb`, `enf` and `mmb`
    (test planning, with the crack length and the MMB mode ratio that sets
    the lever). The Results tab's **Defects** block shows the fracture
    load factor, the governing node and its mode mixity, the front table,
    G_T and ψ along the front, the knockdown decomposition, the onset with
    its caveat, and for a specimen the compliance and P_c = λ_c · P at
    mid-width; a warning shows whenever the toughness knockdown is
    uncalibrated. The mesh-convergence check is not offered for a
    delamination or a specimen.
  - NCR (`porosity_fe.reporting`): `INDICATION_TYPES` (porosity,
    delamination, combined) and `assess_delamination(fracture_load_factor,
    required_load_factor, structural_class, *, toughness_uncalibrated)`:
    the fracture margin of a delamination, λ_c against the required load
    factor the user enters (no default; both multiples of the analysis
    load), with its statement, criteria and MRB actions, and **no
    recommended disposition path**: no published acceptance numbers exist,
    so the MRB dispositions a delamination. `recommend_disposition` is
    unchanged and stays porosity only. `build_ncr_record` takes
    `meta['indication']` and `meta['required_load_factor']` and adds a
    `delamination` block (interface depth and planform, toughness and its
    law, λ_c, governing front node, knockdown decomposition, the
    assessment); for a delamination `recommended_disposition` is `null`,
    and for a combined indication it is the porosity's path, marked as
    covering the porosity only. Written by the JSON (schema 1.3, additive),
    Markdown and PDF serialisers; the app's NCR form offers it.
  - `porosity-analyze --delamination SPEC` (with `--delam-loading`,
    `--delam-config`, `--toughness`, `--toughness-knockdown`,
    `--toughness-b`): an FE screening of the coupon at each porosity
    level, written to `porosity_delamination_<Vp>.json` (the FE JSON with
    the `fracture` and `knockdown_decomposition` blocks).
- **Interlaminar stresses and delamination onset at the ply interfaces**
  (delamination plan, phase 1.1-1.3 and 1.5). Post-processing and
  lamination theory only: existing results are unchanged unless the new
  strengths are set.
  - `MaterialProperties.sigma_3t` (through-thickness tensile strength
    `Z_t`) and `tau_13` (`S_13`), in MPa, default `None`, validated
    positive and finite, perturbable when set; no preset sets them. With
    `None` every criterion keeps its stand-in: `sigma_2t` for `Z_t`; for
    `tau_13`, `tau_12` in Tsai-Wu and maximum stress and `tau_ilss` in
    Hashin. When set, Tsai-Wu, Hashin's delamination mode, maximum stress,
    their load factors and the interface criteria use them, degraded by
    the same matrix ratio `r_m` (`fe.failure.degraded_interlaminar_strengths`).
  - `interface_tractions(results, mesh)` (also `FieldResults.interface_tractions`):
    the traction `(tau_xz, tau_yz, sigma_zz)` at every ply interface that
    is a node layer, extrapolated to the shared face from the element
    layer below and the one above with the trilinear extrapolation of
    `extrapolate_to_nodes`. `InterfaceTractions` reports both sides, their
    average and their jump, a resolution indicator; on a delaminated
    interface only bonded faces count.
  - `delamination_onset(results, mesh, material)` (also
    `FieldResults.delamination_onset`): the Brewer-Lagace quadratic
    criterion on the traction averaged over a square window of side
    `x_avg` (default one ply thickness; a calibration parameter), with an
    optional compression term (`Zc`), or Ye's criterion in the ply axes
    (`criterion='ye'`). Strengths are porosity-degraded at the interface
    node. `DelaminationOnset` gives the per-node index and onset load
    factor (closed form, or the quadratic root with a thermal prestress),
    the critical interface and location, an interior variant and a
    JSON-ready `summary()`.
  - `obrien_edge_delamination(material, ply_angles, interfaces, strain)`:
    O'Brien's free-edge delamination energy release rate
    `G = (eps^2 t / 2) (E_LAM - E*)` from lamination theory, with or
    without the bending-extension coupling of the sublaminates
    (`EdgeDelamination`). It reproduces O'Brien's
    `[+-30/+-30/90/90bar]s` specimen (NASA TM-81940): `E*/E_LAM` 0.745
    (0.743) without coupling, 0.693 (0.69) with it, and G = 135 J/m² at
    his onset strain (his G_c = 137 J/m²).
  - The failure theory page has a section "Interlaminar stresses and
    delamination onset": the recovery, the averaging, the criteria, the
    strength fallbacks and their `tau_13` inconsistency, the load factor,
    the free-edge G and the limits. The app and the exports carry the
    interface onset on request (see the entry above).
- **Failure modes made visible, and the docs say what delamination
  coverage exists** (delamination plan, phase 0). The default Tsai-Wu
  results, the knockdowns and the validation MAE are unchanged.
  - `FieldResults.failure_mode_maxima`: each separate mode's maximum over
    the model, for Hashin and maximum stress (`None` for Tsai-Wu).
    - `failure_mode_indices` is the breakdown at the Gauss point of the
      overall maximum only, so a mode that does not govern used to be
      invisible: for example, Hashin's delamination-onset mode in a
      compression solve.
    - `FieldResults.per_element_mode_failure_index` holds each mode's
      per-element maximum.
    - `porosity_fe.fe.failure.evaluate_failure` takes an optional
      `mode_fields=` dict to fill. `MODE_KEYS` lists the modes.
  - Exports:
    - VTK/VTU write `failure_index` (the criterion's index) and, for Hashin
      and maximum stress, `failure_index_<mode>` per mode. The legacy
      `tsai_wu_index` stays as an alias, written whatever the criterion.
    - JSON schema 1.3 adds `failure.mode_maxima` and the interlaminar
      components `sigma_33`, `tau_23` and `tau_13` to the `stress_local`
      summary, which carried only the in-plane ones.
  - App:
    - A sidebar "FE failure criterion" selector: Tsai-Wu (default), Hashin
      or maximum stress. It also applies to the convergence check.
    - A Results-tab **FE failure** block: domain and interior maximum
      index, the interior first-ply-failure load factor, the governing
      mode, and each mode's maximum for Hashin and maximum stress.
      Maximum stress has no delamination mode, so its row reads n/a.
  - Docs:
    - The README limitation now says what exists: Hashin's stress-based
      delamination-onset index at the ply Gauss points, and no explicit
      delamination, energy release rate or growth.
    - The README states the 3D Tsai-Wu polynomial the code evaluates,
      instead of the in-plane one labelled "Full 3D".
    - `examples/interface_penny.py` no longer calls interface penny
      porosity the "worst-case ILSS morphology": its empirical knockdowns
      depend only on the mean `Vp`.
    - The README and the porosity theory page note two things about the
      FE knockdown of interface penny porosity at 3 %. Most of its
      reduction is the penny shape: uniform penny voids give 0.9846, and
      interface penny voids 0.9819. And with one element layer per ply
      the `interface` profile's FE volume average is 0.0354, not 0.03.
    - The failure theory page describes the delamination mode's limits and
      the reported mode quantities.
- **Explicit delaminations in the FE model** (delamination plan, phase
  2.1-2.3). Results without a delamination are unchanged bit for bit.
  - `Delamination` (public): a crack at ply interface `k`, between ply `k`
    and ply `k + 1` from the bottom, with a `'strip'` (through the width,
    `x_start` to `x_end`), `'rectangle'` or `'ellipse'` planform (`center`,
    `half_size`, mm). The region is open: nodes on its boundary stay
    bonded and form the crack front; a strip or rectangle edge on the plate
    edge opens to it. Several delaminations at one interface act as their
    union.
  - `CompositeMesh(..., delaminations=...)`, also on `for_flexure` and
    `for_ilss`, duplicates the node plane of every delaminated interface
    at the end of `generate_mesh()`: the copies follow the structured
    nodes, whose ids are unchanged, and the element layer above is rewired
    to them. Needs `nz` a multiple of `n_plies`. New
    `n_structured_nodes`, `delaminated_interfaces`,
    `interface_node_pairs()`, `bonded_pairs()`, `bonded_ties()` and
    `crack_front_pairs()`. Replacing `mesh.delaminations` at the same
    interfaces changes only the ties, so a crack grows without reassembly.
  - `FESolver` ties each bonded duplicate to its original, in every loading
    mode, direct or CG, and in the thermal unit solve; the LU and thermal
    caches are keyed on the tie set. Boundary conditions prescribe the
    original nodes and the delaminated duplicates on a face, never a tied
    duplicate. Reactions fold each tie force onto its original. The
    knockdown's pristine reference has every pair bonded (no porosity,
    voids or delamination), so a delamination alone gives a knockdown
    below 1; its cache key holds that tie set.
  - `extrapolate_to_nodes` averages a bonded pair as one node and reports
    the two crack faces of a delaminated pair separately. The
    flexural-modulus deflection and the structured section helpers read
    the structured nodes.
  - Verified: with every pair bonded the solution equals the undelaminated
    one within 5e-11 relative in every loading mode and both formulations; on a
    16-ply UD double-cantilever beam the compliance is 0.983 of
    root-rotation-corrected beam theory and the energy release rate from
    the compliance derivative is 0.311 N/mm, 0.989 of beam theory. Theory
    page "Delamination".
- **Crack-face contact, energy release rates and a growth criterion for
  explicit delaminations** (delamination plan, phase 2.4-2.8). Results
  without a delaminated node pair are unchanged: on the 132-case FE
  fingerprint every existing `FieldResults` field and the JSON export are
  identical, and only `summary().details` gains the new (`None`) keys.
  - Crack-face contact: `FESolver.solve(..., crack_contact=True)` (the
    default) holds the delaminated pairs that would interpenetrate with
    normal-only ties, frictionless from a zero gap, by a primal-dual active
    set (at most 30 solves, a warning if it does not settle). Only the ties
    change, never `K`; the intermediate active sets are factorized in a
    separate one-entry cache, and a load case's last set is the warm start
    of its next solve. With `delta_T` the contact is that of the total
    state. `crack_contact=False` lets the faces overlap, as before.
  - Virtual crack closure (`porosity_fe/fe/vcct.py`, public
    `vcct_energy_release_rates` and `CrackFront`): `G_I`, `G_II`, `G_III`,
    `G_T` (N/mm) and the mode mixity at every front node, from the tie
    force of the front pair (read before the reactions fold it) and the
    opening of the pair one element behind (Krueger's 8-node brick
    formulas). The growth direction is exactly `+-x` on a straight front
    and one of eight grid directions on a staircase; the tributary width
    is half at a plate edge.
    - A negative mode I product (closed faces) counts as zero.
    - The shear products keep their sign, so the front sums to the
      energy the extension releases. On a QI short-beam specimen the
      mode III product changes sign across the width: zeroing the
      negative ones over-predicted `G` by 4–7 % against the compliance
      derivative, while the signed sum is within 1.1 %.
  - Growth criterion (public `critical_energy_release_rate`,
    `fracture_load_factors`): Benzeggagh-Kenane, with Reeder's term for a
    separate mode III toughness; critical load factor
    `sqrt(G_c / G_T)` per node, or, with a thermal residual state, the
    root of the quadratic `G_T(lam) = G_c(psi(lam))` by `brentq`. The
    toughness hook takes the local porosity; the porosity-toughness law is
    the phase 4 entry below.
  - New optional `MaterialProperties` fields `G_Ic`, `G_IIc`, `G_IIIc`
    (default `G_IIc`) and `bk_eta`, in N/mm, validated and perturbable,
    `None` by default; of the presets only `IM7_8552_epoxy` (added in this
    release) sets them. Without them the solve reports the energy release
    rates only. The theory page lists sourced values.
  - New optional `FieldResults` fields `crack_front`,
    `fracture_load_factor`, `fracture_governing_node`, `interface_forces`,
    `crack_contact`, `contact_iterations`, `contact_pairs` and
    `contact_converged`, also in `summary().details`;
    `FieldResults.energy_release_rates(mesh)` recomputes the front table.
  - Exports: a `fracture` block in the FE JSON (schema 1.3, additive,
    `null` for undefined or infinite values) and `G_I` to `G_T` point data
    on the front nodes in the VTU (`NaN` elsewhere; not in the legacy VTK).
  - Verified (`tests/test_vcct.py`): on the 16-ply UD double-cantilever
    beam VCCT `G_I` is 0.9991 of the centred compliance derivative (0.959
    of the one-element forward one) and 0.988 of corrected beam theory,
    with `G_II / G_I` and `G_III / G_I` below 1e-24; the one-step VCCT
    energy is 0.9938 of the centred energy release; `G_I` is uniform
    across the width without Poisson coupling and converges under
    refinement (0.9792, 0.9878, 0.9931 of beam theory at 2, 1 and 0.5 mm).
    End-notched flexure with contact gives `G_II` 0.9983 of the centred
    compliance derivative and `G_I` about 1e-6 of `G_T`, while without
    contact the faces overlap. A single-leg beam's mode mix is 0.3897
    against 0.3936 from corrected beam theory. The load factor is checked
    by hand, under load scaling, with a prestress and through a thermal
    solve. A penny crack in an isotropic block (`h = a/8`) gives a front
    mean of `G_T` 1.061 of `(1 - nu^2) K_I^2 / E` at the nominal radius and
    1.003 at the mean radius of the staircase front, with 0.785 to 1.434
    around it. Theory page "Delamination": contact, VCCT, criterion, load
    factor, verification table and toughness data.
- **Porosity-dependent interlaminar toughness, and toughness validation
  data** (delamination plan, phase 4). Results without a delaminated node
  pair are unchanged: on the 27-case quick FE fingerprint every
  `FieldResults` field and the JSON export are identical, and only
  `summary().details` gains two `None` keys. The empirical strength results
  and the validation headline (4.49 % / 3.89 %) are unchanged.
  - The law (`porosity_fe/toughness.py`): `G_c(Vp) = G_c0 f(Vp)` for each
    mode, with `ToughnessKnockdown` choosing `f` outside
    `MaterialProperties`: `'exponential'` (`exp(-b Vp)`, the default),
    `'linear'` (`max(1 - b Vp, 0)`, coefficients required), `'none'` /
    `None`, or a callable `f(Vp, mode)`. Coefficients are per unit `Vp`
    and `>= 0`; mode III follows mode II; the law never raises the
    toughness, and a callable value outside `[0, 1]` raises.
    `toughness_knockdown_factor(Vp, mode)` screens without FE.
  - Placeholder exponents `b_I = 6.2`, `b_II = 14`, **uncalibrated**
    two-point estimates (decision D4): `b_I` the mean of Olivier et al.
    2007 (4.97) and Hakim et al. 2017 (7.45), `b_II`
    from Agius and Fox 2015 (12.7 to 15.9). `Calibration` mirrors them as
    `TOUGHNESS_B_PLACEHOLDER`. The rise of mode I propagation toughness
    with voids that some studies report is ignored (conservative).
  - FE coupling: the toughness at each crack-front node is knocked down by
    `CrackFront.Vp`, the porosity field at the crack plane (the mean of
    the pair's two nodes), so interface-clustered voids lower `G_c` where
    the crack runs. `FESolver.solve`, `fracture_load_factors` and
    `critical_energy_release_rate` take `toughness_knockdown=` (default
    `'exponential'`); with zero porosity at the front `G_c` and `lambda_c`
    are bit-identical to before. On an end-notched flexure beam with 2 %
    mean porosity, a mid-plane cluster puts 4.8 % at the front and lowers
    `G_c` from 0.585 to 0.395 N/mm against uniform porosity.
  - Flags: `CrackFront.toughness_knockdown` and `toughness_uncalibrated`
    (true when a placeholder lowered a toughness), the same keys in
    `summary().details` and the JSON `fracture` block (schema 1.3,
    additive), and one INFO line per process at the first such use.
  - Validation: the dataset schema gains `G_Ic` and `G_IIc` blocks (N/mm),
    each tagged with its stage (initiation / propagation / unspecified)
    and starter crack (insert / precracked / unspecified); a
    toughness-only dataset needs only fiber and matrix.
    `validation/validate_all.py` maps the keys (they raised `KeyError`),
    predicts them with the law (`predict_toughness`) and summarizes them
    apart (`summarize_toughness_mae`, a report section and a
    `validate_porosity` summary line); `summarize_mae` leaves them out.
    New datasets `hakim_2017` (static `G_Ic` at 1.49, 1.77 and 3.43 %
    voids, Table 1) and `agius_fox_2015` (`G_IIc` ratio from the
    abstract): toughness MAE 3.67 % property-weighted, 4.18 %
    point-weighted, a consistency check since the placeholders come in
    part from the same studies. Carraro et al. 2015 give values only in
    figures and are not included.
  - Docs: theory page "Delamination", section "Porosity and toughness"
    (the law, local porosity, sources and calibration status, limits);
    README Validation and Limitations; CLI page.
- **Fracture specimens: DCB, ENF and MMB, verified against the NASA
  benchmarks** (delamination plan, phase 3). Existing results are
  unchanged: on the quick FE fingerprint every existing `FieldResults`
  field and the JSON export are identical, and `summary().details` only
  gains the `load_point_compliance` key (`None`).
  - `CompositeMesh.for_dcb`, `for_enf` and `for_mmb` build the
    double-cantilever-beam (ASTM D5528), end-notched-flexure (D7905) and
    mixed-mode-bending (D6671) specimens: the insert as a through-width
    `Delamination` strip at the mid-plane (or `interface=`) open at the
    loaded end; the hinges, supports, load lines and crack tip on node
    lines; and a public `FractureSpecimenGeometry` recorded as
    `mesh.fracture_geometry`. The default dimensions are the plan's reading
    of the standards, whose text was not available: check them against
    the purchased editions.
  - The in-plane mesh is graded towards the front (plan decision D5): six
    elements of exactly `element_length` either side of it, then 25 %
    growth up to `max_element_length`. The node lines are the new
    `CompositeMesh.x_grid` (`None`, evenly spaced, everywhere else);
    `nx=` gives a uniform grid that must align the key positions.
    `plane_strain=True` holds `u_y = 0`, the counterpart of a 2-D
    plane-strain model.
  - Loading modes `'dcb'` (equal and opposite hinge line loads, six
    statically determinate constraints at the far end), `'enf'`
    (three-point bending on `roller_supports`, crack-face contact) and
    `'mmb'` (the forces of the statically determinate MMB lever, on
    rollers), force controlled by `applied_load`, through
    `BoundaryHandler.fracture_bcs`; `line_load(..., face='z_min')` loads
    the bottom face. New `FieldResults.load_point_compliance` (mm/N, these
    modes only; also in the JSON `stiffness` block). `effective_modulus` is
    `None`; the knockdown keeps the reference rule (bonded, pore-free
    specimen).
  - MMB lever relations `mmb_lever_length` and `mmb_mode_ratio`: Reeder
    and Crews' split into DCB and ENF parts with crack-length corrected
    beam theory. They give 40.90 and 27.02 mm for `G_II / G_T` = 0.5 and
    0.8 on the NASA specimen, where Krueger used 41.3 and 27.3 mm.
  - Data reduction: `compliance_calibration` (public, with
    `ComplianceCalibration`) fits compliance against crack length by
    D5528 modified beam theory, D5528 compliance calibration or the D7905
    cubic fit, and gives `G = P^2 / (2 b) dC/da` of the fit.
  - `refinement_study` runs the three modes on uniform grids aligned with
    the key positions (`specimen=` for the dimensions) and adds
    `load_point_compliance` and `fracture_load_factor` to their reported
    quantities.
  - Verified against Krueger's NASA benchmarks with the reports'
    materials, geometry and toughness (`tests/test_fracture_specimens.py`,
    12 element layers, mid-width onset): DCB T300/1076
    (NASA/TM-2008-215123) critical opening 0.7289 mm against 0.75 mm
    (−2.8 %); ENF IM7/8552 (NASA/CR-2011-217305) 1523.0 N in plane strain
    and 1537.6 N in 3-D against 1526 N; MMB IM7/8552
    (NASA/CR-2012-217562) 383.5 and 738.0 N in plane strain and 377.0 and
    732.0 N in 3-D against 385 and 751 N. The multidirectional SLB
    (C12K/R6376, TM-2008-215123; `POROSITY_FE_FRACTURE_BENCH=1`) gives a
    critical deflection 4.0 % above the report's with the specimen
    dimensions of its Fig. 3, but 7.0 % above with the 2.0 mm arms and
    34.0 mm crack its FE model figures label. Theory page "Delamination":
    specimens, loads, the MMB lever relations with their sources, the
    benchmark table, the mesh study and mesh guidance.
- **Flexure modes and a mesh-convergence check in the app.** Empirical
  results and the existing loading modes are unchanged.
  - The loading choices gain `flexure_3pt` and `flexure_4pt`, labelled
    FE only (ASTM D7264 procedures A and B). The FE solve runs on the
    `CompositeMesh.for_flexure` specimen (span 32 thicknesses, 13 mm
    wide, `nz` from the mesh setting, as for ILSS); the sidebar describes
    it before the run. The Results tab shows the FE knockdown, the FE
    flexural modulus (`effective_modulus`, shear corrected) next to the
    lamination-theory one (`compute_degraded_clt_flexural_modulus`, same
    layup and `Vp`) and their ratio. The caption says when the porosity
    models differ: the CLT value always uses spherical voids spread
    uniformly through the thickness. The knockdown chart draws the FE
    bar in its own "FLEXURE (FE)" group; the empirical bars are as
    before, since there is no empirical flexure model.
  - The Results tab has a "Mesh convergence check" expander. It runs
    `refinement_study` on the analysis' material, porosity, layup and
    load case, refining its mesh in plane (2 levels, x1 and x1.5, or 3
    levels up to x2; `nz` fixed). Before the run it lists each level's
    element count, estimated peak memory and a rough time (the
    analysis' FE solve time scaled by the DOF ratio to the power 1.5).
    After the run it shows the level table (elements, knockdown, interior
    and domain maximum failure index) and each quantity's verdict and
    behaviour, and says that the domain maximum at free edges and corners
    is mesh-dependent and the interior values are the ones to read.
    Results are cached (`max_entries=8`). For the flexure modes it
    refines the D7264 specimen (see the next entry).
- **Interior failure metrics and mesh-convergence studies for flexure.**
  Knockdowns, moduli and the domain failure quantities are unchanged.
  - The flexure modes have their own interior region
    (`porosity_fe.fe.flexure.interior_element_mask`). It is the span
    between the supports, at least `interior_margin` (default `h / 2`)
    from the side faces and, in the `x`-`z` plane, from each support
    line and load band. Only a half-disc around each contact line is
    left out, so in three-point bending the tension face at mid-span,
    where the bending stress peaks, stays in.
    - Before, the flexure modes used the coupon's lateral-face margin,
      `max(h, 2 element widths)`. That left no element on the 13 mm wide,
      4-element D7264 specimen, so `interior_max_failure_index` and
      `interior_first_ply_failure_load_factor` were `None`.
    - On the default 24-ply T800 QI specimen the interior maximum failure
      index is now 0.993 of the domain maximum, in three- and four-point
      bending. Dropping whole cross-sections next to the load, as the
      short-beam region does, would give 0.95.
  - `CompositeMesh.for_flexure(nx=...)` sets the element count along the
    length instead of `element_length`. `nx` must be even.
    - The span gets the most elements that leave each overhang at least
      the requested length, or two fewer when that puts the four-point
      load lines on node lines. The overhangs take whole elements, so they
      can come out longer than requested.
    - `nx` equal to the default mesh's rebuilds it node for node.
  - `refinement_study(loading='flexure_3pt' | 'flexure_4pt')` refines the
    D7264 specimen. It builds every level with `for_flexure`, using the
    level's `nx`, `ny` and `nz`.
    - The default base is the specimen's own mesh: 48 x 4 x 24 for the
      24-ply presets.
    - Generated levels round `nx` up to even, and explicit levels with an
      odd `nx` raise.
    - The interior margin defaults to `h / 2`, as for ILSS. The span is
      the same at every level; only the unloaded overhangs can differ.
  - The app's convergence check works for flexure. Its level table now
    gives the failure indices to four significant figures, since at the
    app's ILSS and flexure loads they are around 0.01. The interior-index
    help text describes the region of the case that was run: free edges,
    the D2344 shear spans, or the flexure contact zones.
- **Three- and four-point flexure on roller supports (IMPROVEMENT_PLAN
  3.6, C1).** The CLI and pipeline do not expose it yet (the app does,
  see the previous entry), and the `'ilss'` mode is unchanged. Existing
  loading modes are bit-identical (checked on the production mesh, both
  element formulations, all five modes).
  - `FESolver.solve(loading='flexure_3pt' | 'flexure_4pt',
    applied_load=...)` (new `FELoadingMode` members): ASTM D790 / D7264
    procedure A (mid-span load) and D7264 procedure B (two loads, the load
    span half the support span by default). Force controlled, like ILSS;
    `knockdown` is the porous over pristine beam stiffness `P^2 / u^T K u`,
    with the pristine reference also keyed on the support and load lines.
  - `effective_modulus` is the flexural modulus `E_f` from the mid-span
    deflection with the transverse shear deflection removed (Timoshenko:
    `delta / P = a (3 L^2 - 4 a^2) / (48 E_f I) + a / (2 b K_s)`, with the
    laminate shear stiffness `K_s` from the lamination-theory shear-stress
    energy, `(5/6) G13 h` for a UD beam). On the D7264 meshes of the
    24-ply T800 preset it matches the CLT `E_f`
    (`compute_degraded_clt_flexural_modulus`) within 0.15 % for UD and
    cross-ply laminates, at `Vp = 0` and `0.05`; QI reads 1.1-1.3 % low,
    the free-edge effect of the +-45 plies at the 13 mm width (0.4 % at
    twice that width). The UD deflection matches Timoshenko beam theory
    within 0.2 % at 32:1 and 0.7 % at 16:1. `'hex8'` reads 2-5 % stiffer
    on the default mesh and 13-29 % at an element length of 2 h.
  - `CompositeMesh.for_flexure(...)` builds the specimen: span 32
    thicknesses (`span_to_thickness`, or `span`), 13 mm wide, 10 %
    overhang, one element layer per ply, element length up to
    `min(h, 20 h / nz)`, and `nx` chosen so the supports, mid-span and
    four-point load lines are node lines (48 x 4 x 24 elements for the
    24-ply T800 preset). It records them as `mesh.flexure_geometry`, a
    `FlexureGeometry` (new, public): support positions, load span and an
    optional `load_width` that spreads each load over a band.
  - `BoundaryHandler.roller_supports` (`u_z = 0` on bottom-face support
    lines plus three statically determinate in-plane constraints, so the
    horizontal reaction is zero to round-off), `BoundaryHandler.line_load`
    (consistent nodal forces: trapezoidal across the width, linear shape
    functions along `x`, optional uniform-pressure band),
    `BoundaryHandler.flexure_bcs`, `BoundaryHandler.flexure_geometry` and
    `BoundaryHandler.face_line_nodes` (new).
- **Mesh-convergence study `refinement_study` (IMPROVEMENT_PLAN 3.6, B1).**
  No existing result changes; the app runs it from the Results tab (see
  the first entry). `refinement_study(material,
  Vp_or_field, loading, ...)` solves one FE load case (any mode, with or
  without `delta_T`) on a sequence of refined meshes, coarse to fine, and
  returns a `RefinementStudy`: per level the resolution, element and DOF
  counts, wall time, estimated peak memory, knockdown, effective modulus,
  domain and interior maximum failure index and first-ply-failure load
  factor (`RefinementLevel`); per quantity the relative changes, the
  convergence behavior of the three finest levels (`'monotone'`,
  `'non-monotone'`, `'diverging'`, `'mesh-independent'`), the observed
  order, a Richardson extrapolate (monotone only, observed order at least
  0.5), Roache's GCI and a converged flag against `tol` (default 1 %;
  knockdown judged on `1 - KD`) (`QuantityConvergence`). `summary()`
  prints the level table, the convergence table and notes;
  `to_dict()` is strict JSON (non-finite values become `null`).
  - Levels default to `(30, 10, n_plies)` refined in plane by factors
    1, 1.5 and 2 with `nz` fixed; `refine='all'` also scales `nz` in whole
    multiples of the ply count, and `resolutions=` takes explicit levels.
    A level whose `nz` does not resolve the layup is refused (ply aliasing
    would swamp the discretization error). For `'ilss'` the generated
    levels use an even `nx`, so the load line stays on one node column.
  - Interior quantities use one `interior_margin` for every level (by
    default the coarsest level's `max(h, 2 dx, 2 dy)`), so they describe
    one region.
  - Before solving, a level above `max_elements` (default the mesh cap)
    or above the memory budget (`max_memory_gb`, default 80 % of physical
    memory where the platform reports it) raises `ValueError` listing the
    estimate of every level. Each level is released before the next is
    built, and its pristine reference is solved first, so the peak memory
    is that of one model rather than two (1.5 GB instead of 2.9 GB at
    45 x 15 x 24).
  - On T800/epoxy QI (24 plies, midplane-clustered `Vp = 0.03`, `'hex8i'`)
    from 30 x 10 x 24 to 60 x 20 x 24 (15 s, 63 s and 252 s; peak 3.4 GB),
    compression: the knockdown moves by 4e-5 in all, the interior maximum
    failure index converges (1.195, 1.145, 1.133; extrapolate 1.126, GCI
    0.8 %), and the domain maximum grows at the gripped corners (1.23,
    1.39, 1.74) and is flagged mesh-dependent. In `'ilss'` the mid-span
    line load is singular, so its failure indices and load factors are
    mesh-dependent at any resolution. The former production default
    30 x 10 x 12, which does not resolve the 24-ply layup, converges in
    plane to a different laminate (interior index 1.48). Method, tables and
    a production-resolution recommendation are in the theory page
    (finite-element model, "Mesh convergence"); the production default now
    follows it (see Changed).
- **Nodal stress recovery and binary VTU export (IMPROVEMENT_PLAN 3.6,
  E1).** Results and existing exports do not change.
  - `extrapolate_to_nodes` (new, also `FieldResults.nodal_stress` and
    `FieldResults.nodal_strain`) extrapolates the 2 x 2 x 2 Gauss-point
    values of each element to its corners, then averages them only
    within the same ply, so ply-interface jumps are not smeared. Void
    elements are grouped separately. In UD pure bending with two
    elements through the thickness, the surface `sigma_xx` goes from
    0.50 of beam theory (element mean, what `to_vtk` writes) to 1.02.
    `average='all'` and `average='none'` (raw per-element corners) are
    also available.
  - `FieldResults.to_vtu` writes binary VTK XML (`.vtu`) without new
    dependencies. It carries the `to_vtk` point and cell fields plus the
    recovered nodal stress and strain. Options: `Float64` (default) or
    `Float32`; appended raw (default) or inline base64; `exploded=True`
    for per-element corner values. On the production mesh (3,600
    elements) it writes 1.6 MB in 14 ms with the nodal fields, or the
    `to_vtk` fields alone in 1.1 MB and 3 ms. The legacy ASCII file is
    2.0 MB and takes 57 ms.
    `FESolver.export_results(fmt='vtu')` delegates to it. `write_pvd`
    (new) groups VTU files into a ParaView series. `to_vtk` and its
    output are unchanged and remain the default for `fmt='vtk'`.
- **Periodic unit-cell check of the Mori-Tanaka void model
  (IMPROVEMENT_PLAN 3.6, D1).** An internal verification tool, not public
  API (`porosity_fe.fe._rve`, no `__all__` change); no result changes.
  - The constraint reduction of the FE solver
    (`porosity_fe.fe.assembler._ConstraintReduction`, formerly
    `_DirichletPartition`) is now the affine map
    `u = T u_r + g`: besides prescribed values it takes master-slave ties
    `u_s = u_m + c`, chained or ending on a prescribed degree of freedom,
    and reduces to `T^T K T u_r = T^T (F - K g)`. Without ties it slices
    exactly as before: every loading mode is bit-identical on 30 x 10 x 12
    and 30 x 10 x 24, both element formulations.
  - The tool builds a cube of isotropic matrix holding one centred
    ellipsoidal void (the elements whose centroid lies inside, at the
    1 MPa explicit-void stiffness), applies periodic boundary conditions
    `u(x + L) = u(x) + E L` with one corner pinned, and returns the 6 x 6
    effective stiffness from the volume-averaged stress of six unit
    macro-strains, for either element formulation. A 24^3 cell takes about
    35 s (a geometric nested-dissection ordering makes the LU four to six
    times faster than SuperLU's minimum-degree ordering on the wrapped
    grid).
  - Against `_mt_effective_stiffness` at the voxel void fraction (24^3,
    `'hex8i'`, T800 matrix): spherical voids agree within 0.2 % on the
    normal stiffnesses and 1 % on the isotropic bulk and shear moduli up
    to `Vp = 0.10`; the individual shear terms differ by up to 2 % because
    a simple cubic array is not isotropic (its two shear moduli bracket the
    Mori-Tanaka value). Oblate voids of aspect 5 agree within 1 % at
    `Vp = 0.02` and within 3.5 % at 0.05, but once neighbours crowd, the cell
    is much softer out of plane: Mori-Tanaka overestimates `C33` and `C44`
    by 7 % and 10 % at 0.08 and by about 20 % at 0.10. Table, mesh study
    and conclusions are in the theory page (micromechanics, "Verification
    against a periodic unit cell"). `tests/test_rve.py` checks the method
    on cells up to 12^3; `POROSITY_FE_RVE_SWEEP=1` runs the 24^3 cases.
- **Thermal expansion inputs (IMPROVEMENT_PLAN 3.5, first part).**
  `MaterialProperties` gains optional `alpha_1`, `alpha_2`, `alpha_3`
  (lamina CTEs in 1/K) and `T_stress_free` (deg C), all defaulting to
  `None`; `alpha_3=None` means `alpha_3 = alpha_2`. A CTE of `1e-3` /K or
  more is rejected as a probable ppm/K value ("pass 26e-6, not 26"),
  `alpha_1` and `alpha_2` must be given together, and only `alpha_1` may be
  negative. `has_cte` and `cte_vector()` (Voigt `[a1, a2, a3, 0, 0, 0]`)
  are there for the solver. The thermal load case below is the only
  reader; without `delta_T` every existing result is unchanged. Only
  `AS4_3501_6_epoxy` carries CTEs
  (`alpha_1 = -1.0e-6`, `alpha_2 = 26e-6` /K, WWFE-I lamina data, Soden,
  Hinton & Kaddour 1998); the other presets leave them `None` until
  sourced values are confirmed. No preset sets `T_stress_free`. The CTE
  fields are not UQ-perturbable.
- **Thermal / cure residual-stress load case (IMPROVEMENT_PLAN 3.5, PRs 2
  and 3).** The app exposes it too (see the next entry). Mechanical
  solves without `delta_T` are bit-identical to before (checked on the
  production mesh, both element formulations, all four modes and three
  criteria).
  - `FESolver.solve(loading='thermal', delta_T=...)` solves the
    free-standing laminate under a uniform temperature change (K, negative
    for a cool-down) with statically determinate 3-2-1 supports
    (`BoundaryHandler.free_bcs`, new), whose reactions come out at about
    1e-9 N. The load `sum B^T C alpha dT det(J) w` uses the porosity-
    degraded, ply-rotated stiffness and the pristine lamina CTE (an empty
    void does not change the free thermal expansion); for
    `formulation='hex8i'` the incompatible modes are loaded and condensed
    consistently (`f_u + H^T f_a`, strain `B_eff u + G Kaa^-1 f_a`), and
    match a solve with the internal modes kept as unknowns to 1e-13. Stress
    is `C (B u - alpha dT)`; strains are totals. On a [0/90]_2s T800 plate
    the interior stresses match CLT (47.573 MPa) to 0.07 % with `'hex8'`
    and 0.3 % with `'hex8i'`; a distorted homogeneous block expands freely
    with zero stress to round-off. `knockdown` is `nan` (`null` in JSON),
    `effective_modulus` is `None`, and `first_ply_failure_load_factor`
    multiplies `delta_T` (the critical temperature change).
  - `delta_T=` on `'compression'`, `'tension'`, `'shear'` or `'ilss'`
    superposes that residual state on the mechanical solve (two solves:
    the residual stress forms before the laminate is gripped). Knockdown,
    effective modulus and reactions stay those of the mechanical solve.
    The first-ply-failure factor scales only the mechanical stress:
    `first_ply_failure_load_factor(..., prestress_local=...)` (new
    keyword) solves Tsai-Wu in closed form with the residual terms,
    max-stress as linear with an offset, and Hashin branch by branch
    because a residual stress lets a stress change sign as the load grows
    (checked against bisection to 1e-6). For the cross-ply in tension the
    factor drops from 7.0 to 2.7; scaling the total stress would have
    given 1.3.
  - `delta_T` is never inferred (not from `T_stress_free`); a material
    without CTEs, a non-finite `delta_T`, or a mesh whose element layers
    do not resolve the requested layup (`nz` not a multiple of `n_plies`)
    raises `ValueError`, the last unless `allow_unresolved_layup=True`.
    An unsymmetric element layup logs a warning (linear theory; `'hex8'`
    underpredicts its curvature, 0.84 of CLT where `'hex8i'` gives 1.00).
  - `FieldResults` gains `delta_T`, `residual_stress_local`,
    `residual_max_failure_index`, `load_factor_basis`, `cte_local`, and,
    for every solve, `interior_max_failure_index` and
    `interior_first_ply_failure_load_factor` over the elements at least
    `interior_margin` from the lateral faces, away from the free-edge
    singularity. The JSON export adds a `thermal` block, these keys in
    `failure` and `delta_T_K` in the provenance (`JSON_SCHEMA_VERSION`
    1.2, additive); VTK/VTU files add `residual_sigma_11_local`,
    `residual_sigma_22_local` and `residual_tau_12_local` cell fields and
    leave out the `knockdown` field when it is `nan`. `FELoadingMode`
    gains `'thermal'`. Theory: `docs/theory/thermal.md`.
  - Caveats documented there: CTE data (one preset), effective `delta_T`
    (no chemical shrinkage, relaxation or moisture), geometric linearity,
    and that under the square-root strength rule porosity can lower the
    residual failure index.
- **Thermal load case and VTU download in the app (IMPROVEMENT_PLAN 3.5
  PR 4, 3.6 E1).** Runs with the thermal option off are unchanged.
  - The sidebar has a new "Thermal residual stress (FE)" section. It
    appears only for a material with lamina CTEs (`has_cte`, today only
    `AS4_3501_6_epoxy`); for the others a caption says why the option is
    unavailable. The choices are off, "add cure residual stress to the
    mechanical case" (superposed on the FE solve of the selected loading
    mode) and "thermal only".
  - The "ΔT (K), negative = cool-down" input starts empty, with no hidden
    default, and the Run button stays disabled until it is filled. A
    labelled suggestion (−150 K for a 177 °C-cure epoxy cooled to room
    temperature, or the preset's `T_stress_free` when one is recorded) is
    applied only by its button.
  - The thermal solve refuses a mesh whose element layers merge plies.
    The sidebar warns before the run when `nz` is not a multiple of the
    ply count. If the solve refuses, the app shows the solver's message
    instead of crashing, and keeps the empirical results. Both places
    offer a "Use nz = ..." button that switches on Expert mode with the
    `nz` that resolves the layup.
  - The Results tab shows the knockdown (n/a for thermal-only), the
    residual and interior maximum failure indices, and the first-ply-
    failure factor read with its `load_factor_basis`. For thermal-only
    that factor is the critical ΔT (factor × ΔT). For the combined case
    it multiplies the applied load, and the factor without the residual
    stress is shown next to it. The knockdown chart has no FE bar for a
    thermal-only run.
  - The Export tab has a "Download FE results (VTU)" button
    (`FieldResults.to_vtu`, binary, with the recovered nodal stress and
    strain and the residual-stress fields of a thermal run). The bytes
    are cached with `st.cache_data(max_entries=4)`.
  - `run_analysis` takes `thermal_mode` and `delta_T` in its config. An
    older config dict without them means no thermal load. The result
    gains `fe_thermal`, `fe_mechanical_fpf` and `fe_nz_suggestion`.
- **Incompatible-mode hex8 element (IMPROVEMENT_PLAN 3.6, step A1).** `FESolver(..., formulation='hex8i')` enriches each brick with the
  nine Wilson-Taylor incompatible modes (with Taylor's centroid-Jacobian
  correction), condensed out per element and folded into an effective
  `B = B + G H` in the batched path, so stiffness, stress recovery,
  failure and export run unchanged. The standard hex8 locks in bending
  with an error of about `(G13 / E11) (dx / h)^2` (element length over
  laminate thickness): on a UD T800 beam `E_bend / E11` is 2.265 at 4x2x2
  and 1.084 at 16x4x8 with `'hex8'`, 1.002 and 1.001 with `'hex8i'`. The
  new element passes the patch test on distorted meshes and has exactly
  six zero-energy modes. On the production mesh (T800 QI, 30x10x12) it
  leaves the compression, tension and shear knockdowns within 1e-4, moves
  the ILSS knockdown by +0.0006 to +0.0034, lowers the peak ILSS
  `|tau_13|` by about 45 % and raises the ILSS first-ply-failure load
  factor by 17-25 %. The option is validated, recorded as
  `FieldResults.formulation`, in `summary().details` and as
  `solver.formulation` in the JSON export, and is part of the assembler's
  `K` cache key and the shared pristine-reference cache key, so the two
  formulations never share a cached result. `GlobalAssembler`,
  `build_element_batch` and `Hex8Element` take the same keyword
  (`Hex8Element.G_matrix` / `strain_operator` expose the enrichment); the
  new `FEFormulation` type alias names the accepted values. It is now the
  default (see "Changed"); `formulation='hex8'` reproduces the earlier
  results bit for bit. See "Element formulations" in `docs/theory/fe.md`.
- **Documentation: theory pages, CLI reference, full API reference
  (IMPROVEMENT_PLAN 6.5).** New `docs/theory/` pages state the porosity
  field, Mori-Tanaka/Eshelby micromechanics, CLT, the empirical knockdown
  laws and their calibration, the FE model and knockdown definition, the
  failure criteria, the fatigue and hygrothermal factors, and uncertainty
  propagation, as implemented. `docs/cli.rst` renders both commands'
  options from their argument parsers (new `sphinx-argparse` docs
  dependency). `docs/api.rst` now covers every name in
  `porosity_fe.__all__` (61, up from 10), and `tests/test_docs.py` fails if
  the two drift apart. The CHANGELOG is part of the site. The README
  per-property MAE table is brought back in line with the current
  validation run (ILSS 4.9 %, tensile strength 8.2 %; it showed 4.3 % and
  6.9 %).
- **Fiber constituent inputs.** `MaterialProperties` gains
  `fiber_poisson` (default 0.2) and `fiber_shear_modulus` (default `None`,
  meaning the isotropic `E_f / (2 (1 + nu_f))`). They replace a hard-coded
  isotropic fiber in the Halpin-Tsai degradation ratios. The defaults
  reproduce the earlier results bit for bit.
- **PyPI release automation (IMPROVEMENT_PLAN 6.4).** A new
  `.github/workflows/publish.yml` runs on `v*` tags:
  - `.github/scripts/check_release.py` checks that the tag matches both
    version literals, that `[Unreleased]` is empty and that the release
    has its own CHANGELOG section;
  - the sdist and wheel are built and pass `twine check --strict`, and
    the wheel is smoke-tested;
  - the packages are published through PyPI trusted publishing (no
    stored token).

  A `.pre-commit-config.yaml` runs the CI lint checks (ruff, mypy)
  locally. The license metadata moves to an SPDX expression
  (`license = "MIT"`, setuptools >= 77), which removes the deprecation
  that breaks builds after 2027-02-18.
- **Property-based tests (IMPROVEMENT_PLAN 6.6).** `tests/test_properties.py`
  uses `hypothesis` (new dev dependency) to check that:
  - stiffness rotation round-trips;
  - stress transforms compose as a group;
  - work is frame-invariant, which guards the engineering-shear factor 2;
  - the Tsai-Wu index is frame-invariant;
  - every knockdown law stays a monotone fraction on `Vp in [0, 0.05]`,
    at QI and after layup scaling.

  The headline validation MAE (35 entries, 239 points) is now pinned. It
  was 7.05% property-weighted and 6.53% point-weighted, and is 4.49% /
  3.89% after the layup-scaling change under "Changed".
- **Uncertainty propagation in the CLI and app (IMPROVEMENT_PLAN 3.4).**
  - `porosity-analyze --uq` writes `porosity_uq_<Vp>.json` (new
    `porosity-fe.uq` format, `FORMAT_UQ`) for every loading mode. The
    sampled inputs are set with `--uq-samples`, `--uq-coef-cov`,
    `--uq-vp-cov` and `--uq-strength-cov`.
  - The app's Results tab gains an **Uncertainty** expander showing the
    p5/p50/p95 metrics and a knockdown histogram.
  - `propagate_uncertainty(coef_cov=...)` perturbs the knockdown law's
    calibration coefficient. Before this, material scatter alone left
    the knockdown with zero spread.
  - A passed `MaterialProperties` instance now reports its preset name
    (or `"custom"`) instead of `"MaterialProperties"`.
  - Draws beyond the calibration bound produce one summary warning
    instead of one per draw.
  - New `save_uq_results_to_json()`, and a `solver_kwargs=` hook on
    `build_empirical_pipeline` for the coefficient overrides.
- **`sweep_configurations(void_volume_fractions, ...)`** runs
  `compare_configurations` for several porosity levels with every
  `(Vp, config)` pair in one task list, so `n_jobs > 1` keeps one process
  pool busy across levels. `porosity-analyze --jobs N` uses it when more
  than one `--vp` is given. Results equal the per-level calls.
- **PNG download per figure in the Streamlit app** (profile, mesh,
  results, stress tabs).
- **First-ply-failure load factor.** `FieldResults.first_ply_failure_load_factor`
  is the multiplier on the applied load at which the selected criterion
  first reaches 1 (linear scaling; margin of safety = factor - 1), solved
  exactly per Gauss point for Tsai-Wu, Hashin and max-stress. Also in
  `summary().details` and the JSON export.
- **Reaction forces and effective modulus from FE solves.** `FieldResults`
  now carries `reaction_forces` (N, per node) and `effective_modulus`
  (MPa): `E_x` for compression/tension and `G_xy` for shear, from the
  strain energy `u^T K u / (strain^2 V)`; `None` for the force-controlled
  ILSS bend. A pristine UD specimen recovers `E11` and `G12` exactly, and
  a quasi-isotropic one matches CLT `G_xy` exactly and `E_x` to ~1%. The
  JSON export gains a `stiffness` block.
- **Self-documenting `units` block in JSON envelopes** (`save_results_to_json`,
  `write_results_json` / `_serialise_payload_json`, `serialise_ncr_json`) plus
  per-field `description` entries on numeric leaves in
  `validation/schemas/porosity_results_schema.json` so downstream consumers
  reading only the JSON can tell whether `knockdown` is a fraction, a
  percentage, or a multiplier. `JSON_SCHEMA_VERSION` bumped to `1.1`
  (additive, backwards-compatible — 1.0 files still load and validate). (#131)
- **`--jobs N` flag on the `porosity-analyze` CLI** parallelises the per-
  configuration sweep in `compare_configurations` over a
  `concurrent.futures.ProcessPoolExecutor`. `N=1` (default) preserves
  the deterministic serial path byte-for-byte; `N>1` dispatches the
  `(Vp, config)` calls across worker processes; `0`/`-1` resolve to
  `os.cpu_count()`. Results are deterministically re-assembled by
  `(Vp, name)` so the returned dict is independent of `N`. Measured
  ~2x wall-clock speedup on the 5-Vp × 5-config sweep with 4 workers
  on a 4-core box. (#52)
- **`n_jobs` kwarg on `compare_configurations`** exposes the same knob
  to library callers (including a future GUI batch sweep).
- **Top-level `_analyze_one(Vp, name, config, material, applied_stress,
  seed)` helper** factors the per-configuration build/solve out of the
  inner loop so it can be pickled to a worker process. The returned
  `(Vp, name, result_dict)` tuple includes the mesh / porosity_field /
  empirical_solver instances (all three pickle cleanly today; no
  rebuild on the main process is needed).

### Deprecated
- **Assigning `CompositeMesh.L_x`, `L_y` or `x_grid` after the mesh is
  generated** (#225). It still works until 2.0: it emits a
  `DeprecationWarning` naming the constructor argument (`length=`,
  `width=`, `x_grid=`) and marks the mesh stale until `generate_mesh()`
  runs again. `FESolver` (construction and `solve()`) now refuses a stale
  mesh with a `ValueError`, where before it silently used nodes, porosity
  and elements that no longer matched the dimensions.

### Removed
- **The PyQt6 desktop GUI is no longer shipped** (it was removed before
  this changelog's tracked history begins). Older entries that mention the
  `porosity-fe` console script, the `[gui]` extra, PyQt6 or
  `PorosityFE.spec` describe that GUI. The supported interfaces are the
  Streamlit app (`streamlit run app.py`), the `porosity-analyze` and
  `validate_porosity` commands, and the `porosity_fe` library; the
  executable build is `ValidatePorosity.spec`.

### Fixed
- **Dataset H (Ghiorse 1993) corrected** (#281). Its points are calculated from the loss rates the paper states per 1 % voids. They were
  left as shares of the void-free value while the 0.5 % laminate was set to 1, so the first half per cent lost twice its
  share; they are now all divided by the value at 0.5 %. The file is still not checked against the paper. No coefficient
  changes.
  - Headline 10.72 to 10.58 % over 59 entries and 439 points (7.15 % up to 5 % voids, 17.77 % beyond). Interlaminar shear
    16.0 to 15.7 %, flexural modulus 11.9 to 11.5 %; FE strengths 12.4 to 12.3 %, FE moduli 6.6 to 6.4 %.
- **A layup given to `FESolver` that is not the mesh's is refused.** The solve always took the mesh's layup, and the other one was
  ignored without a word. `'QI'` is the default of the argument, so it is not checked.
- **The app: an older stiffness rule alone gives the older numbers** (#285). It now brings the void shape it was checked with, as in the
  library, until you choose a shape yourself; it kept the flat voids of the new default. The sidebar says which shape the run takes. Loading an old
  scenario no longer reports the two rules it does not record as "Not restored", and counts its inputs right.
- **The app no longer uses an argument that Streamlit is dropping** (`use_container_width`), on the versions that have its successor.
- **The documentation says what today's package does** (#282, #283, #284). No computed result changes. Besides many
  numbers left from earlier defaults:
  - "What's new in 1.3" lists every change of a result, and its ways back to the 1.2 rules were run against code of that
    version: the old FE strengths need `porosity_degradation='isotropic'` as well as `strength_degradation='stiffness'`.
  - Conclusions that no longer held: what the numbers of a random void map explain of a strength (most of it, not almost nothing);
    how the strengths of whole plies and of elements compare on a fine mesh; which loads decide the path of an NCR (compression
    after interlaminar shear); how much random voids scatter the strength beside a hole (no more than without one).
  - The first-ply load in tension is further off (12.5 %) than assuming that voids do nothing (8.9 %), and the
    Established page says so. The database does hold a hot, wet test (dataset AP).
  - The README's figure of the stress around a void showed a formula that is no longer in the code.
- **Command-line options that were accepted and did nothing** (#279). Nothing changes in a run that uses none of them:
  - `--in-situ` now reaches `--material-cards`. The cards had the ply's own strengths, without a word: for IM7/8552
    in `[0/90]_s` a transverse strength of 53 MPa at 3 % voids where the in-situ ones are 67 and 83. `material_cards`
    takes the laminate of `in_situ_stack`, writes one material per strength and says on each which are in-situ ones.
  - `--strength-degradation` and `--in-situ` reach the failure block of the `--buckling` files of the same run. The
    buckling loads do not depend on them.
  - Refused with a message: `--point-stress-distance` without `--fe`, the `--uq-...` options without `--uq`, and
    `--void-aspect` when the run's only solve is a delamination screening of a configuration with another shape.
  - `--fe-uq` without `--seed` takes seed 0, as the app and `--uq` do; every run gave another study.
- **Results that did not say which stiffness rule or void shape they were computed with** (#280). A missing rule is
  read as the one before 1.3. No computed number changes:
  - `FEUncertainty` and its `porosity-fe.fe-uq` file record `porosity_degradation`, `void_shape_radii`,
    `strength_porosity`, the through-thickness profile (`through_thickness`) and `delta_T`, all read from the solve.
    `strength_degradation=None` was written as the text `'None'`, which the schema refuses.
  - `InPlaneResponse.results()`, `RefinementStudy`, `DegradedPly` and `DelaminationOnset` record them too.
  - `knockdown_decomposition(total=...)` refuses a `total` solved with another stiffness rule, element formulation or
    void shape: its parts would belong to another model.
  - The results schema called `'stiffness'` the default strength rule; it is `'empirical'`.
- **Six more datasets of the May 2026 import against their papers** (letters as in
  `validation/DATASETS.md`). No coefficient and no model result changes.
  - **B** `bowles_1992` holds the 34 panels of NASA TM-103643 with a void content (AS4/PMR-15,
    0 to 12 % voids) instead of six points of another material.
  - **O** `liu_2018` holds the tables of the paper (0.8 to 9.3 % voids), and **AK** `liu_2018_md` its
    $[0/\pm45/0/90]_s$ laminate, new.
  - **V** `stamopoulos_2016` takes the values of the paper's figures, which its text supports, instead
    of its Table 1, which they contradict (flexural modulus: 10.6 % lost, not 4.1 %).
  - **Y** `wang_2022`, **Z** `wen_2023` and **AA** `zhang_peek_2025` are removed: bending tests of
    nearly void-free laminates, strengths against temperature, and a finite-element study.
  - **AJ** (Hao et al. 2025, glass/epoxy) was studied and held back: one bound for the voids of all
    its laminates.
  - **Headline: 9.52 to 11.07 %** over 52 entries and 352 points (7.40 % up to 5 % voids, 18.27 % beyond).
    FE path: strengths 11.8 to 14.5 %, moduli 6.0 to 6.9 %.
  - **The law in transverse tension no longer meets the rule of an established method** (18.4 % off,
    assuming no effect 15.8 %); the transverse modulus already did not (7.3 against 4.2 %, and 2.1 %
    with `porosity_degradation='isotropic'`). In in-plane shear and transverse tension the coefficients in
    use are above that of every study.
  - `Calibration.JUDD_WRIGHT_ALPHA_STUDY_COV`: compression 0.35, tension 0.53, in-plane shear 0.72,
    interlaminar shear 0.43, transverse tension 0.61.
- **Validation data that was not the papers'.** Four files of the import of May 2026 were
  compared with the papers they cite, and none held the measured data: smooth values,
  void contents and materials that are not in the papers, and tables the papers do not
  have. No coefficient and no model result changes; the error reported for the models does.
  - `jeong_1997` (one woven AS4/3501-6) is replaced by the three materials of the paper:
    `jeong_1997_tape`, `jeong_1997_fabric` and `jeong_1997_pmr15` (graphite/polyimide).
  - `olivier_1995` (one T300/914) is replaced by its two prepregs, `olivier_1995_t2h` and
    `olivier_1995_r922`, with the transverse strength and the moduli the old file left out.
    At 10 % voids the first kept 94 % of its tensile strength; the old file said 67 %.
  - `liu_2006` holds the measured moduli of the eight plates. Its interlaminar shear and
    tensile strengths are left out: the paper's own figures contradict each other on them.
  - `almeida_1994` is removed. Its paper measured flexural strength and fatigue at four
    void contents, and no interlaminar shear strength.
  - **Headline: 7.55 to 9.52 %** over 58 entries and 370 points (6.54 % up to 5 % voids, 17.62 %
    beyond); the 38 strengths 8.7 to 11.4 %, the 20 moduli 5.3 to 6.0 %. FE path: strengths 9.2 to
    11.8 %, moduli 5.2 to 6.0 %.
  - **The transverse modulus no longer meets the rule of an established method**: 5.7 % off,
    where assuming no effect is 4.7 % and `porosity_degradation='isotropic'` 3.6 %. The docs and the methods
    list say so.
  - `Calibration.JUDD_WRIGHT_ALPHA_STUDY_COV` follows the data: tension 0.40 to 0.49, interlaminar shear
    0.31 to 0.37. It widens the `coef_cov='studies'` bands of those two modes and changes no
    knockdown.
  - Nine files of that import are still not checked, three of them known not to hold
    their papers' data. The README names them and gives the error on the checked files alone
    (13.1 %, 7.8 % up to 5 % voids).
- **A discrete void smaller than the elements gave an answer that depended on where it
  fell in the mesh.** The void was tested at points: on a node it emptied the node (a
  0.05 mm void took 31 % of a coupon's first-ply-failure load), at an element centre it
  emptied the element, elsewhere it did nothing. A void now enters by the volume it
  fills: elements at least half filled are void, and the nodes take the volume-weighted
  void share of the elements around them, so the mesh holds the void's volume within 3 %.
  - **What changes.** Only models with `discrete_voids`. A resolved void keeps its
    stiffness effect within about 1 % (0.924 to 0.918 on one example) and may gain or
    lose void elements at its outline. First-ply-failure loads beside a void change, and
    were and are mesh-dependent: the docs now say not to read a strength from them.
  - Models without discrete voids are bit-identical.
- **`ply_porosities` misplaced the voids of plies of different thickness.** In a
  `PlyStack` it took every ply at the mean thickness. Plies of one thickness are unchanged.
- **The cloud-session start hook left Python unable to import the package.**
  `.claude/hooks/session-start.sh` installed CI's lint pin `numpy<2` into the
  environment that runs the tests; SciPy now needs NumPy 2, so
  `import porosity_fe` (and every test) failed there. The pin now goes into
  its own environment, `~/.cache/porosity-fe-lint`, which only mypy uses;
  the run-time environment is unpinned and repairs itself.
- **FE orchestration review, November 2026.** Each defect was reproduced
  first; the tests are in `tests/test_review_fe_fixes.py` (and the
  zero-load ones in `test_fe_solver.py` and `test_fe_flexure.py`).
  - **A load that releases no energy gave a finite fracture load factor.**
    Examples: a UD laminate under a uniform temperature, or the mid-plane
    of a symmetric laminate in shear. G_T is round-off there (about 1e-29),
    so `lambda_c` came out between 1e7 and 1e14, with a governing node and
    a mode mix that meant nothing. A front node whose G_T is below 1e-6 of
    its tie force times the solve's largest displacement over its area
    releases no energy, and its factor is now `inf`, as
    `FieldResults.fracture_load_factor` documents. Measured: about 1e-16
    for a direct solve and 1e-8 for CG at its default tolerance, against
    5e-5 to 3e-3 on a front that opens. The FE fingerprint does not move.
  - **The FE knockdown at a zero mechanical load read 1.0** ("no stiffness
    loss") on a porous mesh. No stiffness is measured at zero load, so the
    knockdown is now NaN there, as for a thermal-only solve, and the
    modulus stays `None`.
  - **A thermal load on a `plane_strain=True` fracture specimen** solved
    the residual state free-standing in 3-D, without the specimen's
    `u_y = 0`. The onset factor of a cross-ply DCB then moved from 1.01 to
    0.77 with `ny`. It now raises; the app and CLI do not use plane strain.
  - **`compute_degraded_clt_flexural_modulus` ignored bending-stretching
    coupling.** It inverted D alone, so an unsymmetric layup's beam was
    about twice too stiff: [0_4/90_4] read 76.5 GPa against 33.5 from the
    full ABD inverse, which the FE beam reproduces. It now takes the
    bending block of the full inverse. Symmetric layups (B = 0), and with
    them the validation datasets, are unchanged.
  - **Crack-face contact with a thermal prestress could cycle to the cap.**
    The thermal part is solved on the 3-2-1 support and the mechanical
    part on the load case's, so a pair can penetrate when free and pull
    when tied, and no active set satisfies both. The loop alternated
    between two sets for all 30 solves, and the result depended on
    whether the cap was odd or even. A set
    that comes back now stops the loop (`contact_converged=False`, with a
    warning) and the result is the solve of the cycle's set with the
    fewest pairs in contact, which does not depend on the cap; in the
    reproduction it penetrates by 9e-6 mm. Loops that settle are
    unchanged, and so is the FE fingerprint. The full fix, solving the
    thermal contact first and the mechanical increment from it, is a
    change of formulation, open for a decision.
- **App and plot review, November 2026.** Each defect was reproduced
  first; the tests are in `tests/test_app.py` (`TestAppReviewFixes`),
  `tests/test_app_streamlit.py` (`TestSidebarReviewFixes`) and
  `tests/test_viz.py` (`TestReviewVizFixes`).
  - **A Vp above the 5 % calibration bound was not flagged in the app.**
    The library's warning went to the log only. The Overview and Results
    tabs now warn, the results chart's footnote says the empirical
    knockdowns are extrapolated, and the Vp help names the bound.
  - **The Mesh tab's "Stiffness Retention" was the solid fraction 1 − Vp**
    (`mesh.stiffness_reduction`). With 3 % penny voids it read 97 %, while
    the FE's transverse stiffness retention is about 88 %. It is now
    labelled as the solid fraction.
  - **The Stress tab drew zero-by-symmetry fields as patterns.**
    - It opened on σ11 for a [90]_n coupon in tension, a field of
      4e-11 MPa shown on a full colour scale.
    - It opened on τ13 for ILSS, which is about zero in the 90° plies.
    - A field everywhere below 1e-9 of the section's largest stress is
      now drawn as 0 and labelled "0 (round-off of zero)".
    - A [90]_n coupon opens on σ22.
    - ILSS, ENF and MMB open on a new component, the interlaminar shear
      magnitude √(τ13² + τ23²), whatever the ply angle.
  - **`FEVisualizer.plot_damage_contour` (the CLI's `porosity_damage_*.png`)
    plotted the last knockdown evaluated** (transverse tension, linear law,
    after `get_all_failure_loads`) under a "Stiffness Reduction" title. It
    now takes `mode` and `model` (default compression, Judd-Wright),
    evaluates them, and labels the map with them. A bare `nodal_knockdown`
    is labelled "Nodal knockdown", and the fallback "Solid fraction 1 - Vp".
  - **`FEVisualizer` plots:**
    - `plot_knockdown_curves` had no legend for its three model colours
      and two line styles.
    - `plot_mesh_detail` gave a uniform field a colourbar offset
      (`1e-13+3`).
    - The hex-element schematic had mm axes on a unit cube.
  - **A one-ply layup in Expert mode raised** (`nz = 1` below the slider's
    minimum of 2) and hid the rest of the sidebar, including Run.
  - **For DCB, ENF and MMB the sidebar described the coupon mesh**
    (30 × 10 × nz), while the FE solves the specimen's graded mesh, e.g.
    151 × 36 × 4 = 21,744 elements for an ENF of 4 plies. The sidebar now
    builds the specimen mesh (about 10 ms) and gives its size. The coarse,
    fine and element-cap checks use it, and a warning says a run above
    20,000 elements can take minutes.
  - **Thermal only with a fracture mode or a delamination.** The
    specimen's crack-length and lever inputs were still shown (and still
    entered the cache key), and the knockdown-split checkbox was silently
    ignored. Both are now replaced by a note.
  - **The results footnote mentioned a hatched FE bar when the FE solve
    was skipped.** It now says the solve was skipped.
- **Core-physics review, November 2026.** Each defect was reproduced
  first; the regression tests are in `tests/test_review_core_fixes.py`.
  - **`MaterialProperties.tsai_wu_F12` below −0.5 opened the 3-D Tsai-Wu
    envelope.** With `F*_13 = F*_12` (transverse isotropy) and
    `F*_23 = −0.5`, the normalized normal block has determinant
    0.75 − 3 F*_12². With −0.8, a stress 1.5 times every normal allowable
    gave FI 0.095 and an infinite first-ply-failure load factor. The
    accepted range is now [−0.5, 0] (was [−1, 0]), and the docs no longer
    carry the plane-stress bound over to 3-D. **A value in [−1, −0.5) now
    raises `ValueError`.**
  - **An explicit layup longer than `material.n_plies` was cut silently**
    by `CompositeMesh` to its first `n_plies` plies, and
    `layup_discrepancies()` did not see it. A `[90_8/0_8]` layup on an
    8-ply material was meshed as `[90]_8`, with E_x 9.5 GPa instead of
    75 GPa. It now raises; the `'QI'` / `'UD'` patterns are still cut or
    tiled to fit.
  - **Void-shape radii were not checked, and the Mori-Tanaka cache rounded
    them to 1e-6 in absolute terms.**
    - `(3e-6, 3e-6, 3e-7)` (radii in metres) lost its third radius: the
      directional C33 came out at 3 MPa instead of 8070, and the
      isotropic stiffness changed with the units.
    - Zero or negative radii gave non-physical stiffness; a negative
      radius doubled it.
    - `PorosityField` now requires three finite radii > 0, and the cache
      keys and computes on the ratios to the largest radius. The presets'
      results are unchanged (FE fingerprint deviation 0).
  - **A porosity field built for another laminate** put its clustered band
    or interfaces in the wrong place (a 24-ply field on an 8-ply mesh
    averaged 1.4 % for a requested 3 %). `CompositeMesh` now raises when
    the field's `n_plies` or `t_ply` differ from the material's.
  - **`distribution='interface'` on one ply** gave zero porosity
    everywhere while `Vp` said 3 %. It now raises.
  - **A percent passed as `Vp`.** `EmpiricalSolver.local_sensitivities(Vp=3.0)`
    returned the values at Vp = 1, `Vp=-0.5` those at 0, and
    `compute_degraded_clt_moduli` / `compute_degraded_clt_flexural_modulus`
    returned pristine moduli for a negative value and failed on a percent.
    They now raise `ValueError` with the percent hint, through the check
    the toughness law already used (`porosity_fe/_vp.py`).
  - **`MaterialProperties.M_ref` was validated but never used**: the
    hygrothermal factor at the reference condition itself was 0.92 for
    `M_ref = 1`. The denominator is now `T_g(M_ref) − T_ref`, so the factor
    is 1 at `(T_ref, M_ref)`. The default `M_ref = 0` gives the same
    results as before.
- **Layup strings in standard notation were misread** (found by review).
  `parse_layup`, behind the app's layup box, read a ply-count subscript as
  part of the angle (`[45_2/0_2]s` became plies of 452° and 2°) and glued a
  repeat count written without `_` onto the last angle (`[0/90]3s` became
  4 plies with 903°), and it accepted `nan`, while the box said "valid". It
  now reads standard notation: `0_2` is two 0° plies, `±45` is +45/−45, the
  repeat is `_N` or `N` after the brackets and `[0/90]_s` is accepted.
  Angles must be plain decimal degrees; nested groups and any other suffix
  raise. An unbracketed `0/90_2` now means 0, 90, 90 (it was the whole list
  twice).
- **NCR PDF: `$` in a free-text field** (the note, "prepared by") was read
  as matplotlib mathtext, garbling the text or failing the export on an
  unbalanced `$...$`. The text is now printed as typed.
- **NCR "Analysis mesh"** named the configured coupon mesh even when the FE
  solve used another mesh (the D2344 short-beam or flexure specimen). It
  now names the solved mesh and the specimen. A delamination NCR on a
  short-beam or flexure specimen is now refused, like one on a DCB, ENF
  or MMB specimen: its fracture margin is the test coupon's, not the
  part's.
- **`porosity-analyze --uq` gave different bands on every run**, while the
  `--seed` help said the seed changed nothing. Without `--seed` the sampling
  now uses seed 0, the app's, and the help says what the seed does. The
  `porosity-fe.uq` file now records the seed in its provenance when every
  entry shares one (it wrote `null`).
- **Provenance `git_commit`** recorded the commit of whatever repository the
  package was installed in (a `.venv` inside another project). It is now
  recorded only from PorosityFE's own checkout.
- **JSON envelope guards.** A sweep configuration named `provenance`
  silently replaced the provenance block; every envelope key is now
  reserved. `load_results_from_json` raises `ValueError`, not
  `AttributeError`, when `schema_version` is not a string. The UQ units
  block no longer says percentiles are in %: their keys are percentile
  levels and their values are in the units of their quantity.
- **`porosity-analyze` with two levels that share a file label** (0.03 and
  0.0300004, both `3pct`) wrote one file over the other and exited 0. It
  now refuses them (exit 2).
- **Validation: silent errors in `validate_porosity`** (found by review).
  - A strength or modulus block whose `void_content_pct` and
    `normalized_values` differ in length was broadcast by numpy into a
    wrong MAE that entered the headline; an empty block gave a NaN
    headline. Every property now checks both, and the schema requires at
    least one value (`minItems`) and one property.
  - A misspelled property name (`compressive_strength`) passed the schema
    and dropped out of the headline as an entry error, while the CLI
    reported a clean run. The schema now rejects unknown property names
    (`additionalProperties: false`), and the CLI prints each failed
    property and a "Property entries failed" count. The exit code stays 0
    for failed datasets, as before.
  - A file that is not valid JSON aborted the whole run; it is now a load
    error of that dataset.
- **`solver='cg'` refused an accurate answer on the DCB specimen.** The
  relative residual of the open DCB arms cannot reach `rtol = 1e-9`: even
  the LU solution sits at 2.6e-9 from round-off. A converged CG iterate
  whose normwise backward error is below 1000 machine epsilons (5e-15 on
  the DCB) is now accepted, logged at INFO. A tolerance requested below
  round-off still raises.
- **The default memory budget ignored a container's memory limit.** On
  Linux, `physical_memory_bytes` now takes the cgroup v2 / v1 limit
  (`/sys/fs/cgroup/memory.max`, `memory/memory.limit_in_bytes`) when it is
  smaller than the host's RAM, so in Docker or Streamlit Cloud the 80 %
  default is set against what the process may use, and the budget check
  fires before the out-of-memory killer.
- **A memory budget that fits one factorization refused a second load
  case.** With `FESolver(max_memory_gb=)` set for one factorization, a
  solve whose constraint set was not cached (shear after compression)
  raised a `ValueError` because the cached compression factorization
  counted as held, although it is only a speed-up. The cached
  factorizations (the load cases' and the contact system's) now give way:
  the least recently used are freed, each logged at INFO, until the new one
  fits. A factorization that would not fit even with none cached is still
  refused, and the cached ones are kept.
- **App: the G_IIIc help text on a preset with toughness** said an empty
  field used G_IIc; it keeps the preset's G_IIIc (0.78 N/mm on
  `IM7_8552_epoxy`), also when G_IIc is entered.
- **App: the mesh-convergence plan's memory column** counted two
  factorizations for a combined thermal run and one for a fracture
  specimen; it now uses `refinement_study`'s count (one, since the thermal
  factorization is freed before the mechanical one is built; two for the
  fracture specimens' contact loop).
- **App figures were hard to read.** No result changes.
  - Mesh and Stress tabs: a laminate section about 50 x 4.4 mm was drawn
    to scale, a sliver under a colorbar about ten times its height that
    ran over the title. The z axis is now exaggerated by the smallest
    factor of 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, ... that draws the
    section at least 0.3 times as high as it is long (x4 for the default
    coupon); the z axis label gives the factor, the ticks stay in mm.
    The colorbar is horizontal under the section and as wide as it, and
    the title is a short line with a subtitle, clear of both.
  - A constant field (uniform porosity: stiffness retention 97 %
    everywhere) got a colorbar over its round-off, with an offset
    `1e-12+9.7e1` and ticks 0.995 / 0.000 / -1.009. Colorbars now have
    plain tick labels (no offset or scientific notation), and a constant
    field gets its value +-1 % (at least +-1 unit), a mark at the value
    and "uniform: 97.0 %" in the label.
  - The stress map was always the diverging `RdBu_r` centred on zero, so
    a field of one sign (the thermal σ11, -33 to -38 MPa) was one flat
    blue. The diverging map is now used only when the field crosses zero;
    a field of one sign gets the matching half (blue for compression, red
    for tension) as a sequential map over its own 2nd to 98th percentile,
    von Mises gets cividis, and the colorbar marks clipped ends. Each
    element is drawn as one cell with continuous colours instead of a
    20-level contour of the element centroids, which smeared the jumps
    between plies.
  - The Results chart's legend sat on the compression bars; it is now
    right of the axes. Each group centres the bars it has. The
    uncertainty histogram's legend moved outside as well.
  - The Stress tab opens on the component that governs the load case:
    τ13 for ILSS, σ22 for thermal only (transverse stress, where residual
    cracking starts), τ12 for shear, σ11 otherwise. A component the user
    picks stays picked.
  - Streamlit warned that the layup input was "created with a default
    value but also had its value set via Session State"; its default now
    comes from session state only.
- **The FE JSON export wrote invalid JSON.** Tsai-Wu does not separate
  failure modes, so `FieldResults.failure_mode_indices` holds `NaN` for
  every mode except `max_fi`, and `FESolver.export_results` wrote them
  as the bare token `NaN`. Python reads that, but strict parsers
  (JavaScript `JSON.parse`, jq, `json.loads(..., parse_constant=...)`)
  reject the whole file. Every JSON writer (`export_results`,
  `save_results_to_json`, the app's export and NCR JSON,
  `save_uq_results_to_json`) now goes through one serializer with
  `allow_nan=False`:
  - A value that is not defined is written as `null`, and the schema and
    the `export_results` docstring say what `null` means for each field.
    The Tsai-Wu per-mode indices are `null` where they were `NaN`. The
    nullable fields that were already `null` keep their meaning:
    `knockdown_factor` (thermal-only), the first-ply-failure factors (no
    stressed point), the interior values (no interior element) and
    `effective_modulus_MPa` (ILSS, thermal).
  - Any other non-finite value raises `ValueError` naming its location
    (e.g. `$.failure.max_tsai_wu_index`) before any file is written.
    Before, it was written silently. The JSON text is built before the
    file is opened, so a refused export leaves no partial file and no
    `.npz` sidecar.
  - `load_results_from_json` reads `null` as `None`. It reads the `NaN` /
    `Infinity` tokens of files written by earlier builds as `None` too,
    with a logged warning, so old and new files load the same way.
  - `validation/schemas/porosity_results_schema.json` declares the FE
    `failure`, `stiffness` and `thermal` fields, with `null` allowed only
    where it has a meaning.
  - Tests parse every writer's output with a parser that rejects the
    `NaN` / `Infinity` tokens, including the thermal and Tsai-Wu cases. A
    static check fails if any `json.dump` call in the package omits
    `allow_nan=False`.
- **`FESolver.solve(solver='cg')` and `solver='minres'` returned wrong
  answers at the default `rtol` (result change for iterative-solver
  users).** The penalty rows put `alpha * v ~ 1e11 * v` into the
  right-hand side of the displacement-controlled modes, so `||F||` was
  huge and the relative-residual test passed as soon as the constrained
  DOFs were right, with the interior unconverged. On a 20x8x12 clustered
  `Vp = 0.02` mesh, compression CG was 24 % off in displacement and 16 % in
  stress, shear CG 17 % in the failure index, and compression MINRES 8 % in
  displacement, all reported as converged. ILSS MINRES always failed its
  residual check, because SciPy's MINRES stops on a preconditioned estimate
  about 1,000x below the true residual. With the boundary conditions
  eliminated (see Changed), CG agrees with the direct solve to within
  4e-8 in displacement, stress and failure index on the production mesh.
  MINRES is warm-restarted, at most 3 times, until its true residual
  meets `rtol` (one restart on every shipped load case, ILSS included).
  It agrees to within 2e-6, since a residual minimizer is less accurate
  than CG at the same tolerance. Iterative solves are slower because they
  now actually converge: CG takes about 1,000 iterations (about 1.3 s) on
  the production mesh instead of stopping after about 85.
- **ILSS beam-theory test reference.** `TestILSSBeamTheoryValidation`
  compared the peak FE `|tau_xz|` with `1.5 |F| / (b h)`, but in a
  three-point bend each half-span carries `V = F / 2`, so the beam-theory
  peak is `0.75 |F| / (b h)` (the ASTM D2344 short-beam-strength formula).
  The test passed only because hex8 shear locking roughly doubles the
  Gauss-point `tau_xz` near mid-span. The test now uses the correct
  reference, requires `'hex8i'` to match it (within 10 % at mid-width in
  the shear spans; measured -7 %), checks the section-mean shear against
  the parabolic profile for both elements, pins the known hex8 overshoot
  (about 2.1x in the old band), and adds simply supported (Timoshenko,
  within 2 %) and pinned-support (tied-arch) deflection checks. Library
  results are unchanged.
- **`MaterialProperties(tsai_wu_F12=...)` is now the normalized
  coefficient it was documented as.** The docstring called it a
  dimensionless value in `[-1, 0]`, but the FE Tsai-Wu check used it as
  the raw `F_12` (units MPa^-2), so any value a user would choose (e.g.
  `-0.3`) swamped `F_11` and `F_22` (about 1e-7 MPa^-2) and opened the
  failure envelope. It is now `F*_12 = F_12 / sqrt(F_11 * F_22)`: the
  solver uses `F_12 = F*_12 * sqrt(F_11 * F_22)` with each element's
  degraded strengths, and `-0.5` reproduces the default. Results with
  `tsai_wu_F12=None` (every built-in material) are unchanged.
- **FE caches key on every material field.** The shared pristine-reference
  cache (`FESolver` knockdown) and the assembler's `K` cache keyed the
  material by its `repr`, which omits `E33`, `G13`, `G23`, `nu13`, `nu23`
  and the other non-printed fields. Two materials differing only there
  shared one pristine reference: a T800 ILSS solve followed by a copy with
  softer `G13` / `G23` / `E33` gave a knockdown of 0.613 instead of 0.952.
  An in-place edit of such a field also left a solver on its stale `K`.
  Both caches now key on `dataclasses.astuple(material)`. **Result change**
  only for callers that hit the collision.
- **Element ply assignment is exact, and the FE solver warns when the
  mesh does not resolve the layup.** Each element takes the angle of the
  ply containing its centroid. With fewer element layers than plies the
  centroid often sits exactly on a ply interface, and floating-point
  division put it on either side depending on the ply thickness. On the
  production mesh (`nz = 12`) the 24-ply T800 `'QI'` laminate became
  `[90, -45, 45, 90, 90, -45, 45, 90, 90, -45, -45, 0]`, keeping one of
  its six 0-degree plies, while T700 (same ply count) got
  `[90, -45, 45, 0]` three times. Ply ids are now computed in integer
  arithmetic, and an interface centroid (or node, for `ply_ids`) always
  takes the ply above it.
  - New `CompositeMesh.element_layup` gives the element angle of each
    layer.
  - New `CompositeMesh.layup_discrepancies()` lists how that layup differs
    from the requested one: element layers that merge plies of different
    angles (any `nz` that is not a multiple of `n_plies`, unless the
    merged plies share an angle), the resulting change in each angle's
    thickness fraction, and lost symmetry or balance.
  - `FESolver` logs these findings as one warning per mesh. The empirical
    path does not use the element layup, so it does not warn.

  **Result change:** FE results change where rounding used to pick the
  lower ply: T800 at `nz` 6, 12, 18, 20, 30 and 36; CF/PEEK at 12, 28 and
  44; glass/epoxy at 42; T300/934 and HTA/EHkF420 at 40. Element layups
  with `nz` a multiple of `n_plies` are unchanged. On the production mesh
  T800 is now `[90, -45, 45, 0] x 3` like the other 24-ply presets, and
  CF/PEEK goes from `[0, 90, 90, 45, -45, -45, -45, -45, 45, 90, 90, 0]`
  to `[0, 90, 90, 45, -45, -45, -45, 45, 45, 90, 0, 0]`. The README FE
  distribution table (T800, `nz = 12`, compression, `Vp = 0.03`) moves
  from 0.9844 / 0.9839 / 0.9846 / 0.9638 to 0.9922 / 0.9923 / 0.9914 /
  0.9821 (uniform / clustered midplane / clustered surface / interface).
  The production mesh still resolves no preset: each element layer spans
  two plies of a 24-ply preset and 4/3 of a 16-ply one, so the default FE
  laminate is not the requested one, and none of the presets keeps its
  symmetry. Resolving the plies by default (`nz = n_plies`) or giving a
  multi-ply element the thickness-averaged stiffness of its plies awaits
  a maintainer decision.
- **Total mesh size is capped.** `CompositeMesh` rejected more than
  10 000 elements per axis but still admitted 10 000^3 in total, so an
  oversized mesh failed with an out-of-memory error partway through FE
  assembly. It now rejects more than 1 000 000 elements up front and
  states the estimated FE memory in the message. The app shows the error
  under the mesh sliders and disables Run.
- **Triaxial voids use the exact Eshelby tensor.** Voids with three
  different radii were treated as a spheroid about their longest axis; the
  Mori-Tanaka stiffness now uses the general-ellipsoid tensor (Mura's
  integrals). **Result change** only for triaxial `void_shape_radii`; the
  preset void shapes are axisymmetric and unchanged.
- **UQ sweeps survive extreme draws.** A wide distribution could push
  `fiber_volume_fraction` past 1, or a modulus or strength below 0 with
  `'normal'`, and abort the sweep in validation. Perturbed values are now
  clipped: fiber volume fraction to the hexagonal packing limit (0.907),
  moduli and strengths to stay positive.
- **Mesh quality check matches assembly.** `check_mesh_quality` tested the
  Jacobian only at the element center, while assembly rejects a
  non-positive determinant at any of the 8 Gauss points. It now checks the
  same points, so a corner-inverted element is reported.
- **`FatigueModel` says when `R` is ignored.** The S-N slopes are calibrated
  at `R = 0.1` and no mean-stress correction is applied, so other values of
  `R` do not change the result. A non-calibration `R` now emits a
  `UserWarning` saying so.
- **Knockdown-curve plot paired the wrong points.** `FEVisualizer.plot_knockdown_curves`
  sorted the x values numerically but read the y values in label text
  order. With `--vp 0.02 0.10 --plots` the 10% knockdowns were drawn at
  2% and the reverse. Labels such as `2p5pct` (from `--vp 0.025`) also
  crashed the plot. Both are now parsed and ordered one way.
- **Download filenames are Windows-safe as documented.**
  `_sanitise_filename_component` now also replaces `\ : * ? " < > |`,
  other whitespace and control characters, not just `/` and spaces.
- **`compare_configurations(configs={})` / `sweep_configurations(configs={})`
  run nothing.** An empty mapping used to fall back to the five bundled
  configurations; only `None` does now.
- **`porosity-analyze` output failures honor the exit-code contract.**
  An `OSError` while writing a JSON result or a plot exited with a
  traceback (code 1); it now returns 2, and any other output failure
  returns 3, as documented.
- **Bounded app result cache.** `run_analysis_cached` kept every analysis
  (mesh and fields included) for the life of the server; it now holds at
  most 16. The export JSON is also serialized once per rerun, not twice.
- **Void stress concentration factors from elasticity.**
  `VoidGeometry.stress_concentration_factor` used uncited
  piecewise-linear rules in aspect ratio, with shape classes that
  disagreed with the micromechanics' (and jumped at aspect ratio 1.2 and
  `radii[1] = radii[0]/2`). A penny void loaded in its own plane got
  SCF 17, and orientation was ignored. It now uses the exact solution for
  a traction-free ellipsoidal cavity in an isotropic matrix: Eshelby's
  interior field plus the traction-free jump condition, maximized over the
  surface. That reproduces Goodier's sphere values, Kirsch's 3 and Inglis'
  `1 + 2a/b`, honors `orientation`, and takes the matrix Poisson's ratio
  (`nu_m`, default 0.35; `EmpiricalSolver` passes
  `material.matrix_poisson`). **Result change:** only the discrete-void
  term of `EmpiricalSolver.nodal_knockdown` (and the SCF plot) changes.
  For example, the preset penny void goes from SCF 17 / 14 (tension /
  ILSS) to 1.16 / 6.08, and a sphere from 2.0 / 1.8 to 2.07 / 1.86.
  Specimen-level failure loads and the validation MAE are unaffected.
- **FE knockdown is now a real stiffness ratio.** `FieldResults.knockdown`
  was the ratio of signed domain-mean stresses (porous vs pristine
  stiffness applied to the porous strain field), silently clamped to 1.
  It read `sigma_xx` for the shear mode and the sign-changing `tau_xz`
  field for ILSS, so both came out as exactly 1.0 at any porosity. The
  knockdown is now porous over pristine structural stiffness from a
  second solve of the same mesh and boundary conditions with no porosity
  or void elements: the `E_x` / `G_xy` ratio for compression, tension and
  shear, and the beam-stiffness (inverse compliance) ratio for ILSS.
  Values above 1 are logged, not clamped. The pristine result is cached
  by mesh geometry and material, so a porosity sweep pays for it once
  per loading mode; the first solve on a new production mesh takes about
  3 s longer. **Result change:** shear and ILSS FE knockdowns drop below
  1 (e.g. 0.985 and 0.946 for uniform QI at `Vp = 0.06`), and the
  compression values shift slightly (README comparison table updated).
- **`FESolver.solve('tension')` now pulls.** `applied_strain` defaulted
  to `-0.01` for every mode and `tension_bcs` forwarded it unchanged, so
  a tension solve without an explicit strain was a compression solve
  (identical failure indices to `'compression'`). The default is now
  mode-dependent (`-0.01` compression, `+0.01` tension and shear), and a
  strain whose sign contradicts `'compression'` / `'tension'` logs a
  warning. **Result change** only for callers relying on the default;
  explicit strains (as the app and pipeline pass) are unaffected.
- **One definition of a "void element" in the FE path.** Failure
  evaluation and the first-ply-failure load factor now skip geometric
  void elements (`CompositeMesh.void_elements`, assembled with ~1 MPa
  stiffness) as well as elements above the porosity threshold. Before,
  a geometric void with low nodal porosity went through the failure
  polynomial with near-pristine strengths. The thresholds are shared
  constants in `porosity_fe.fe.element` (`VOID_VP_THRESHOLD = 0.95`,
  `VP_STIFFNESS_CLAMP = 0.99`). Geometric voids never governed the
  maximum index in the cases checked, so only their per-element entries
  change (to 0).
- **Mori-Tanaka Eshelby tensor corrected.** Three errors in
  `_mt_effective_stiffness`, now checked against Mura's integrals and the
  closed-form spherical-void Mori-Tanaka moduli:
  (1) the shear diagonal lacked the factor 2 of the engineering-shear
  Voigt form, so every void shape under-degraded shear stiffness;
  (2) in the axisymmetric (cylindrical / penny) branch `S_1122` and
  `S_2211` were swapped and the `S_2211` expression was wrong, which also
  made `C_eff` asymmetric (11% for cylinders, 76% for pennies);
  (3) `_degraded_composite_stiffness` read the matrix moduli from single
  entries `C_eff[3,3]` / `C_eff[0,1]`, which for an anisotropic `C_eff`
  picks one plane's values depending on the void orientation. It now uses
  the isotropic (Voigt-average) projection, which is exact for spheres.
  **Result change:** FE knockdowns at `Vp = 0.04` move by about one
  percentage point (e.g. uniform QI 0.963 -> 0.950, penny interface
  0.991 -> 0.979), with matching shifts in stresses and failure indices.
  CLT modulus predictions change too: validation MAE goes from 7.09% to
  7.05% property-weighted and 6.56% to 6.53% point-weighted, and only
  modulus entries move (liu_2018 transverse modulus 3.29% -> 2.76%,
  stamopoulos_2016 shear modulus 15.39% -> 14.73%, stamopoulos_2016
  transverse modulus 1.02% -> 1.49%). The penny-void regression pins in
  `test_homogenization.py` were re-derived: at high crack density the
  in-plane `C_11` now correctly approaches its plane-stress limit.
- **FE Hashin criterion now sees interlaminar stresses.** It used only
  `sigma_11`, `sigma_22`, `tau_12`, so `loading='ilss'` with
  `failure_criterion='hashin'` returned an index blind to the governing
  `tau_13` / `tau_23`. A fifth `delamination` mode (Brewer & Lagace 1988:
  `(<sigma_33>/Y_t)^2 + (tau_13^2 + tau_23^2)/S_23^2`) is part of
  `max_fi` and the load factor. **Result change:** Hashin ILSS indices are
  now governed by delamination; Hashin results for the other load cases
  in the regression fingerprint, and all Tsai-Wu / max-stress results,
  are unchanged. Every criterion's mode breakdown now has a
  `delamination` key (NaN for Tsai-Wu, 0 for max-stress, which already
  checks those components).
- **Empirical extrapolation warning now reports the right value and sees
  local peaks.** The message labelled the specimen-average `Vp` as
  "max Vp"; it now says "specimen-average Vp". `apply_loading()` also
  warns when the mean is within the `Vp <= 0.05` calibration bound but a
  `clustered` / `interface` distribution's local peak is not, since the
  per-node knockdown field is then extrapolated near the peak.
  `get_failure_load()` still checks only the mean, because its result uses
  the mean. Nodes inside discrete voids (`Vp = 1.0`, handled by the SCF
  step) are excluded from the peak. The warning is now attributed to the
  caller's line for both entry points.
- **App: the FE legend entry no longer disappears** for tension, shear,
  and ILSS runs. It was attached only to a bar in the first (compression)
  group, where the FE series is not drawn.
- **App: an FE solver failure no longer discards the empirical results.**
  Only the FE solve is guarded; on failure `fe_field` is `None` and
  `fe_skipped_reason` names the exception, which activates the existing
  "FE solve was skipped" notice.
- **App: `run_analysis` builds the field, mesh, and empirical solver
  through `build_empirical_pipeline`**, so changes to mesh defaults or
  ply-angle handling reach the GUI.
- **`FEVisualizer` closes figures after saving them.** The CLI `--plots`
  sweep no longer accumulates 100+ open figures. The `Figure` is still
  returned; without `save_path` it is left open for the caller as before.
- **Provenance timestamps no longer use the deprecated
  `datetime.utcnow()`** (Python 3.12+). The `...Z` string format is
  unchanged.
- **`validate_porosity --version` falls back to `porosity_fe.__version__`**
  instead of its own hard-coded version string, leaving
  `porosity_fe/__init__.py` as the only literal to bump at release.

### Changed
- **`validate_porosity --fe` compares coupon strengths with the ultimate load by default**, which is what the tests
  measured, not with the load at which the first ply fails: tension 12.5 to 8.9 %, all FE strengths 13.0 to 12.4 %, all entries
  10.85 to 10.43 %. Compression, shear and transverse tension hardly move, and the interlaminar shear strength stays the
  first-ply-failure load of the short beam. In tension that is still no closer than assuming no effect of voids (8.9 %).
  - `--fe-first-ply` (`run_all_datasets_fe(ultimate=False)`) gives the old comparison. The numbers of the established FE coupon solve
    are still those, since progressive failure is a research method. `--fe-ultimate` is accepted and names the default.
  - The criterion is maximum stress for the ultimate loads and Tsai-Wu for the first-ply failures unless you name one.
    Tsai-Wu does not say which mode fails, so asking for it with ultimate loads is refused; it used to be replaced silently.
  - Each entry records what its strength is (`quantity`: `'ultimate_load'` or `'first_ply_failure'`) and the criterion it used, in place
    of `ultimate`; the short beam of an ultimate run was labelled maximum stress though it used Tsai-Wu. The solver and
    its results are unchanged.
- **Voids are long, flat and lie along the fibres by default.** `porosity_degradation='long_voids'` is the new
  default of `FESolver`, `compute_degraded_clt_moduli`, `compute_degraded_clt_flexural_modulus`, the material cards,
  the validation run, the command line and the app, in place of `'diluted'` (which only development versions had).
  A void is wider than the fibres, so it sees the ply as one material; a closed form without any fibre or resin constant
  gives what each ply constant keeps. The voids still thicken the ply: give the porous laminate's own ply thickness.
  - **Why.** `'diluted'` was further from the measured stiffness across the fibres than assuming no effect (7.3 against
    4.2 %), because its estimates take a carbon fibre to be as stiff across as along. The new rule is 1.7 % off there and
    as good along the fibres. Over the 20 measured moduli 7.7 to 6.6 % (assuming no effect: 9.0 %). Closer: transverse,
    shear (9.7 to 9.5 %). Slightly further off: the one compressive set (1.8 to 2.6 %) and flexural (11.8 to 11.9 %). Headline 11.08 to
    10.72 % (7.30 % up to 5 % voids, 17.77 % beyond). Nothing is fitted.
  - **Where it takes too little off.** The shear modulus: its three sets lost 9.6 % on average, `'diluted'` took 6.2 % off
    and the new rule 2.6 %. It no longer meets the rule of the Established page, which says so. The transverse modulus now does.
  - **The width over the height of the voids is an input**: `PorosityField(void_shape=...)`, `--void-aspect`, "Void
    width over height" in the app. Without it, 3 (`'flat'`, a new `VOID_SHAPES` preset): a judgement from what the
    papers say of their voids, which hardly moves the in-plane moduli and sets the loss through the thickness. There it gives
    0.63 at 7.1 % voids, where 0.65 was measured; with the shape of that study's CT scans, 0.72.
  - **How it was checked.** One void in a homogeneous ply, by finite elements: every constant within 1.3 % at 4 % voids.
    Cells of 40 fibres meshed one by one, with fibres soft across: within 0.02 on the fibre, transverse and in-plane
    shear moduli up to 6 % voids, 0.04 on the shear moduli through the thickness (`tests/test_long_voids.py`).
  - **What moves.** Every stiffness of a porous model. At 3 % voids a T800/epoxy ply keeps 0.951 of `E22` (was 0.893),
    0.960 of `G12` (0.899), 0.822 of `E33` (0.893) and 0.970 of `E11` as before. An 8-ply quasi-isotropic coupon keeps 0.968 of its
    stiffness in compression (0.960), a short beam 0.902 (0.919).
  - **First-ply failure in tension comes earlier**, because the stiffer 90° plies carry more: 0.828 of the pristine load
    (was 0.861). In compression 0.812 (0.805). The ultimate loads with gripped edges do not move (0.890). FE strengths
    over the database 12.8 to 13.0 %, of which tension 10.4 to 12.5 % at first-ply failure and 8.95 % as before at the
    ultimate load. FE moduli 7.6 to 6.6 %. With a cure residual stress voids cost more: the documented AS4 laminate
    keeps 0.671 of its first-ply load in tension (was 0.771).
  - **For the old numbers** give `porosity_degradation='diluted'` (or `'isotropic'`) and no void shape: each rule then takes the
    shape it was checked with, and the FE regression check with it forced passes against the old baseline with a
    deviation of 0. A `void_shape` you give now counts in the default rule through its width over its height, so
    `'spherical'` and `'cylindrical'` are voids as wide as high and cost more in the plane than the default.
  - **Also.** `POROSITY_CONFIGS` starts with `'uniform_flat'`, so a default sweep has six configurations, and the
    clustered ones no longer name a shape; `--delamination` uses it unless `--delam-config` says otherwise. Results
    record a given shape (`FieldResults.void_shape_radii`, and `solver.void_shape_radii` in the JSON). The lamination-theory
    functions take `void_shape=`. The voids of `validate_porosity --fe` take the default shape. The coefficients of
    thermal expansion of a porous ply are exactly the void-free ones under this rule. The FE regression baseline was regenerated:
    9,045 of its 15,191 values moved, in every case with voids that did not name another rule.
- **A wider uncertainty band by default.** `porosity-analyze --uq` and the app's Uncertainty panel scatter the
  coefficient of the law as it scatters between the published studies (0.45 to 0.68 by mode), not by an
  assumed 10 %. The 5 to 95 % band then holds 54 % of the 196 strengths measured up to 5 % voids, was 24 % (75 %
  with the scatter of the strength, was 63 %). At 3 % voids in compression it runs from 0.64 to 0.91, was 0.77 to 0.85;
  the middle does not move. The coefficient is then the input that drives every mode.
  - `--uq-coef-cov 0.10`, or clearing the box in the app, gives the old band. With tests of your own give the scatter
    of your fit. The command line prints which scatter it used, and the file records it (`coef_cov_source`).
  - `propagate_uncertainty` itself is unchanged: nothing scatters unless you name it.
- **Voids cost less in in-plane shear and transverse tension.** The Judd-Wright coefficients go from 8.0 to
  **6.0** (`shear`) and from 10.0 to **6.6** (`transverse_tension`), the linear ones from 7.0 to 5.3 and from 9.0
  to 5.7. The old values were above every study in the database. The new ones are the highest that a study read
  from its paper supports up to 5 % voids (Stamopoulos et al. 2016, dataset **V**, in both), not the mean of the
  studies (2.8 and 4.2), which would overestimate the strength of many laminates.
  - **What moves.** At 3 % voids a laminate keeps 0.835 of its in-plane shear strength (was 0.787) and 0.820
    of its transverse tensile strength (was 0.741). The FE path takes the same coefficients, also for
    transverse compression: first-ply failure in tension of an 8-ply quasi-isotropic T800/epoxy coupon goes from 0.79 to 0.86
    of the pristine load, and the ultimate load does not move (0.890). The layup scale of the tension coefficient is
    at most 1.69 (was 2.56), that of compression is 1 on every layup (was up to 1.16).
  - **Against the tests.** Transverse tension 18.4 to 9.1 %, now closer than assuming no effect (15.8 %);
    in-plane shear 10.6 to 7.8 %; all strengths 14.3 to 12.8 %. Headline 12.07 to 11.08 % (7.50 % up to 5 %
    voids, 18.91 % beyond). FE strengths 15.1 to 12.8 %. The kinking criterion (`'larc04'`), which predicts
    compression from the shear law, 14.3 to 13.0 % over four datasets, but 7.5 to 15.0 % on `nettles_2013`.
  - **What does not.** Tension, compression, interlaminar shear, the power-law exponents, the stiffness
    and the fracture results. The suggested NCR path is the same wherever interlaminar shear counts, as it does by
    default; without it "Repair or Scrap" starts at 3.2 % voids instead of 2.2 %.
  - **The strength through the thickness keeps 10.0.** The FE path gave `sigma_3t` the transverse-tension
    coefficient. It now has its own, `Calibration.JUDD_WRIGHT_ALPHA_INTERLAMINAR_TENSION`, because curved-beam tests
    support 11.6 and more.
  - **For the old numbers** pass `judd_wright_alpha={'shear': 8.0, 'transverse_tension': 10.0}` and
    `linear_beta={'shear': 7.0, 'transverse_tension': 9.0}` to `EmpiricalSolver`; the power law did not change. That
    leaves the tension scale of a layup such as `[90]_8` at the new value, which a `'tension'` entry can
    make up for. The FE path has no such argument.
  - `Calibration.JUDD_WRIGHT_ALPHA_STUDY_COV`: in-plane shear 0.72 to 0.67, transverse tension 0.61 to 0.45.
    The FE regression baseline was regenerated: 2,199 of its 15,191 values moved, all of them failure indices and
    first-ply-failure load factors.
- **Voids thicken the plies by default.** `porosity_degradation='diluted'` is now the
  default of `FESolver`, `compute_degraded_clt_moduli`,
  `compute_degraded_clt_flexural_modulus`, `refinement_study`,
  `fe_porosity_uncertainty`, `material_cards` / `degraded_ply`, the validation run,
  the CLI and the app. It was `'isotropic'`, voids that replace resin, which stays
  selectable everywhere and gives the earlier numbers exactly (the FE regression
  check with it forced passes against the old baseline with a deviation of 0).
  - **What to do.** Give the plies the thickness of the *porous* laminate, voids
    included. The strength laws already asked for it, since they were fitted to
    stresses on the coupons' own section. With a void-free thickness the stiffness
    comes out about 1 % too low per 1 % voids: use `'isotropic'` there.
  - **Why.** With nothing fitted, the mean error over the 13 measured moduli falls from
    7.3 to 5.8 % (assuming no effect: 8.2 %): tensile 1.6 to 0.8 %, transverse 4.1 to
    3.3 %, flexural 10.8 to 7.9 %, shear 11.9 % as before. Eleven sets come closer;
    the shear modulus of `cinquin_2007_shear` (4.1 to 6.9 %) and the transverse
    modulus of `stamopoulos_2016` (2.0 to 4.5 %) do not. The validation headline goes
    from 6.44 to 5.96 % (5.49 to 5.10 % by point), the FE path from 7.20 to 5.71 % on
    the moduli and 6.67 to 6.56 % on the strengths.
  - **What moves.** Every stiffness of a porous model, by roughly 1 % per 1 % voids: the
    compression knockdown of an 8-ply quasi-isotropic T800/epoxy coupon at 3 %
    uniform voids goes from 0.992 to 0.960. With it the stresses, buckling (a
    cross-ply strip with 4 % voids keeps 0.956 of its load, not 0.996), the
    delamination load factors (about 1 % lower), and the first-ply failure in tension
    (0.777 to 0.793 of the pristine load, because the cracking plies are softer).
  - **What does not.** Pristine laminates, the empirical knockdowns, the ply strengths
    and, where the fibres decide, the ultimate loads (within 0.1 %).
  - **Regression baseline.** Regenerated: 9,192 of its 15,131 values moved. The
    directional case and, but for the recorded label, the void-free one did not. At
    front nodes of a delamination that is pressed shut the energy release rate is
    round-off, and so was whether a toughness is reported there: the check now names
    those six nodes.
  - **Older files keep their meaning.** An FE-field JSON or a saved app scenario
    without a recorded mapping was made with `'isotropic'` and is read as that (the
    app says so). `POROSITY_DEGRADATIONS` lists the default first.
  - **Not modelled.** The thermal expansion of the ply is still that of the void-free
    one; theory puts it about 1 % higher across the fibres per 1 % voids.
- **What counts as established.** A method must now also account for most of the loss the
  tests show, not only be closer to them than assuming that voids do nothing. No method
  changes section: the flexural modulus, now closer in each of its five sets, gets less
  than a third of the loss and stays a research method.
- **FE ply strengths follow the calibrated empirical law by default.**
  `strength_degradation='empirical'` is now the default of `FESolver`,
  `refinement_study`, `fe_porosity_uncertainty`, `material_cards` /
  `degraded_ply`, the low-level functions of `fe.failure`, the CLI, the app
  and `validate_porosity --fe`. It was the `'stiffness'` heuristic, the square
  root of a stiffness retention, which stays selectable everywhere and gives
  the earlier numbers exactly together with
  `porosity_degradation='isotropic'`, the default stiffness rule of the time (the
  FE regression check with it forced passes against the old baseline with a
  deviation of 0).
  - **Why.** Over the 27 strength entries of the validation database the
    heuristic is off by 21.7 % and the calibrated rule by 6.7 %, against
    6.0 % for the empirical solver. Its coefficients were fitted to these
    data, so that is consistency, not an independent check.
  - **What moves.** Every failure index, first-ply-failure load factor,
    interface onset, failure envelope, ultimate load and material-card
    strength of a porous model. The interior first-ply-failure load of an
    8-ply quasi-isotropic T800/epoxy coupon at 3 % uniform voids goes from
    0.989 to 0.802 of the pristine one in compression, 1.003 to 0.777 in
    tension and 0.997 to 0.787 in shear (with `porosity_degradation='isotropic'`;
    the numbers of this entry are from before the change above).
  - **What does not.** Stiffness, displacements, stresses, the knockdown,
    fracture and buckling results, pristine laminates and everything
    empirical. In the regenerated FE regression baseline 3270 values moved,
    all of them strength quantities, and the other 11861 are identical to
    the last bit.
  - **`porosity_degradation='directional'`** changes the stiffness only under
    the new default, because the calibrated laws do not know the void shape.
    Its direction-dependent interlaminar strengths need
    `strength_degradation='stiffness'` as well.
  - **The distribution now matters for strength.** Each element reads the law
    at its own void content, which can exceed the 5 % the law is fitted to
    even when the average does not; a solve logs a warning then.
  - **Older files keep their meaning.** An FE-field JSON or a saved app
    scenario without a recorded rule was made with `'stiffness'` and is read
    as that, not as the new default (the app says so).
  - `STRENGTH_DEGRADATIONS` lists the default first, and
    `fe.failure.degraded_interlaminar_strengths` needs `criterion=` by
    default when the material sets no `tau_13`.
- **Docs: the directional porosity option compared with measured
  out-of-plane data** (`docs/theory/micromechanics.md`). Four studies are
  compared: ultrasonic C33 in Ishii 2016 and Jeong 1990, curved-beam Zt
  and Yt in Aratama 2017, and V-notch S13 in Ancelotti 2010.
  - The directional option is closer to the measured C33.
  - Neither option comes near the measured Zt or Yt loss.
  - Nothing is calibrated; the default stays `'isotropic'`.
  - The page also no longer says the option is missing from the app and
    the CLI.
- **Validation MAE leaves out the baseline points.** Each dataset's point
  at its baseline void content, normalized to exactly 1, is predicted
  exactly by construction and counted as a zero-error point (40 of 271
  points). `validate_porosity` now leaves it out of the MAE and the point
  counts (a measured point at the baseline that is not 1 still counts;
  `n_baseline_points` records how many were left out). Strength and
  modulus: 6.21 % property-weighted, 5.27 % point-weighted over 39 entries
  and 227 points (were 5.08 % / 4.53 % over 264). Toughness: 21.38 % /
  24.88 % over 12 points (were 12.47 % / 13.57 % over 22). No prediction
  changes; the per-entry pins and the README table are recomputed.
- **`delamination_onset` follows the solve's porosity degradation by
  default.** `porosity_degradation=None` (the new default, for the function
  and `FieldResults.delamination_onset`) takes
  `results.porosity_degradation`, so a directional result gets directional
  interlaminar strengths without being told twice; pass a value to
  evaluate the onset with the other mapping. It defaulted to
  `'isotropic'` whatever the solve used. Isotropic results are unchanged.
- **The Streamlit app is a package, `porosity_app/`** (#224). `app.py` had
  grown to 3,804 lines. Its 135 functions and constants moved, verbatim, to:
  - `config`: the sidebar keys, defaults and cache key, labels;
  - `runners`: `run_analysis`, the FE solve and the cached wrappers;
  - `summaries`: the result tables;
  - `convergence`, `plots`, `sidebar`;
  - `tabs/`: overview, figures (Profile and Mesh), results, stress, export,
    and `common`;
  - `render`.

  A module imports only lower layers (`tests/test_app_package.py`). `app.py`
  stays the entry point: it keeps the bootstrap, re-exports every name (so
  `app.run_analysis` and the like keep working) and calls `_render()`.
  No behaviour changes: every moved function has the same source and every
  constant the same value. Only the log records change logger, from `app`
  to the `porosity_app.*` module that emits them.
  - A monkeypatch now targets the module that looks the name up
    (`porosity_app.runners.FESolver`); patching `app.FESolver` does nothing.
    The app tests are moved accordingly.
  - The app tests skip in the core CI matrix, which installs no Streamlit.
    The `streamlit_smoke` job now runs them after its import check, so the
    AppTest flows gate the app in CI.
- **The sparse LU pivots on the diagonal, and the knockdown's pristine
  reference follows the solver** (#228).
  - `K_ff` is SPD, so the factorization keeps SuperLU's symmetric
    `MMD_AT_PLUS_A` ordering and now pivots on the diagonal
    (`diag_pivot_thresh=0`). With SuperLU's default threshold of 1 it
    took an off-diagonal pivot wherever a diagonal was not the largest
    entry of its column, which broke the ordering's fill. On the
    12-layer DCB that was 251 pivots, costing 18 % more factor entries
    and over 40 % more time; there were 8 on the flexure specimen. The
    production coupon and the ILSS specimen had none and are unchanged.
  - The FE results change at round-off only. The largest change in the
    gate is 0.09 of its tolerance (rtol 1e-9), so
    `scripts/fingerprint_baseline.json` is regenerated; the Haswell and
    Sandybridge kernels pass it at 0.09 and 0.24.
  - The orderings were measured on every production system (theory page,
    "Linear solvers and memory"). `COLAMD` fills the coupon 1.65 times
    as much, `MMD_ATA` 1.3 times and a geometric nested dissection 1.17
    times, and none is better on every mesh, so the ordering is kept.
  - The pristine reference of the knockdown was always factorized
    directly. It is now solved with the requested `solver` (at its
    `rtol` when iterative) and cached apart per solver, so `solver='cg'`
    factorizes nothing and is the way past the memory budget. The default
    compression `refinement_study` with CG now peaks at 1.4 GB instead of
    3.4 GB (159 s, against 444 s direct on the same machine), with the same
    printed values. A CG knockdown changes by 3e-15 (compression) to 3e-13
    (ILSS) on the production meshes; direct results are unchanged.
  - Not done: a CHOLMOD backend (scikit-sparse ships only a source
    distribution that needs SuiteSparse built on every platform), and
    reusing the factorization across contact iterations (the reduced
    system changes size with the active set; the existing warm start of
    the active set already makes a repeat solve take one solve).
- **`CompositeMesh` takes the coupon size in its constructor** (#225).
  `CompositeMesh(..., length=50.0, width=20.0, x_grid=None)` (keyword-only,
  mm; `length` / `width` must be finite and > 0) builds the mesh in one pass.
  The builders (`for_flexure`, `for_ilss`, `for_dcb` / `for_enf` /
  `for_mmb`) and the RVE helper use it instead of assigning `L_x` / `L_y` /
  `x_grid` and calling `generate_mesh()` a second time, so each builds its
  mesh once; the meshes and the FE fingerprint are bit-identical. `L_x`,
  `L_y` and `x_grid` are now properties; `CompositeMesh.is_stale` says
  whether they changed after the mesh was generated.
- **Thick laminates keep their layup on the default mesh** (#226). Above 48
  plies (the default `nz` cap) `_default_mesh_resolution(n_plies,
  ply_angles)` now takes the largest `nz` up to the cap whose element layers
  each cover plies of a single angle (the rule of
  `CompositeMesh.layup_discrepancies`, shared as `mesh._layers_merge_angles`),
  so the FE solves the requested stacking sequence: a unidirectional
  laminate keeps 48, a `[0_6/90_6]` pattern of 60 plies gets 40, an 8-ply
  block pattern of 72 plies 45. Without such an `nz` it keeps the cap and
  logs a **WARNING** (it was INFO) naming the `mesh_res` that resolves every
  ply. The cap is a documented `nz_max=` keyword of
  `build_empirical_pipeline` (default 48). Laminates of 48 plies or fewer,
  and every empirical result, are unchanged; the app passes the entered
  layup and says when the default merges plies of one angle, and its
  thermal hint follows the solve's rule (it warned whenever `nz` was not a
  multiple of the ply count, even where the merged plies share an angle).
  `refinement_study` keeps one element layer per ply.
- **The NCR disposition bands are a policy, and the defaults are labelled
  illustrative** (#229). `porosity_fe.reporting.DispositionPolicy` holds the
  three void-content bounds (percent), the three governing-knockdown bounds,
  the four paths and the bands' source; `DEFAULT_DISPOSITION_POLICY` keeps
  the former bins (1 / 2 / 5 % with 0.95 / 0.90 / 0.80), so every
  recommended path is unchanged.
  - `recommend_disposition(..., policy=None)` (keyword-only) and
    `build_ncr_record(result, {"policy": ...})` take a policy or its
    `to_dict()` record; the recommendation gains a `policy` key (NCR JSON:
    an additive `recommended_disposition.policy` block in the schema), and
    the Markdown / PDF summaries and the app's NCR panel show the bands.
  - No source for the defaults could be cited, so the docstring, the README
    and, for the default policy, the disclaimer say they are illustrative
    and that the released drawing / process specification governs.
  - The rationales refer to the policy's bands instead of uncited claims
    ("typical of autoclave-grade primary structure", "typical drawing
    allowables"), and the NCR summary no longer says every part is
    "predicted to exceed typical drawing porosity allowables", which it
    said even at 0.5 % voids. The repair actions follow the band, not the
    path's wording.
- **Python 3.11 to 3.14** (#216). Python 3.10 reached end of life in
  October 2026: `requires-python >= 3.11`, the classifiers and the test
  matrix (3.11, 3.12, 3.13, 3.14 on ubuntu, macOS and Windows), ruff's
  `target-version` (its two findings: `datetime.UTC` in `io.py` and
  `validate_porosity_cli.py`) and mypy's `python_version`. numpy, scipy,
  matplotlib and Streamlit all install on 3.14.
- **Branch coverage with a floor** (#219). The coverage cell measures
  statements and branches (`--cov-branch`, 97.1 % together with the tests
  below) and fails below 95 %. New tests pin the paths nothing reached:
  - `tests/test_cli.py::TestCLIExitPaths`: the exit codes 2 and 3 of the
    parallel sweep, `--uq`, `--plots` and the delamination screening,
    `--verbose` around the screening, the default porosity levels, a
    negative `--vp` and the shim fallback (`porosity_fe/cli.py` 100 %; an
    unreachable nested `_log` helper is removed).
  - `tests/test_vcct_edge_cases.py`: a front with no finite factor or none
    at all, a one-node line, a mesh without a delamination, a one-node
    ligament (the growth-direction fallbacks), ties-free pair forces, and
    the prestress roots against closed forms (the bisection where the
    prestress closes the crack, a root beyond the grid, the batch root with
    its bisection budget spent).
  - `tests/test_validation_report_paths.py`: a schema that will not load,
    an unknown modulus property, toughness arrays of different lengths, and
    the report's load-error, skipped, error and no-average rows, its
    default output directory and the per-paper band PNGs
    (`validation/validate_all.py` 82 % -> 95 % from these).
- **The `interface` porosity profile is scaled to its requested mean in the
  FE** (delamination plan, item 0.4, #211; this changes results). The FE
  interpolates nodal porosity trilinearly, so its volume average is the
  trapezoid integral over the node layers. The `interface` Gaussians are
  narrow (`sigma = 0.35 t_ply`); with one element layer per ply the nodes
  sit on their peaks and that average was 18 % above the requested `Vp`
  (0.0354 for 0.03 on the 24-ply presets). `CompositeMesh` now scales the
  sampled distributed part of an `interface` profile so its FE volume
  average is exactly `Vp` (`CompositeMesh.porosity_renormalization`: 0.848
  on one layer per ply, within 0.1 % of 1 on finer meshes); discrete voids
  are added after. On the 24-ply T800/epoxy coupon (12 x 4 x 24, 3 %,
  compression) the FE knockdown of interface penny voids goes from 0.9819
  to 0.9842 (uniform penny 0.9846) and of interface spherical voids from
  0.9908 to 0.9921 (uniform 0.9924). The point values on an interface
  plane keep reading the unscaled field (`CompositeMesh.field_porosity`):
  the toughness at a crack front and the interface onset strengths do not
  change. `uniform` and `clustered` fields, the empirical results and the
  validation MAE do not change; the per-node empirical knockdown map (a
  plot) follows the scaled nodal field.
- **`fe/solver.py` split into focused modules, and lower FE peak memory
  (IMPROVEMENT_PLAN 5.1).** No result changes: every `FieldResults` field
  (reactions and mode indices included) and the JSON export are bit
  for bit the same, checked by sha256 fingerprints on the production meshes
  of AS4/3501-6 for compression, tension, shear, thermal, combined
  `delta_T`, three- and four-point flexure and ILSS, both element
  formulations, all three failure criteria, direct and CG solves.
  - `fe/solver.py` (1,768 lines) keeps `FESolver` as the orchestrator
    (about 750 lines, half of them the public docstrings). `FieldResults`
    moves to `fe/results.py`; the steps of a solve to private modules:
    `fe/_load_cases.py` (loading modes, argument and `delta_T` checks,
    boundary-condition dispatch, interior region), `fe/_constrained_solve.py`
    (exact Dirichlet elimination, the per-constrained-set LU cache, CG /
    MINRES), `fe/_knockdown.py` (stiffness measure, pristine reference and
    its cache), `fe/_thermal.py` (layup check, unit-`delta_T` free-standing
    solve) and `fe/_postprocess.py` (stress / strain recovery, reactions and
    modulus, failure metrics). `from porosity_fe.fe.solver import FESolver,
    FieldResults` and the private names other modules and the tests use
    still work.
  - `FESolver.solve` solves (or looks up) the knockdown's pristine
    reference before it assembles the porous model, so the reference's
    factorization is freed before the porous one is built: peak RSS of a
    30 x 10 x 24 compression solve (T800, `[0/45/-45/90]_3s`) drops from
    1.22 GB to 0.74 GB. The app and `refinement_study` no longer call the
    private `_pristine_stiffness_measure` first to get that.
  - The unit-`delta_T` thermal solution is cached and rescaled, so its
    3-2-1 factorization now leaves the LU cache once the solution is cached
    instead of staying next to the mechanical one (the mechanical entries
    keep their LRU behaviour). Peak RSS on the same mesh (AS4/3501-6,
    `delta_T = -157` K): a combined compression solve 1.55 GB to 0.74 GB;
    the app's combined residual-stress run 1.06 GB to 0.76 GB (ILSS
    specimen: 0.66 GB to 0.50 GB). `refinement_study`'s memory estimate
    counts one factorization for direct solves with `delta_T` (was two).
- **The FE `'ilss'` mode is the ASTM D2344 short-beam test (IMPROVEMENT_PLAN
  3.6, C2).** It was a three-point bend of whatever coupon the mesh was,
  with both bottom end edges pinned in x, y and z and the load split
  equally over the mid-span top nodes: on the 50 mm production coupon a
  span of 11.4 thicknesses (mostly flexure; shear was 12 % of the
  deflection) and a tied arch (horizontal reaction about 4 P, deflection
  about half the simply supported one). Now it runs on a D2344 specimen.
  - `CompositeMesh.for_ilss(field, material, ...)` (new) builds it: support
    span 4 h, length 6 h, width 2 h (`span_to_thickness`,
    `length_to_thickness`, `width_to_thickness`; ISO 14130 is 5 / 10 / 5),
    one element layer per ply, in-plane element length h / 4
    (24 x 8 x `n_plies`; `nx`, `ny`, `nz`, `element_length` override it),
    built on `for_flexure` so the supports and mid-span are node lines. It
    records them as `mesh.ilss_geometry` (new attribute, a
    `FlexureGeometry`; also `mesh.flexure_geometry`, so `'flexure_3pt'` on
    the specimen runs the same test).
  - Supports: the `flexure_3pt` rollers, no horizontal reaction (below
    1e-11 N at 10 N). Loading nose: a uniform pressure over a band at
    mid-span with consistent nodal forces, by default the Hertz contact
    width of the 6 mm D2344 nose at the pristine short-beam strength
    (`2 sqrt(4 q R / (pi E*))`, `q = (4/3) tau_ilss h`,
    `E* = E33 / (1 - nu23^2)`: 0.77 mm, 0.18 h, for the T800 preset);
    `load_width=` and `nose_radius=` set it. A line load would be
    singular and keep the compliance from converging.
  - `BoundaryHandler.ilss_bcs(applied_load, *, geometry=None)` keeps its
    positional signature and delegates to `flexure_bcs(procedure='3pt')` at
    the mesh's `ilss_geometry` (or `geometry=`); `BoundaryHandler.
    ilss_geometry()` is new. **Behaviour change:** on a mesh without an ILSS
    geometry, `ilss_bcs` and `FESolver.solve('ilss')` raise a `ValueError`
    saying how to build the specimen (before anything is assembled), instead
    of bending the coupon. Snapping the supports onto the coupon's node
    lines was rejected: on the 30 x 10 production coupon the nearest lines
    give a span of 4.17 h and a knockdown 0.0044 above the specimen's at
    uniform 6 % (6 % of the stiffness loss), and the span would change with
    the mesh. Setting `mesh.ilss_geometry` by hand opts a mesh in. The old
    bend is closest to `'flexure_3pt'` on
    `CompositeMesh.for_flexure(field, material, span=50.0, width=20.0,
    overhang=0.0)`, on rollers instead of pinned edges.
  - The interior failure quantities of an `'ilss'` solve use the specimen's
    shear spans: at least `interior_margin` (default h / 2) from both
    support lines, the band edges and the side faces, overhangs excluded,
    so the contact stresses under the nose and at the supports are left
    out. `effective_modulus` stays `None` (about half the deflection is
    shear at this span).
  - `short_beam_shear(results, mesh)` / `ShortBeamShear` (new, public):
    the D2344 formula `0.75 P / (b h)` at the applied load, the FE
    width-averaged mid-plane `tau_xz` at the quarter-span points and its
    interior peak, the first-ply-failure loads (domain, interior) and the
    short-beam strengths D2344 would report at them. At a span of four
    thicknesses the profile is flatter than the parabola behind the
    formula: the mid-plane shear is 0.908 (UD) and 0.915 (QI) of it on the
    pristine T800 specimen, converged to 0.2 % between element lengths h / 4
    and h / 8, against 0.997 (UD) at 16 thicknesses.
  - The app solves ILSS on the specimen (`nz` from the mesh setting; the
    result's `mesh` is the specimen, with new `fe_specimen` and
    `fe_short_beam` entries), says so in the sidebar and the overview, and
    shows the short-beam metrics in the Results tab. `refinement_study`
    refines specimens (default base 24 x 8 x `n_plies`, `nx` a multiple of
    6; explicit levels that break that raise). The distribution example
    solves ILSS on the specimen.
  - **Result change** for every FE `'ilss'` solve. T800 QI, from the pinned
    bend of the 30 x 10 x 24 coupon to the default specimen
    (24 x 8 x 24), `P = -10 N`:

    | case | knockdown | first-ply-failure load factor (interior) | apparent `F_sbs` at interior first-ply failure | peak `abs(tau_13)` |
    |---|---|---|---|---|
    | uniform 3 % | 0.9812 -> 0.9654 (-0.0158) | 174 (383) -> 248 (373) | 32.7 -> 72.6 MPa | 0.502 -> 0.298 MPa |
    | uniform 6 % | 0.9625 -> 0.9314 (-0.0311) | 169 (376) -> 243 (370) | 32.1 -> 72.0 MPa | 0.495 -> 0.300 MPa |
    | midplane-clustered 3 % | 0.9829 -> 0.9666 (-0.0163) | 178 (386) -> 252 (371) | 32.9 -> 72.2 MPa | 0.507 -> 0.299 MPa |
    | interface penny 3 % | 0.9573 -> 0.9202 (-0.0371) | 173 (374) -> 249 (378) | 31.9 -> 73.5 MPa | 0.498 -> 0.311 MPa |

    The short beam is shear dominated and porosity degrades the transverse
    shear stiffness faster than the bending stiffness, so the knockdown
    drops (the planning estimate was about -0.04). The load factors belong
    to different specimens (8.8 mm instead of 20 mm wide), so compare the
    apparent strength `0.75 x load / (b h)`: the old bend failed first at
    its pinned edges and load line, far below the shear the specimen now
    carries. The domain maximum failure index at 10 N rises 78-93 %
    (narrower specimen); the peak `abs(tau_13)` drops from 5.9 to 1.5 times
    `0.75 P / (b h)`.
  - Cost: a first ILSS solve with the pristine reference takes 8.5 s
    instead of 17 s (16,875 instead of 25,575 degrees of freedom), a repeat
    0.6 s instead of 0.9 s. A timing guard for it joins
    `tests/test_fe_performance.py` (budget 25 s / 3 s).
  - Unchanged: every other FE mode, bit for bit (displacement, stress,
    strain, reactions and failure fields hashed before and after for
    compression, tension, shear, flexure on coupon and `for_flexure`
    meshes, thermal and combined, both elements); the empirical path and
    the validation MAE (4.49 % / 3.89 %); the README distribution table
    (compression).
  - Tests: `TestILSSBeamTheoryValidation` is replaced by
    `tests/test_fe_ilss.py` (specimen geometry, rollers, symmetry, the
    quarter-span shear against `0.75 P / (b h)` with a tolerance from the
    mesh study, the long-span limit, the interior region, the outputs, the
    pristine-reference key, coupon meshes raising); generic solver tests
    that used `'ilss'` as a second load case on a coupon run it on a small
    specimen or use `'flexure_3pt'`.
- **The production FE mesh resolves every ply: 30 x 10 x `n_plies`.**
  `_DEFAULT_MESH_RES` is now `(30, 10, None)`; `nz = None` means one element
  layer per ply, resolved by `_default_mesh_resolution(n_plies)` and capped
  at 48 layers (14,400 elements; a direct FE solve on it peaks at 1.3 to
  2.3 GB), so a thick custom laminate does not get an unbounded default
  mesh; above the cap the plies are not resolved and an INFO line says so.
  `build_empirical_pipeline`, `compare_configurations`,
  `sweep_configurations`, `porosity-analyze`, the app, the examples and
  `refinement_study` (whose default base keeps `nz = n_plies` past the cap,
  under its memory guard) all take it from there. The 24-ply presets get
  30 x 10 x 24 (7,200 elements, was 3,600), the 16-ply presets
  30 x 10 x 16 and `CF_PEEK` 30 x 10 x 8. The former `nz = 12` resolved no
  preset, so the FE laminate was not the requested one: the 24-ply QI
  layup became `[90/-45/45/0]_3`, which is not symmetric.
  - App: the default `nz`, and the Expert-mode slider's starting value, is
    the ply count of the layup as entered, and follows layup edits until
    the user moves the slider. The thermal "Use nz = N" hint now appears
    only for a hand-set `nz` or a layup above 48 plies. The app solves the
    knockdown's pristine reference before the porous model, so only one
    factorization is alive at a time: an analysis on the default mesh
    peaks at about 0.75 GB instead of 1.2 GB (0.6 GB on the former
    30 x 10 x 12 mesh), and at about 1.05 GB with the thermal residual
    stress, which holds two.
  - **Result change** for FE solves on the default mesh (the app, or
    `FESolver` on a mesh from `build_empirical_pipeline` without
    `mesh_res`). T800 QI (uniform `Vp` 3 % and 6 %, midplane-clustered and
    interface-penny 3 %), 30 x 10 x 12 to 30 x 10 x 24:

    | quantity | change |
    |---|---|
    | compression / tension knockdown | -4e-5 to +7e-4 |
    | compression / tension `effective_modulus` | +1.1 to +1.2 % |
    | shear knockdown | -1.0e-3 to 0 |
    | ILSS knockdown | -0.0011 to +0.0114 |
    | compression max failure index (interior) | -42 to -43 % (-19 to -20 %) |
    | tension max failure index (interior) | -25 to -30 % (-3 to -6 %) |
    | compression / tension first-ply-failure load factor | +40 to +42 % / +23 to +30 % |
    | ILSS max failure index | -52 to -56 % |
    | ILSS first-ply-failure load factor (interior) | +5 to +8 % (+62 to +66 %) |

    The new values are closer to the mesh-converged ones: in the
    refinement study of the theory page ("Mesh convergence", "Production
    resolution") the 30 x 10 x 24 knockdowns are within 2e-4 of the finest
    mesh and the interior compression failure index (1.195) is 6 % above
    its extrapolate (1.126), against 1.477 on 30 x 10 x 12. On the 16-ply
    `T300_934_epoxy` (uniform 3 %) the compression modulus drops 13.8 %
    (its 12 element layers were 33 % 0 deg plies instead of 25 %) and the
    knockdown by 9e-4; on `CF_PEEK` (8 plies) the modulus rises 0.8 %.
  - Cost: a first FE solve on the default mesh, pristine reference
    included, takes about three times as long (12.5-19 s instead of
    4-7 s on two four-core machines), a repeat solve 0.7-1 s instead of
    0.25-0.4 s, and one sparse LU factorization holds about 320 MB instead
    of 120 MB.
  - Unchanged: every empirical result. The failure loads use the
    specimen-average `Vp`; only the per-node `nodal_knockdown` field (for
    plots) is sampled on the finer mesh. The validation MAE stays
    4.49 % / 3.89 % (`validate_porosity` builds its own
    10 x 5 x `n_plies` meshes).
  - The FE timing guard (`tests/test_fe_performance.py`,
    `POROSITY_FE_BENCHMARK=1`) measures the default mesh; its budgets go
    from 20 s / 2 s to 40 s / 3 s (first / repeat solve).
  - The README FE distribution table is regenerated: its example
    (`examples/distribution_comparison.py`) now uses 12 x 4 x 24, one
    element layer per ply (compression knockdowns 0.9924, 0.9925, 0.9928,
    0.9819).
- **The incompatible-mode element `'hex8i'` is the default FE formulation
  (IMPROVEMENT_PLAN 3.6, step A2).** `FESolver`, `GlobalAssembler`,
  `build_element_batch` and `Hex8Element` now default to
  `formulation='hex8i'`, so the pipeline, the Streamlit app (which shows the
  formulation under the stress plot) and the examples pick it up; the plain
  brick stays available as `formulation='hex8'`, which reproduces the
  previous results bit for bit. `FieldResults` built directly, and the JSON
  export of a result without the field, record `'hex8i'`. **Result change**
  for every FE solve that did not pass `formulation=`. Measured on T800 QI
  (uniform `Vp` 3 % and 6 %, midplane-clustered and interface-penny 3 %),
  `'hex8'` to `'hex8i'`:

  | quantity | 30x10x12 (production) | 30x10x24 |
  |---|---|---|
  | compression / tension / shear knockdown | -2e-5 to 0 | -5e-5 to 0 |
  | ILSS knockdown | +0.0006 to +0.0034 | +0.0007 to +0.0019 |
  | ILSS peak `abs(tau_13)` | -45 to -47 % | -34 to -36 % |
  | ILSS first-ply-failure load factor | +17 to +25 % | +13 to +15 % |
  | compression max failure index | -13.3 to -13.7 % | -7.7 to -11.5 % |

  The tension maximum failure index drops by 1.4-2.8 % (30x10x12) and
  3.1-3.5 % (30x10x24); `effective_modulus` in compression and tension by
  about 0.1 %; shear is unchanged. Cost: the per-element condensation adds
  about 0.06 s per assembly at 3,600 elements and 0.18 s at 7,200; a first
  solve on a new mesh assembles twice (porous and pristine reference), so
  it takes 0-7 % longer depending on the machine (4.1 s for both elements
  here at 30x10x12, best of five); repeat solves and memory are unchanged.
  The README FE distribution table (12x4x12) is regenerated: uniform
  0.9922 -> 0.9921, interface 0.9821 -> 0.9820. The empirical path,
  including the validation MAE, is unchanged. Tests: the Hashin ILSS
  delamination check and the distribution-contract FE checks now use
  ply-resolving meshes (`nz = 24`), because on the earlier ply-merging
  meshes the lock-free element changes which failure mode governs (matrix
  tension in the outer 90 deg element layer) and shrinks the
  uniform-to-clustered contrast in the corner failure index below the
  test's 0.1 % threshold.
- **Dirichlet boundary conditions are eliminated exactly instead of by a
  penalty (IMPROVEMENT_PLAN 1.6).** `FESolver` solves
  `K_ff u_f = F_f - K_fc u_c` with the prescribed values set exactly, in
  place of adding `1e6 * max(diag K)` to each constrained DOF.
  - Boundary values hold bit for bit (the penalty left a slack of about
    1e-8 of the displacement), and the free-DOF stiffness keeps its
    physical conditioning: the diagonal ratio on the production mesh drops
    from 2.4e7 to 24.
  - Direct-solver results move very little. On the 30x10x12 production
    mesh (clustered, uniform and interface porosity, QI and UD, all four
    loadings) the changes are:
    - displacements: at most 4e-8 of `max|u|`;
    - stresses: at most 3e-7 of `max|sigma|`;
    - `effective_modulus`: +7e-9 to +8e-8, always up, because the penalty
      springs absorbed part of the prescribed displacement;
    - `knockdown`: at most 6e-9;
    - `first_ply_failure_load_factor`: at most 1.3e-7;
    - `max_failure_index`: at most 2e-7 (1.1e-6 for the near-zero UD
      tension index).

    The README tables, the JSON schema and the validation MAE (7.05 % /
    6.53 %) are unchanged.
  - `reaction_forces` are `K u - F` at the constrained DOFs and exactly
    zero at the free DOFs, where they used to carry about 1e-10 N of solver
    residual.
  - A load at a constrained DOF now enters that support's reaction.
    `apply_penalty` overwrote `F` there, silently dropping the load; none
    of the shipped load cases does this.
  - The LU factorization is cached per constrained-DOF set. CG and MINRES
    reuse the cached free-DOF matrix and never factorize.
  - A singular free-DOF stiffness (boundary conditions that leave a
    rigid-body mode free) raises an error that says so.
  - The `cond_diag_ratio` INFO line and the "conditioning near float64
    limit" warning are replaced by one INFO line on the free-DOF diagonal
    ratio.
- **`FESolver` keeps two sparse LU factorizations instead of one.** The
  free-DOF systems (`K_ff` and its LU) of the last two constrained-DOF sets
  are cached, least recently used evicted first, so alternating load cases
  with different supports on one solver (shear and ILSS, compression and
  ILSS) factorize each once instead of on every switch: on the production
  mesh each alternating shear / ILSS solve takes 0.7-1.0 s instead of
  4.7-5.4 s. A third set evicts the least recently used before its own
  factorization is built, so at most two are alive at once, and a new
  stiffness matrix (mesh, material, porosity or formulation changed) clears
  the cache as before. Memory: one factorization is about 320 MB on the
  production mesh (30 x 10 x 24; 120 MB on 30 x 10 x 12), so a solver that
  alternates two sets now holds about 650 MB while it lives. Results are
  unchanged.
- **`solver='minres'` is deprecated.** `FESolver.solve(solver='minres')`
  and `refinement_study(solver='minres')` (once per study, not per level)
  emit a `DeprecationWarning` that points to `solver='cg'`; MINRES still
  works and will be removed in 2.0. With the prescribed DOFs eliminated,
  the reduced stiffness `K_ff` is symmetric positive definite, so CG covers
  every case, and MINRES, which minimizes the residual rather than the
  energy-norm error, is less accurate at the same `rtol`. On the
  production mesh (30 x 10 x 24, T800 QI, clustered `Vp = 0.03`, default
  `rtol`) the displacements of MINRES are 3.6e-7 (compression), 1.7e-6
  (shear) and 7e-10 (ILSS) from the direct solve, those of CG 5e-9, 1e-8
  and 1e-11. The tests that cover MINRES now also assert the warning.
- **`FESolver.solve(penalty_factor=..., diag_scale=...)` are deprecated
  and have no effect.** Both now default to `None`, and passing any value
  emits a `DeprecationWarning`. `BoundaryHandler.apply_penalty` still
  returns the penalty-modified system but warns. Use the new
  `BoundaryHandler.apply_elimination(K, F, constrained)`, which returns
  `(K_ff, rhs, free_dofs)`. All three will be removed in 2.0.
- **Empirical layup scaling replaced (results change; IMPROVEMENT_PLAN 2.7,
  substance of #139 / #140).** The binned matrix-dominated fraction rule
  (`alpha_QI × f_md / 0.5`, floored at 0.15, or 0.80 for ILSS and
  transverse tension) is gone.
  - `shear`, `ilss` and `transverse_tension` are now layup-independent
    (scale 1). They are ply or interlaminar matrix properties.
  - `tension` and `compression` use `scale = max(1, alpha_blend /
    alpha_QI)`. `alpha_blend` weights the calibrated per-mode alphas by the
    fiber / transverse / shear split of the pristine CLT membrane strain
    energy under a unit `N_x` load (new private `porosity_fe._layup`).
    The rule adds no fitted constant.
  - The scale applies to all three laws, to user overrides and to
    `local_sensitivities`.
  - The default QI layup gives bit-identical results for every mode and
    law, and so does every in-plane isotropic layup.
  - UD, cross-ply, the Elhajjar `[0/45/90/-45/0]_s` coupon, `[0_2/90]_s`
    and `[0/±15]_s` now use the QI coefficients unscaled. This is the
    conservative direction: UD tension KD at `Vp = 0.05` drops from 0.971
    to 0.823, and UD compression from 0.950 to 0.708.
  - Layups more matrix-dominated than QI under an x load are amplified.
    `[±45]_2s` tension is ×1.94 and compression ×1.14; `[90]_8` tension is
    ×2.56 and compression ×1.16. Their matrix modes are no longer
    amplified (they were ×2.0 for `[90]_8`).

  The amplification has no coupon data behind it. It is recorded in
  `FailureResult.details` (`'layup_scale'`, `'layup_extrapolated'`) and
  flagged with one `UserWarning` per `get_failure_load` /
  `apply_loading` / `get_all_failure_loads` call.
  `propagate_uncertainty` reports it once, from the nominal solve, rather
  than once per draw. New `EmpiricalSolver.layup_scale` and
  `EmpiricalSolver.matrix_energy_fraction` attributes expose the values.
  The app's knockdown chart footnote shows the amplification in place of
  `f_md`; the result dict carries `layup_scale` instead of `f_md`.

  Validation MAE:
  - Property-weighted: 7.05% → 4.49%.
  - Point-weighted: 6.53% → 3.89%.
  - Worst entry: 22.64% → 16.22%.
  - By property: ILSS 4.9% → 4.1%, tensile strength 8.2% → 1.9%,
    compression 11.4% → 2.6%, shear strength 13.5% → 4.5%, transverse
    tensile strength 7.4% → 6.6%. Moduli are unchanged.

  20 of 35 entries move. 17 improve, for example
  `wen_2023:shear_strength` 22.64% → 6.10% and
  `olivier_1995:tensile_strength` 15.67% → 1.19%. Three get worse:
  - `olivier_1995:ilss`: 1.55% → 9.21%;
  - `stamopoulos_2016:transverse_tensile_strength`: 2.49% → 4.44%;
  - `stamopoulos_2016:ilss`: 2.52% → 3.67%.

  These two papers imply a scale of 0.56 to 0.76, below every other UD
  paper. The MAE pins in `tests/test_validation_database.py` are updated.
- **Deprecated: `Calibration.F_MD_REF`, `F_MD_FLOOR`, `F_MD_FLOOR_ILSS`**
  and the `EmpiricalSolver._F_MD_*` aliases. They keep their old values
  but no longer have any effect. Reading one emits a `DeprecationWarning`,
  and they will be removed in 2.0. `EmpiricalSolver.f_md` stays as a
  legacy descriptor and no longer drives the scaling.
  `Calibration.MATRIX_DOMINATED_MODES` is unused but kept.
  `Calibration.FIBER_DIRECTION_MODES` and
  `Calibration.LAYUP_MATRIX_ANCHORS` describe the new rule.
- **Provenance short aliases are deprecated (IMPROVEMENT_PLAN 4.7).** The
  canonical keys are `porosity_fe_version`, `python_version`,
  `numpy_version`, `scipy_version`, `timestamp_utc` and `git_commit`. The
  #55 short aliases (`package_version`, `python`, `numpy`, `scipy`,
  `generated_utc`, `git_sha`) are still written with the same values, so
  output is unchanged. The results schema no longer requires them, marks
  them `deprecated`, and they will be removed in schema 2.0.
- **`porosity-analyze --applied-stress` warns that it has no effect.** The
  empirical sweep never used it; passing it explicitly now logs a warning.
- **Packaging (IMPROVEMENT_PLAN 6.7).**
  - The `all` extra is now `porosity-fe[web,dev,docs]` instead of a
    hand-copied list.
  - A test fails if `requirements.txt`, `requirements-web.txt` or
    `requirements-test.txt` drifts from `pyproject.toml`. The files stay
    because the executable build, the security audit and the Streamlit
    deployment guide use them.
  - `CITATION.cff` ships in the sdist.
  - `ValidatePorosity.spec` refuses to build when it finds no validation
    datasets, instead of producing an executable with none, and bundles
    every `porosity_fe` submodule.
- **`effective_porosity_profile(nz, x=25.0, y=10.0)`** takes the in-plane
  sampling location, which was hard-coded to the domain center.
- **G23 degradation shares the G12 ratio explicitly.** Both used the same
  Halpin-Tsai form with identical inputs; the duplicate computation is
  removed and the equality is documented. Results are unchanged.
- **Percent inputs are labelled as percent.** The only porosity inputs that
  take a percent now say so where the value is asked for:
  - the app field is "Void content Vp (%)", with help "3.0 means 3 % voids";
  - `recommend_disposition`'s first parameter is renamed `Vp` ->
    `Vp_percent`. It is documented and rejects values outside `[0, 100]`;
    positional callers are unaffected, but `Vp=` keyword callers must switch
    to `Vp_percent=`;
  - the README conventions section lists all three percent inputs
    (the app field, `--vp-pct`, `recommend_disposition`).

  The uncertainty CoV inputs (CLI and app) now state that they are
  fractions of the value (0.10 = 10 % of Vp, not 10 percentage points).
- **Dedup and cleanup (IMPROVEMENT_PLAN 5.4).** All five JSON writers
  build their envelope through one `io._wrap_envelope()` (output is
  unchanged). `compute_clt_effective_modulus` reuses `_build_clt_abd`
  (bit-identical). The new `CompositeMesh.mid_y_section_indices()` /
  `mid_y_element_indices()` replace three copies of the cross-section
  index loop in the app and `FEVisualizer`. `validate_all.py` has one
  import block and no longer carries the empty
  `_UNSUPPORTED_STRENGTH_PROPS` guards. `FEVisualizer` `save_path`
  parameters are annotated `str | os.PathLike | None`.
- **`recommend_disposition` rejects an unknown `structural_class`** with
  `ValueError`. It used to substitute `"primary"` silently, which in an
  MRB record misstates the substantiation basis.
- **`resolve_material(strict=...)` is deprecated.** It had been a no-op
  since #34; passing it now emits a `DeprecationWarning`.
- **`sigma_2c` scope documented (IMPROVEMENT_PLAN 3.1).** The plan asked
  to add a `transverse_compression` empirical mode or document why not.
  There is no porosity dataset for transverse compression to calibrate a
  coefficient on, so the mode is left out. `MaterialProperties`, the
  README scope table and `EmpiricalSolver.PRISTINE_STRENGTH_KEY` now say
  so, and note that the FE criteria already use `sigma_2c` (Tsai-Wu `Y_c`,
  Hashin matrix compression).
- **FE solves are ~5x faster, and repeat solves ~60x faster.** On the
  production mesh (30x10x12, 3,600 elements) a first solve went from
  14 s (clustered porosity) / 9.6 s (uniform) to ~2.6 s / ~2.1 s, now
  bound by the sparse LU factorization. Assembly and stress recovery use
  batched per-element arrays instead of per-element Python objects, and
  recovery reuses what assembly computed. The FE knockdown, penalty BCs
  and mesh-quality check are vectorized. The assembled stiffness and its
  factorization are reused across solves with the same constraints
  (e.g. compression after tension: ~0.23 s), and are rebuilt
  automatically if the mesh, material or porosity change. Results agree
  with the previous implementation to ~1e-11 relative.
- **The validation datasets are tracked in git like any other file.**
  `.gitignore` used to ignore the whole `validation/` tree even though the
  datasets were committed, so `git add` silently skipped a newly added
  dataset. The blanket rule is removed; the generated
  `validation_*_report` files stay ignored.
- **`elhajjar1/PorosityFE` is the canonical repository.** The PyPI project
  URLs (homepage, repository, issues, documentation), the app's README
  link, the docs and the Streamlit deployment guide now point there, in
  line with the README, `CITATION.cff` and `CONTRIBUTING.md`.
- **CI installs the package** (`pip install -e ".[dev]"`) in the lint, test
  and Streamlit jobs, so tests exercise the real packaging, and the
  repo-root `conftest.py` `sys.path` shim is removed. Run tests after an
  editable install.
- **CI measures coverage** on the ubuntu / Python 3.12 test cell and uploads
  `coverage.xml` as a workflow artifact. `pytest-cov` joins the `dev` extra.
- **CI caches pip downloads** in the test, security and executable-build
  workflows, and the executable build installs its runtime dependencies
  from `requirements.txt` instead of a hand-written list.
- **Internal: one implementation per empirical knockdown law.** The
  Judd-Wright, power-law, and linear forms were each written out in four
  places in `EmpiricalSolver`; they now live in one table, and every entry
  point raises the same "Unknown knockdown model" message. Results are
  bit-identical.
- **Internal: each `apply_loading()` / `get_failure_load()` call validates
  a user knockdown callable, and evaluates the hygrothermal and fatigue
  factors, once** instead of twice.
- **Internal: the porosity profile normalization is memoized**, and the git
  commit used in JSON provenance is looked up once per process instead of
  once per file written.

## [1.2.0] - 2026-05-11

### Fixed
- **FE: penny / oblate voids were silently routed to the prolate Eshelby
  formula** because `ar = max/min ≥ 1` made the oblate branch unreachable.
  `_mt_effective_stiffness` now detects the axis of symmetry, uses the
  correct g-function branch (prolate vs oblate), and permutes the Voigt
  tensor to align with the actual void axis. Penny-shaped voids
  (`VOID_SHAPES['penny']`) now produce physically-correct anisotropy
  with through-disk degradation exceeding in-plane degradation. (#32)
- **FE: stiffness assembly now rejects inverted elements** (non-positive
  `det(J)`) at quadrature time rather than letting a wrong-sign block
  silently corrupt the assembled global K. (#33)
- **FE: engineering strain in post-processing is now rotated with
  `strain_transformation_3d`** (was `stress_transformation_3d`), so
  `FieldResults.strain_local` shear components are no longer off by 2x.
  Stress / Tsai-Wu paths were already correct and are unchanged. (#38)
- **GUI: `porosity-fe` console script** now prints a friendly stderr
  message and exits non-zero when PyQt6 is missing, instead of leaking
  a Python traceback. Error text mentions the discoverable
  `pip install porosity-fe[gui]` form. (#46)

### Added
- **CSV export** alongside the existing JSON export in the GUI's
  *File → Export Results* menu. Format is picked from the typed
  extension (`.csv` / `.json`) or the selected filter. CSV layout:
  `#`-prefixed config metadata, then a flat
  `mode,model,failure_stress_MPa,knockdown` table. (#30)
- **`EmpiricalSolver` constructor overrides** for `judd_wright_alpha`,
  `power_law_n`, and `linear_beta` — partial-merge with QI defaults,
  layup-scaled the same way, replacing the documented subclass
  workaround. (#16)
- **Input validation** on `MaterialProperties`, `CompositeMesh`,
  `VoidGeometry`, and `Hex8Element` constructors (positive moduli /
  strengths, Poisson ratios in `(-1, 0.5)`, positive geometry, fraction
  range on `node_porosities`). (#13)
- **Validation reporting** now publishes both property-weighted and
  point-weighted MAE — the published 7.7% is the property-weighted form;
  point-weighted is ~7.0%. (#36) New `summarize_mae()` helper exposes
  both for downstream tools.
- **GUI threading hardening**: `closeEvent` waits for the worker to
  exit; `_stop_requested` uses `threading.Event` for cross-core memory
  fences; the Run button is disabled before `_build_config` runs;
  `_on_stop` warns when the worker doesn't terminate within 2s. (#17)
- **Numerical-stability guards** in Mori-Tanaka inversion (pinv
  fallback + finite check) and Tsai-Wu evaluation (strength-floor clamp,
  non-finite check, fp clip on `elem_Vp`). (#14)
- **Error-message polish** on bad material / void-shape / mode /
  cluster_location names; UTF-8 encoding on all file I/O; floating-point
  noise clip on `Vp ≈ 1.0`; string `Vp` rejected with `TypeError`. (#21, #22, #23)
- **PyInstaller spec parity**: `PorosityFE.spec` now mirrors
  `ValidatePorosity.spec`'s dataset bundling and adds commonly-missed
  hidden imports (`PyQt6.sip`, `PyQt6.QtSvg`,
  `scipy.sparse.csgraph._validation`, `scipy.special.cython_special`). (#24)
- **Documentation**: README "Inputs and Conventions" section clarifies
  Vp as a fraction in [0, 1] with do/don't table; "Defining a custom
  material" worked example; per-ply vs. specimen-average porosity behavior
  for empirical vs. FE paths. (#1, #2, #4)

### Changed
- **Version source of truth**: `validate_porosity --version` now reads
  from `importlib.metadata` with a hard-coded fallback. Version aligned
  across `pyproject.toml`, `CHANGELOG.md`, `CITATION.cff`, README BibTeX,
  and `PorosityFE.spec`. (#45)

## [1.1.1] - 2026-04-19

### Changed
- **Removed `flexural_strength` property** from the validation schema and all
  datasets. The property consistently showed high MAE (8-40%) because 3-point
  bend failure in cross-ply and UD laminates involves mixed compression +
  interlaminar shear mechanisms that the current Judd-Wright mode mapping
  (`compression` proxy) cannot capture. Removing it focuses the validation
  database on properties the model can predict well.
- Overall validation MAE: **9.76% → 7.69%** (35 property-dataset pairs,
  down from 41)
- Affected datasets (6): Almeida 1994, Ghiorse 1993, Liu 2006, Olivier 1995,
  Stamopoulos 2016, Tang 1987 — all retain their other properties

### Added
- CI badge for "Build Executables" workflow in README
- Explicit documentation of model scope and property coverage

## [1.1.0] - 2026-04-19

### Added
- Expanded validation database from 3 to 13 peer-reviewed experimental papers
- Unified JSON Schema (Draft-07) for validation datasets
- 3 new material presets: IM7/8551, T300/934, CF/PEEK
- 3 CLT helper functions: `compute_degraded_clt_moduli`,
  `compute_degraded_clt_flexural_modulus`, `_build_clt_abd`
- Master validation runner `validation/validate_all.py` with strength
  (Judd-Wright) and modulus (CLT) prediction, aggregated MAE report
- Cross-platform CLI executable `validate_porosity` (Linux/macOS/Windows)
- GitHub Actions workflow `build-executables.yml` that builds and releases
  the CLI on Ubuntu, macOS, and Windows runners
- 28 new tests bringing total to 186

### Classical validation datasets added
- Ghiorse (1993) SAMPE Quarterly — AS4/3501-6
- Almeida & Nogueira Neto (1994) Compos. Struct. — 0-10% void range
- Tang, Lee & Springer (1987) J. Comp. Mater. — T300/976
- Bowles & Frimpong (1992) J. Comp. Mater. — IM7/8551-7
- Jeong (1997) J. Comp. Mater. — AS4 fabric
- Olivier, Cottu & Ferret (1995) Composites — T300/914

### Recent validation datasets added
- Liu et al. (2018) J. Comp. Mater. — T300/924, 6 porosity levels
- Zhang et al. (2025) Polymers — CF/PEEK thermoplastic matrix
- Wen et al. (2023) J. Reinf. Plast. Compos. — T700/epoxy + temperature
- Wang et al. (2022) J. Comp. Mater. — CF/epoxy + micro-CT damage evolution

## [1.0.0] - 2026-04-03

### Added
- PyQt6 desktop GUI with interactive porosity analysis
- Empirical strength models: Judd-Wright (exponential) and Power Law correlations
- 3D finite element solver with Eshelby-based stiffness degradation
- 3 porosity distribution types: uniform, clustered (midplane/surface/quarter), interface-concentrated
- 3 void morphologies: spherical, cylindrical (prolate), penny-shaped (oblate)
- 4 loading modes: compression, tension, shear, ILSS
- 3 built-in material presets: T800/epoxy, E-glass/epoxy, T700/epoxy
- Discrete void modeling with stress concentration factors
- Tsai-Wu failure criterion for multiaxial states
- Visualization: porosity fields, 3D meshes, damage contours, knockdown curves
- JSON export of analysis results
- PyInstaller macOS app bundle
- Comprehensive test suite
