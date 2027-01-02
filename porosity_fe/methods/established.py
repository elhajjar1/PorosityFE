"""The established methods (:mod:`porosity_fe.methods`)."""

from __future__ import annotations

from . import Method

ESTABLISHED: tuple[Method, ...] = (
    Method(
        key='empirical_knockdown',
        title='Empirical strength knockdowns',
        section='established',
        summary=(
            "Gives the share of its void-free strength that a laminate keeps at an average "
            "void content, in tension, compression, in-plane shear, interlaminar shear and "
            "transverse tension."),
        evidence=(
            "Against 39 sets of published strength tests on porous carbon-fibre laminates the "
            "default law (Judd-Wright) is 12.7 % off on average, where assuming no effect of "
            "voids is 25.0 %: 8.9 % in tension, 14.1 % in compression, 7.8 % in in-plane "
            "shear, 15.7 % in interlaminar shear and 9.1 % in transverse tension. Over the "
            "points up to 5 % voids it is 8.0 % off. On the 36 sets whose numbers were read from "
            "the papers it is 13.3 % off, and 8.0 % up to 5 % voids."),
        limits=(
            "Use it up to 5 % voids; beyond that it extrapolates, warns and is far less "
            "accurate. The law in tension does not meet the rule of this section: it is no closer "
            "than assuming no effect (8.9 % both), because it takes too much off. The tension and "
            "compression coefficients were fitted to an old data file whose points are not in "
            "its paper, and are above what the paper's coupons support. The power law, "
            "10.4 % off, loses less with its built-in exponents. No test here has glass fibres "
            "or measures transverse compression, and all compare the share of strength kept, "
            "not MPa."),
        entry_points=('EmpiricalSolver.get_failure_load', 'EmpiricalSolver.get_all_failure_loads',
                      'compare_configurations', 'sweep_configurations'),
        options=('--vp', '--vp-pct', '--layup'),
        docs='theory/empirical#calibrated-coefficients',
    ),
    Method(
        key='stiffness',
        title='Ply and laminate stiffness',
        section='established',
        summary=(
            "Gives the elastic constants of a porous ply, and the in-plane moduli of a laminate "
            "made of it."),
        evidence=(
            "Against tests on porous laminates, with nothing fitted, the tensile modulus is 2.3 % "
            "off, the compressive one 2.6 %, the transverse modulus 1.7 % and the shear modulus "
            "9.5 %; assuming no effect of voids is 3.5, 9.1, 4.2 and 11.3 % off. Cells with every "
            "fibre meshed and voids wider than the fibres agree within 0.02 on the fibre and "
            "transverse moduli up to 6 % voids."),
        limits=(
            "The voids are taken to thicken the plies, so give the thickness of the porous "
            "laminate; for that of a void-free one use the isotropic option. They are taken to be "
            "long and three times as wide as high unless you give their shape, which hardly "
            "moves the in-plane moduli but sets the loss through the thickness. The flexural "
            "modulus is a research method. The shear modulus does not meet the rule of this "
            "section: the tests lost 9.6 % on average and the model takes 2.6 % off. One of the "
            "three sets lost 21 % at 3.4 % voids, against 3 % here."),
        entry_points=('compute_degraded_clt_moduli', 'compute_clt_effective_modulus',
                      'degraded_ply'),
        options=('--porosity-degradation', '--void-aspect'),
        docs='theory/micromechanics#long-voids-in-the-ply-the-default',
    ),
    Method(
        key='fe_coupon',
        title='FE coupon solve and first-ply failure',
        section='established',
        summary=(
            "Solves a tension, compression or shear coupon in 3-D, every element at its own void "
            "content, and gives the stiffness, the stresses and the load at which the first ply "
            "fails."),
        evidence=(
            "Run on the published tests behind the empirical knockdowns and the ply stiffness, "
            "with the voids spread evenly and the Tsai-Wu criterion, it is 6.4 % off on the "
            "moduli (20 sets of tests) and 12.9 % on the strengths (39 sets). Its ply strengths "
            "use the coefficients of the empirical knockdowns, so this shows that it reproduces "
            "that fit; it is not an independent check."),
        limits=(
            "First-ply failure is not the strength of a multidirectional laminate, which carries "
            "more. The first-ply load in tension does not meet the rule of this section: it is "
            "12.5 % off, further than assuming no effect (8.9 %). How the result depends on where "
            "the voids are and on their shape is a prediction that no test here checks. Read the "
            "interior values: the maxima at edges and grips depend on the mesh."),
        entry_points=('FESolver.solve', 'FieldResults', 'refinement_study'),
        options=('--fe', '--fe-criterion'),
        docs='theory/failure#calibrated-strengths-the-default',
    ),
    Method(
        key='short_beam',
        title='Short-beam shear specimen',
        section='established',
        summary=(
            "Builds the short beam of ASTM D2344 and solves it loaded as in the test, for the "
            "apparent interlaminar shear strength."),
        evidence=(
            "14.9 % off on 19 sets of interlaminar shear tests on porous laminates, with the "
            "coefficient of the empirical knockdown, where assuming no effect is 35.7 %: 8.3 % on "
            "ten of them and 15 to 32 % on nine that go beyond 5 % voids."),
        limits=(
            "The first-ply load is good to about 5 %, because it moves with the mesh. The "
            "stresses right under the supports and the load do not settle at all. The model has no "
            "size effect, and thicker beams are weaker in tests: compare coupons of one thickness."),
        entry_points=('CompositeMesh.for_ilss', 'short_beam_shear'),
        options=('--fe',),
        docs='theory/fe#short-beam-shear-ilss',
    ),
    Method(
        key='allowable',
        title='Allowable porosity',
        section='established',
        summary=(
            "Gives the largest average void content at which a laminate still keeps the share of "
            "its strength that you require."),
        evidence=(
            "It is the empirical knockdown read the other way, so the errors given there apply. "
            "The inversion matches the closed form of each law to twelve digits."),
        limits=(
            "A small error in strength is a large one in void content: 5 % of the interlaminar "
            "shear strength is worth 0.5 % voids, half of the 1.05 % that leave 90 % of it. The "
            "power law allows about twice as much; take the smallest of the three. The limit on "
            "the drawing or in the process specification still decides whether a part is "
            "accepted."),
        entry_points=('EmpiricalSolver.allowable_porosity',
                      'EmpiricalSolver.get_all_allowable_porosities', 'PorosityAllowable'),
        options=('--required-knockdown',),
        docs='theory/empirical#allowable-porosity',
    ),
    Method(
        key='fitting',
        title='Coefficients fitted to your own data',
        section='established',
        summary=(
            "Fits the coefficient of a strength law to your own coupon tests, with its confidence "
            "interval."),
        evidence=(
            "The regression matches SciPy and the closed forms to nine digits. On the 22 "
            "compression and 29 tension coupons of Elhajjar (2025) it gives 2.6 (1.8 to 3.5) and "
            "1.1 (0.4 to 1.9); the built-in values, 6.9 and 3.9, are above both intervals."),
        limits=(
            "The interval is the scatter of your coupons about the law; it does not say that the "
            "law has the right form. Use the fit up to the largest void content you tested, for "
            "that material and that kind of load."),
        entry_points=('fit_knockdown', 'KnockdownFit'),
        options=(),
        docs='theory/empirical#calibrating-a-new-material',
    ),
    Method(
        key='thermal',
        title='Thermal residual stress',
        section='established',
        summary=(
            "Gives the stress that a temperature change, such as the cool-down from cure, leaves "
            "in each ply, alone or under a load."),
        evidence=(
            "Within 1 % of laminate theory in cross-ply, angle-ply and quasi-isotropic laminates, "
            "and in a cross-ply with 2 and 5 % voids. No residual stress measured in a porous "
            "laminate is compared."),
        limits=(
            "Linear and elastic, with one temperature change for the whole laminate: cure "
            "shrinkage, relaxation and moisture are left out. The thermal expansion of a ply is "
            "taken as that of the void-free one, which is what theory gives for the default long "
            "voids; no measurement of it is compared. Of the presets only AS4/3501-6 has expansion "
            "coefficients."),
        entry_points=('FESolver.solve', 'InPlaneResponse.thermal_expansion'),
        options=('--delta-t',),
        docs='theory/thermal#verification',
    ),
    Method(
        key='in_plane',
        title='Combined in-plane loading',
        section='established',
        summary=(
            "Gives the stiffness, the strains and the ply stresses of a laminate under any "
            "combination of in-plane loads."),
        evidence=(
            "With the voids spread evenly the stiffness and the ply stresses are those of "
            "laminate theory to nine digits, with and without voids. The errors of the ply "
            "stiffness apply."),
        limits=(
            "All four edges are held, so there is no free edge and no delamination. The load at "
            "which a porous laminate fails under several loads at once is a research method "
            "(first-ply-failure envelopes)."),
        entry_points=('FESolver.in_plane', 'InPlaneResponse'),
        options=(),
        docs='theory/fe#combined-in-plane-loading-and-failure-envelopes',
    ),
    Method(
        key='open_hole',
        title='Open-hole stress concentration',
        section='established',
        summary=(
            "Gives how much higher the stress is at the edge of a hole than far from it, in a "
            "tension or compression coupon."),
        evidence=(
            "Against the published solution for a hole in a plate of finite width it is 1.6 % low "
            "for an isotropic plate and 0.9 % low for a quasi-isotropic laminate. A cross-ply is "
            "8 % low on the default mesh and within 1 % on a finer one. All of these are "
            "void-free."),
        limits=(
            "It is a stress, not a strength: the strength of a coupon with a hole is a research "
            "method. Refine the mesh around the hole for a laminate far from quasi-isotropic; a "
            "unidirectional one is 13 % low on the default mesh."),
        entry_points=('CompositeMesh.for_open_hole', 'open_hole_analysis',
                      'orthotropic_stress_concentration', 'OpenHoleAnalysis'),
        options=('--open-hole', '--open-hole-width'),
        docs='theory/fe#open-hole-coupons',
    ),
    Method(
        key='fracture',
        title='Energy release rates and fracture specimens',
        section='established',
        summary=(
            "Gives the energy that a delamination releases as it grows, split into its three "
            "modes, and solves the DCB, ENF and MMB fracture test specimens."),
        evidence=(
            "The loads at which the crack of these three specimens starts to grow are within 3 % "
            "of NASA's published benchmarks. A multidirectional specimen is 4 % off its benchmark "
            "with the specimen dimensions of the report, and 7 % with those of its model figures. "
            "All of these are void-free."),
        limits=(
            "Voids enter through the ply stiffness only. The load at which a delamination grows "
            "in a porous laminate also needs the toughness of that laminate: its default law is a "
            "research method and can be switched off. Read the average along a curved delamination, "
            "and check the default specimen sizes against the ASTM standards."),
        entry_points=('Delamination', 'CompositeMesh.for_dcb', 'CompositeMesh.for_enf',
                      'CompositeMesh.for_mmb', 'vcct_energy_release_rates', 'CrackFront',
                      'compliance_calibration'),
        options=('--delamination', '--toughness-knockdown'),
        docs='theory/delamination#nasa-benchmarks',
    ),
    Method(
        key='material_cards',
        title='Material cards for another solver',
        section='established',
        summary=(
            "Writes the stiffness and the strengths of the porous ply as Abaqus or Nastran "
            "material data, one material for each void content."),
        evidence=(
            "The numbers are those of the FE coupon solve, so the errors given for it and for the "
            "ply stiffness apply. The tests read them back from the text of the files; none of "
            "the files has been run in Abaqus or Nastran here."),
        limits=(
            "The strengths are not allowables: apply your own margins. The through-thickness "
            "constants of a card for solid elements have not been validated. Thermal expansion is "
            "written as that of the void-free ply."),
        entry_points=('material_cards', 'write_material_cards', 'degraded_ply', 'ply_porosities'),
        options=('--material-cards', '--card-element'),
        docs='theory/micromechanics#long-voids-in-the-ply-the-default',
    ),
)
