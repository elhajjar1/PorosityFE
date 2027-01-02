"""The research methods (:mod:`porosity_fe.methods`)."""

from __future__ import annotations

from . import Method

RESEARCH: tuple[Method, ...] = (
    Method(
        key='envelope',
        title='First-ply-failure envelopes',
        section='research',
        summary=(
            "Gives the loads at which the first ply of a laminate fails under any combination of "
            "in-plane loads, beside those of the void-free laminate."),
        evidence=(
            "For a void-free unidirectional ply the outline is the closed form of the criterion. "
            "The effect of voids has been compared with tests under one load at a time only: no "
            "test on a porous laminate here has two loads at once."),
        limits=(
            "The outline is first-ply failure, not the strength of a multidirectional laminate, "
            "which carries more. All four edges are held, so there is no free edge and no "
            "delamination. No test measures how voids lower the transverse compressive strength; "
            "it takes the coefficient of in-plane shear."),
        entry_points=('FESolver.failure_envelope', 'FailureEnvelope'),
        options=('--envelope', '--envelope-directions', '--envelope-criterion'),
        docs='theory/fe#combined-in-plane-loading-and-failure-envelopes',
    ),
    Method(
        key='progressive',
        title='Progressive failure and ultimate load',
        section='research',
        summary=(
            "Follows the ply failures of a laminate after the first one, taking away the "
            "stiffness each failure costs, up to the highest load it carries."),
        evidence=(
            "The load path agrees with an independent lamination-theory calculation. Against "
            "seven sets of tension tests on porous laminates the ultimate load is 8.9 % off, "
            "where first-ply failure is 12.5 % off. Assuming that voids do nothing is 8.9 % off "
            "as well, and only three of those laminates crack before they break. "
            "It does not improve compression or shear, and ultimate loads under combined "
            "loading or with unevenly spread voids have not been compared with tests."),
        limits=(
            "What a cracked ply keeps of its stiffness is an assumption, a thousandth by "
            "default. With gripped edges it hardly matters; for a coupon with free edges it "
            "moves the documented example from 664 to 826 MPa, and the answer there also "
            "depends on the element size. No delamination and no buckling."),
        entry_points=('FESolver.progressive_failure', 'FESolver.ultimate_envelope',
                      'PlyDiscount'),
        options=('--progressive', '--progressive-criterion', '--progressive-matrix'),
        docs='theory/failure#progressive-failure-ultimate-load',
    ),
    Method(
        key='crack_density',
        title='Crack density in progressive failure',
        section='research',
        summary=(
            "Works out what a cracked ply still carries from the spacing of its cracks, "
            "instead of assuming a fraction, and reports the cracks per mm."),
        evidence=(
            "The stiffness kept is within 0.04 of a separate model with explicit cracks. The "
            "load at each measured crack density of three carbon/epoxy laminates is about 6 % "
            "off, given the cracking strength of each laminate, and the modulus of a cracked "
            "glass/epoxy laminate is 8 % too high. No crack density of a porous laminate is "
            "in the database, and the tension tests on porous laminates do not tell this "
            "method from the assumed fraction (8.8 and 8.9 % off)."),
        limits=(
            "At a free edge or a hole the load still depends on the element size. A thin ply "
            "cracks too early unless in-situ strengths are given, and no delamination grows "
            "from the crack tips. A coupon takes several times the solves of the assumed "
            "fraction."),
        entry_points=('FESolver.progressive_failure', 'ProgressiveFailure.crack_density'),
        options=('--progressive-cracking',),
        docs='theory/failure#progressive-failure-ultimate-load',
    ),
    Method(
        key='open_hole_strength',
        title='Open-hole strength',
        section='research',
        summary=(
            "The strength of a coupon with a hole, from the energy its fibres take to break "
            "across the net section, or from the stress at a distance from the hole that you "
            "give."),
        evidence=(
            "With nothing fitted, the energy method is 5.2 % off on average for five hole "
            "sizes in tension and 8.0 % for six coupons in compression (IM7/8552, published "
            "tests, none of them on porous laminates). No test of a porous laminate with a "
            "hole is in the database, so what voids do to this strength is a prediction of "
            "the model alone. The stress-at-a-distance method has not been compared with "
            "tests here."),
        limits=(
            "The energy is a measured property with no default, and voids do not lower it in "
            "the model. Two published values for IM7/8552 in compression differ by a factor of "
            "1.7, which is 10 to 18 % in strength. The fibres may break across the net section "
            "only, and splitting and delamination at the hole are left out."),
        entry_points=('CompositeMesh.for_open_hole', 'FESolver.progressive_failure',
                      'OpenHoleAnalysis.notched_strength'),
        options=('--fiber-fracture-energy', '--point-stress-distance'),
        docs='theory/failure#strength-of-a-coupon-with-a-hole',
    ),
    Method(
        key='in_situ',
        title='In-situ strengths',
        section='research',
        summary=(
            "Raises the transverse tensile and in-plane shear strength of a ply held between "
            "plies of other angles, which cracks later than on its own, the more so the "
            "thinner it is."),
        evidence=(
            "The formulas give the four published in-situ strengths of IM7/8552 to 0.1 MPa. "
            "Against measured cracking of AS4/3501-6 blocks, with the toughness chosen to fit "
            "the 0.25 mm block, those of 0.51 and 1.02 mm come out 17 and 37 % too high. "
            "Voids take the same share of an in-situ strength as of the ply's own, and no "
            "data say whether they should."),
        limits=(
            "Do not count on it for blocks of more than two or three plies. It needs the "
            "ply's mode I toughness, and for the shear strength also the mode II toughness "
            "and a measured shear non-linearity. It does not improve the open-hole strengths, "
            "and the empirical path does not take it."),
        entry_points=('in_situ_stack', 'in_situ_strengths'),
        options=('--in-situ',),
        docs='theory/failure#in-situ-strengths',
    ),
    Method(
        key='larc04',
        title='Fibre kinking (LaRC04)',
        section='research',
        summary=(
            "A failure criterion (larc04) that takes fibre compression as kinking, so the "
            "compressive strength of a porous ply follows from its shear strength and shear "
            "stiffness."),
        evidence=(
            "Against four sets of compression tests on porous laminates it is 12.8 % off with "
            "no coefficient fitted to compression tests; the empirical law, which has one, is "
            "14.1 % off, and assuming that voids do nothing 22.1 %. On three of the four, "
            "whose coupons lost little for their void content, it is only two or three points "
            "closer than assuming nothing. No "
            "test of a porous laminate in transverse compression or under combined loading is "
            "in the database."),
        limits=(
            "Shear is taken as linear, which matters most when compression and shear act "
            "together. The shear coefficient it rests on is that of one study, up to "
            "3.4 % voids. It takes for granted that voids shrink the whole shear curve with the "
            "shear strength; if they left its curved part alone the loss would nearly vanish, "
            "and no test says which. A ply whose compressive strength is not below its shear modulus is "
            "refused."),
        entry_points=('FESolver', 'FESolver.failure_envelope'),
        options=('--fe-criterion', '--envelope-criterion', '--progressive-criterion'),
        docs='theory/failure#larc04-fibre-kinking',
    ),
    Method(
        key='hybrid',
        title='Hybrid laminates',
        section='research',
        summary=(
            "Lets every ply of an FE analysis have its own material and thickness, such as glass "
            "plies on a carbon laminate."),
        evidence=(
            "The modulus of a unidirectional carbon and glass laminate equals laminate theory to "
            "six digits, with and without voids, and the residual stress along the fibres matches "
            "it within 0.1 %. A quasi-isotropic hybrid is 0.7 % below it, because of its free "
            "edges. No test on a hybrid laminate is compared."),
        limits=(
            "The strength that a glass ply loses to voids is taken from tests on carbon-fibre "
            "laminates, which no test here checks. Where two materials meet, the weaker one is "
            "assumed to govern. The empirical knockdowns refuse a hybrid laminate."),
        entry_points=('PlyStack', 'parse_ply_stack'),
        options=('--plies',),
        docs='theory/fe#hybrid-laminates',
    ),
    Method(
        key='flexure',
        title='Flexural modulus and the flexure specimens',
        section='research',
        summary=(
            "Gives the flexural modulus of a porous laminate, from laminate theory or from the "
            "three- and four-point flexure specimens of ASTM D7264."),
        evidence=(
            "Against seven sets of flexure tests on porous laminates it is 11.5 % off, where "
            "assuming that voids do nothing is 14.3 %, and it is the closer in each set. But the "
            "tests lost 11.8 % on average and the model loses 2.5 %, less than a quarter. None "
            "of the studies here records how much thicker the porous coupons were, which would "
            "tell part of the rest."),
        limits=(
            "Do not use it for the flexural stiffness that voids cost: at their highest void content "
            "six of the seven sets lost 2 to 7 times what it gives, the three cross-ply ones the "
            "most, and the seventh two thirds of it. "
            "Do not use it for flexural strength: the strength laws were 8 to 40 % off there, and "
            "the property was taken out of the database."),
        entry_points=('CompositeMesh.for_flexure', 'compute_degraded_clt_flexural_modulus'),
        options=('--fe',),
        docs='theory/fe#flexure',
    ),
    Method(
        key='buckling',
        title='Linear buckling',
        section='research',
        summary=(
            "Gives the load at which a flat coupon buckles in compression or shear; voids lower "
            "it through the stiffness of the plies."),
        evidence=(
            "A void-free strip in compression buckles within 0.4 % of the exact column load, and "
            "a thin layer over a delamination 4 % below the clamped-plate estimate. Shear "
            "buckling has no such check, and no buckling test on a porous laminate is compared."),
        limits=(
            "The loss due to voids is probably too small, because buckling follows the bending "
            "stiffness and the model misses most of the loss of flexural modulus seen in tests. It "
            "compares laminates of one thickness, and porous ones are thicker. "
            "Linear: no initial imperfection, no load after buckling, no residual stress."),
        entry_points=('FESolver.buckling', 'linear_buckling', 'BucklingResult'),
        options=('--buckling',),
        docs='theory/fe#linear-buckling',
    ),
    Method(
        key='porous_toughness',
        title='Porosity-dependent toughness and the delamination margin',
        section='research',
        summary=(
            "Lowers the interlaminar toughness by the void content at the crack, and gives "
            "the load at which a delamination in a porous laminate starts to grow."),
        evidence=(
            "The coefficients are placeholders, estimated from two points each in three "
            "studies. Over eight sets of toughness tests on porous laminates the law is "
            "22.5 % off, where assuming that voids do nothing is 27.4 %, and the studies "
            "contradict each other: toughness falls, holds or rises with voids. The growth "
            "load of a delamination in a porous laminate has not been compared with a test."),
        limits=(
            "Every result a placeholder changes is marked uncalibrated: give coefficients "
            "measured on your material, or the void-free toughness. The law never lets the "
            "toughness rise with voids, knows nothing of their size or shape, and rests on "
            "data up to 5 % voids."),
        entry_points=('ToughnessKnockdown', 'toughness_knockdown_factor',
                      'fracture_load_factors', 'fracture_load_factor_uncertainty'),
        options=('--delamination', '--toughness', '--toughness-knockdown', '--toughness-b', '--delam-loading',
                 '--delam-config'),
        docs='theory/delamination#porosity-and-toughness',
    ),
    Method(
        key='delamination_growth',
        title='Delamination growth, static and fatigue',
        section='research',
        summary=(
            "Grows a delamination step by step under a rising load, or under load cycles by a "
            "Paris law (growth per cycle against energy release rate) with your coefficients."),
        evidence=(
            "The static growth of a crack along a beam follows beam theory within 1 %, and "
            "the cycles follow the growth law exactly. Neither has been compared with a "
            "measured growth, with or without voids. Voids enter through the ply stiffness and "
            "the toughness at the crack, whose coefficients are placeholders."),
        limits=(
            "No growth coefficients ship. The toughness stays at its starting value as the "
            "crack grows, so fibre bridging is left out, and so is growth driven by buckling. "
            "The crack advances by whole elements."),
        entry_points=('FESolver.delamination_growth', 'FESolver.fatigue_delamination_growth',
                      'ParisLaw'),
        options=('--delam-growth', '--paris', '--fatigue-peak'),
        docs='theory/delamination#growth-by-node-release',
    ),
    Method(
        key='interface_onset',
        title='Interface onset and free-edge delamination',
        section='research',
        summary=(
            "The stresses on the ply interfaces, the load at which they would start a "
            "delamination, and the energy release rate of a delamination growing from a free "
            "edge."),
        evidence=(
            "The interface stresses balance the ply forces of lamination theory to 0.3 % when "
            "extrapolated from the two finest meshes. The free-edge formula gives 0.135 N/mm "
            "for O'Brien's void-free specimen against his 0.137. The load at which a "
            "delamination starts has not been compared with any test, void-free or porous."),
        limits=(
            "At a free edge the starting load depends on the averaging length, and on the "
            "mesh until the elements are smaller than that. The through-thickness strengths "
            "are stand-ins unless you give them, since no preset has them. The free-edge "
            "formula ignores voids."),
        entry_points=('delamination_onset', 'interface_tractions', 'obrien_edge_delamination'),
        docs='theory/failure#interlaminar-stresses-and-delamination-onset',
    ),
    Method(
        key='porosity_fields',
        title='Where the voids are, and their shape',
        section='research',
        summary=(
            "Gives the finite-element model voids that are not spread evenly (clustered in some "
            "plies, by a void content measured ply by ply, or by a measured or random map in the "
            "plane) or of another shape than the default, and the spread "
            "of its results over many random maps."),
        evidence=(
            "Every comparison with tests here takes the default shape, spread evenly. The random maps "
            "have the average, scatter and correlation asked for. That the strength follows the "
            "void content at each point is an assumption no test here checks: the strength laws "
            "were fitted to coupon averages, and the datasets report only averages. In the "
            "documented example 30 random maps give a compression load 19 % below that of evenly "
            "spread voids."),
        limits=(
            "Local void contents soon pass the 5 % the strength laws were fitted to, and some "
            "of the scatter is probably counted twice, since the coupons behind the laws were "
            "not uniform either. The scatter and the correlation length describe your part "
            "and have no defaults. The empirical path uses only the average of a map."),
        entry_points=('PorosityField', 'PorosityMap', 'PorosityField.from_map',
                      'PorosityField.from_profile', 'PorosityField.random',
                      'fe_porosity_uncertainty'),
        options=('--fe-uq', '--fe-uq-samples', '--porosity-cov', '--correlation-length'),
        docs='theory/uncertainty#random-porosity-fields',
    ),
    Method(
        key='discrete_voids',
        title='Discrete voids and their stress concentration',
        section='research',
        summary=(
            "Places single ellipsoidal voids in the laminate and gives the stress "
            "concentration at their surface."),
        evidence=(
            "The stress concentration is the exact solution for a cavity in a uniform "
            "isotropic material and matches the textbook values for a sphere, a round hole "
            "and an elliptic one. What a single void does to the strength of a laminate has "
            "not been compared with any test, and the way its effect fades with distance is "
            "an assumed formula."),
        limits=(
            "The fibres around the void are not in the stress concentration. It lowers the "
            "local knockdown map of the empirical path but not its failure load. In the "
            "finite-element path a void enters by the volume it fills: one smaller than the "
            "elements adds its small volume and no stress concentration, and beside a larger "
            "one the load at first failure depends on the mesh."),
        entry_points=('VoidGeometry', 'VoidGeometry.stress_concentration_factor'),
        docs='theory/porosity#discrete-voids',
    ),
    Method(
        key='uncertainty',
        title='Uncertainty of the empirical knockdown',
        section='research',
        summary=(
            "Carries the scatter of the void content, the coefficient and the void-free strength "
            "through the empirical knockdown, and ranks which of them matters most."),
        evidence=(
            "The band is still too narrow. The range meant to hold 90 % of the results holds "
            "54 % of the 196 strengths measured on laminates with up to 5 % voids, and 74 % with "
            "the scatter of the strength added (26 and 68 % in compression). That is with the "
            "scatter of the coefficient between published studies, the default, each study left "
            "out of the scatter it is compared with. With an assumed 10 % instead it holds 24 "
            "and 63 %. The sampling itself is standard and matches a case with a known answer."),
        limits=(
            "The scatter between studies rests on 4 to 17 sets of tests per strength and holds up "
            "to 5 % voids. For a laminate you have tested, use that of your own fit. The scatter of "
            "the void content (10 %) and of the strength (5 %) is assumed: use your own. It is "
            "not a design allowable."),
        entry_points=('propagate_uncertainty', 'sensitivity_ranking'),
        options=('--uq', '--uq-samples', '--uq-coef-cov', '--uq-vp-cov', '--uq-strength-cov'),
        docs='theory/uncertainty#empirical-knockdown',
    ),
    Method(
        key='fatigue_environment',
        title='Fatigue and environment',
        section='research',
        summary=(
            "Multiplies the strength knockdown of the voids by a factor for load cycles and "
            "one for service temperature and moisture."),
        evidence=(
            "The slope of the fatigue curve comes from published reviews of carbon-fibre "
            "laminates and the temperature and moisture factor from a published rule for the "
            "resin. No fatigue test on porous laminates is in the validation database. One set of "
            "hot, wet short beams (82 °C) kept 0.65 of the strength, where the factor gives 0.78 "
            "without moisture and 0.66 with 1 %; how much they took up is not reported, so they "
            "neither confirm nor contradict it. Porous coupons lost less to heat and moisture than "
            "void-free ones, so multiplying by the effect of voids was on the safe side. Against hot "
            "tests of one void-poor T700/epoxy the "
            "temperature factor is unsafe in interlaminar shear (0.70 kept at 70 °C, where it "
            "gives 0.84) and in compression, and too severe in in-plane shear."),
        limits=(
            "For screening only, and in the empirical path only; design values should come from "
            "tests. The fatigue curve is for a stress ratio of 0.1, its correction to other "
            "ratios is not calibrated on porous laminates, and by default voids do not change "
            "its slope. The temperature and moisture factor needs the dry glass-transition "
            "temperature, which no preset has."),
        entry_points=('FatigueModel', 'EmpiricalSolver.get_failure_load',
                      'MaterialProperties.environment_knockdown'),
        options=('--cycles', '--mean-stress', '--stress-ratio', '--compression-stress-ratio',
                 '--fatigue-porosity-slope', '--service-temperature', '--moisture', '--tg-dry'),
        docs='theory/fatigue_environment#fatigue-and-hygrothermal-knockdowns',
    ),
    Method(
        key='layup_scaling',
        title='Layup scaling above the quasi-isotropic calibration',
        section='research',
        summary=(
            "Raises the loss of tensile strength for layups that load the "
            "matrix more than a quasi-isotropic one does, such as [±45] or [90]."),
        evidence=(
            "None of the 32 strength and modulus datasets is modelled with such a layup, so "
            "the scale rests on lamination theory and the coefficients of the other modes. It "
            "reaches 1.69 in tension; in compression it is 1 on every layup. Unidirectional, "
            "cross-ply and quasi-isotropic layups have a scale of 1 and are not affected."),
        limits=(
            "The empirical path applies it without being asked, with a warning. Where you "
            "have coupons of the layup, fit the coefficient to them instead."),
        entry_points=('EmpiricalSolver', 'EmpiricalSolver.get_failure_load'),
        options=('--layup',),
        docs='theory/empirical#layup-scaling',
    ),
    Method(
        key='degradation_options',
        title='Directional and stiffness-based degradation options',
        section='research',
        summary=(
            "Three alternatives to the default effect of voids on a ply in the finite-element "
            "path: strengths that follow the loss of stiffness, flat voids that weaken "
            "the ply more through its thickness than in its plane, and strengths that read "
            "the void content of the whole ply instead of each element's own."),
        evidence=(
            "The stiffness-based strengths are 21.2 % off over 39 sets of strength tests on "
            "porous laminates, against 12.3 % for the default and 25.0 % for assuming that voids "
            "do nothing: they fall too little. The directional option is further off than the "
            "default from the through-thickness stiffness measured in two studies: it "
            "loses too little. Together the two keep 0.87 of the through-thickness strength "
            "at 6 % voids, where tests kept 0.50. No test here can tell whole-ply strengths "
            "from the default."),
        limits=(
            "Use the stiffness-based strengths to see where and how a laminate fails first, "
            "not how much strength the voids cost. The directional option changes nothing for "
            "spherical voids, and changes strengths only together with the stiffness-based "
            "rule. It is too stiff where flat voids are crowded, from about 8 % locally. "
            "Whole-ply strengths differ from the default only on a mesh with several element "
            "layers per ply."),
        entry_points=('FESolver', 'degraded_ply'),
        options=('--strength-degradation', '--porosity-degradation'),
        docs='theory/failure#degraded-strengths',
    ),
    Method(
        key='disposition',
        title='NCR disposition path',
        section='research',
        summary=(
            "Suggests use as is, engineering evaluation, repair or scrap for a nonconformance "
            "report (NCR), from the void content and the lowest predicted strength. Takes "
            "several readings across a panel, and names the loads that set the path."),
        evidence=(
            "The bands behind the suggestion (at most 1, 2 or 5 % voids with at least 95, 90 "
            "or 80 % of the strength kept) are illustrative. They come from no standard or "
            "specification and have not been compared with any disposition or test. The "
            "strength they read is that of the empirical knockdowns."),
        limits=(
            "It is a suggestion for the review board, not a disposition: the porosity limit "
            "of the released drawing or process specification governs. Put in the bands of "
            "your own organisation. A load left out of the assessment is a claim about the "
            "part, not a result. A delamination gets no suggested path."),
        entry_points=('reporting.recommend_disposition', 'reporting.DispositionPolicy',
                      'reporting.disposition_loads', 'reporting.build_ncr_record'),
        docs='theory/delamination#in-the-app-the-cli-and-the-ncr',
    ),
)
