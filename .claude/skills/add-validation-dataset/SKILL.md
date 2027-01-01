---
name: add-validation-dataset
description: Add a new peer-reviewed experimental porosity dataset to the validation database. Use when the user says things like "add the Smith 2024 dataset", "digitize Fig 3 from Liu 2018 and add it", or "add a new ILSS validation paper" — anything that creates a new JSON file under validation/datasets/ that the validate_porosity CLI and validation/validate_all.py runner will consume.
---

# Add a validation dataset

The validation database is a directory of JSON files under
`validation/datasets/`, schema-checked against
`validation/schemas/validation_dataset_schema.json`. One file holds one
material under one test condition, so a paper with two prepregs, or with
dry and hot, wet coupons, gives two files. The `validate_porosity` CLI
iterates the directory, runs each strength and modulus dataset through the
empirical pipeline and lamination theory, and each toughness dataset
through the porosity-toughness law, and writes
`validation_master_report.png` + `validation_detail_report.md` + the
parity figures. The PyInstaller spec (`ValidatePorosity.spec`) bundles
every `*.json` under `validation/datasets/`, so a new dataset ships with
the next release build.

A new dataset is more than its file. It needs a letter, a material
mapping, and it moves numbers that tests pin and pages quote (steps 3, 4
and 7). It never moves a coefficient: see step 6.

## Required information

- **The paper itself.** Enter numbers only from its own tables, figures or
  text, never from a review, a search result or memory. If the paper is not at
  hand, say so and stop. A paper that does not measure
  the property against void content on porous laminates (computed values, one
  void content, fatigue only, cure temperature changed with the voids) is
  not a dataset: register it as `held back` with the reason (step 3).
- **Identity**: full citation, DOI if it has one, and where each value comes from: the
  table or figure, and how it was read ("Table 2, printed values"; "Fig. 5a,
  markers read from the vector graphics of the PDF").
- **Material**: `fiber`, `matrix`, and for every strength or modulus also
  `fiber_volume_fraction` (in `[0.3, 0.8]`), `n_plies`, `ply_angles` (a list
  of degrees, one per ply) and optionally `layup_name`. If the paper does not
  give one of them, assume the most plausible value and say in `notes` that
  it is an assumption and whether the prediction depends on it. A dataset with
  toughness only needs just `fiber` and `matrix`.
- **How the voids were made** (`void_origin`) and how their content was
  measured (`porosity_measurement`).
- **The baseline**: `baseline_porosity_pct`, the void content of the least
  porous group, by whose value everything is divided.
- **At least one property.** The schema accepts these keys and nothing else:
  `compression_strength`, `tensile_strength`, `transverse_tensile_strength`,
  `ilss`, `shear_strength`, `compression_modulus`, `tensile_modulus`,
  `transverse_tensile_modulus`, `flexural_modulus`, `shear_modulus`, and the
  toughness ones `G_Ic` and `G_IIc`. There is no key for the flexural
  strength, the transverse compressive or the through-thickness strength.

## Steps

1. **Pick a filename.** `<firstauthor>_<year>.json`, lower-case
   (`nettles_2013.json`). With several files from one paper, add what tells
   them apart: the material (`olivier_1995_t2h`, `olivier_1995_r922`), the
   layup (`liu_2018_md`) or the condition (`koushyar_2011_rtd`,
   `koushyar_2011_hw`).

2. **Write the JSON.** Use `validation/datasets/olivier_1995_t2h.json` (six
   properties of a unidirectional laminate) as the template, and
   `validation/datasets/asp_brandt_1997.json` for toughness. Fill in
   `reference`, `doi`, `data_source`, `material`, `porosity_measurement`,
   `baseline_porosity_pct`, `void_origin`, `properties` and `notes`.
   - **`void_origin`** is required for strengths and moduli (a test asks for
     it, the schema does not): `method`, one of `consolidation pressure`,
     `atmospheric cure`, `resin infusion`, `added agent` and `not stated`
     (the schema defines them), and `detail`, a few words.
   - **`data_source`** says which table or figure, and how each value was
     read and checked, with the reading uncertainty of a digitized figure.
   - **Every property block** needs `void_content_pct` (percent, `[0, 15]`)
     and `normalized_values` of the same length. Add `test_standard`,
     `test_config` (`temperature_C`, `humidity`, `span_to_depth`,
     `n_specimens_per_point`...), `void_content_uncertainty`,
     `normalized_uncertainty` and `digitization_method` (`tabulated`,
     `webplotdigitizer` or `direct`) where the paper gives them.
   - **Strengths and moduli**: normalized values up to 1.2, measured values in
     `absolute_values_MPa`.
   - **`G_Ic` and `G_IIc`** also need `stage` (`initiation`, `propagation` or
     `unspecified`) and `precrack` (`insert`, `precracked` or `unspecified`),
     each one string or one entry per point. Normalized values go up to 2.0,
     and the measured ones are `absolute_values_N_per_mm` (= kJ/m²).
   - **The first point** is the baseline group: its void content is
     `baseline_porosity_pct` and its value 1.0. Points at the baseline with
     exactly 1 are left out of the errors.
   - **`ply_angles` are in the test's axes, 0° along `x`.** Exceptions: a ±45
     tension test that the standard reduces to the ply's in-plane shear is
     entered in the ply's axes (`[0] * n_plies`, as `cinquin_2007_shear`); a
     transverse property is that of the unidirectional layup `[0] * n_plies`
     across its fibres (as `aratama_2019`); a woven ply is a `0`.
   - **`notes`** say what a reader of the numbers must know: how the pressure or
     the cure was changed, whether the fibre content or the thickness changed
     with the voids, what was left out and why (points above 15 % voids, a
     series with another cure), what the paper contradicts itself on, what was
     assumed, and which other dataset has the same panels and so is not
     independent of it.

3. **Give it a letter.** Add an entry at the end of
   `validation/dataset_register.json` with the next free letter (never one
   used before, also not that of a removed file), and the same row to the
   table of `validation/DATASETS.md`. `source` is `checked` only when the
   numbers were read from the paper itself, else `not checked` (the README's
   "Which files were checked" passage must then name the file) or
   `does not match`. A paper that was studied but not entered gets a letter
   too, with `held back` and the reason in the table. Update the ranges of
   letters under that table and in the README. Use the letter whenever you
   report on the dataset.

4. **Map the material.** Every strength or modulus dataset needs its exact
   `(fiber, matrix)` pair in `_FIBER_MATRIX_TO_PRESET` in
   `validation/validate_all.py`. Without it the file passes the schema, but
   each property ends as an error (`No material preset for ...`) and is
   missing from the headline. Map a new pair to the closest preset by the
   modulus class of the fibre and the kind of matrix, with a comment that
   says so; add a preset (the `add-material-preset` skill) only if none is
   close and the lamina constants have a source. The empirical strengths do
   not read the preset for 0°, cross-ply and quasi-isotropic layups; the
   moduli and the FE path do. Toughness needs no mapping.

5. **Validate the file and run it**:
   ```bash
   python -c "
   import json, jsonschema
   schema = json.load(open('validation/schemas/validation_dataset_schema.json'))
   data   = json.load(open('validation/datasets/<new_file>.json'))
   jsonschema.validate(data, schema)
   print('schema OK')"
   validate_porosity --output-dir /tmp/poros-val        # a few seconds
   validate_porosity --output-dir /tmp/poros-val --fe   # about a minute more
   ```
   In `validation_detail_report.md` look at the row of each property of the
   new dataset, at the coefficient it supports ("The coefficient each study
   supports"), and that no row says ERROR. Compare the measured values with
   the paper once more where a point is far off: a misread axis looks like a
   poor model.

6. **Do not refit anything.** New data never change a coefficient of
   `Calibration` or a preset. If
   `test_two_modes_take_the_highest_study` fails, or the dataset speaks for
   another coefficient, say so to the owner: it is the owner's decision. What
   does follow the data is `Calibration.JUDD_WRIGHT_ALPHA_STUDY_COV` in
   `porosity_fe/empirical.py`, the scatter between the datasets, which is the
   default band of `porosity-analyze --uq` and of the app
   (`test_shipped_scatter_is_the_database_s` compares it with the database).

7. **Bring the pinned and quoted numbers up to date.** Run
   ```bash
   python -m pytest tests/test_validation_database.py \
       tests/test_dataset_register.py tests/test_study_coefficients.py \
       tests/test_methods.py tests/test_doc_numbers.py -v
   POROSITY_FE_VALIDATION=1 python -m pytest tests/test_validation_fe.py -v
   ```
   and change an expected value only after checking that the new dataset
   alone moved it:
   - `tests/test_validation_database.py`: `_MAE_BASELINES` (one entry per
     property), the headline with its number of entries and points, the
     number of points read from the paper, and for toughness its own summary;
   - `tests/test_study_coefficients.py`: the split at 5 % voids, the points
     above the law, the report lines, the points in the uncertainty band;
   - `tests/test_methods.py` (`TestTheRule`): the errors that decide whether a
     method is established. If one crosses the error of assuming no effect,
     the text of the method and its page change, not only the number;
   - `tests/test_validation_fe.py`: the FE errors.

   Then the pages, which quote the same numbers and the counts of datasets,
   papers, entries and points:
   - `README.md`, "Validation": the count of datasets and publications, the
     table by property, the tables by void content and by checked files, the
     FE table, the overall errors, "Where it misses most";
   - `docs/established.md`, `docs/research.md` (with the table of the
     uncertainty band) and the texts in `porosity_fe/methods/`;
   - `docs/theory/empirical.md`: the coefficient of each study, the table by
     void origin, the count of layups; `docs/theory/uncertainty.md`: the
     scatter; `docs/theory/failure.md`: the FE strengths;
     `docs/theory/micromechanics.md`: the moduli;
     `docs/theory/delamination.md`: toughness;
   - `CLAUDE.md`, "Validation database": the counts and the headline;
   - `CHANGELOG.md`, and `docs/whatsnew.md` for the headline;
   - `screenshots/validation_parity_strength_modulus.png`, copied from the
     report folder of a run with matplotlib's `savefig.dpi` at 110.

   `python scripts/doc_numbers.py` lists quoted numbers that moved. Reread the
   sentences around each one: a conclusion may have moved with it.

8. **Commit everything together**: the JSON, the register, the mapping, the
   tests and the pages. The datasets live in git, which is where they are
   backed up; an uncommitted one does not reach CI or the next release build.

## What this skill does NOT cover

- **Adding a new material preset.** That is the `add-material-preset` skill.
  Most datasets need only a mapping to an existing preset (step 4).
- **Schema changes.** If the paper has data that fit none of the property
  keys, or lie beyond the limits, that is a schema edit, not a dataset add:
  surface it as a follow-up and don't widen the schema silently.
- **Changing a coefficient** (step 6).
