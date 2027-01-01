# The validation datasets by letter

Every dataset has a fixed letter. It stays with the dataset whatever is added or
removed: a new dataset takes the next letter, and the letter of one that leaves the
database is not used again. After Z come AA, AB and so on. The list itself is
[`dataset_register.json`](dataset_register.json); `validate_porosity` prints the letters in its
detail report.

The last column says how the numbers of the file stand to the paper it cites:
**checked** (read from the paper itself: its tables, figures or text; each file's
`data_source` says which. Two have a narrower source: B was read from the authors' NASA
report of the same study, AB from the abstract of its paper), **not checked**, or
**does not match** (compared, and not the paper's data; the file waits for the measured
points). **Removed** files are no longer in the database, and a paper that is **held back** was
studied and not entered; for both the table says why.

| Letter | File | Fibre / matrix | Measures | Numbers against the paper |
|---|---|---|---|---|
| A | `aratama_2019` | UTS50 / #135 epoxy | transverse strength, transverse modulus | checked |
| B | `bowles_1992` | AS4 / PMR-15 polyimide | interlaminar shear | checked |
| C | `cinquin_2007_qi` | Intermediate-modulus carbon / 180 C-cure epoxy | compression strength, compression modulus | checked |
| D | `cinquin_2007_shear` | Intermediate-modulus carbon / 180 C-cure epoxy | in-plane shear strength, shear modulus | checked |
| E | `elhajjar_2025` | T700GC-12K-31E / #2510 epoxy | compression strength, tensile strength | checked |
| F | `gagauz_2017_8552` | IM7 / 8552 epoxy | interlaminar shear | checked |
| G | `gagauz_2017_m21` | IMA / M21 epoxy | interlaminar shear | checked |
| H | `ghiorse_1993` | AS4 / 3501-6 epoxy | interlaminar shear, flexural modulus | not checked |
| I | `goodwin_1997_5h` | AS4 fabric / Araldite F epoxy | interlaminar shear | checked |
| J | `goodwin_1997_plain` | AS4 fabric / Araldite F epoxy | interlaminar shear | checked |
| K | `jeong_1997_fabric` | Carbon / epoxy | interlaminar shear | checked |
| L | `jeong_1997_pmr15` | Carbon fabric / PMR-15 polyimide | interlaminar shear | checked |
| M | `jeong_1997_tape` | Carbon / epoxy | interlaminar shear | checked |
| N | `liu_2006` | T700 / TDE85 epoxy | flexural modulus, tensile modulus | checked |
| O | `liu_2018` | T300 / 924 epoxy | tensile strength, tensile modulus, transverse strength, transverse modulus | checked |
| P | `nettles_2013` | T800 / 5320 epoxy | compression strength | checked |
| Q | `olivier_1995_r922` | Carbon / epoxy | tensile strength, transverse strength, interlaminar shear, flexural modulus | checked |
| R | `olivier_1995_t2h` | Carbon / epoxy | tensile strength, transverse strength, interlaminar shear, tensile modulus, transverse modulus, flexural modulus | checked |
| S | `olivier_2007_shear` | T700 / epoxy | in-plane shear strength | checked |
| T | `rojek_2019` | HTS 12k / 6376C epoxy | tensile strength, tensile modulus | checked |
| U | `saenz_castillo_2019` | AS4 / PEEK (thermoplastic) | in-plane shear strength, shear modulus | checked |
| V | `stamopoulos_2016` | HTA 24k / EHkF 420 epoxy | transverse strength, transverse modulus, in-plane shear strength, shear modulus, flexural modulus, interlaminar shear | checked |
| W | `tang_1987` | T300 / 976 epoxy | tensile strength, flexural modulus, interlaminar shear | not checked |
| X | `uhl_1988` | Carbon / epoxy | compression strength | checked |
| Y | `wang_2022` | Wang et al. 2022, doi:10.1177/00219983211073727 | bending only: four laminates below 0.3 % voids and one at 21 %, no tension tests | removed |
| Z | `wen_2023` | Wen et al. 2023, doi:10.1177/07316844221143747 | strength against temperature; porosity measured on the broken coupons only | removed |
| AA | `zhang_peek_2025` | Zhang et al. 2025, carbon/PEEK | the effect of voids is computed by finite elements, not measured | removed |
| AB | `agius_fox_2015` | not named in the abstract / out-of-autoclave prepreg resin (not named in the abstract) | mode II toughness | checked |
| AC | `asp_brandt_1997` | HTA / 6376C epoxy (Ciba-Geigy) | mode I toughness, mode II toughness | checked |
| AD | `carraro_2015_0deg` | STS40 F13 24K (Tenax-J) in a Saertex X-C-218 g/m2 +-45 non-crimp fabric / EC157 epoxy (Elantas), W152LR amine hardener | mode I toughness | checked |
| AE | `carraro_2015_45deg` | STS40 F13 24K (Tenax-J) in a Saertex X-C-218 g/m2 +-45 non-crimp fabric / EC157 epoxy (Elantas), W152LR amine hardener | mode I toughness | checked |
| AF | `hakim_2017` | T700 / EPON 828 epoxy (EPIKURE 3223) | mode I toughness | checked |
| AG | `olivier_2007` | T700GC / M21 (Hexcel) | mode I toughness | checked |
| AH | `russell_street_1982` | AS1 / 3501-6 epoxy (Hercules) | mode I toughness, mode II toughness | checked |
| AI | `vorobyev_2020` | Carbon Wrap Tape-230/500 (UD carbon tape) / EPOLAM 2040 epoxy, EPOLAM 2042 hardener | mode I toughness | checked |
| AJ | `hao_2025` | Hao et al. 2025, doi:10.1016/j.compstruct.2024.118710 | S-glass/epoxy, interlaminar shear against thickness; one bound for the voids of all laminates (below 2 %) | held back |
| AK | `liu_2018_md` | T300 / 924 epoxy | tensile strength, tensile modulus | checked |
| AL | `bender_2020` | Carbon fabric / vinyl hybrid | interlaminar shear | checked |
| AM | `costa_2001_fabric` | Carbon fabric / F584 epoxy | interlaminar shear | checked |
| AN | `costa_2001_tape` | Carbon / epoxy | interlaminar shear | checked |
| AO | `koushyar_2011_rtd` | IM7 / 977-2 epoxy | interlaminar shear | checked |
| AP | `koushyar_2011_hw` | IM7 / 977-2 epoxy | interlaminar shear | checked |
| AQ | `zhu_2026` | Zhu et al. 2026, doi:10.1088/2053-1591/aec4a7 | interlaminar shear of five vacuum-bag laminates; each is a different mix of plies, and none is free of voids | held back |
| AR | `zhang_2026` | Zhang et al. 2026, doi:10.1002/pc.71877 | bending of four vacuum-bag laminates; one panel each, voids measured beside the coupons, ply count and fibre content not given | held back |
| AS | `liu_2006_ilss` | T700 / TDE85 epoxy | interlaminar shear | checked |
| AT | `liu_2004` | T700 / TDE85 epoxy | flexural modulus | checked |
| AU | `patlolla_2012` | Patlolla et al. 2012, SAMPE Fall Technical Conference | interlaminar tension of curved beams, a property the database has no key for; one void-poor and two porous panels of one layup, three porous ones of another, material not named | held back |

The strength and modulus datasets behind the validation error in the
[README](../README.md#validation) are A to X, AK to AP, AS and AT; AB to AI measure interlaminar toughness and are
reported apart. AP is the only one with a hot, wet test: 82 °C after 30 days at 71 °C and 85 % relative
humidity, on the panels that AO tested dry at room temperature.

Four files of the same import as B, E, H, O, V, W, Y, Z and AA were replaced or removed
before the letters were given: Jeong 1997 (now K, L and M), Liu 2006 (N), Olivier 1995 (Q and R) and
Almeida 1994 (removed: flexural strength and fatigue only).
