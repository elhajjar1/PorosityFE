# The validation datasets by letter

Every dataset has a fixed letter. It stays with the dataset whatever is added or
removed: a new dataset takes the next letter, and the letter of one that leaves the
database is not used again. After Z come AA, AB and so on. The list itself is
[`dataset_register.json`](dataset_register.json); `validate_porosity` prints the letters in its
detail report.

The last column says how the numbers of the file stand to the paper it cites:
**checked** (read from the paper itself: its tables, figures or text; each file's
`data_source` says which), **not checked**, or **does not match** (compared, and not the
paper's data; the file waits for the measured points).

| Letter | File | Fibre / matrix | Measures | Numbers against the paper |
|---|---|---|---|---|
| A | `aratama_2019` | UTS50 / #135 epoxy | transverse strength, transverse modulus | checked |
| B | `bowles_1992` | IM7 / 8551-7 epoxy | interlaminar shear | does not match |
| C | `cinquin_2007_qi` | Intermediate-modulus carbon / 180 C-cure epoxy | compression strength, compression modulus | checked |
| D | `cinquin_2007_shear` | Intermediate-modulus carbon / 180 C-cure epoxy | in-plane shear strength, shear modulus | checked |
| E | `elhajjar_2025` | T700GC-12K-31E / #2510 epoxy | compression strength, tensile strength | does not match |
| F | `gagauz_2017_8552` | IM7 / 8552 epoxy | interlaminar shear | checked |
| G | `gagauz_2017_m21` | IMA / M21 epoxy | interlaminar shear | checked |
| H | `ghiorse_1993` | AS4 / 3501-6 epoxy | interlaminar shear, flexural modulus | not checked |
| I | `goodwin_1997_5h` | AS4 fabric / Araldite F epoxy | interlaminar shear | checked |
| J | `goodwin_1997_plain` | AS4 fabric / Araldite F epoxy | interlaminar shear | checked |
| K | `jeong_1997_fabric` | Carbon / epoxy | interlaminar shear | checked |
| L | `jeong_1997_pmr15` | Carbon fabric / PMR-15 polyimide | interlaminar shear | checked |
| M | `jeong_1997_tape` | Carbon / epoxy | interlaminar shear | checked |
| N | `liu_2006` | T700 / TDE85 epoxy | flexural modulus, tensile modulus | checked |
| O | `liu_2018` | T300 / 924 epoxy | tensile strength, tensile modulus, transverse strength, transverse modulus | not checked |
| P | `nettles_2013` | T800 / 5320 epoxy | compression strength | checked |
| Q | `olivier_1995_r922` | Carbon / epoxy | tensile strength, transverse strength, interlaminar shear, flexural modulus | checked |
| R | `olivier_1995_t2h` | Carbon / epoxy | tensile strength, transverse strength, interlaminar shear, tensile modulus, transverse modulus, flexural modulus | checked |
| S | `olivier_2007_shear` | T700 / epoxy | in-plane shear strength | checked |
| T | `rojek_2019` | HTS 12k / 6376C epoxy | tensile strength, tensile modulus | checked |
| U | `saenz_castillo_2019` | AS4 / PEEK (thermoplastic) | in-plane shear strength, shear modulus | checked |
| V | `stamopoulos_2016` | HTA 24k / EHkF 420 epoxy | transverse strength, transverse modulus, in-plane shear strength, shear modulus, flexural modulus, interlaminar shear | not checked |
| W | `tang_1987` | T300 / 976 epoxy | tensile strength, flexural modulus, interlaminar shear | not checked |
| X | `uhl_1988` | Carbon / epoxy | compression strength | checked |
| Y | `wang_2022` | Carbon fiber / epoxy | tensile strength, tensile modulus | not checked |
| Z | `wen_2023` | T700 / epoxy | compression strength, tensile strength, in-plane shear strength, interlaminar shear | not checked |
| AA | `zhang_peek_2025` | Carbon fiber (PEEK-CF60) / PEEK (thermoplastic) | transverse strength, transverse modulus | does not match |
| AB | `agius_fox_2015` | not named in the abstract / out-of-autoclave prepreg resin (not named in the abstract) | mode II toughness | checked |
| AC | `asp_brandt_1997` | HTA / 6376C epoxy (Ciba-Geigy) | mode I toughness, mode II toughness | checked |
| AD | `carraro_2015_0deg` | STS40 F13 24K (Tenax-J) in a Saertex X-C-218 g/m2 +-45 non-crimp fabric / EC157 epoxy (Elantas), W152LR amine hardener | mode I toughness | checked |
| AE | `carraro_2015_45deg` | STS40 F13 24K (Tenax-J) in a Saertex X-C-218 g/m2 +-45 non-crimp fabric / EC157 epoxy (Elantas), W152LR amine hardener | mode I toughness | checked |
| AF | `hakim_2017` | T700 / EPON 828 epoxy (EPIKURE 3223) | mode I toughness | checked |
| AG | `olivier_2007` | T700GC / M21 (Hexcel) | mode I toughness | checked |
| AH | `russell_street_1982` | AS1 / 3501-6 epoxy (Hercules) | mode I toughness, mode II toughness | checked |
| AI | `vorobyev_2020` | Carbon Wrap Tape-230/500 (UD carbon tape) / EPOLAM 2040 epoxy, EPOLAM 2042 hardener | mode I toughness | checked |

A to AA are the strength and modulus datasets behind the validation error in the
[README](../README.md#validation); AB to AI measure interlaminar toughness and are reported apart.
