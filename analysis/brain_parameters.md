# Parameters of the brain-parenchyma artery/vein model

Code: `brain_parenchyma_core.py` (physics), `brain_parenchyma_sim.py` (figures). Cortical set = `scale_cortex()`, deep set = `scale_deep()`.

Status column: **M** = measured in the cited source; **S** = modelled/simulated in the source; **A** = assumed here (no verified source for the specific number); **D** = derived here from other rows.
Verification: **V-full** = number read from the paper's full text (PMC) in this session; **V-abs** = paper confirmed to exist (Crossref/PMC/PubMed) and number taken from abstract or search snippet only; **unverified** = number not confirmed in any source I could open.
Species matters: nearly all in-vivo vessel-level data below are **mouse** (heart rate ~7 Hz, vessels 10-60 um). Human data exist only at MRI scale (>= 0.3 mm voxels).

## 1. Vessels and geometry

| Parameter (code name) | Value used | Plausible range | Species | Source | Status / verification |
|---|---|---|---|---|---|
| Penetrating arteriole lumen diameter (`a` = 20 um radius) | 40 um | 10-300 um | mouse 11 um median (all penetrating arterioles); human perforators 80-300 um detected at 7 T (sub-voxel 10-300 um anatomical) | Blinder 2013 (mouse median 11 um, venules 9 um); Bouvy 2015 (human 10-300 um, measured vessels est. 80-300 um); Santisakultarm 2012 (mouse arterioles 10-60 um) | M. Blinder V-full, Bouvy V-full, Santisakultarm V-full. 40 um is an **A**: mid-range, not a measurement of human cortical penetrators. Human cortical value (Duvernoy 1981, Brain Res Bull 7:519, doi 10.1016/0361-9230(81)90007-1) -> paper exists, number **unverified** |
| Ascending venule lumen diameter (`rv` = 25 um radius) | 50 um | 9 um (mouse median) - ~100 um | mouse / human | Blinder 2013 (median 9 um) | arteriole/venule size ratio **A** |
| Arteriole-venule centre spacing (`d`) | 280 um | 100-670 um | mouse | Santisakultarm 2012: shortest capillary path penetrating arteriole -> ascending venule median 490 um (IQR 330-670 um), personal observation of P. Tsai; Blinder 2013: venules outnumber arterioles 3.0 +/- 0.1 : 1, ~100 um venule spacing (model-based, Fig 8) | V-full for the numbers; the 280 um Euclidean spacing is **A** (path length 490 um != straight-line distance). Primate ratio arterioles:venules ~1.6:1 (Hirsch 2012, citing Weber 2008, via review text) |
| PVS outer / arteriole area ratio (`gamma` = 0.7) | PVS area = 0.7 x lumen area (outer radius 26 um) | 0.14 (fixed tissue) - 1.4 (in vivo) | mouse pial | Mestre 2018: PVS area/artery area 1.4 +/- 0.1 in vivo, 0.14 +/- 0.04 after perfusion fixation; width ~40 um on 50-60 um arteries. Bedussi 2017: PVS ~20 um wide at leptomeningeal arteries | V-full. Pial values; penetrating PVS size is not measured in these papers -> **A** |
| Vessel length / cortical depth (`L`) | 2.5 mm (cortex); 20 mm (deep) | 1.5-4 mm human cortex | human | textbook cortical thickness; not looked up | **A / unverified** |
| Section depth (`z0`) | 1.25 mm | - | - | modelling choice | A |
| Block margin, grid (`margin`, `h`) | 140 um, 1 um | - | - | numerical | A |

## 2. Pressure and blood flow

| Parameter | Value used | Range | Species | Source | Status |
|---|---|---|---|---|---|
| Arteriole pressure at this level (`p_sys`, `p_dia`, `pulse_p`) | 59 / 38 mmHg, pulse 21 mmHg p-p | pulse ~10-30 | cat pial arterioles: pressure tracks systemic (Circ Res 1972, 99 pial arteries); no penetrating-level pulse pressure found | **unverified** - no source opened gave penetrating-arteriole pressure in mmHg. Treated as **A**. Schmid 2017 fits pial pressures to literature data but gives no numbers in text. Deep set (113/73) is also **A** |
| Venule transmural pulse | 0 | - | - | Santisakultarm 2012: heartbeat modulation of speed falls from arterioles to capillaries to venules (qualitative) | A |
| Mean RBC / blood speed arteriole (`v_art`) | 5 mm/s (cortex); 45 mm/s (deep) | 2-30 mm/s | mouse (cortex); human 7 T (deep) | Santisakultarm 2012: centreline RBC speed 13 -> 3 mm/s for 60 -> 10 um surface/penetrating arterioles; Schmid 2017: literature range 2.0-30 mm/s for penetrating arterioles, simulated means 2.4-5.3 mm/s; Bouvy 2015: mean 0.63 +/- 0.19 cm/s (centrum semiovale, 0.5-1.0 per subject), 4.6 +/- 0.64 cm/s (basal ganglia lenticulostriates), 7 T, partial-volume underestimate | M (V-full for all three) |
| Venule speed (`v_ven`) | 1.5 mm/s | 1-4 mm/s | mouse | Santisakultarm 2012: 1 -> 4 mm/s for 10 -> 60 um ascending venules | M, V-full |
| Pulsatility index arteriole (`pi_art`) | 0.35 (cortex), 0.40 (deep) | 0.24-0.62 | human 7 T | Bouvy 2015: PI 0.24-0.39 (centrum semiovale), 0.32-0.51 (BG; abstract says 0.51-0.62, conflicts with Table 1); PI over-estimated by partial volume | M, V-full; mouse cortical PI not extracted |
| Venule PI (`pi_ven`) | 0.10 | 0-0.2 | - | Santisakultarm 2012 qualitative (damped) | A |
| Blood viscosity, density (`mu_b`, `rho_b`) | 2.5 mPa s (3.5 for deep), 1050 kg/m3 | 1.6-4 mPa s | mouse capillaries 1.6 mPa s (Santisakultarm, from tube haematocrit 0.22); bulk blood ~3.5 | Santisakultarm 2012 for 1.6 | V-full (1.6); the rest **A** |
| Reynolds number (derived) | cortical arteriole mean 0.084, peak 0.105; venule peak 0.034; deep arteriole 5.4 | 0.01-0.5 (cortex) | - | rho U D / mu | D |
| Womersley number (derived) | 0.034 arteriole, 0.043 venule (1.1 Hz); deep 0.29; mouse (7 Hz, 40 um) ~0.09 | 0.02-0.15 | - | (D/2) sqrt(2 pi f rho/mu) | D |
| Heart rate (`f`) | 1.1 Hz | 0.8-1.7 human; mouse 7.1 Hz (Santisakultarm, 430 +/- 100 bpm, isoflurane) | human / mouse | Santisakultarm 2012 for mouse | human value A |

## 3. Wall pulsation

| Parameter | Value used | Range | Species | Source | Status |
|---|---|---|---|---|---|
| Arteriole diameter pulsation (`dil`) | 2 % of diameter p-p (0.20 um radial at a = 20 um) | 1-10 % | mouse pial | Bedussi 2017: relative diameter change 10 +/- 3 %, 6 +/- 2 %, 1 +/- 1 % in three vessels, two non-pulsatile (absolute um not reported). Mestre 2018: peak wall speed 21.2 +/- 3.7 um/s on 50-60 um MCA branches; % change shown only as a normalised waveform | M (V-full). The 2 % is a choice inside the range, **A**. No human or penetrating-arteriole measurement found |
| Waveform shape (`_raw`) | systolic peak at phase 0.16 + dicrotic hump | - | - | generic arterial shape | **A** (shape only; amplitude from the row above) |
| Deep-vessel pulsation | 2.5 % | - | - | - | A |

## 4. Tissue mechanics and tissue motion

| Parameter | Value used | Range | Species | Source | Status |
|---|---|---|---|---|---|
| Shear modulus (`G`) | 1 kPa (E ~ 3 kPa) | E 0.6 - ~8.5 kPa | bovine (indentation), human (MRE) | Budday 2015, J Mech Behav Biomed Mater 46:318, doi 10.1016/j.jmbbm.2015.02.024: bovine grey matter 1.39 +/- 0.29 kPa, white 1.90 +/- 0.59 kPa (quasi-static indentation, effective modulus). Human MRE ~50 Hz grey matter 2.8 kPa (shear modulus; in a pillow-driver study whose citation I could not pin down: **unverified**). Ingeberg 2023 (Hum Brain Mapp 44:6575, doi 10.1002/hbm.26524): intrinsic-MRE cortical GM 200 +/- 14 Pa but "relative" arbitrary scaling | Budday V-abs (numbers from search summary); stiffness at ~1 Hz is poorly known; it is frequency dependent. Displacement-driven results are independent of G (see model note) |
| Poisson ratio undrained / drained (`nu_u`, `nu_d`) | 0.499 / 0.35 | 0.45-0.5 / 0.2-0.4 | - | modelling | A |
| Pore-pressure diffusivity (derived) | c = k M / mu = 8.1e-11 m2/s; skin depth 4.8 um per beat | - | - | from k, G, nu_d | D |
| Cardiac brain-tissue motion, whole brain (NOT in this model) | bulk displacement 0.01-0.2 mm; peak velocity 1.5-2 mm/s | see below | human | Poncelet 1992 Radiology 185:645, doi 10.1148/radiology.185.3.1438740: peak velocities ~2 mm/s caudally in brainstem, 1.5 mm/s medially in thalami, excursions <= 0.5 mm, n = 14. Terem 2018 MRM 80:2549, doi 10.1002/mrm.27236 (amplified MRI, n = 2, 3 T): no absolute displacement given; cites Zhong 2009 (Med Phys 36:3413, doi 10.1118/1.3157109) smallest detected motion 0.04 mm in occipital lobe, Soellinger 2009 (MRM 61:153, doi 10.1002/mrm.21802) displacements ~0.01 mm, Enzmann and Pelc ~0.20 mm brainstem. A secondary snippet quotes max brain displacement 187 / 100 um (Pahlavian / Adams) | Poncelet V-abs; Terem V-full (for what it says it cites); the cited Zhong/Soellinger/Enzmann values are second-hand: **unverified** at source; Pahlavian 187 um **unverified** |
| Cardiac volumetric strain of tissue | grey matter 7.2 +/- 0.6 x 1e-4 (7 T), 8.3 +/- 2.4 x 1e-4 (3 T); white matter 2.3 and 2.1 x 1e-4; whole brain 4.5-5.1 x 1e-4; brain volume change 0.47-0.53 mL | - | human, n = 5-6 | Adams 2019 NMR Biomed 32:e4050, doi 10.1002/nbm.4050 (cine DENSE) | M, V-full. Peak at ~32 % of the cycle |
| Local brain motion, two-photon | up to ~1.5 um displacement of dendritic spines, 40-100 um deep; breathing shift 0.7 um | - | mouse S1 | Paukert and Bergles 2012 J Physiol 590:2955, doi 10.1113/jphysiol.2012.228114 | M, V-full |

## 5. Fluid transport in tissue and perivascular spaces

| Parameter | Value used | Range | Species | Source | Status |
|---|---|---|---|---|---|
| Hydraulic permeability (`k`) | 1.5e-17 m2 | 1e-17 - 4e-15 m2 | rat hippocampal neuropil (EM reconstruction) | Holter 2017 PNAS 114:9894, doi 10.1073/pnas.1706942114: 10.7-14.7 nm2 (1.1-1.5e-17 m2), up to 33-70 nm2 for subvolumes with larger extracellular fraction; earlier literature values 720-4000 nm2 (0.7-4e-15 m2) from infusion experiments (Basser 1992, Microvasc Res 44:143, doi 10.1016/0026-2862(92)90077-3 is one of the infusion-based sources) | S (simulation), V-full. Two orders of magnitude disagreement; the sim uses the low value |
| Extracellular volume fraction | ~20 % (not a model input) | 8-32 % | rat | Holter 2017 | V-full |
| Interstitial fluid viscosity (`mu_f`) | 0.8 mPa s | - | - | water at 37 C (Holter uses 0.8) | V-full |
| Steady arteriole -> venule interstitial gradient (`grad_static`) | 0.1 mmHg/mm | < 0.01 - 1 | - | Holter 2017: reported brain pressure gradients typically < 0.01 mmHg/mm; 1 mmHg/mm used as upper bound -> interstitial speeds < 10 nm/s (8.95-12.2 nm/s) | V-full; 0.1 is **A** |
| ICP pulse amplitude (`icp_pulse`) | 1 mmHg p-p | ~1 (normal), rising to > 4-5 at high ICP | human | Wagshul 2011 Fluids Barriers CNS 8:5, doi 10.1186/2045-8118-8-5, Fig 2 caption: typical ~1 mmHg | V-full |
| PVS CSF flow speed, pial | mean 18.7 um/s (95 % CI 9.4-28); Re ~ 0.001; Pe ~ 1000; net flow in direction of blood flow, pulsatile (cardiac modulation 99 %); mean flow falls ~40 % with acute hypertension | - | mouse, ketamine/xylazine, pial | Mestre 2018 Nat Commun 9:4878, doi 10.1038/s41467-018-07318-3 | M, V-full |
| PVS microsphere velocity | 17 +/- 2 um/s mean | - | mouse pial | Bedussi 2017 JCBFM, doi 10.1177/0271678X17737984 | M, V-full |
| Interstitial solute transport | diffusion-dominated; no convective transport detected in parenchyma | - | mouse / rat | Smith 2017 eLife 6:e27679, doi 10.7554/eLife.27679; Jin 2016 J Gen Physiol 148:489, doi 10.1085/jgp.201611684 (several mmHg para-arterial to paravenous difference needed for significant advection); Holter 2017 | V-abs |
| Glymphatic hypothesis | periarterial influx and efflux real; no evidence for perivenous principal outflow | - | rodent | Iliff 2012 Sci Transl Med, doi 10.1126/scitranslmed.3003748 (original); Hladky and Barrand 2022 Fluids Barriers CNS 19:9, doi 10.1186/s12987-021-00282-z (critical review) | Iliff: existence confirmed, numbers not read; Hladky V-abs |

## 6. Where sources disagree

- **Perivascular / glymphatic flow.** Mestre 2018 and Bedussi 2017 measure 17-19 um/s pulsatile, net-forward flow in pial PVS of anaesthetised mice, driven by wall motion, but that is on the surface; Mestre saw no microsphere transport along penetrating-arteriole PVS. PVS width is ~10x smaller after fixation, so histology understates it. Smith 2017, Jin 2016 and Holter 2017 find parenchymal transport diffusive and permeability too low for bulk flow. Hladky and Barrand: no sweep toward perivenous spaces. Iliff 2012 (convective influx through parenchyma) is the opposing view. This model sides with **no net parenchymal convection**: the PVS response is linear and has zero mean, interstitial Darcy flow is nm/s.
- **Permeability**: 1e-17 m2 (Holter, simulation) vs 0.7-4e-15 m2 (infusion experiments), a factor of 100 or more.
- **Stiffness**: grey vs white matter ordering reverses between indentation, large-strain tests and MRE; values 0.2-5 kPa depending on method, frequency and scaling.
- **Pulsatility index** in 7 T perforators: abstract 0.51-0.62 vs table 0.32-0.51 for basal ganglia (Bouvy).
- **Rodent vs human**: wall pulsation, PVS flow, vessel diameters and arteriole-venule counts are mouse; tissue strain and bulk motion are human. Mouse heart rate is 6x faster, anaesthetics change pulsation.

## 7. Bioreactor values (provisional, supplied)

lumen 1.8 mm, spacing 6.5 mm, pulse 9.26 mmHg p-p at inlet falling to 1.9-1.3, peak velocity 10.7 cm/s, Re mean 42 / peak 202, Womersley ~2.9, lumen dilation 1.3-5 % (uncertain), gel motion 0.10-0.15 mm/s peak, E ~3 kPa (1-10), k ~1e-16 m2, Darcy <= ~60 nm/s, 1.68 Hz. Entries derived here for the comparison chart (flagged **D**): gel displacement ~7-20 um (= v_peak / (2 pi f)), bioreactor wall strain ~ dilation (1.3-5 %), lower-bound pulse 1.3 mmHg.

## 8. Citation verification summary

Verified to exist by Crossref (title/authors/year/journal/DOI matched): Terem 2018, Adams 2019, Mestre 2018, Paukert 2012, Wagshul 2011, Blinder 2013, Santisakultarm 2012, Bouvy 2015, Bedussi 2017, Budday 2015, Holter 2017, Smith 2017, Schmid 2017, Poncelet 1992, Hirsch 2012, Iliff 2012, Jin 2016, Hladky 2022, Basser 1992, Zhong 2009, Soellinger 2009 (published online 2008, issue 2009), Duvernoy 1981. Ingeberg 2023 verified from its PMC page only.
Numbers read from full text: Terem (what it cites), Adams, Mestre, Paukert, Wagshul, Santisakultarm, Bouvy, Bedussi, Holter, Blinder, Schmid (partial: text only through ~100k chars). Numbers from abstract/snippet only: Budday, Poncelet, Soellinger, Zhong, Smith, Jin, Hladky.
**Unverified values**: penetrating-arteriole pressure and pulse pressure; human cortical penetrating vessel diameters and density; cortical depth; MRE 2.8 kPa citation; Enzmann and Pelc 1992 and the Pahlavian 187 um figure; steady interstitial gradient (0.1 mmHg/mm); venule PI; PVS size around penetrating arterioles.
