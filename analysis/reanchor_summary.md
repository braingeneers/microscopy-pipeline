# Re-anchoring summary: input sensor excluded, organoids at z = 10.8 mm

Labels: **[V]** video-constrained, **[S]** sensor-estimated (midpoint, output), **[C]** computed, **[A]** assumed, **[F]** fitted.
Code: `analysis/gel_cavity_reanchor.py` (fit / export / figure), `gel_cavity_core.py` (anchor mode), `video_pressure_inversion.py` (depth/projection options).
Core mode: `GEL_ANCHOR=reanchor` (default) or `GEL_ANCHOR=sensors3` (old 3-sensor model, input waveform, top p = 0). `GEL_PTOP` sets the media head (default 0.26 mmHg).
Old figures: `scratchpad/old_anchor_3sensor/`.

## 0. Inputs that changed during the task (user)
- Organoids are about 1.5 mm below the gel surface: z = 12.33 - 1.5 = **10.8 mm** (+-0.5 mm), above the rib lattice (top z = 9), not at lumen height (5.5 mm). The gel-top level itself is uncertain (12.3-14.6 mm depending on what "70 % fill" is referenced to); depth is taken relative to the surface, and a higher surface is not modelled.
- Lateral position: "roughly centred", i.e. midway between the lumens, with **+-0.25 mm** used for video-derived uncertainty (+-0.5 mm shown as a bound). Depth stays an unconfirmed assumption (z = 5.5 mm earlier, now 10.8 mm +-0.5 mm).
- The video registers only motion projected in the image plane. Base case: strictly top-down (x, y only). Bounds: full 3D magnitude, and 20 / 40 degree tilts about x or y.

## 1. Video -> pressure inversion at the corrected depth (final_video_pressure.png, video_pressure_notes.md)
Method as before (tied/untied linear profile, 400 Monte Carlo scenarios, 281 accepted at chi2 <= 12). Values are mmHg per kPa of gel modulus (p-p).

| quantity | z = 5.5 mm, 3D (earlier) | z = 10.8 mm, top-down in-plane (now) |
|---|---|---|
| port-end arterial - venous differential D1, median (68 %) | 0.80 (0.44-1.48) | **1.19 (0.61-1.92)** |
| arterial port end a1 | - | 1.29 (0.63-2.19) |
| U-bend end (common mode) a0 | - | **0.14 (0.03-0.54)** |
| venous port end v1 | - | 0.00 (0.00-0.27) |
| central case, tied fit | D1 1.3 | D1 1.64, chi2 2.4 |

Implied pressures at E = 3 kPa: D1 = 3.6 (1.8-5.8) mmHg, U-bend end 0.4 (0.1-1.6) mmHg, venous port end ~0.

E required for the video to equal each sensor quantity (median, 68 %):
- input - output (9.76 mmHg): **8.2 kPa (5.1-15.9)**; input p-p (10.4): 8.1 (4.7-16.6)
- midpoint p-p 2.14 = U-bend end: 15 kPa (3.9-62); midpoint - output (1.41): undetermined (>= 4 kPa at 68 %, upper end open)
- output p-p 0.74 = venous port end: >= 2.7 kPa (upper end open)

Which factors matter: the view geometry explains 64 % of the variance of log D1, the waveform factor kappa 27 %, depth 7 %, lateral offset 3 % (+-0.25 mm changes the port speed by < 4 %; the x-component is ~0 midway, so the in-plane signal is mostly the y-component). Port-organoid speed in different views for the same pressures: top-down 0.125, tilt 20 deg about x 0.107, about y 0.196, 40 deg 0.227 / 0.302, full 3D 0.414 mm/s, i.e. the E that would match the video is 2.6 / 4.7 / 5.4 / 7.2 / **10 kPa** depending on the unknown view. Vertical heave (free surface) dominates this close to the surface, so a top-down view sees only a fraction of the motion.

**Does the earlier conclusion survive?** Earlier: "video agrees with the midpoint/output pair and overstates nothing, the input amplitude is about 4 x too large". Now it **weakens, it does not reverse**:
- At E = 3 kPa the video differential (3.6 mmHg) is still below the input - output sensor difference (9.8) by about 2.7 x (68 %: 1.7-5.4 x), but the input is consistent with the video if E >= 5 kPa (8 kPa median), which is within the range of the view ambiguity.
- The video no longer supports the midpoint/output pair on its own: it implies a small U-bend and venous pressure (0.4 and ~0 mmHg at 3 kPa) against sensors of 2.1 and 0.74, so those need E >= 4 kPa at the video's own numbers, or the video is under-registering motion (view geometry). The video cannot discriminate between "input right, E ~ 8 kPa" and "midpoint/output right, E ~ 3 kPa".
- What the video does support is the **differential**: arterial port end minus the U-bend/venous end is a few mmHg at E ~ 3 kPa (i.e. a pulse at the gel inlet of a few mmHg, not 10).

## 2. Coupled fit without the input sensor (final_reanchor_scenarios.png)
Fitted to the video (peak speed 0.125 mm/s at the port organoid + profile, top-down, z = 10.8 mm), midpoint and output p-p; **input weight exactly 0**. Model: 1D Womersley flow + gel-lumen compliance (3D FE, level h0.3, the finest finished) + soft silicone outlet tube (ID 4 mm, wall 1 mm, E 1.5 MPa **[A]**, length **[F]** since it is unmeasured) + inlet-side tubing compliance C_in **[F]**; pump flow shape = measured midpoint beat **[A]**, peak = 5 x mean.

Mean flow 0.06 mL/s (default). p-p in mmHg. Sensors: midpoint 2.14, output 0.74.

| scenario | cost | E (kPa) | C_in (uL/mmHg) | tube L (m) | Da / Dv (mm) | inlet port | gel inlet | midpoint | output | video port speed (mm/s) | profile o1:o2:o3:o4 (video 1:1.17:0.54:0.40) | mean arterial dilation p-p | midpoint waveform rms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a baseline, E free | 0.54 | 1.84 | 13.2 | 0.10 | 1.8 / 1.8 | 3.59 | 3.27 | 2.05 | 0.71 | 0.124 | 1:0.91:0.70:0.63 | 12.5 % | 0.17 mmHg |
| **b E = 3 kPa (used for the figures)** | 0.62 | 3.0 (fixed) | 3.5 | 0.07 | 1.8 / 1.8 | **3.40** | **3.14** | 2.10 | 0.69 | 0.125 | 1:0.92:0.72:0.65 | 7.7 % | 0.52 mmHg |
| c diameters free | 0.077 | 2.61 | 7.5 | 0.26 | 0.95 / 1.17 | 5.01 | 4.90 | 2.15 | 0.74 | 0.125 | 1:0.87:0.57:0.40 | 11 % | 0.10 mmHg |

Mean flow 0.03 / 0.12 mL/s (refitted; pulse flow scales with the mean):

| | gel inlet p-p | midpoint | output | video speed | cost | E |
|---|---|---|---|---|---|---|
| a 0.03 / 0.12 | 2.02 / 3.81 | 1.45 / 2.30 | 0.68 / 0.68 | 0.108 / 0.124 | 1.26 / 0.50 | 1.09 / 1.91 |
| b 0.03 / 0.06 / 0.12 | 2.06 / 3.14 / 4.98 | 1.51 / 2.10 / 2.87 | 0.82 / 0.69 / 0.66 | 0.090 / 0.125 / 0.141 | 1.48 / 0.62 / 0.74 | 3 |
| c 0.03 / 0.12 | 4.26 / 4.30 | 2.14 / 2.14 | 0.74 / 0.74 | 0.125 / 0.125 | 0.074 / 0.075 | 2.64 / 2.74 |

**Which scenario is the reference, and why.** Scenario **b (E = 3 kPa, lumens 1.8 mm; sensor-anchored on midpoint + output, video as a consistency check)**.
- Scenario a is formally the baseline and is not clearly worse than b (cost 0.54 vs 0.62; a is slightly better, especially in the midpoint waveform shape). But E in a is poorly determined: the cost is flat between 1.8 and 3 kPa, and the video-implied E ranges from 2.6 to 10 kPa with the unknown view. Under the instruction for an ill-determined video constraint I used the sensor-anchored E = 3 kPa scenario for the figures.
- It is a consistent choice: b reproduces the video port speed (0.125 mm/s top-down) without being asked to, both sensors within 0.05 mmHg, and gives a gel-inlet pulse within 4 % of a. **Between a and b the pressures are the same to ~5 %; all displacement, strain and dilation numbers scale as 1/E, so a is 1.6 x larger than b** (E 1.84 vs 3).
- Scenario c fits everything best (cost 0.077, E 2.6 kPa) but needs both gel lumens at 0.95-1.17 mm (area about a third of the molded 1.8 mm) and gives a 4.9 mmHg gel inlet pulse. This is the geometry-dependent alternative; it is not excluded (no measurement of the lumen bore after molding is available) but I judge it less plausible.
- The degeneracy is visible: gel-inlet pulse 3.1-3.3 (a, b) vs 4.9 (c); the fit cannot tell E from lumen diameter.

Exported solution (`reanchor_solution.npz`): oscillatory part from b, aligned to the sensor timeline (one common shift of 18 samples = 43 ms); static levels below.

## 3. Static pressures and boundary (task 3) [S]/[C]/[A]
- Venous side: midpoint mean 1.28 and output mean 1.08 mmHg **[S]**, interpolated with the viscous (Poiseuille) drop profile.
- Arterial side: midpoint mean + computed viscous drop (0.05 mmHg at the gel inlet, 0.06 at the port; 1.34 mmHg at the inlet port) **[C], not measured**; stated on the figures.
- Gel top boundary: media head +0.26 mmHg (range 0.15-0.37 [A]), same gauge as the sensors (zero = the sensors' zero reading). The old model used p = 0 and "above outlet diastolic".
- Consequence: gauge pressure at the arterial inlet falls to **-0.6 mmHg** in diastole (peak 2.8) because the 3.4 mmHg pulse is applied about a fixed mean of 1.3 mmHg and the waveform is skewed (mean at 40 % of the p-p range).

## 4. Before / after (E = 3 kPa for both; old = 3-sensor anchor with input 10.4 mmHg)

| quantity | before (3-sensor) | after (reference b) |
|---|---|---|
| pulse at the inlet port, p-p | 10.40 (input sensor) | 3.40 |
| pulse at the gel inlet | 10.40 | 3.14 |
| arterial gel lumen, in -> out | 10.40 -> 2.17 | 3.14 -> 2.46 |
| U-bend tube | 2.14 | 2.15 -> 2.06 |
| venous gel lumen, in -> out | 2.13 -> 0.74 | 1.90 -> 0.89 |
| output (sensor 0.74) | 0.74 | 0.69 (fit) |
| peak velocity, arterial gel lumen (cm/s) / Re | 10.7 / 202 | 13.4 / 250 |
| peak velocity, venous gel lumen | 4.2 / 76 | 15.8 / 288 |
| inlet barb | 13.0 / 223 | 12.4 / 217 |
| U-bend tube | 1.35 / 43 | 4.55 / 146 |
| venous tube | 1.24 / 35 | 8.0 / 205 |
| mean Re (gel lumens) | 42 | 42 |
| arterial lumen dilation p-p, mean / max | 24 % / 41 % | **8.5 % / 11.7 %** (venous 3.9 % / 6.4 %) |
| gel motion at organoids z = 10.8 mm, port, top-down in-plane (mm/s) | 0.42 (needs E ~ 10 kPa to match video) | **0.125** (matches video) |
| same, o2 / o3 / o4 | 0.44 / 0.29 / 0.16 | 0.125 / 0.100 / 0.069 |
| same, full 3D magnitude, port | 1.19 | 0.41 |
| in-plane p-p displacement at organoids (um) | 43 / 45 / 29 / 16 | 10.1 / 9.3 / 7.2 / 6.6 |
| max gel displacement (um) | 625 | 54 at peak (83 over the cycle) |
| free-surface heave, max (um) / volume (uL) | 180 / 29 | 16.9 / 4.0 |
| peak von Mises strain (p99) | 0.37 (0.17) | **0.032 (0.016)**: small-strain model is valid now |
| volume stored per pulse (uL) | 31 | 14 |
| seepage speed in gel, median / p99 / max (mm/s) | 2.5e-6 / 3.1e-5 / 7.1e-5 | 1.0e-6 / 4.4e-6 / 1.0e-5 |
| wall flux at peak systole, arterial (nL/s) | 3.5 out | 0.58 out (venous 0.37 out) |

Note: the old flow comparison uses the same z = 10.8 mm; the old model's organoid speed was 0.42 mm/s at 3 kPa, so the old anchor needed E ~ 10 kPa to match the video.

**Seepage direction with the media-head boundary (+0.26 mmHg).** The lumen pressure is above the head almost everywhere, so seepage runs out of both lumens toward the free surface and between the lumens. **Media is not drawn into the venous lumen** (net venous wall flux +0.10 to +0.47 nL/s over the cycle, always outward; its lowest local pressure, at the U-bend end in diastole, is only 0.07 mmHg below the head, which would be a local inflow of no consequence). The arterial inlet end troughs 0.69 mmHg below the head in diastole, with net arterial wall flux -0.25 to +0.82 nL/s: a small diastolic **inflow of media into the arterial lumen at its inlet end** is possible. Both statements depend directly on the +-0.3 mmHg offsets of the sensors and the head height (see section 6). Seepage is 1e-8 to 1e-5 mm/s, 4-6 decades below the imaged 0.1 mm/s gel motion.

## 5. Anything that looks wrong or unstable
1. The video constraint at z = 10.8 mm is ill-determined for E and the pressure split: it depends on the view geometry (E 2.6 to 10 kPa for tilt/3D views; variance share 64 %). I did not force a conclusion (section 1).
2. Scenario b's midpoint waveform shape is off (rms 0.52 mmHg against p-p 2.14; the model peak is later than the sensor peak), amplitudes are matched. This is the known feature that the sensors show the output leading the midpoint, which no passive model reproduces. Scenario a is much better here (0.17).
3. The fitted outlet-tube length is short (0.05-0.10 m) in a and b and long (0.3 to 3 m, essentially unconstrained) in c. Pending tubing lengths will tell. Fits at 0.03 and 0.12 mL/s are poorer for b (cost 1.5 / 0.74, midpoint off by -0.63 / +0.72 mmHg): the sensors favour about 0.06 mL/s *if* E = 3 kPa and the lumens are 1.8 mm (not for a or c).
4. Arterial lumen dilation of 8-13 % p-p in a-c vs about 1.3 % imaged (focal plane/depth unknown): a persistent factor-of-6 conflict.
5. Gauge pressure -0.6 mmHg at the inlet in diastole and **flow reversal in both gel lumens** (about -11 cm/s) follow from mean + 5 x peak flow with the measured beat shape. This is an assumed waveform, not measured; the old anchor damped it downstream, the new one does not (venous gel lumen peak speed 15.8 cm/s vs 4.2).
6. Scenario c needs gel lumens of 0.95-1.17 mm instead of the molded 1.8 mm.
7. Midpoint/output p-p are matched exactly only for the flow they were fitted at; mean flow is itself a pending measurement.

## 6. What each pending measurement will change
| pending | effect |
|---|---|
| **mean flow rate** (assumed 0.06 mL/s, peak 5 x mean) | Pulse amplitude along the path scales about linearly: gel inlet 2.1 / 3.1 / 5.0 mmHg for 0.03 / 0.06 / 0.12 mL/s (b); velocity and Re scale with the flow; dilation, strain, deformation and the seepage scale with the pulse; with E free (a) the sensors absorb it (E 1.1-1.9 kPa) |
| **zero-flow sensor offsets** | Shift the mean levels (1.28 / 1.08 mmHg) one-to-one: the venous and arterial gauge levels, the pressure relative to the media head (so the sign of seepage near the venous U-bend end and the arterial inlet end) and the local inflow/outflow conclusion. The 0.20 mmHg midpoint - output mean difference is at that scale. Pulse amplitudes and the gel motion do not change |
| **tubing lengths** | Fix the outlet tube length (now 0.05-0.1 m fitted, unconstrained in c) and the inlet-side compliance C_in (1-25 uL/mmHg, about 0.1-3 m of tubing) instead of fitting them: this decides the split between a, b and c, the gel-inlet pulse (3.1-3.3 vs 4.9) and the waveform shape |
| **focal depth** | Fixes the organoid depth z (depth +-0.5 mm changes the video-implied E by only -3 to +13 %), and the view geometry matters much more (2.6-10 kPa); it also fixes where the imaged dilation (1.3 %) was measured, which now conflicts with the 8-13 % computed |
| **gel stiffness** | Displacement, strain, dilation and the heave scale as 1/E at fixed lumen pressures (a vs b: x1.6); the pressure itself moves by about 5 % (3.27 vs 3.14 mmHg at the gel inlet); a direct E measurement would remove the a/b/c ambiguity (c needs E and a smaller lumen) |

## 7. Figures written (scratchpad)
final_pressure.png, final_flow.png, final_reynolds.png, final_timeseries.png, final_pressure_cycle.gif, final_flow_cycle.gif, final_reynolds_cycle.gif, final_pressure_gelscale.png, final_flow_gelscale.png (no contour lines), final_deformation.png, final_deformation_timeseries.png, final_deformation_cycle.gif, final_sensor_data.png (input greyed, "not used as anchor"), final_coupled_outlet.png (key-results box no longer clipped), final_video_pressure.png, final_reanchor_scenarios.png. Colour scales: pressure 0-3 mmHg (cycle max 2.8), Re 0-300, deformation 0-90 um, heave 0-30 um, strain 0-0.05, all fixed across time.
