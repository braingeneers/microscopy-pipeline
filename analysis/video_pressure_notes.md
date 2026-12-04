# Video-implied pulsatile pressure in the gel bioreactor

Code: `analysis/video_pressure_inversion.py` (`run`, `lid`). Figure: `final_video_pressure.png`. Numbers: `video_pressure_results.json`.
Labels: **[V]** video-constrained, **[S]** sensor-estimated, **[A]** assumed, **[C]** computed (elastic basis).
Elastic basis: finest finished level is **uniform h = 0.3 mm** (nu 0.499, 12 load cases). h0.4 was also used as an alternative. h0.2 and the graded levels are not finished. The rigid-top bound was solved by me at h0.4.

## 0. UPDATE: organoid depth corrected (user), conclusions below revised
The organoids sit about 1.5 mm below the gel surface: **z = 12.33 - 1.5 = 10.8 mm (+-0.5 mm)**, above the rib lattice (top z = 9), not at lumen height 5.5 mm. The gel-top level itself is uncertain (12.3-14.6 mm depending on what "70 % fill" refers to; depth is taken relative to the surface). Lateral position: midway between the lumens, **+-0.25 mm** (+-0.5 mm shown as a bound). Sections 1-6 below were written for z = 5.5 mm and are superseded by this section where they differ. Code: `video_pressure_inversion.py` (env `ORG_DEPTH=lumen` restores the old depth; new observable modes `inplane` (default, strictly top-down), `norm3`, `tilt<deg><x|y>`).

Observable: the video registers only the image-plane projection. Base case top-down in-plane (x, y); bounds: full 3D magnitude, 20 and 40 degree tilts. Near the free surface most of the motion is vertical heave, so the view matters (variance share of log D1: view geometry 64 %, kappa 27 %, depth 7 %, lateral 3 %).

Results (mmHg per kPa, p-p, median (68 %), 400 MC scenarios, 281 accepted): port-end differential D1 **1.19 (0.61-1.92)** (z = 5.5: 0.80); arterial port end 1.29 (0.63-2.19); U-bend end (common mode) 0.14 (0.03-0.54); venous port end 0.00 (0-0.27). At E = 3 kPa: D1 = 3.6 (1.8-5.8) mmHg. Central case (pooled, 0.125 mm/s, kappa 0.135 s, top-down): D1 1.64, chi2 2.4. By view (D1 central): top-down 1.64, 3D 0.48, tilt 20 deg about x / y 4.0 / 1.0, 40 deg 1.4 / 0.75. Lateral +-0.25 mm changes D1 by < 3 %, depth +-0.5 mm by -11 / +5 %.

E required (median, 68 %): input - output (9.76 mmHg) **8.2 kPa (5.1-15.9)**; input p-p (10.4) 8.1 (4.7-16.6); midpoint p-p 2.14 = U-bend end 15 kPa (3.9-62); midpoint - output (1.41) >= 4 kPa, upper end open; output 0.74 = venous port end >= 2.7 kPa, upper end open.

**Earlier conclusion (video agrees with midpoint/output, input overstated about 4 x): weakens, does not reverse.** At E = 3 kPa the video differential is about 2.7 x below input - output (68 %: 1.7-5.4 x), and the input is consistent with the video if E >= 5 kPa. The video no longer supports the midpoint/output pair by itself (U-bend and venous pressures implied 0.4 and ~0 mmHg at 3 kPa, against 2.1 and 0.74). What it supports is the differential, a few mmHg at E ~ 3 kPa. The video does not discriminate "input right, E ~ 8 kPa" from "midpoint/output right, E ~ 3 kPa". The coupled fit (reanchor_summary.md) reproduces the video port speed (0.125 mm/s top-down) with E = 3 kPa, midpoint and output sensors, and a 3.1 mmHg pulse at the gel inlet.

## 1. What the video actually provides (less than the task assumed)
- **[V]** The only absolute number is the peak gel speed at the port organoid, 0.10-0.15 mm/s (`gel_cavity_core.V_TISSUE_IMG`). Its derivation (pixel calibration, direction, band-limiting) is not reproducible from the repo.
- **[V]** The relative profile across the 4 organoids comes from the pickles in `scratchpad/dp/rep{1,2,3}_dp.pkl`:

| set | o1 | o2 | o3 | o4 | note |
|---|---|---|---|---|---|
| pooled | 1 | 1.17 | 0.54 | 0.40 | SNR-weighted |
| rep2 | 1 | 1.48 | 0.45 | 0.24 | clean, SNR 2.7-9.6 |
| rep1 | 1 | 0.76 | 0.92 | 2.46 | SNR about 3, non-monotone |
| rep3 | 1 | 1.61 | 1.44 | 1.76 | SNR about 2.5, non-monotone |

  Rep1 and rep3 amplitudes are the peak-to-peak (p-p) of a noisy mean waveform, so they are biased up by noise. Fitting them gives a chi2 of 21 (rep1) and 2.6 (rep3) but meaningless profiles. They are shown in the tornado but not used in the Monte Carlo (MC).
- The stored per-organoid waveforms are **above-ROI minus below-ROI differential displacements** along a PCA-selected 1D direction. They are in uncalibrated resized pixels (rep2 o1 is 0.26 px p-p, at about 0.24 mm per resized px, which would be about 60 um and does not match 0.125 mm/s). The sign is only aligned to the vessel ROI.
- **There are no direction components.** Only |u| is usable. So "away from art vs away from ven" cannot be used, and a mirror-image solution (ven > art) cannot be excluded by the data. I excluded it by the ordering prior **[A]** p_art,port >= p_ubend >= p_ven,port >= 0.
- **Depth and focal plane are not recorded.** I took z = 5.5 mm (lumen axis height) and x midway between the lumens (0.25 mm), as in earlier work. Camera and pixel scale are uncalibrated (oblique, hand-held).
- **Replicates.** There are 3 reps, with unequal SNR and different f0 (1.72-1.81 Hz). The absolute scale is a single number with a 0.10-0.15 range.

## 2. Method
- Gel displacement is linear in the lumen pressures and scales as 1/E. Per unit p/E (mmHg per kPa) the model gives |u| at the organoids (3D norm, with the in-plane x,y norm as an alternative). The basis was checked against the stored h0.4 metrics and reproduces them exactly.
- Profile along each lumen: p(f) = p_ubend + (p_port - p_ubend) g(f), with f = 0 at the gel U-bend end and f = 1 at the inlet end. g is linear in the central case, with convex and concave exponential alternatives.
  - **Tied model (3 par):** art and ven are equal at the gel U-bend end. **[A]** The tie neglects inertance in the stubs and U-bend, which could give 0.5 mmHg or so.
  - **Untied model (4 par):** free ends, used to see what is not determined.
- Data vector: d(o1) = v_pk x kappa, times the profile. Fit by relative least squares (15% per organoid), non-negative increments for the ordering, and a cap of 12 mmHg/kPa **[A]** on any lumen p/E (the common mode is otherwise unbounded).
- **Amplitude convention.** Everything is p-p (max - min over the beat), not amplitude. The displacement waveform is assumed to follow the pressure waveform in phase and quasi-statically. Art and ven pulses are assumed in phase (the sensors show about 16 degrees of lead, which is ignored).
- **Speed to displacement.** kappa = p-p / max|d/dt|, with the waveform truncated to 4 harmonics like the video analysis.
  - Sinusoid: 0.181 s.
  - Sensor waveforms: 0.106 (input), 0.142 (mid), 0.129 (out). I use the mean of mid and out, 0.135 s, as central.
  - Video rep2 (o1, o2; noisy, 4 harmonics): 0.088 s.
  - Pressure waveforms are sharper than a sinusoid, so the sinusoid assumption overstates p-p displacement and pressure by about 1.3x relative to the sensor waveform. The video-only kappa is not reliable because the stored waveforms are noise-dominated.
- Uncertainty is from an MC of 600 scenarios drawn from:
  - profile: pooled or rep2;
  - speed: 0.10-0.15 mm/s;
  - kappa: four choices;
  - depth: z within +/-1 mm;
  - lateral: x within +/-0.5 mm;
  - grid: h0.3 or h0.4;
  - g: linear, convex or concave;
  - observable: 3D or in-plane.
  - Scenarios that cannot reproduce the organoid profile (tied chi2 > 12) are rejected: 281/600 accepted. This acceptance threshold is a judgement. The D1 median is 0.94, 0.80 and 0.75 mmHg/kPa for thresholds 6, 12 and 25.

## 3. Results
Central case (pooled, 0.125 mm/s, kappa 0.135 s, z = 5.5, h0.3, linear, 3D): fitted |u| = 16, 16, 11, 6 um vs data 17, 20, 9, 7 um; chi2 = 4.2.

**Port-end (inlet-end) arterial - venous p-p, D1:**
- Central case: 1.3 mmHg/kPa.
- MC median 0.80, 68% interval 0.44-1.48, 90% interval 0.27-2.3 mmHg/kPa.

| E (kPa) | D1 median | 68% | 90% |
|---|---|---|---|
| 1 | 0.8 | 0.4-1.5 | 0.3-2.3 |
| 1.5 | 1.2 | 0.7-2.2 | 0.4-3.5 |
| 3 | 2.4 | 1.3-4.4 | 0.8-6.9 |
| 5 | 4.0 | 2.2-7.4 | 1.4-11.5 |
| 10 | 8.0 | 4.4-14.8 | 2.7-23 |

The central case gives 2.0 mmHg at E = 1.5 and 4.0 mmHg at E = 3.

**Mid-gel D(0.5):** 0.36 mmHg/kPa (68%: 0.16-0.74), i.e. 0.5 mmHg at 1.5 kPa and 1.1 at 3 kPa. This depends on the assumed profile shape, and the shape is only weakly constrained.

**What is determined (linearised information, 15% per organoid):**
- **Well determined:** the port-end differential D1 = pa - pv, formal sd 0.13 mmHg/kPa (10%). Systematics (depth, lateral position) dominate over this.
- **Not determined:**
  - Common mode: the organoids sit midway between the lumens, so the two lumens' x-pushes cancel (|u| per mmHg on both lumens is only 1.7-2.7 um at E = 3 kPa). The h0.4 to h0.3 change moves that cancellation by up to 33% (o2: 2.7 to 1.8 um/mmHg).
  - Common-mode sd 1.4 mmHg/kPa, and the split of D1 into (pa - pu) and (pu - pv) has sd 1.7 mmHg/kPa. So **inlet-end vs U-bend-end partition is not determined**; only their sum is.
  - The U-bend-end differential D0 (untied) is only bounded: median 0.03, 90% < 0.6 mmHg/kPa, near zero only because of the ordering prior.
- **Mean (static) pressure:** not inferable. Video has no zero-pressure reference.

**Pump on/off check.** I ran a crude 160x90 frame-difference check on all three clips (A003C016-18, 37-47 s). Gross change energy is flat except for the last few seconds, which look like camera stop or handling. The 1.76 Hz line is inconsistent and low SNR on a hand-held camera. I found no pump-off to pump-on transition, so no static pressure can be estimated.

**Video fixes p only up to E.** Video measures p/E. Every pressure above is E x (mmHg/kPa) and is meaningless without an independent stiffness.

## 4. Comparison with sensors **[S]**
Sensor p-p were computed on the beat-averaged waveforms (p-p of the difference waveform, which accounts for phase):

| pair | p-p (mmHg) | E needed (median; 68%; 90%) | plausible 1-5 kPa? |
|---|---|---|---|
| input - output (p-p of difference; the 10.4 in the brief is the input p-p alone, and p-p(in) - p-p(out) is 9.7) | 9.76 | 12 kPa; 6.6-22; 4.2-36 | Only the 5% tail reaches 5 kPa. **Not consistent** for E <= 3 kPa. |
| input - midpoint | 8.52 | 16; >= 6.5; >= 3.7 | Same as above. **Not consistent** at E <= 3 kPa. |
| midpoint - output | 1.41 | 27 (poorly bounded); >= 2.5; >= 1.2 | **Consistent.** The video allows mid-out up to 1.2 mmHg/kPa, so E of 1-3 kPa matches it. |

Reading: at E = 1.5-3 kPa the video gives an inlet-end differential of about 1-7 mmHg, below the input-based 8.5-9.8 mmHg. The mid-to-output pair is compatible. Because the video cannot separate in-mid from mid-out, the input-midpoint comparison is partly a test of the tied-ordering prior. In-mid does carry most of the sensor differential, and the video-allowed in-mid is at most 2.3 mmHg/kPa (95%).

Combined with the input tap's known vibration contamination, the most plausible reading is that the input p-p (10.4) is overestimated. For consistency at 1-5 kPa the input p-p would need to be at most about 2.3 x E (about 2-11 mmHg, tail only). Alternatively the real gel is stiffer than 5 kPa near the lumens.

## 5. Sensitivity (one at a time, effect on D1, central 1.32 mmHg/kPa)

| factor | D1 (mmHg/kPa) |
|---|---|
| grid h0.4 vs h0.3 | 1.32 vs 1.32 (differential converged) |
| depth -1 mm | 0.60, but the fit is poor (chi2 178; rejected) |
| depth +1 mm | 0.49 |
| lateral -0.5 mm (toward art) | 0.89 |
| lateral +0.5 mm (toward ven) | 2.42 |
| rigid top (lid) | 1.47 (+11%) |
| profile rep2 | 1.24 |
| speed 0.10 / 0.15 mm/s | 1.06 / 1.59 |
| kappa sinusoid | 1.77 |
| kappa from video rep2 | 0.86 |
| in-plane only | 1.89 |
| convex / concave profile | 2.14 / 0.94 |

Variance share of log D1 (one-way R^2 over accepted scenarios): depth 0.38, lateral 0.27, kappa 0.11, speed 0.06, profile 0.07, the rest under 0.05.

**Depth and lateral position of the organoids dominate**, i.e. the central z = 5.5 mm and x = midway assumption. Next are the waveform factor kappa and the absolute speed. Grid (h0.3 vs h0.4) and the top boundary (+11% for a bound case) are minor for the differential, though not for the common mode.

## 6. Caveats
- The absolute speed (0.10-0.15 mm/s) and its provenance are the single point of failure. A calibrated, tripod-mounted measurement of displacement at known depth, with a bead or marker in the gel, would reduce the depth and kappa dominance.
- The stored waveforms are differential (above-below) rather than absolute displacement. I treated the quoted speed as absolute |u|. The geometry of the boxes (about 5 mm across) is not in physical units, so this was not modelled.
- Top boundary was bounded with a rigid lid at h0.4 (linear profile only). Real free-surface effect is between this and the free solve.
- Linear small-strain elasticity, perfect bonding, no poroelasticity, E uniform with depth (a softer gel at depth would lower E and raise the required stiffness gap).
