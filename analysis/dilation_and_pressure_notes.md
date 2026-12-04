# Lumen dilation, mean pressures, restrictions, outlet line, bubbles

Labels: **[M]** measured, **[C]** computed from the STL / 3D elastic basis / tube law, **[A]** assumed, **[F]** fitted, **[I]** inferred.
Code (all in /home/user/microscopy-pipeline/analysis/): `dilation_anisotropy.py`, `bore_scan.py`, `pressure_budget.py`, `gel_cavity_outlet.py` (outlet/inlet line + refits), `outlet_figure.py`; `gel_cavity_coupled.py` extended (new `solve` arguments Zout, C_in, Da, Dv, qscale, Qm; defaults reproduce the old results exactly).
Figure: scratchpad/final_coupled_outlet.png (final_coupled.png left unchanged). Fit pickles: scratchpad/outlet_fit_*.pkl.
Not touched: gel_cavity_elastic.py / _deform.py / _gelscale.py. The elastic basis used is the cached h = 0.4 mm, nu = 0.499 one (coarse: ~4.5 cells across the lumen).

---------------------------------------------------------------------------------------------------

## A. Lumen dilation "~1.3 %"

### A1. Where it comes from [I, not measured]
`gel_cavity_core.py` line ~707: `img_dilation = mean(V_TISSUE_IMG) / (2 pi F0_PULSE) / R_lumen`, with V_TISSUE_IMG = 0.10-0.15 mm/s.
So 1.3 % = (peak optical-flow gel speed 0.125 mm/s) / (2 pi 1.758 Hz) / 0.9 mm = **displacement amplitude of the gel at the port-side organoid, assuming a pure sinusoid, divided by the lumen radius**.
- It is NOT a wall-edge track, not a strain, and has no position/gauge-length/resolution of its own. The speed came from dense optical flow on the video (gel_pressure_sim / pulsatility code); the per-pixel noise floor is not stored with the number.
- Direction: whatever in-plane/projected direction optical flow sees (oblique camera, handheld), not specifically lateral or vertical.
- It is an amplitude (half p-p). The coupled-fit code reports dilation as p-p of the area-equivalent DIAMETER (6.9 %). Those are different quantities (factor 2 in definition alone).
- It implicitly assumes the wall moves like the gel at the organoid. The 3D elastic solve says it does not (below).

### A2. Direct measurement from the videos: not possible [measured: looked]
Checked bio_vids/A003C016/17/18 (4K, 50 fps, 37-47 s each; same files as bio_box). The camera is oblique and hand-held; the molded lumens are not visible as edges in the gel (gel and perfusate are both pink and clear; only the lattice ribs, organoids and the stub/U-bend plastic show). Pixel size at the device: chamber 37.4 mm spans ~2000 native px, i.e. ~0.02 mm/px near the chamber, varying with perspective (not calibrated). A wall edge that could be tracked would move ~50-110 um p-p per the model (2.5-6 px at 4K), i.e. detectable if the walls were visible. So: **no dilation number from video can be given**. Needed: a top-down (perpendicular) or side-on shot with a ruler in the frame, back-lit or with a dye/bead in the perfusate (or fluorescent beads / dyed lumen) so the lumen edge has contrast, tripod, same frame rate; plus a simultaneous pressure trace for phase.
What can be tracked now: the organoids (dark red blobs). The existing speed profile is that.

### A3. What the elastic basis predicts for the same observable [C, coarse grid]
Lumen axes are at z = 5.5 mm, **6.8 mm below the gel top (z 12.33) and 4.0 mm above the plastic floor** (user confirmed lumen placement). So the "free surface above / plastic trough below" asymmetry is mild at the lumen:
| (E = 3 kPa, per 1 mmHg on both lumens, mean over span) | lateral (x) wall | vertical (z) wall | ratio lat/vert |
|---|---|---|---|
| wall displacement | 20.5 um (2.3 % of D) | 24.1 um (2.7 % of D); top wall 35, bottom wall 13 um | 0.85 (0.84-0.88 along the span) |
- Area-equivalent diameter change is 2.5 %/mmHg; the lateral width change is ~0.92x of that, vertical ~1.08x. Anisotropy is a ~10-15 % effect, **not a factor 5**. Near the stub ends (|y| ~ 11.5 mm) lateral/vertical are within 5 % of the mid-span values at this resolution (the bonded plastic stubs do not visibly stiffen the span at 0.4 mm grid).
- Fitted model (E 3.0 kPa, R_art/R_ven/R_out/C_x lumped): mean arterial lumen pressure p-p 2.6 mmHg -> wall dilation 6.9 % p-p of D (radial p-p 62 um; lateral-width change 6.3 % = 114 um p-p).
- Organoid displacement in the same model: 11 um p-p at the port organoid (speed 0.125 mm/s matched by the fit), i.e. amplitude/R = **0.61 %**, and **wall radial p-p / organoid p-p = 5.6**. The organoids sit 3.25 mm from either lumen axis, midway between lumens where the two lumens' x-pushes partly cancel.
- Conclusion: the 1.3 % and the 6.9 % are different observables. Like for like (organoid displacement / R) the model gives 0.6 % amplitude vs 1.26 % from the video-inferred sinusoid; the factor ~2 is the sinusoid assumption (peak speed 0.125 mm/s of the real, harmonic-rich waveform corresponds to only ~11 um p-p, not 22.6 um). So **there is no demonstrated conflict between gel speed and lumen dilation**; the previously quoted 5x "over" compared a wall p-p diameter strain with an organoid sinusoid-amplitude/R. The wall dilation itself (3.4 % radial amplitude, 6.9 % p-p diameter at E = 3 kPa) has never been measured. Caveats: 0.4 mm grid, staircase lumen wall, linear elasticity, nu 0.499; finer solves may move the 5.6 by ~10-20 %.

### A4. Remaining candidate explanations (only relevant if someone measures the wall and finds it much smaller than 3.4 % amplitude)
| candidate | effect on wall dilation | plausibility |
|---|---|---|
| strain stiffening | wall strains are <= 7 % p-p; GelMA stiffening below 10 % strain is < ~20 % | low (<=1.2x) |
| stiff skin at lumen wall | thin shell: needs E_s t ~ 1.7 E R, e.g. 150 um of 10x stiffer gel; UV is from above only, rod coating/UV-dose gradient would more likely make the wall softer | low (needs 10x dose contrast at the rod) |
| lumen smaller (swelling) | linear elasticity: fractional dilation is independent of R; only flow resistance (D^-4) and pressure change. Fit with free D gives D_art 1.35-1.8, D_ven 0.6-1.8 mm | does not reduce % dilation |
| near rib / stub | <= ~15 % variation along the span in the FE | low |
| lumen pressure lower than assumed | dilation ∝ pressure, but the speed (primary data) pins p/E: lower p needs lower E too (E 1.4-1.7 kPa fits with ~2.1-2.5 mmHg input) -> dilation would be larger, not smaller | opposite direction |
| depth gradient in E (see below) | softer at depth -> larger dilation | opposite direction |
| optical projection | in-plane width change is 0.85-0.92 of the equivalent; refraction/perspective unknown | small |
Most likely reading: the 1.3 % is a different observable (organoid motion), not a conflict.

---------------------------------------------------------------------------------------------------

## B. Restrictions, mean drop, outlet line, offsets

### B1. Is every restriction in the 1D path? [C from 0.02 mm STL sections, bore_scan.py]
Distributed viscous resistance uses the measured bore D(s) (core, 0.125 mm voxels). Minor losses were NOT in the model; added here (pressure_budget.py).
Segments in flow order (clean circular sections; no internal ridges or steps inside the stubs; Deq = inscribed diameter):
| segment | D (mm) | L (mm) |
|---|---|---|
| inlet barb, flared mouth narrowing | 2.33 -> **1.54 throat** (7.7 deg half-angle taper over ~2.7 mm) | 2.7 |
| arterial stub (step up from 1.54: area ratio 0.38) | 2.49 | 18.4 |
| molded gel lumen (art) | 1.8 | 22.9 |
| arterial stub to U-bend | 2.49 | 17 |
| printed U-bend / sleeve | 3.2 | 20.4 |
| venous stub | 3.49 | 16.2 |
| molded gel lumen (ven) | 1.8 | 22.9 |
| venous stub | 3.49 | 12.4 |
| outlet barb: **step 3.49 -> 2.54** then flare to 3.44 over ~3.3 mm | 2.54-3.44 | 3.3 |
(The previously used inlet-barb "~2.0 mm" is really a 1.54 mm throat; the earlier voxel profile smoothed it to 1.72.)
Result at 0.06 mL/s [C]: viscous 0.108 mmHg (1.80 mmHg s/mL) + minor losses 0.010 mmHg (mean flow) / 0.26 mmHg (at the x5 peak flow 0.3 mL/s; biggest items: both stub/gel-lumen contractions ~0.08 each, barb 0.04). Entrance/developing-flow terms included (K~1.2 on contractions). Reynolds at peak: 150-250. **As-designed geometry gives a mean in->out drop of ~0.12 mmHg and ~0.3 mmHg extra peak dip; it does not come near 4.0 mmHg.** (Venous/outlet barbs and tubes beyond the port are in the return-line section.)

### B2. What 4.0 mmHg mean drop would take  [C, pressure_budget.py]
Note ΔP ∝ Q/d^4 : Q and the restriction are degenerate in the mean drop.
| Q (mL/s) | R needed (mmHg s/mL) | equivalent bore for 1 / 5 / 23 mm length | orifice K=1 | as-designed visc+minor | Re_peak (1.8 mm) |
|---|---|---|---|---|---|
| 0.02 | 200 | 0.20 / 0.30 / 0.43 mm | 0.16 mm | 0.04 | 71 |
| 0.06 | 66.7 | 0.26 / 0.39 / 0.57 mm | 0.27 mm | 0.12 | 212 |
| 0.10 | 40 | 0.30 / 0.44 / 0.65 mm | 0.35 mm | 0.21 | 354 |
| 0.20 | 20 | 0.35 / 0.53 / 0.77 mm | 0.50 mm | 0.47 | 707 |
- Flow alone: the as-designed device would give 4.0 mmHg only at **~0.9 mL/s** (15x the assumed; 0.5 mL per roller pulse, vs 0.034 at 0.06 mL/s: not credible for a 35 rpm pump on 4 mm tubing, and the pulse amplitudes would then be ~15x too large).
- Sensor offsets: 4.0 mmHg = 5.4 cmH2O. With offsets of ±1-3 cmH2O per sensor (±0.74-2.2 mmHg) a pair can differ by up to ±4.4 mmHg, so **an offset difference between the input and midpoint taps alone (≥1.7 cmH2O each in opposite directions, or 5.4 cmH2O on one) can explain the whole 4.0**. The mean readings: input 5.10, midpoint 1.28, output 1.08 mmHg: mid-out is only 0.20 mmHg (0.27 cmH2O), consistent with the 0.05 mmHg venous-leg viscous drop within any offset; all of the 3.8-4.0 sits between input and midpoint. A real resistance would have to be in the arterial branch (inlet barb / arterial stub / arterial gel lumen) or in a bubble in the arterial side.
- Compatibility with the pulse fit: sensors-only fit wanted R_art = 20 mmHg s/mL (effective 0.76 mm arterial lumen) -> at 0.06 mL/s that is a 1.2 mmHg mean drop, 3x short of 3.8; at Q = 0.19 mL/s it would give 3.8 mmHg (but that flow breaks the AC budget, see Q scan). So the pulse and mean hints are "same sign, not same size". The input tap p-p is vibration-contaminated, so that 20 is itself doubtful.
- Collapsed / swollen / blocked arterial lumen: a partly collapsed arterial lumen of D_eff 0.4-0.55 mm (23 mm long) gives 4 mmHg at 0.06 mL/s; at Q=0.1 mL/s 0.65 mm. Sub-atmospheric pressure collapse of the *venous* lumen (siphon below) also raises the venous resistance, and the free-D fits do prefer a narrowed venous lumen (D_ven 0.6-1.0 mm). That alone costs only 0.7-3x in R_ven, so it can't give the 4 mmHg either; to explain both you would need arterial D ≈ 0.5 mm, which the AC fit disfavors (D_art 0.8-1.8).
- **Bubble Jamin threshold** (user's idea, computed, [C], contact angles [A]): per bore-spanning pinned bubble ΔP = 2σ(cosθr − cosθa)/r with σ = 0.07 N/m: 2.5 mm bore 0.56 mmHg (Δcos 0.67, hydrophobic printed resin), 0.28 mmHg (Δcos 0.33); 3.5 mm 0.40; 4 mm silicone 0.27; 1.8 mm hydrogel lumen 0.35 (Δcos 0.3); 1.54 mm barb throat 0.9. So **~7-15 bubbles in series (or 4-5 in the narrow arterial parts) could give 4 mmHg of flow-independent drop**, and a stick-slip nonlinear pulse. Bretherton-type drag of a *moving* bubble is only ~0.02 mmHg, so only pinned/held bubbles matter. Plausible but unverified; strongest testable explanation next to sensor offsets.

### B3. Outlet line, siphon, venous lumen  [C/A]
Inputs: soft silicone ID 4 mm (3/16 in), wall 0.8-1.6 mm, E_sil 1-3 MPa [A]; length and drop unknown.
- Tube law (Lamé): C' = 12.0 / 6.9 / 2.7 uL/mmHg per metre for (0.8 mm, 1 MPa) / (1.0, 1.5 MPa) / (1.6, 3 MPa). R' = 1.19 mmHg s/mL per m (Poiseuille). Inertance ωL' = 6.6 mmHg s/mL per m at 1.76 Hz (not negligible vs the fitted 2-5 downstream resistance; it is in the model).
- Luer barb end: 3/16 in luer barb bore is an **estimate** ~2.4 mm x ~15 mm -> 0.14 mmHg s/mL (if the bore is 1.6 mm: 0.7). Negligible vs the other numbers either way.
- Gravity: the full-bore gravity-driven capacity of a vertical 4 mm tube is ~62 mL/s vs 0.06 mL/s, so with the end open to air the return **cannot run full**: it falls as a film/slug stream (column break), with the tap pressure ~atmospheric + local viscous/meniscus terms (~0.3 mmHg per meniscus). A full siphon requires a continuous liquid column, i.e. a submerged or throttled end and no air.
- Static pressure at the output tap for a full siphon: p ≈ −ρ g Δh + R_ret Q. A 7 mmHg minimum drop is Δh ≥ 9.5 cm; 35 mmHg is 47.6 cm. The return viscous term is 0.07 mmHg per m, i.e. negligible. **The measured +1.08 mmHg (input +5.10) contradicts a full siphon** unless: (i) the return has air/column break (most likely, consistent with the reading), (ii) the end is throttled so that R_ret Q ≈ Δp+1.1 (needs 135-600 mmHg s/mL = a ~0.2-0.33 mm bore over 5 mm; the luer barb is 8x too wide), (iii) both output and input taps are offset by ≥ +8 mmHg (11-49 cmH2O; the sensors are at the well, so no), or (iv) the tap is hydrostatically referenced ≥ 11 cm below the channel by liquid-filled line (not plausible for a short stub). Also the input tap reads +5.1 mmHg; a pump pushing against a vacuum return would read negative/near zero there. So the data say the line is NOT sealed full; I treat "free-fall/air in return" as the working state, and the lumen mean pressure ≈ +1 mmHg, not −7 to −35.
- If it were a full siphon: venous lumen transmural pressure −7.9 to −36 mmHg vs gel exterior (+0.15-0.37 mmHg media head). Neo-Hookean cavity law with G_eff matched to the FE (E = 3 kPa): area closes to 49 % at −18 mmHg, 25 % at −45 mmHg; linear small-strain would give 2.5 %/mmHg of radius, i.e. 17 % radius closure already at −7 mmHg. With E = 1.5 kPa (fit-preferred) it closes to ~25 % at −10 mmHg. So a full siphon of ≥ 7 mmHg **predicts partial collapse (30-80 % area loss) of the venous lumen**; the AC fit's narrowed D_ven (0.6-1.0 mm) is in the same direction, but it is also consistent with simple air/bubbles or swelling, so it is not proof.
- Seepage: with the media layer on top, the top is a constant-pressure source at ρ g h = +0.15-0.37 mmHg (2-5 mm) and the gel is traction-free there. A sub-atmospheric venous lumen reverses the seepage (media drawn down through the gel into the venous lumen); magnitude with k = 1e-16 m^2: flux 2.7e-8 m/s, total 3.5e-6 mL/s = 6e-5 of Q (x10 for k = 1e-15). Negligible to the flow; poroelastic equilibration D ~ k M/μ ≈ 3e-10 m^2/s (1 mm in ~1 h, 5 mm in ~1 day) means the gel near the lumen sees the suction as a skeleton load first, then relaxes.
- **gel_cavity_core top boundary**: `_laplace_system` sets p = 0 at the top and `CoupledState` gauges all lumen pressures to "outlet diastolic = 0". Suggest setting the top Dirichlet value to the media head (+0.15-0.37 mmHg, 0.26 default, in the SAME absolute-gauge reference as the measured lumen means) and gauging lumen pressures against atmosphere (measured means ~+1.1 to +5) rather than outlet-diastolic. This changes only the mean seepage (sign for a sub-atmospheric lumen), not the pulse amplitude or the elastic dilation. Not edited.

### B3b. Refit with the return/inlet line in the solve (gel_cavity_outlet.py)  [F, multi-start local least squares]
Model: tube = Womersley + thick-wall tube-law transmission line (loss tangent 0.05 [A]) terminated by the luer end; inlet silicone tubing = shunt compliance C_in at the inlet (flow into the device = pump flow − iωC_in P_in); gel lumens with free D_art, D_ven in 0.4-1.8 mm (resistance from that bore, compliance ∝ D^2); free flow-amplitude scale; the rigid printed U-bend gets NO extra compliance now (C_x removed). Cost = same residual as before (video speed + organoid profile weight 3 / 1.5, midpoint/output weight 2, input 0.2).
| model | cost | notes |
|---|---|---|
| previous lumped (E, R_art, R_ven, R_out, C_x = 3.2 uL/mmHg at the U-bend) | 0.167 | E 3.0 kPa, dil 6.9 % p-p |
| same with free diameters (D_art 1.36, D_ven 1.34, C_x 7.2) | 0.187 | E 4.3 |
| soft return tube only (L free, mid spec) | 0.51 | L→0.11 m; 3 specs: 0.31-0.51 (L 0.09-0.11 m), E 3.3-6.1 kPa |
| tube only, flow amplitude ×0.33 / 0.67 / free(0.47) / 1.67 / 3.33 | 0.126 / 0.19 / 0.142 / 0.45 / 1.8 | needs L 2.3-3.8 m at ×≤0.67 |
| **tube (0.6-2.5 m) + inlet shunt C_in ≈ 8-11 uL/mmHg** | **0.12-0.14** | E 1.4-1.7 kPa; D_ven 0.6-1.0, D_art 0.8-1.8; input p-p 2.0-2.5 mmHg |
Readings:
- The "implausible" 3.1 uL/mmHg is supplied by tubing, but **on the inlet side, not the outlet and not at the U-bend** (the U-bend is rigid printed plastic): C' = 7 uL/mmHg/m for the mid spec (12 for the soft spec, 2.7 stiff) -> the earlier 3.1 uL/mmHg = 0.26-1.1 m of 4 mm tubing; the better-fitting 8-11 uL/mmHg = 0.7-1.6 m (soft spec) to 1.2-1.6 m (mid), 4 m (stiff). The outlet tube alone, with its inertance and an open (reservoir) termination, makes things worse: long outlet tubes push the output p-p above 0.74 mmHg unless C_in damps the flow first.
- The fit improves (0.167 -> 0.12-0.14) with inlet+outlet tubing and free diameters, but the improvement is modest and the data do not constrain the outlet length (cost is flat between 0.6 and 2.5 m, 0.17 at 4 m; 0.31 at 0.1 m). E comes out lower (1.4-1.7 kPa) than before and the implied dilation higher (11 % p-p). Parameter uncertainty is the spread over the L profile above; the Gauss-Newton sd values in the logs are unreliable (flat valleys). Tube-only fixed-L profiles without C_in were poorly converged and are not quoted.
- **Q scan** (flow amplitude scale on 0.06 mL/s mean x5 peak; includes peak/mean uncertainty because only the pulsatile amplitude matters for the pulse): x0.33 and x0.47-0.67 fit as well as or better than x1 (cost 0.13-0.19); x1.67 and x3.33 fit worse (0.45, 1.8). So the AC data, with these impedances, favor mean Q ≲ 0.06 mL/s (or a lower peak/mean ratio) over higher Q; the implied inlet p-p stays ~2-2.5 mmHg for ×0.33-1. Mean-drop conclusions scale as in the B2 table (R_req ∝ 1/Q, Re_peak ∝ Q). Required compliance is not simply ∝ Q because the fit re-balances E, L and C_in.
- Bubbles as the compliance: C = V/(γ P_abs) with P_abs ≈ 760 mmHg: 1 uL air = 0.0013 uL/mmHg. A bore-spanning bubble 3 mm long: 2.5 mm bore 15 uL -> 0.02 uL/mmHg; 4 mm tube, 10 mm long: 126 uL -> 0.17 uL/mmHg. To supply 3.1 uL/mmHg needs 2.4 mL air (19 such 10 mm bubbles in 4 mm tube); 8-11 uL/mmHg needs 6-8 mL. **Bubbles cannot supply it; soft tubing can** (0.2-1.6 m).
- Bubble at a sensor port [C estimate, geometry assumed]: a trapped bubble in a port with a ~1.5 mm x 5 mm liquid neck acts as a spring-mass resonator: f0 ≈ 11 Hz for 10 uL, 3.5 Hz for 100 uL (the second pump harmonic is 3.5 Hz). It does not low-pass at 1.76 Hz (RC corner ~ 10^4 Hz) but gives gain >1 near f0, phase shifts of a few to tens of degrees, and strongly couples vibration at those frequencies. This is consistent in kind with a poorly coherent, vibration-contaminated input tap and with the odd 16 deg lead of the output relative to the midpoint, but there is no evidence tying a specific bubble to a specific sensor.

### B4. Offsets and the zero-flow check
- Reference-port height difference in air: ρ_air g Δz is ~0.001 mmHg/cm, negligible. What matters is the liquid column between the channel and the diaphragm and any trapped air in the port (an air slug can hold a meniscus offset of ±0.3 mmHg and drifts).
- With ±1-3 cmH2O per sensor the means allow: input−mid ∈ [−0.6, +8.2] mmHg, mid−out ∈ [−4.2, +4.6]: i.e. the data cannot distinguish an offset from a real 3.8 mmHg restriction. The 0.2 mmHg mid-out agreement is the only offset-independent-looking statement. The midpoint sensor points down with its reference hole on the back, so its diaphragm sits at a different height from the channel; a few cm of liquid column ± trapped air in its port is likely a >1 cmH2O effect.
- Simple zero-flow check: pump off, circuit full and bubble-free, return end raised to the same level as the well (or all lines clamped closed with the reservoir connected at well level); read all three sensors for a minute with the device at rest, then repeat with the reservoir raised by 10 cm (expect +7.36 mmHg on every sensor if the column is continuous; a smaller step shows air). Then run the pump at a timed Q, read the means, and subtract the zero-flow readings: that gives the true input→midpoint→output drops directly.

---------------------------------------------------------------------------------------------------

## Gel modulus and a depth gradient [literature, recalled from memory; not re-checked online]
5 % w/v GelMA with high degree of substitution, LAP, 385-405 nm: reported compressive/Young's moduli of ~1-10 kPa (Nichol 2010 Biomaterials 31:5536 for 5 % with I2959 ~ a few kPa; Yue 2015 Biomaterials 73:254; Loessner 2016 Nat Protoc 11:727; LAP absorptivity Fairbanks 2009 Biomaterials 30:6702: ε ≈ 30-40 /M/cm at 405, ~200+ at 365 nm). Modulus rises steeply with dose at low dose; a weak source for 30 s is probably sub-saturating, so 1-4 kPa is more plausible than 5-10 kPa, and "never measured" means ±3x. The fit's E 1.4-4 kPa is in range.
Depth: at 0.05-0.1 % LAP (1.7-3.4 mM) A405 ≈ 0.06-0.12 per cm (T 76-87 % per cm), A385 ≈ 0.2-0.5 per cm (T 30-65 %), plus phenol-red media and GelMA scattering; at 7 mm depth the dose is ~0.45-0.9 of the top, and with a steep E(dose) at low dose the gel around the lumens is **softer than the top, by a factor ~1.3-3**. Direction of effects: softer at depth -> larger lumen and organoid motion per mmHg; a stiffer top cap -> smaller surface heave and slightly less top-wall motion (lat/vert ratio drifts from 0.85 toward 1); the E fitted from organoids at z = 5.5 mm (lumen depth) is the local deep value, so it should be lower than a top-surface indentation value. Does not reduce the wall dilation.

---------------------------------------------------------------------------------------------------

## Bubbles in the videos [measured: looked; could not determine most]
Looked at stills and a 10 s (500 frame) temporal analysis of the U-bend crop in clips A003C016/017. Seen: the printed U-bend is clear with a hazy, textured region at its dome (clip 16) and a small localized spot there whose intensity varies at ~1.76 Hz (frame-to-frame temporal-FFT ratio 9.6 at p99 in clip 16, 4.9 in clip 17); tiny dark specks in the silicone tubes near the stubs (clip 17, 16). No bore-spanning bubble I could identify, and sensor ports are not in view. A 1.76 Hz spectral line is present over the whole crop (including rigid plastic edges), so camera/device vibration at the pump frequency cannot be separated from true bubble/liquid motion with these hand-held clips. **Could not determine bubble sizes or whether they oscillate.** Needed: tripod macro video (60+ fps) of each port/sensor tee and the U-bend, a scale bar, a fixed reference mark on rigid plastic in the same field, and a bubble-containing and a bubble-free run; bubble length change ΔL/L over the pulse gives ΔV = A ΔL directly = local flow/compliance (C = ΔV/Δp).

---------------------------------------------------------------------------------------------------

## What will change when you bring the measurements (results update as follows)
| measurement | what it changes |
|---|---|
| **Mean flow** (timed collection at the return; or pump tube ID x rpm x roller volume; 35.2 rpm if 3 rollers) | scales: B2 required restriction (D ∝ Q^1/4), Re, minor losses (∝Q^2), siphon-free drop; the flow-amplitude scale in the fit (set `qscale = Q_mean/0.06` with the peak/mean ratio unchanged, or `qscale=Qm(ρp−1)/(0.06*4)`), after which E, C_in, D_ven are refit (`gel_cavity_outlet.py` key `qs_*`). Also settles whether the 4 mmHg can be a flow effect (needs ~0.9 mL/s: no) |
| **Zero-flow sensor readings** (procedure above) | removes the three offsets; the input→mid→out mean drops become real; decides offset vs restriction vs bubble Jamin for the 4.0 mmHg |
| **Tubing lengths and the unrestrained 3/16 in tube wall** | inlet length x C' -> C_in (fix C_in in `fit`; e.g. 1 m of mid spec = 7 uL/mmHg); outlet length -> `Ltube`; replaces the free-L profile; if inlet < 0.5 m the "inlet shunt" story fails and another compliance is needed |
| **Heights** (reservoir below well, sensor vs channel, liquid-filled?) | siphon static pressure −ρ g Δh at the tap and in the venous lumen (D panel); with air/free fall confirmed, only the hydrostatic term of the sensor lines matters; sets the venous transmural pressure and thus collapse risk |
| **Lumen visibility video / wall tracking** | direct wall dilation to compare with 3.4 % amplitude (6.9 % p-p); lateral/vertical ratio check vs 0.85; stiff-skin or E check |
| **Gel stiffness** (indentation or compression of a sacrificial cast at the same dose, at two depths) | E in the fit (fix E; remaining residual goes to D, C_in) and depth gradient |
| **Bubble count/size** (macro video) | Jamin sum for the mean drop and bubble compliance (C = V/(γP_abs), 1 uL = 0.0013 uL/mmHg) |

## Open items / could not determine
- Direct dilation (walls invisible). Bubble positions/oscillation. Which of offset, Jamin bubbles, or a narrowed arterial lumen carries the 4 mmHg (all are consistent). The outlet length (flat cost) and whether the return is full or in free fall (reading favors free fall). The depth-gradient size. Finer-grid FE not used.
