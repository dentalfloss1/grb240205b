# Galactic extinction correction of the optical/nIR data (10 Dec 2026)

## What was done
1. **E(B−V) along the sight line.**
   - Source: IRSA Galactic Dust Reddening and Extinction service, queried on 10 Dec 2026 at the afterglow position (RA 351.459271°, Dec −55.118175°, J2000; l = 326.1°, b = −58.0°) with a 5′ region.
   - Schlafly & Finkbeiner (2011) recalibration: **E(B−V) = 0.0085 ± 0.0006 mag** (mean over the region; the scatter is 0.0006).
   - Schlegel, Finkbeiner & Davis (1998): 0.0099 mag. The S&F11 value is the one adopted.
2. **Extinction law:** Fitzpatrick (1999), R_V = 3.1, so A_V = 0.026 mag. Python package `extinction` (v0.4), function `fitzpatrick99`.
3. **Wavelengths:** each point uses the effective wavelength already adopted in OTHERDATA_CONVERSIONS.md.

| Band | λ_eff | A_λ (mag) | flux factor |
|---|---|---|---|
| B | 445 nm | 0.034 | 1.032 |
| g | 477 nm | 0.032 | 1.029 |
| V | 551 nm | 0.026 | 1.024 |
| r | 617.6 nm | 0.022 | 1.020 |
| R | 658 nm | 0.020 | 1.019 |
| I | 806 nm | 0.014 | 1.013 |
| J | 1.25 µm | 0.007 | 1.006 |
| H | 1.662 µm | 0.004 | 1.004 |

4. **What changed in the data:**
   - flux and err are multiplied by 10^(0.4 A_λ).
   - The rms column (the 10% systematic floor) is recomputed as 0.1 × the corrected flux.
   - Applied once to all 17 `otherdata.txt` copies by `remeasure/galactic_extinction.py`. The stamp file `remeasure/GALACTIC_EXTINCTION_APPLIED` prevents a second application.
   - `old/` is not touched.

## Size of the effect
- The fluxes rise by 0.4–3.2%, smaller than the 10% rms floor used in the fits. The fits are not expected to change measurably.
- The correction is applied for correctness and to answer the question pre-emptively.

## Host-galaxy extinction (not corrected)
- **The test:** the near-simultaneous Skynet colours give an optical spectral index β (F_ν ∝ ν^β) of:
  - −0.63 at 0.104–0.108 d (B, V, R)
  - −0.61 at 0.122–0.126 d (B, V, R, I)
  - (−0.66 and −0.64 before the Galactic correction)
- **What that implies:**
  - The existing fits put the optical bands between ν_m and ν_c (fitp run: p = 2.18 ± 0.04, ν_c ≈ 8e8 GHz), where an unextincted spectrum has β = −(p−1)/2 = −0.59. That is what is observed.
  - If instead ν > ν_c, the intrinsic β would be −p/2 ≈ −1.1. The observed spectrum is bluer than that, which dust cannot produce, since dust only reddens.
  - At z = 0.824 these bands sample the rest-frame UV (B ↔ 244 nm), where host dust would act strongly. So the colours limit host extinction to a small value, of order A_V,host ≲ 0.1 mag (rough estimate, no formal fit).
- **No host correction is applied.** The fitter's per-band absorption factors (`fit_above_max_rest_freq`) only act above max_rest_freq, so they are not used for these points.

## Fits affected
These configs include the optical/nIR points (max_rest_freq = 2.47e6 GHz), so they must be re-run:
- fitp
- withoptical/{wind,ism}
- forwardreverse/ism/thinshell/{fitg,fixg}
- jetforwardreverse/wind/forwardonly
- jetremovereverse/{wind,ism}

The others (max_rest_freq = 1000 GHz) are radio-only, but they are re-run anyway because of the re-measured 4 cm fluxes.

The optical extrapolation figure (`publication_optical_ir_extrapolation.png`) also needs remaking.

## References
- Schlafly, E. F. & Finkbeiner, D. P. 2011, ApJ, 737, 103
- Schlegel, D. J., Finkbeiner, D. P. & Davis, M. 1998, ApJ, 500, 525
- Fitzpatrick, E. L. 1999, PASP, 111, 63
