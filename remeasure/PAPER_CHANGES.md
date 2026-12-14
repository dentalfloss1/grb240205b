# Suggested paper changes (updated 14 Dec 2026)
Line numbers are for `pasguide.tex` in GRB240205B-paper at commit 016b8e0, plus the restored Section 3.2 list (14 lines inserted after line 366). Lines up to 366 match the older `paper.tex` copy.

## A. Galactic extinction (optical/nIR)

**Table of optical/nIR data (caption at line 118).** Replace "and no extinction correction has been applied" with:

> The flux densities are corrected for Galactic extinction using $E(B-V)=0.0085$~mag \citep{2011ApJ...737..103S} and the \citet{1999PASP..111...63F} extinction law with $R_V=3.1$ ($A_\lambda=0.004$--$0.034$~mag).

**Rows (lines 125–140): replace with**
```
        0.0975 & $g$ & $6.285\times10^{14}$ & $2358\pm217$ & BOOTES-7 & \citep{2024GCN.35686....1F}\\
        0.1042 & $B$ & $6.737\times10^{14}$ & $1567\pm25$ & Skynet & \citep{2024GCN.35687....1D}\\
        0.1052 & $B$ & $6.737\times10^{14}$ & $1567\pm25$ & Skynet & \citep{2024GCN.35687....1D}\\
        0.1062 & $V$ & $5.441\times10^{14}$ & $1885\pm16$ & Skynet & \citep{2024GCN.35687....1D}\\
        0.1082 & $R$ & $4.556\times10^{14}$ & $1998\pm18$ & Skynet & \citep{2024GCN.35687....1D}\\
        0.1092 & $V$ & $5.441\times10^{14}$ & $1688\pm14$ & Skynet & \citep{2024GCN.35687....1D}\\
        0.1096 & $r$ & $4.854\times10^{14}$ & $1999\pm18$ & REM & \citep{2024GCN.35694....1F}\\
        0.1104 & $H$ & $1.804\times10^{14}$ & $2780\pm102$ & REM & \citep{2024GCN.35694....1F}\\
        0.1222 & $R$ & $4.556\times10^{14}$ & $1708\pm17$ & Skynet & \citep{2024GCN.35687....1D}\\
        0.1232 & $B$ & $6.737\times10^{14}$ & $1315\pm15$ & Skynet & \citep{2024GCN.35687....1D}\\
        0.1232 & $I$ & $3.720\times10^{14}$ & $1907\pm33$ & Skynet & \citep{2024GCN.35687....1D}\\
        0.1262 & $V$ & $5.441\times10^{14}$ & $1568\pm12$ & Skynet & \citep{2024GCN.35687....1D}\\
        0.1392 & $R$ & $4.556\times10^{14}$ & $1558\pm14$ & Skynet & \citep{2024GCN.35687....1D}\\
        0.1392 & $V$ & $5.441\times10^{14}$ & $1341\pm10$ & Skynet & \citep{2024GCN.35687....1D}\\
        0.8468 & $g$ & $6.285\times10^{14}$ & $215\pm20$ & BOOTES-6 & \citep{2024GCN.35696....1F}\\
        2.0000 & $J$ & $2.398\times10^{14}$ & $50\pm7$ & PRIME & \citep{2024GCN.35708....1G}\\
```

**Modelling section, line 300**, after the sentence on X-ray and optical data, add:

> The optical and near-infrared flux densities were corrected for Galactic extinction ($E(B-V)=0.0085$~mag; \citealt{2011ApJ...737..103S}), which changes them by at most 3\%. We did not correct for extinction in the host galaxy: the near-simultaneous $BVRI$ photometry at $\approx0.1$~d gives an optical spectral index of $\beta\approx-0.62$ ($F_\nu\propto\nu^{\beta}$), consistent with the unextincted value of $-(p-1)/2$ expected for $\nu_m<\nu<\nu_c$, which implies little host-galaxy reddening.

**Figure caption, line 418.** Replace "The data are not extinction corrected." with:

> The data are corrected for Galactic extinction but not for host-galaxy extinction.

**Bibliography:** add Schlafly & Finkbeiner 2011 (2011ApJ...737..103S) and Fitzpatrick 1999 (1999PASP..111...63F).

## B. Radio re-measurement (self-calibrated 4 cm, ep03–ep08)
- **Table 1, lines 205–223:** new values from `remeasure/selfcal_carta.csv` (also in `TODO.md` in the Drive package):

| line | epoch, band | flux ± err (µJy) | rms (µJy) |
|---|---|---|---|
| 205 | ep03 5.5 GHz | 259 ± 21 | 21 |
| 206 | ep03 9 GHz | 587 ± 23 | 21 |
| 207 | ep04 5.5 GHz | 357 ± 15 | 17 |
| 208 | ep04 9 GHz | 619 ± 15 | 14 |
| 211 | ep05 5.5 GHz | 622 ± 28 | 33 |
| 212 | ep05 9 GHz | 632 ± 34 | 39 |
| 216 | ep06 5.5 GHz | 339 ± 22 | 25 |
| 217 | ep06 9 GHz | 477 ± 18 | 18 |
| 218 | ep07 5.5 GHz | 400 ± 15 | 20 |
| 219 | ep07 9 GHz | 263 ± 15 | 18 |
| 222 | ep08 5.5 GHz | 239 ± 17 | 21 |
| 223 | ep08 9 GHz | 169 ± 15 | 17 |

- **Line 207 typo:** `11.057-10.341` → `11.057-11.341`.
- **ATCA section:** add the self-calibration paragraph (draft in `TODO.md` §3), and state Stokes I calibration.
- **Figure 1:** `referee_figure_v2.pdf` with the new caption (draft in `TODO.md` §4).

## C. Numbers that change after the re-fits
Source: the re-run fits in grb240205b, branch `remeasure-selfcal` (528d111; `remeasure/FIT_RESULTS.md`) and `publication_plots/publication_fit_statistics.csv`.

### C1. Fit-statistics table (`tab:redchisq`, lines 397–408)
The row labels follow the list of model combinations in Section 3.2 (the bullet list removed in d2c38bf).

| line | row | BIC | χ²ν | DOF | fit folder |
|---|---|---|---|---|---|
| 397 | Forward Shock Only, k=2 | 270.7 (was 245.4) | 6.83 (6.16) | 38 | forwardonly/wind |
| 398 | Forward Shock Only, k=0 | 165.9 (172.3) | 4.07 (4.24) | 38 | forwardonly/ism |
| 399 | Forward Shock Only, t>6, k=2 | 98.2 (71.4) | 4.03 (2.81) | 22 | removereverse/wind |
| 400 | Forward Shock Only, t>6, k=0 | 115.6 (97.9) | 4.81 (4.01) | 22 | removereverse/ism |
| 401 | Forward + Jet, t>6, k=2 | **198.1** | **4.95** | 37 | jetremovereverse/wind |
| 402 | Forward + Jet, t>6, k=0 | **320.1** | **8.25** | 37 | jetremovereverse/ism |
| 403 | Forward + Reverse Shock, k=2 | 137.8 (127.3) | 3.31 (3.02) | 36 | forwardreverse/wind |
| 404 | Forward + Reverse Shock, k=0 | 138.2 (125.0) | 3.32 (2.96) | 36 | forwardreverse/ism |
| 405 | Forward + Reverse + Optical/nIR, k=2 | 235.6 (226.4) | 4.14 (**4.97 in paper; fit gave 3.97**) | 52 | withoptical/wind |
| 406 | Forward + Reverse + Optical/nIR, k=0 | 3266.7 (2678.4) | 62.43 (51.12) | 52 | withoptical/ism |
| 407 | $^*$Forward + Reverse + Jet, k=2 | 147.4 (131.0) | 3.57 (3.11) | 35 | jetforwardreverse/wind |
| 408 | Forward + Reverse + Jet, k=0 | 127.4 (122.7) | 3.00 (2.87) | 35 | jetforwardreverse/ism |

Problems in the existing table:
- **Rows 387–388 had their k labels swapped.** The old k=2 row (284.3, 7.28) was the k=0 fit, and the old k=0 row (170.9, 4.22) was the k=2 fit. The values above are under the correct labels.
- **Those two fits also include the optical/nIR points.** That's why they have 37 DOF rather than 21. Consider the label "Forward + Jet + Optical/nIR, $t>6$".
- **Row 391 had a typo:** χ²ν 4.97 should have been 3.97.
- **The k=2 jet row (393) is still consistent with no jet break:** t_j = 140 (−122/+72) d, unconverged, and BIC worse than without the jet. The footnote stays.
- The two thin-shell fits are not in the table and didn't converge, so nothing changes there.

### C2. Light-curve figure captions (radio-only statistics of the plotted models)
These come from `publication_fit_statistics.csv`. They differ slightly from C1 because the plotting script re-samples its own chains. The captions were already out of step with the table (2.79/35 and 3.09/35).
- **Line 278 (wind):** forward + reverse "2.79 with 35" → **3.24 with 36**; forward only "6.16 with 38" → **6.74 with 38**.
- **Line 285 (ISM):** forward + reverse "3.09 with 35" → **3.25 with 36**; forward only "4.24 with 38" → **4.03 with 38**.
- If you want the captions to match the table exactly, use the C1 values instead: 3.31/36, 6.83/38, 3.32/36, 4.07/38.

### C3. Line 388: the "$\sim3$ or $\sim4\sigma$ departure"
- The new wind forward + reverse model underpredicts epoch 2 (1.43 d) by:
  - 9 GHz: 312 ± 43 µJy observed vs 217 µJy model → **2.4σ**
  - 16.7 GHz: 969 ± 202 µJy observed vs 585 µJy model → **2.3σ**
- σ here combines err and rms in quadrature, in log flux, as in the fit likelihood. The old model gave 3.0σ and 2.8σ on the same measure.
- Suggested replacement: "$\sim2$--$2.5\sigma$ departure". The scintillation explanation still applies.

### C3b. Line 388, last sentence: fitted p
- "$p=2.18\pm0.04$" → **$p=2.19\pm0.04$** (fitp: 2.185, −0.036/+0.036). "Matching the fiducial value of 2.2" still holds.

### C4. Ψ table (`tab:psi`, lines 517–520)
Recomputed with `psi.ipynb` on the updated data.
- **The 5.5 and 9 GHz rows change**, and the 9 GHz peak moves from 11.2 d to 17.4 d (ep05):
```
       17.4 & 5.5        & $622\pm28$ & -0.80 to -0.78 & -0.49 to -0.47 \\
       17.4 & 9.0        & $632\pm34$ & -0.70 to -0.67 & -0.39 to -0.37\\
```
- **The 1.3–1.6 and 2.6–3.1 GHz rows are unchanged.** However, the notebook doesn't reproduce the paper's existing ISM column for those rows: it gives −0.18 to −0.06 and −0.11 to −0.05, where the paper has −0.14 to −0.05 and −0.10 to −0.07. The wind column reproduces exactly. Worth checking which inputs the ISM column was made with.
- **The conclusion at line 532 holds:** all values are still within the typical range.

### C5. Statements that still hold (no change needed)
- **Line 385:** "the wind medium is clearly favored":
  - t>6 forward only: BIC 98.2 (wind) vs 115.6 (ISM)
  - forward + reverse + optical/nIR: 235.6 vs 3266.7
- **Line 436:** ν_a,0,rev, F_0,rev, F_0, ν_a,0 and ν_m,0 are all still constrained.
- **Low-frequency section:** "detected the afterglow out to a year post-burst or longer" still holds (MeerKAT 1.3 GHz: 918 d).
- **Γ_min ≈ 100:** unaffected (it uses epoch 1 only).

### C6. Figures to replace in the paper repo
- **Committed:** `0.8/1.3/6.55GHzmodellc_meas.png` (016b8e0).
- **Not yet copied:**
  - `publication_lightcurves_{wind,ism}.png`, `publication_residuals_{wind,ism}.png`, `publication_optical_ir_extrapolation.png` (from `publication_plots/`)
  - `cornerwind.png`: source not identified. It matches none of the committed `corner.png` files; probably `forwardreverse/wind`, but check.
