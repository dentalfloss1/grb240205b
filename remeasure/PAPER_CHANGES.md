# Suggested paper changes (10 Dec 2026)
Line numbers are for the `paper.tex` in the Drive package.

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

**Figure caption, line 404.** Replace "The data are not extinction corrected." with:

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

## C. After the re-fits
Update everything that quotes fit results:
- the fit-statistics table (lines ~388–395)
- the parameter values and Ψ values (Section 4)
- the "∼3–4σ departure" sentence (line 374)
- the conclusions
- the light-curve and residual figures
