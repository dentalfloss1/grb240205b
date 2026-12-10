"""Correct the optical/nIR points in every otherdata.txt for Galactic extinction (run ONCE; it refuses to re-run).
E(B-V) = 0.0085 mag (Schlafly & Finkbeiner 2011, IRSA dust service, 5' region; SFD98 gives 0.0099),
Fitzpatrick (1999) law with R_V = 3.1 at each band's adopted effective wavelength.
flux and err are multiplied by 10^(0.4 A_lambda); rms (a 10% systematic floor) is recomputed as 0.1 x flux."""
import csv, glob, os
import numpy as np
import extinction

EBV, RV = 0.0085, 3.1
C = 299792458.0
stamp = 'remeasure/GALACTIC_EXTINCTION_APPLIED'
if os.path.exists(stamp):
    raise SystemExit('already applied (see ' + stamp + ')')
done = []
for path in sorted(glob.glob('**/otherdata.txt', recursive=True)):
    if path.startswith('old/'):
        continue
    rows = list(csv.reader(open(path)))
    for r in rows[1:]:
        nu = float(r[1]) * 1e9
        lam_A = C / nu * 1e10
        if not 3000 < lam_A < 25000:          # optical/nIR only
            continue
        A = float(extinction.fitzpatrick99(np.array([lam_A]), RV * EBV, RV)[0])
        k = 10 ** (0.4 * A)
        flux, err = float(r[2]) * k, float(r[3]) * k
        r[2], r[3] = repr(round(flux, 6)), repr(round(err, 6))
        r[4] = f'{0.1 * flux:.4g}'
    with open(path, 'w', newline='') as f:
        csv.writer(f, lineterminator='\n').writerows(rows)
    done.append(path)
open(stamp, 'w').write(f'E(B-V)={EBV} SF11, F99 R_V={RV}\n' + '\n'.join(done) + '\n')
print('\n'.join(done))
