"""Apply the CARTA re-measurements (remeasure/selfcal_carta.csv) to every grbmeas.csv in the repo.
flux/err = CARTA peak and its fit error (uJy), rms = image rms (uJy), as in the existing files.
Run from the repo root: python3 remeasure/apply.py"""
import csv, glob, os

DATES = {3: 6.32085532407, 4: 11.2002534722, 5: 17.449849537, 6: 23.3450462963, 7: 54.2514699074, 8: 75.1264699074}
meas = {(int(r['epoch']), float(r['freq'])): r for r in csv.DictReader(open('remeasure/selfcal_carta.csv'))}

def fmt(x):
    return str(int(round(float(x))))

changed = []
for path in sorted(glob.glob('**/grbmeas.csv', recursive=True)):
    rows = list(csv.reader(open(path)))
    head = rows[0]
    legacy = head[0] == 'obs'
    n = 0
    for r in rows[1:]:
        if legacy:
            key = (int(r[0]), float(r[3]))
            if key in meas and r[7] in ('C', 'X'):          # ATCA 4 cm rows only (obs 6 also holds MeerKAT)
                m = meas[key]; r[4], r[5], r[6] = fmt(m['flux']), fmt(m['err']), fmt(m['rms']); n += 1
        else:
            for (ep, fr), m in meas.items():
                if abs(float(r[0]) - DATES[ep]) < 1e-6 and abs(float(r[1]) - fr) < 1e-6:
                    r[2], r[3], r[4] = fmt(m['flux']), fmt(m['err']), fmt(m['rms']); n += 1
    if n:
        with open(path, 'w', newline='') as f:
            csv.writer(f, lineterminator='\n').writerows(rows)
        changed.append(f'{path}: {n} rows')
print('\n'.join(changed))
