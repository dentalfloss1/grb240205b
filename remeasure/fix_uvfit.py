"""Replace the corrupted 12-row ep01 9 GHz uv-fit block in active modeling grbmeas.csv files
with the authentic 15 x 45-min slices from GRB240205B-paper/grbmeas.csv (relative to Fermi-GBM
trigger 2024-02-05 22:13:08 UT), and align ep01/ep02 image RMS with Table 1 (30, 43, 29 uJy)."""
import csv
import datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER_CSV = ROOT / "GRB240205B-paper" / "grbmeas.csv"
TRIGGER = dt.datetime(2024, 2, 5, 22, 13, 8)

TARGET_DIRS = [
    "forwardonly/wind",
    "forwardonly/ism",
    "forwardreverse/wind",
    "forwardreverse/ism",
    "jetforwardreverse/wind",
    "jetforwardreverse/ism",
    "withoptical/wind",
    "withoptical/ism",
    "fitp",
]

def build_uv_rows():
    rows = []
    with open(PAPER_CSV) as f:
        for r in csv.DictReader(f):
            if r["obs"] == "1" and float(r["freq"]) == 9.0:
                t1 = (dt.datetime.strptime(r["start"], "%Y-%m-%d %H:%M:%S.%f") - TRIGGER).total_seconds() / 86400.0
                t2 = (dt.datetime.strptime(r["stop"], "%Y-%m-%d %H:%M:%S.%f") - TRIGGER).total_seconds() / 86400.0
                mid = (t1 + t2) / 2.0
                flux = int(round(float(r["flux"])))
                err_val = int(round(float(r["err"])))
                if flux < 0:
                    rows.append([f"{mid:.12f}", "9", str(flux), "0", str(err_val)])
                else:
                    rows.append([f"{mid:.12f}", "9", str(flux), "1e-30", str(err_val)])
    assert len(rows) == 15, f"Expected 15 uv-fit rows, got {len(rows)}"
    return rows

def update_csv(path: Path, uv_rows):
    with open(path) as f:
        rows = list(csv.reader(f))
    header = rows[0]
    body = rows[1:]
    new_body = []
    inserted_uv = False
    for r in body:
        t = float(r[0])
        nu = float(r[1])
        # Replace ep01 9 GHz uv-fit rows once
        if t < 0.5 and nu == 9.0:
            if not inserted_uv:
                new_body.extend(uv_rows)
                inserted_uv = True
            continue
        # Align ep01 5.5 GHz and ep02 5.5/9 GHz RMS with Table 1
        if abs(t - 0.247909895833) < 1e-6 and nu == 5.5:
            r[4] = "30"
        elif abs(t - 1.43040393519) < 1e-6 and nu == 5.5:
            r[4] = "43"
        elif abs(t - 1.43040393519) < 1e-6 and nu == 9.0:
            r[4] = "29"
        new_body.append(r)
    assert inserted_uv, f"No ep01 9 GHz rows found in {path}"
    assert len(new_body) == 47, f"Expected 47 data rows in {path}, got {len(new_body)}"
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(new_body)

def main():
    uv_rows = build_uv_rows()
    for rel in TARGET_DIRS:
        p = ROOT / rel / "grbmeas.csv"
        update_csv(p, uv_rows)
        print(f"Updated {rel}/grbmeas.csv (47 rows: 44 detections + 3 limits)")

if __name__ == "__main__":
    main()
