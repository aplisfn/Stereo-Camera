import csv, json, sys
import numpy as np

gt = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "ground_truth.json"))
rows = list(csv.DictReader(open(sys.argv[2] if len(sys.argv) > 2 else "results.csv")))


def stats(vals, truth):
    v = np.array(vals, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return "-", "-", "-", "-"
    return f"{v.mean():.1f}", f"{v.std():.1f}", f"{abs(v.mean() - truth):.1f}", f"{100 * abs(v.mean() - truth) / truth:.1f}%"


print("| Besaran | n | Asli (cm) | Stereo rata2 | std | Selisih (cm) | Error % | Single rata2 | Selisih (cm) | Error % |")
print("|---|---|---|---|---|---|---|---|---|---|")
for name, truth in gt.items():
    names = [name]
    if name == "tinggi_orang":                      
        names += ["tinggi_orang_auto", "tinggi_orang_auto_terpotong"]
    for nm in names:
        sel = [r for r in rows if r["nama"] == nm]
        if not sel:
            continue
        st = stats([float(r["stereo_cm"]) for r in sel], truth)
        si = stats([float(r["single_cm"]) if r["single_cm"] else np.nan for r in sel], truth)
        print(f"| {nm} | {len(sel)} | {truth} | {st[0]} | {st[1]} | {st[2]} | {st[3]} | {si[0]} | {si[2]} | {si[3]} |")