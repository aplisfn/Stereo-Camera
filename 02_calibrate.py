import argparse, glob, os
import cv2
import numpy as np
from common import save_calibration

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="calib_images")
ap.add_argument("--cols", type=int, default=9)
ap.add_argument("--rows", type=int, default=6)
ap.add_argument("--square", type=float, required=True, help="ukuran kotak (cm)")
ap.add_argument("--out", default="stereo_calibration.yaml")
ap.add_argument("--swap", action="store_true",
                help="tukar peran kiri/kanan (pakai kalau hasil kalibrasi bilang kamera tertukar)")
ap.add_argument("--max-view-err", type=float, default=1.0,
                help="buang otomatis pasangan dgn error baris (px) di atas nilai ini, lalu kalibrasi ulang")
a = ap.parse_args()

pattern = (a.cols, a.rows)
objp = np.zeros((a.cols * a.rows, 3), np.float32)
objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square

lf = sorted(glob.glob(os.path.join(a.dir, "left_*.png")))
rf = sorted(glob.glob(os.path.join(a.dir, "right_*.png")))
if a.swap:
    lf, rf = rf, lf
    print(">> mode --swap: gambar 'right_*' dipakai sebagai KIRI, 'left_*' sebagai KANAN")
assert len(lf) == len(rf) and lf, "gambar kiri/kanan tidak berpasangan / kosong"
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)

def find_corners(img):
    """findChessboardCornersSB lebih akurat; fallback ke versi klasik + cornerSubPix."""
    if hasattr(cv2, "findChessboardCornersSB"):
        ok, c = cv2.findChessboardCornersSB(img, pattern, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if ok:
            return True, c.astype(np.float32)
    ok, c = cv2.findChessboardCorners(img, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if ok:
        c = cv2.cornerSubPix(img, c, (11, 11), (-1, -1), crit)
    return ok, c


names, objpts, ptsl, ptsr, size = [], [], [], [], None
for fl, fr in zip(lf, rf):
    il, ir = cv2.imread(fl, 0), cv2.imread(fr, 0)
    size = (il.shape[1], il.shape[0])
    okl, cl = find_corners(il)
    okr, cr = find_corners(ir)
    if okl and okr:
        d_same = np.linalg.norm(cl - cr, axis=-1).mean()
        d_flip = np.linalg.norm(cl - cr[::-1], axis=-1).mean()
        if d_flip < d_same:
            cr = cr[::-1].copy()
            print("urutan sudut dibalik:", os.path.basename(fl))
        names.append(os.path.basename(fl)); objpts.append(objp); ptsl.append(cl); ptsr.append(cr)
    else:
        print("lewati (corner tidak ketemu):", os.path.basename(fl))
print(f"{len(objpts)} pasangan valid dari {len(lf)}, ukuran {size}")


def run(objpts, ptsl, ptsr):
    rl, kl, dl, rvl, tvl = cv2.calibrateCamera(objpts, ptsl, size, None, None)
    rr, kr, dr, rvr, tvr = cv2.calibrateCamera(objpts, ptsr, size, None, None)
    print(f"RMS kamera kiri  : {rl:.4f} px\nRMS kamera kanan : {rr:.4f} px")
    rms, kl, dl, kr, dr, R, T, E, F = cv2.stereoCalibrate(
        objpts, ptsl, ptsr, kl, dl, kr, dr, size, flags=cv2.CALIB_FIX_INTRINSIC,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7))
    print(f"RMS stereo       : {rms:.4f} px   (bagus: < ~0.5, masih ok: < ~1)")
    return rl, rr, rms, kl, dl, kr, dr, R, T, E, F


def view_errors(kl, dl, kr, dr, R, T):
    """error epipolar per pasangan setelah rectification: |y_kiri - y_kanan| rata-rata (px)"""
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(kl, dl, kr, dr, size, R, T,
                                                flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    errs = []
    for cl, cr in zip(ptsl, ptsr):
        ul = cv2.undistortPoints(cl, kl, dl, R=R1, P=P1).reshape(-1, 2)
        ur = cv2.undistortPoints(cr, kr, dr, R=R2, P=P2).reshape(-1, 2)
        errs.append(np.abs(ul[:, 1] - ur[:, 1]).mean())
    return np.array(errs), (R1, R2, P1, P2, Q)


def prefilter(objpts, ptsl, ptsr, names):
    """Buang pasangan yang pose relatif kiri->kanan-nya menyimpang dari median semua pasangan.
    Rig kaku => pose relatif harus SAMA di semua pasangan. Yang menyimpang = pasangan salah
    (tidak sinkron / corner tertukar / blur). Memakai median jadi tahan terhadap outlier."""
    _, kl, dl, rvl, tvl = cv2.calibrateCamera(objpts, ptsl, size, None, None)
    _, kr, dr, rvr, tvr = cv2.calibrateCamera(objpts, ptsr, size, None, None)
    Ts, rots = [], []
    for a1, b1, a2, b2 in zip(rvl, tvl, rvr, tvr):
        Rl, Rr = cv2.Rodrigues(a1)[0], cv2.Rodrigues(a2)[0]
        Rrel = Rr @ Rl.T
        Ts.append((b2.reshape(3) - Rrel @ b1.reshape(3)))
        rots.append(cv2.Rodrigues(Rrel)[0].ravel())
    Ts, rots = np.array(Ts), np.array(rots)
    Tm, Rm = np.median(Ts, axis=0), np.median(rots, axis=0)
    dT = np.linalg.norm(Ts - Tm, axis=1)
    dR = np.degrees(np.linalg.norm(rots - Rm, axis=1))
    tolT = max(0.5, 4 * 1.4826 * np.median(dT))
    tolR = max(1.0, 4 * 1.4826 * np.median(dR))
    keep = [i for i in range(len(dT)) if dT[i] <= tolT and dR[i] <= tolR]
    for i in range(len(dT)):
        if i not in keep:
            print(f"prefilter buang {names[i]} (selisih T {dT[i]:.2f} cm, rotasi {dR[i]:.2f} deg)")
    if len(keep) < len(dT) and len(keep) >= 8:
        sel = lambda lst: [lst[i] for i in keep]
        return sel(objpts), sel(ptsl), sel(ptsr), sel(names)
    return objpts, ptsl, ptsr, names


objpts, ptsl, ptsr, names = prefilter(objpts, ptsl, ptsr, names)
MIN_PAIRS = 12
while True:
    rl, rr, rms, kl, dl, kr, dr, R, T, E, F = run(objpts, ptsl, ptsr)
    errs, _ = view_errors(kl, dl, kr, dr, R, T)
    worst = int(np.argmax(errs))
    if errs[worst] <= a.max_view_err or len(objpts) <= MIN_PAIRS:
        break
    print(f"buang {names[worst]} (error baris {errs[worst]:.2f} px), sisa {len(objpts) - 1}")
    for lst in (objpts, ptsl, ptsr, names):
        lst.pop(worst)
if errs.max() > a.max_view_err:
    print("\n!!! PERINGATAN: kalibrasi MASIH JELEK. Jangan dipakai. Ambil ulang gambar chessboard "
          "(papan rata, diam saat spasi, tajam/tidak blur, variasi sudut & jarak).\n")

errs, (R1, R2, P1, P2, Q) = view_errors(kl, dl, kr, dr, R, T)
baseline = float(np.linalg.norm(T))
f = P1[0, 0]
report = [
    f"Jumlah pasangan dipakai : {len(objpts)}",
    f"Ukuran gambar           : {size}",
    f"RMS kiri / kanan / stereo : {rl:.4f} / {rr:.4f} / {rms:.4f} px",
    f"Baseline |T|            : {baseline:.3f} cm   (T = {T.ravel().round(3)})",
    f"Focal setelah rectify   : {f:.2f} px",
    f"Error baris (|yL-yR|) setelah rectify: rata2 {errs.mean():.3f} px, maks {errs.max():.3f} px",
]
if T[0, 0] > 0:
    report.append("!!! PERINGATAN: T_x positif -> kamera kiri & kanan TERTUKAR. "
                  "Jalankan ulang dengan opsi --swap (dan pakai --swap juga di 04_measure.py).")
print("\n".join(report))
for n, e in zip(names, errs):
    print(f"  {n}: {e:.3f} px")
open("rectification_report.txt", "w").write("\n".join(report) + "\n")

save_calibration(a.out, size, mtx_left=kl, dist_left=dl, mtx_right=kr, dist_right=dr,
                 R=R, T=T, E=E, F=F, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
                 rms_stereo=rms, baseline_cm=baseline)
print("tersimpan:", a.out)


m1 = cv2.initUndistortRectifyMap(kl, dl, R1, P1, size, cv2.CV_32FC1)
m2 = cv2.initUndistortRectifyMap(kr, dr, R2, P2, size, cv2.CV_32FC1)
il, ir = cv2.imread(lf[0]), cv2.imread(rf[0])
before = cv2.hconcat([il, ir])
after = cv2.hconcat([cv2.remap(il, *m1, cv2.INTER_LINEAR), cv2.remap(ir, *m2, cv2.INTER_LINEAR)])
for img in (before, after):
    for y in range(20, size[1], 40):
        cv2.line(img, (0, y), (img.shape[1], y), (0, 255, 0), 1)
cv2.putText(before, "SEBELUM rectification", (10, 25), 0, 0.7, (0, 0, 255), 2)
cv2.putText(after, "SESUDAH rectification", (10, 25), 0, 0.7, (0, 0, 255), 2)
cv2.imwrite("rectification_demo.png", cv2.vconcat([before, after]))
print("tersimpan: rectification_demo.png")
