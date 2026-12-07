import argparse, csv, os, time
import cv2
import numpy as np
from common import load_calibration

MODES = {
    ord('1'): ("tinggi_orang", 2, "klik puncak kepala, lalu telapak kaki"),
    ord('2'): ("objek_panjang", 2, "klik ujung-ujung sisi PANJANG objek"),
    ord('3'): ("objek_lebar", 2, "klik ujung-ujung sisi LEBAR objek"),
    ord('4'): ("objek_tinggi", 2, "klik ujung bawah & atas objek"),
    ord('5'): ("jarak", 1, "klik 1 titik (mis. dada subjek / badan objek)"),
}


class Rig:
    def __init__(self, path):
        c = load_calibration(path)
        self.size = c["size"]
        w, h = self.size
        self.mapl = cv2.initUndistortRectifyMap(c["mtx_left"], c["dist_left"], c["R1"], c["P1"], (w, h), cv2.CV_16SC2)
        self.mapr = cv2.initUndistortRectifyMap(c["mtx_right"], c["dist_right"], c["R2"], c["P2"], (w, h), cv2.CV_16SC2)
        self.maps = cv2.initUndistortRectifyMap(c["mtx_left"], c["dist_left"], None, c["mtx_left"], (w, h), cv2.CV_16SC2)
        self.Q, self.P1, self.P2 = c["Q"], c["P1"], c["P2"]
        self.f = float(self.P1[0, 0])                        
        self.f_single = float(c["mtx_left"][0, 0])            
        self.baseline = float(-self.P2[0, 3] / self.P2[0, 0])  
        if self.baseline <= 0 or self.Q[3, 2] <= 0:
            print("PERINGATAN: baseline/Q bernilai negatif -> kamera kiri & kanan kemungkinan TERTUKAR "
                  "(atau kalibrasi salah). Jalankan 02_calibrate.py dengan --swap, lalu 04_measure.py juga dengan --swap.")

    def rectify(self, l, r):
        return (cv2.remap(l, *self.mapl, cv2.INTER_LINEAR), cv2.remap(r, *self.mapr, cv2.INTER_LINEAR))

    def to3d(self, u, v, d):
        X = self.Q @ np.array([u, v, d, 1.0])
        return X[:3] / X[3]


def make_sgbm(max_disp, block=5):
    nd = int(np.ceil(max_disp / 16.0) * 16)
    return cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=block,
                                 P1=8 * block * block, P2=32 * block * block, disp12MaxDiff=1,
                                 uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                                 preFilterCap=63, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def compute_disparity(sgbm, gl, gr, scale=1.0):
    if scale != 1.0:
        gl = cv2.resize(gl, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gr = cv2.resize(gr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    d = sgbm.compute(gl, gr).astype(np.float32) / 16.0
    if scale != 1.0:
        d = cv2.resize(d, (int(gl.shape[1] / scale), int(gl.shape[0] / scale)), interpolation=cv2.INTER_NEAREST) / scale
    return d


def match_point(gl, gr, u, v, win=21, dmin=3, dmax=200):
    """Cari titik (u,v) kiri di gambar kanan SEPANJANG BARIS YANG SAMA (karena sudah rectified).
    Template matching + refine subpixel (parabola). Return disparity, skor (0..1) atau (None, skor)."""
    h, w = gl.shape
    r = win // 2
    u, v = int(round(u)), int(round(v))
    if u - r < 0 or u + r >= w or v - r < 0 or v + r >= h:
        return None, 0.0
    tpl = gl[v - r:v + r + 1, u - r:u + r + 1]
    x0 = max(0, u - dmax - r)
    x1 = min(w, u - dmin + r + 1)
    if x1 - x0 < win:
        return None, 0.0
    strip = gr[v - r:v + r + 1, x0:x1]
    res = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED)[0]
    i = int(np.argmax(res))
    score = float(res[i])
    sub = 0.0
    if 0 < i < len(res) - 1:
        a, b, c = res[i - 1], res[i], res[i + 1]
        den = a - 2 * b + c
        if abs(den) > 1e-9:
            sub = 0.5 * (a - c) / den
    ur = x0 + r + i + sub
    return float(u - ur), score


_HOG = None
_HOG_WARNED = False


def detect_person_bbox(bgr):
    """Deteksi orang pakai HOG people detector bawaan OpenCV. Return (x,y,w,h) terbesar atau None.
    Kalau build OpenCV tidak punya HOGDescriptor (mis. OpenCV 5), return None -> segmentasi
    memakai area tengah gambar (orang harus berdiri di tengah frame)."""
    global _HOG, _HOG_WARNED
    if _HOG is None:
        if not hasattr(cv2, "HOGDescriptor"):
            if not _HOG_WARNED:
                print("Info: cv2.HOGDescriptor tidak tersedia di versi OpenCV ini -> "
                      "deteksi orang pakai area tengah frame (berdiri di TENGAH gambar).")
                _HOG_WARNED = True
            return None
        _HOG = cv2.HOGDescriptor()
        _HOG.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    rects, _ = _HOG.detectMultiScale(bgr, winStride=(8, 8), padding=(8, 8), scale=1.05)
    if len(rects) == 0:
        return None
    return tuple(int(v) for v in max(rects, key=lambda r: r[2] * r[3]))


def estimate_body_disparity(disp, region, max_disp):
    """Cari disparity BADAN: puncak histogram disparity TERDEKAT (disparity terbesar) yang cukup besar.
    Orang = objek vertikal (disparity seragam, area besar); lantai menyebar ke banyak disparity (tiap bin kecil);
    dinding di belakang punya disparity lebih kecil."""
    x0, x1, y0, y1 = region
    sub = disp[y0:y1, x0:x1]
    v = sub[(sub > 3) & (sub < max_disp)]
    if v.size < 500:
        return None
    hist, edges = np.histogram(v, bins=np.arange(3, max_disp + 1, 1.0))
    sm = np.convolve(hist, np.ones(3), mode="same")           
    thr = max(0.25 * sm.max(), 1500)
    cand = np.nonzero(sm >= thr)[0]
    if cand.size == 0:
        return None
    k = int(cand.max())                                      
    lo, hi = edges[max(k - 1, 0)], edges[min(k + 2, len(edges) - 1)]
    sel = v[(v >= lo) & (v <= hi)]
    return float(np.median(sel)) if sel.size else None


def segment_person(disp, bbox=None, max_disp=192, rig=None):
    """Pisahkan orang dari background pakai disparity.
    1) d0 = disparity badan (dari bbox HOG kalau ada, kalau tidak dari histogram area tengah frame)
    2) mask = piksel dengan disparity dekat d0 -> komponen terhubung yang memuat titik tengah
    3) pangkas baris lantai: baris yang terlalu lebar atau disparity mediannya menjauh dari d0
    Return (mask_bool, d0) atau (None, None)."""
    H, W = disp.shape
    valid = (disp > 3) & (disp < max_disp)
    if bbox is not None:
        x, y, w, h = bbox
        cx0, cx1 = max(x + int(0.3 * w), 0), x + int(0.7 * w)
        cy0, cy1 = max(y + int(0.25 * h), 0), y + int(0.65 * h)
        core = disp[cy0:cy1, cx0:cx1][valid[cy0:cy1, cx0:cx1]]
        if core.size < 50:
            return None, None
        d0 = float(np.median(core))
    else:
        cx0, cx1, cy0, cy1 = int(0.30 * W), int(0.70 * W), int(0.10 * H), int(0.90 * H)
        d0 = estimate_body_disparity(disp, (cx0, cx1, cy0, cy1), max_disp)
        if d0 is None:
            return None, None
    tol = max(1.5, 0.05 * d0)
    mask = (valid & (np.abs(disp - d0) < tol)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None, None
    ref = (min(max(int((cy0 + cy1) / 2), 0), H - 1), min(max(int((cx0 + cx1) / 2), 0), W - 1))
    k = lab[ref]
    if k == 0:   
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = lab == k

    
    rows = np.nonzero(comp.any(axis=1))[0]
    cm_per_px = None
    if rig is not None:
        cm_per_px = (rig.f * rig.baseline / d0) / rig.f         
    ok = np.zeros(H, bool)
    for r in rows:
        xs = np.nonzero(comp[r])[0]
        rm = np.median(disp[r][comp[r]])
        good = abs(rm - d0) <= max(1.0, 0.04 * d0)
        if cm_per_px is not None:
            good &= (xs.max() - xs.min() + 1) * cm_per_px <= 100.0   
        ok[r] = good
    mid = int(np.clip((cy0 + cy1) // 2, 0, H - 1))
    if not ok[mid]:
        cand = np.nonzero(ok)[0]
        if cand.size == 0:
            return None, None
        mid = int(cand[np.argmin(np.abs(cand - mid))])
    r0 = r1 = mid
    while r0 - 1 >= 0 and ok[r0 - 1]:
        r0 -= 1
    while r1 + 1 < H and ok[r1 + 1]:
        r1 += 1

    cols = np.nonzero(comp[r0:r1 + 1].any(axis=0))[0]
    xa, xb = int(cols.min()), int(cols.max())
    xc0, xc1 = xa + int(0.35 * (xb - xa)), xa + int(0.65 * (xb - xa)) + 1
  
    gap, r = 0, r0 - 1
    while r >= 0 and gap <= 15:
        if comp[r, max(xa - 10, 0):xb + 11].any():
            r0, gap = r, 0
        else:
            gap += 1
        r -= 1
    dtol = max(0.4, 0.015 * d0)
    r = r1 + 1
    while r < H:
        row = disp[r, xc0:xc1]
        v = row[(row > 3) & (row < max_disp)]
        if v.size < 0.3 * (xc1 - xc0) or np.median(v) > d0 + dtol:
            break
        r += 1
    r1 = r - 1
    out = np.zeros_like(comp)
    out[r0:r1 + 1, xa:xb + 1] = comp[r0:r1 + 1, xa:xb + 1]
    return out, d0


def refine_head(bgr, comp, disp, d0):
    """Pulihkan kepala/rambut yang tidak punya disparity valid, pakai GrabCut (OpenCV saja) pada area di atas siluet.
    Disparity 'jauh dari badan' = pasti background; badan = pasti foreground; sisanya diputuskan warna."""
    H, W = comp.shape
    ys, xs = np.nonzero(comp)
    if ys.size < 500 or not hasattr(cv2, "grabCut"):
        return comp
    y0, y1 = int(ys.min()), int(ys.max())
    xa, xb = (int(v) for v in np.percentile(xs, [2, 98]))
    hgt = y1 - y0
    up = int(0.30 * hgt)
    ry0 = max(0, y0 - up)
    if y0 - ry0 < 8:
        return comp
    pad = int(0.4 * (xb - xa))
    rx0, rx1 = max(0, xa - pad), min(W, xb + pad)
    ry1 = min(H, y0 + int(0.35 * hgt))
    roi = np.ascontiguousarray(bgr[ry0:ry1, rx0:rx1])
    c = comp[ry0:ry1, rx0:rx1]
    dd = disp[ry0:ry1, rx0:rx1]
    gc = np.full(c.shape, cv2.GC_PR_BGD, np.uint8)
    far = (dd > 3) & (np.abs(dd - d0) > max(3.0, 0.15 * d0))
    gc[far] = cv2.GC_BGD
    cxm, half = (xa + xb) // 2 - rx0, max(int(0.22 * (xb - xa)), 8)
    strip = np.zeros(c.shape, bool)
    strip[: y0 - ry0, max(cxm - half, 0):cxm + half] = True      
    gc[strip & ~far] = cv2.GC_PR_FGD
    gc[c.astype(bool)] = cv2.GC_PR_FGD
    gc[cv2.erode(c.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)] = cv2.GC_FGD
    try:
        cv2.grabCut(roi, gc, None, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return comp
    fg = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab = cv2.connectedComponents(fg)
    core = cv2.erode(c.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
    if not core.any():
        return comp
    keep = np.isin(lab, np.unique(lab[core & (lab > 0)]))
    out = comp.copy()
    top_limit = y0 - int(0.28 * hgt)                                
    add = np.zeros_like(comp)
    add[ry0:ry1, rx0:rx1] = keep
    add[:max(top_limit, 0)] = False
    add[:, :max(xa - pad // 2, 0)] = False
    add[:, xb + pad // 2:] = False
    return out | add


def person_height(rig, mask, disp, d0):
    """Titik kepala (baris teratas mask) & kaki (baris terbawah) -> 3D -> tinggi (cm)."""
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    if ys.size < 500:
        return None
    ytop, ybot = int(np.percentile(ys, 0.3)), int(np.percentile(ys, 99.7))
    band = max(3, int(0.02 * (ybot - ytop)))
    ut = float(np.median(xs[ys < ytop + band])); ub = float(np.median(xs[ys > ybot - band]))

    def disp_at(u, v):
        u, v = int(u), int(v)
        win = disp[max(v - 8, 0):v + 9, max(u - 8, 0):u + 9]
        m = mask[max(v - 8, 0):v + 9, max(u - 8, 0):u + 9] & (win > 3)
        return float(np.median(win[m])) if m.sum() > 10 else d0

    dt, db = disp_at(ut, ytop + band), disp_at(ub, ybot - band)
    pt, pb = rig.to3d(ut, ytop, dt), rig.to3d(ub, ybot, db)
    return dict(head=(ut, ytop), feet=(ub, ybot), d_head=dt, d_feet=db, p_head=pt, p_feet=pb,
                height=float(np.linalg.norm(pt - pb)), feet_cut=bool(ybot >= H - 3), head_cut=bool(ytop <= 2))


def pixel_dist_single(p1, p2):
    return float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))


class ResultStore:
   
    HEADER = ["video", "frame", "nama", "d1", "d2", "z1_cm", "z2_cm", "stereo_cm", "single_cm"]

    def __init__(self, path):
        self.path, self.rows, self.session = path, [], []
        if os.path.exists(path):
            with open(path, newline="") as f:
                rd = list(csv.reader(f))
            self.rows = [r for r in rd[1:] if r]
        self._save()

    def _save(self):
        try:
            with open(self.path, "w", newline="") as f:
                csv.writer(f).writerows([self.HEADER] + self.rows)
            return True
        except PermissionError:
            print(f"!!! Tidak bisa menulis {self.path}: tutup dulu kalau file sedang dibuka di Excel.")
            return False

    def add(self, row):
        row = [str(v) for v in row]
        self.rows.append(row)
        self.session.append(row)
        self._save()

    def undo(self):
       
        if not self.session:
            return None
        row = self.session.pop()
        for i in range(len(self.rows) - 1, -1, -1):
            if self.rows[i] is row:
                del self.rows[i]
                break
        self._save()
        return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--calib", default="stereo_calibration.yaml")
    ap.add_argument("--max-disp", type=int, default=192)
    ap.add_argument("--disp-scale", type=float, default=1.0, help="0.5 = SGBM di resolusi setengah (lebih cepat)")
    ap.add_argument("--single-z", type=float, default=None,
                    help="jarak kamera-subjek (cm) yang diukur manual, dipakai utk estimasi SINGLE camera")
    ap.add_argument("--min-score", type=float, default=0.6, help="skor minimal template matching")
    ap.add_argument("--csv", default="results.csv")
    ap.add_argument("--allow-cut", action="store_true",
                    help="simpan juga hasil tombol A yang kakinya terpotong frame, dengan label tinggi_orang_auto_terpotong")
    ap.add_argument("--swap", action="store_true",
                    help="tukar sisi kiri/kanan video (HARUS sama dengan opsi --swap saat kalibrasi)")
    ap.add_argument("--bench", action="store_true", help="tanpa GUI: ukur FPS stereo vs single")
    a = ap.parse_args()

    rig = Rig(a.calib)
    cap = cv2.VideoCapture(a.video)
    assert cap.isOpened(), "video tidak bisa dibuka"
    W, H = rig.size
    sgbm = make_sgbm(a.max_disp)
    print(f"baseline {rig.baseline:.2f} cm | focal {rig.f:.1f} px | ukuran {W}x{H}")

    if a.bench:
        return bench(cap, rig, sgbm, a)

    state = dict(mode=None, pts=[], pts3=[], pts_r=[], ds=[], paused=False, show_disp=True, epi=True,
                 clicked=None, auto=None, mask=None, last_msg="pilih mode: tekan 1-5", fps=0.0)
    store = ResultStore(a.csv)

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN and x < W and state["mode"] is not None:
            state["clicked"] = (x, y)

    cv2.namedWindow("stereo (kiri | kanan)")
    cv2.setMouseCallback("stereo (kiri | kanan)", on_mouse)
    frame_idx, bgr_l, bgr_r, disp = -1, None, None, None
    t_prev = time.perf_counter()

    while True:
        advance = (not state["paused"]) or state.get("step", False)
        state["step"] = False
        if advance or bgr_l is None:
            ok, raw = cap.read()
            if not ok:
                state["paused"] = True
                state["last_msg"] = "video selesai (Q untuk keluar)"
                if bgr_l is None:
                    break
            else:
                frame_idx += 1
                state["auto"], state["mask"] = None, None
                assert raw.shape[1] == 2 * W and raw.shape[0] == H, \
                    f"ukuran video {raw.shape[1]}x{raw.shape[0]} != 2x{W} x {H} (sesuai kalibrasi)"
                half_l, half_r = (raw[:, W:], raw[:, :W]) if a.swap else (raw[:, :W], raw[:, W:])
                bgr_l, bgr_r = rig.rectify(half_l, half_r)
                gl, gr = cv2.cvtColor(bgr_l, cv2.COLOR_BGR2GRAY), cv2.cvtColor(bgr_r, cv2.COLOR_BGR2GRAY)
                if state["show_disp"]:
                    disp = compute_disparity(sgbm, gl, gr, a.disp_scale)

      
        if state["clicked"] is not None:
            u, v = state["clicked"]; state["clicked"] = None
            state["paused"] = True
            name, npts, _ = state["mode"]
            d, score = match_point(gl, gr, u, v, dmax=a.max_disp)
            if d is None or score < a.min_score or d <= 0:
                state["last_msg"] = f"gagal match (skor {score:.2f}); klik titik lain yang lebih bertekstur"
            else:
                p3 = rig.to3d(u, v, d)
                state["pts"].append((u, v)); state["pts3"].append(p3)
                state["pts_r"].append((u - d, v)); state.setdefault("ds", []).append(d)
                state["last_msg"] = f"titik {len(state['pts'])}: d={d:.2f}px  Z={p3[2]:.1f}cm  skor={score:.2f}"
                if len(state["pts"]) == npts:
                    if npts == 2:
                        size_st = float(np.linalg.norm(state["pts3"][0] - state["pts3"][1]))
                        px = pixel_dist_single(state["pts"][0], state["pts"][1])
                        size_si = px * a.single_z / rig.f if a.single_z else float("nan")
                        z1, z2 = state["pts3"][0][2], state["pts3"][1][2]
                        store.add([os.path.basename(a.video), frame_idx, name, *np.round(state["ds"], 3),
                                     round(z1, 2), round(z2, 2), round(size_st, 2), round(size_si, 2)])
                        state["last_msg"] = f"{name}: stereo={size_st:.1f}cm | single={size_si:.1f}cm | Z={(z1+z2)/2:.0f}cm | X = batalkan"
                    else:
                        z = float(state["pts3"][0][2])
                        store.add([os.path.basename(a.video), frame_idx, name, round(state["ds"][0], 3), "",
                                     round(z, 2), "", round(z, 2), ""])
                        state["last_msg"] = f"jarak {z:.1f} cm (d={state['ds'][0]:.2f}px) | X = batalkan"
                    print(f"[frame {frame_idx}] {state['last_msg']}")
                    state["pts"], state["pts3"], state["pts_r"], state["ds"] = [], [], [], []
                    state["done_lines"] = state.get("done_lines", [])

      
        vis_l, vis_r = bgr_l.copy(), bgr_r.copy()
        view = cv2.hconcat([vis_l, vis_r])
        if state["epi"]:
            for y in range(20, H, 40):
                cv2.line(view, (0, y), (2 * W, y), (0, 255, 0), 1)
        for (p, pr) in zip(state["pts"], state["pts_r"]):
            cv2.circle(view, (int(p[0]), int(p[1])), 4, (0, 0, 255), -1)
            cv2.circle(view, (int(pr[0]) + W, int(pr[1])), 4, (0, 0, 255), -1)
        if state["mask"] is not None and state["auto"] is not None:
            ov = view[:, :W]
            ov[state["mask"]] = (0.6 * ov[state["mask"]] + 0.4 * np.array([255, 128, 0])).astype(np.uint8)
            res, bbox = state["auto"]
            if bbox is not None:
                bx, by, bw, bh = bbox
                cv2.rectangle(view, (bx, by), (bx + bw, by + bh), (255, 255, 0), 1)
            cv2.line(view, tuple(map(int, res["head"])), tuple(map(int, res["feet"])), (0, 255, 255), 2)
            cv2.circle(view, tuple(map(int, res["head"])), 5, (0, 0, 255), -1)
            cv2.circle(view, tuple(map(int, res["feet"])), 5, (0, 0, 255), -1)
        if len(state["pts"]) == 2:
            cv2.line(view, tuple(map(int, state["pts"][0])), tuple(map(int, state["pts"][1])), (0, 0, 255), 2)

        now = time.perf_counter()
        inst = 1.0 / max(now - t_prev, 1e-6); t_prev = now
        state["fps"] = inst if state["fps"] == 0 else 0.9 * state["fps"] + 0.1 * inst
        hint = state["mode"][2] if state["mode"] else "A = tinggi otomatis, 1-5 = manual"
        mname = state["mode"][0] if state["mode"] else "-"
        cv2.rectangle(view, (0, 0), (2 * W, 62), (0, 0, 0), -1)
        cv2.putText(view, f"FPS {state['fps']:.1f} | frame {frame_idx} | mode: {mname} | {hint}", (8, 20), 0, 0.5, (0, 255, 255), 1)
        cv2.putText(view, state["last_msg"], (8, 48), 0, 0.55, (255, 255, 255), 1)
        cv2.imshow("stereo (kiri | kanan)", view)

        if state["show_disp"] and disp is not None:
            dv = np.clip(disp, 0, a.max_disp) / a.max_disp * 255
            dv = cv2.applyColorMap(dv.astype(np.uint8), cv2.COLORMAP_JET)
            dv[disp <= 0] = 0
            cv2.imshow("disparity", dv)

        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        elif k == ord(' '):
            state["paused"] = not state["paused"]
        elif k == ord('n'):
            state["step"] = True
        elif k == ord('d'):
            state["show_disp"] = not state["show_disp"]
            if not state["show_disp"]:
                cv2.destroyWindow("disparity")
        elif k == ord('e'):
            state["epi"] = not state["epi"]
        elif k == ord('a'):
            state["paused"] = True
            dsp = compute_disparity(sgbm, gl, gr, a.disp_scale) if disp is None else disp
            bbox = detect_person_bbox(bgr_l)
            mask, d0 = segment_person(dsp, bbox, a.max_disp, rig)
            if mask is not None:
                mask = refine_head(bgr_l, mask, dsp, d0)
            res = person_height(rig, mask, dsp, d0) if mask is not None else None
            if res is None:
                state["auto"], state["mask"] = None, None
                state["last_msg"] = "orang tidak ketemu: berdiri lebih dekat/tegak, cahaya cukup, atau pakai mode manual (1)"
            else:
                state["auto"], state["mask"] = (res, bbox), mask
                z = (res["p_head"][2] + res["p_feet"][2]) / 2
                px = pixel_dist_single(res["head"], res["feet"])
                size_si = px * a.single_z / rig.f if a.single_z else float("nan")
                warn = " | KAKI TERPOTONG frame, tidak valid" if res["feet_cut"] else (" | KEPALA terpotong" if res["head_cut"] else "")
                state["last_msg"] = f"tinggi orang (auto): {res['height']:.1f} cm | single {size_si:.1f} | Z={z:.0f} cm{warn}"
                save_name = None
                if not (res["feet_cut"] or res["head_cut"]):
                    save_name = "tinggi_orang_auto"
                elif a.allow_cut and not res["head_cut"]:
                    save_name = "tinggi_orang_auto_terpotong"
                    state["last_msg"] += " | disimpan sbg TERPOTONG (batas bawah)"
                if save_name:
                    state["last_msg"] += " | TERSIMPAN, X = batalkan"
                    store.add([os.path.basename(a.video), frame_idx, save_name, round(res["d_head"], 3),
                                 round(res["d_feet"], 3), round(res["p_head"][2], 2), round(res["p_feet"][2], 2),
                                 round(res["height"], 2), round(size_si, 2)])
                print(f"[frame {frame_idx}] {state['last_msg']}")
        elif k == ord('u') and state["pts"]:
            for key in ("pts", "pts3", "pts_r", "ds"):
                state[key].pop()
        elif k == ord('c'):
            state["pts"], state["pts3"], state["pts_r"], state["ds"] = [], [], [], []
            state["auto"], state["mask"] = None, None         
        elif k == ord('x'):
            row = store.undo()
            state["auto"], state["mask"] = None, None
            state["last_msg"] = (f"DIBATALKAN & dihapus dari {a.csv}: {row[2]} frame {row[1]} = {row[7]} cm"
                                 if row else "tidak ada hasil (sesi ini) yang bisa dibatalkan")
            print(state["last_msg"])
        elif k == ord('s'):
            cv2.imwrite(f"screenshot_f{frame_idx}.png", view)
        elif k == ord('f'):
            cv2.imwrite(f"frame{frame_idx}_left.png", bgr_l); cv2.imwrite(f"frame{frame_idx}_right.png", bgr_r)
            state["last_msg"] = f"tersimpan frame{frame_idx}_left.png / _right.png (gambar bersih, tanpa overlay)"
        elif k in MODES:
            state["mode"] = MODES[k]
            state["pts"], state["pts3"], state["pts_r"], state["ds"] = [], [], [], []
            state["paused"] = True
            state["last_msg"] = f"mode {MODES[k][0]}: {MODES[k][2]}"

    cap.release(); cv2.destroyAllWindows()


def bench(cap, rig, sgbm, a):
    """FPS pipeline stereo (remap 2 gambar + SGBM) vs single (undistort 1 gambar)."""
    W, H = rig.size
    t_st = t_si = 0.0
    n = 0
    while True:
        ok, raw = cap.read()
        if not ok:
            break
        l, r = (raw[:, W:], raw[:, :W]) if a.swap else (raw[:, :W], raw[:, W:])
        t0 = time.perf_counter()
        rl, rr = rig.rectify(l, r)
        compute_disparity(sgbm, cv2.cvtColor(rl, cv2.COLOR_BGR2GRAY), cv2.cvtColor(rr, cv2.COLOR_BGR2GRAY), a.disp_scale)
        t1 = time.perf_counter()
        cv2.remap(l, *rig.maps, cv2.INTER_LINEAR)
        t2 = time.perf_counter()
        t_st += t1 - t0; t_si += t2 - t1; n += 1
    print(f"{n} frame")
    print(f"STEREO (rectify + SGBM, disp-scale {a.disp_scale}) : {n / t_st:.1f} FPS ({1000 * t_st / n:.1f} ms/frame)")
    print(f"SINGLE (undistort 1 kamera)                       : {n / t_si:.1f} FPS ({1000 * t_si / n:.1f} ms/frame)")


if __name__ == "__main__":
    main()