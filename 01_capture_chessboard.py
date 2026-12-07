import argparse, os, time
import cv2
from common import open_cam, read_pair

ap = argparse.ArgumentParser()
ap.add_argument("--left", type=int, default=3)
ap.add_argument("--right", type=int, default=4)
ap.add_argument("--cols", type=int, default=9, help="sudut dalam horizontal")
ap.add_argument("--rows", type=int, default=6, help="sudut dalam vertikal")
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--height", type=int, default=480)
ap.add_argument("--backend", default="auto", choices=["auto", "dshow", "msmf", "v4l2", "avf"])
ap.add_argument("--out", default="calib_images")
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
cl = open_cam(a.left, a.width, a.height, a.backend)
cr = open_cam(a.right, a.width, a.height, a.backend)
pattern = (a.cols, a.rows)
flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
n = len([f for f in os.listdir(a.out) if f.startswith("left_")])
last = 0
print("SPASI = simpan, Q = selesai. Target minimal 25 pasangan, variasi posisi/sudut/jarak.")

while True:
    fl, fr = read_pair(cl, cr)
    if fl is None:
        break
    gl, gr = cv2.cvtColor(fl, cv2.COLOR_BGR2GRAY), cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    okl, cl_pts = cv2.findChessboardCorners(gl, pattern, flags)
    okr, cr_pts = cv2.findChessboardCorners(gr, pattern, flags)
    vl, vr = fl.copy(), fr.copy()
    if okl: cv2.drawChessboardCorners(vl, pattern, cl_pts, okl)
    if okr: cv2.drawChessboardCorners(vr, pattern, cr_pts, okr)
    both = okl and okr
    view = cv2.hconcat([vl, vr])
    cv2.putText(view, f"tersimpan: {n}  | {'SIAP (spasi)' if both else 'chessboard belum terdeteksi di kedua kamera'}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if both else (0, 0, 255), 2)
    cv2.imshow("kiri | kanan", view)
    k = cv2.waitKey(1) & 0xFF
    if k == ord('q'):
        break
    if k == ord(' ') and both and time.time() - last > 0.5:
        cv2.imwrite(os.path.join(a.out, f"left_{n:03d}.png"), fl)   
        cv2.imwrite(os.path.join(a.out, f"right_{n:03d}.png"), fr)
        n += 1
        last = time.time()
        print("simpan pasangan", n)

cl.release(); cr.release(); cv2.destroyAllWindows()
