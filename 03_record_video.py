"""Rekam video stereo -> satu file side-by-side (kiri | kanan), 1 frame = 1 pasangan sinkron.
R = mulai/stop rekam, Q = keluar.

contoh: python 03_record_video.py --left 3 --right 4 --out video_stereo.avi
PENTING: kamera TIDAK BOLEH digeser/diputar sejak kalibrasi (posisi relatif harus sama).
"""
import argparse, time
import cv2
from common import open_cam, read_pair

ap = argparse.ArgumentParser()
ap.add_argument("--left", type=int, default=3)
ap.add_argument("--right", type=int, default=4)
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--height", type=int, default=480)
ap.add_argument("--fps", type=float, default=20)
ap.add_argument("--backend", default="auto", choices=["auto", "dshow", "msmf", "v4l2", "avf"])
ap.add_argument("--out", default="video_stereo.avi")
a = ap.parse_args()

cl = open_cam(a.left, a.width, a.height, a.backend)
cr = open_cam(a.right, a.width, a.height, a.backend)
writer, rec, t0, n = None, False, time.time(), 0
while True:
    fl, fr = read_pair(cl, cr)
    if fl is None:
        break
    assert fl.shape == fr.shape == (a.height, a.width, 3), f"ukuran frame {fl.shape}, {fr.shape}"
    both = cv2.hconcat([fl, fr])
    if rec:
        writer.write(both); n += 1
    view = both.copy()
    cv2.putText(view, "REC" if rec else "STANDBY (R = rekam)", (10, 25), 0, 0.7,
                (0, 0, 255) if rec else (0, 255, 0), 2)
    cv2.imshow("rekam stereo", view)
    k = cv2.waitKey(1) & 0xFF
    if k == ord('r'):
        if not rec:
            writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"MJPG"), a.fps, (a.width * 2, a.height))
            rec, t0, n = True, time.time(), 0
        else:
            rec = False; writer.release()
            print(f"selesai: {n} frame, {n / (time.time() - t0):.1f} fps nyata (set --fps mendekati ini)")
    if k == ord('q'):
        break
if writer is not None and rec:
    writer.release()
cl.release(); cr.release(); cv2.destroyAllWindows()
