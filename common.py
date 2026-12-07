import sys
import cv2
import numpy as np

BACKENDS = {
    "auto": None,
    "dshow": getattr(cv2, "CAP_DSHOW", None),   
    "msmf": getattr(cv2, "CAP_MSMF", None),     
    "v4l2": getattr(cv2, "CAP_V4L2", None),     
    "avf": getattr(cv2, "CAP_AVFOUNDATION", None),  
}


def open_cam(index, width=640, height=480, backend="auto", fps=30):
    api = BACKENDS.get(backend)
    cap = cv2.VideoCapture(index) if api is None else cv2.VideoCapture(index, api)
    if not cap.isOpened():
        sys.exit(f"Kamera index {index} tidak bisa dibuka (backend={backend}).")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    aw, ah = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Kamera {index}: {aw}x{ah} @ {cap.get(cv2.CAP_PROP_FPS):.0f} fps")
    if (aw, ah) != (width, height):
        print(f"  PERINGATAN: kamera {index} tidak mendukung {width}x{height}, kalibrasi harus pakai ukuran yang sama!")
    return cap


def read_pair(cap_l, cap_r):
    
    if not (cap_l.grab() and cap_r.grab()):
        return None, None
    ok_l, fl = cap_l.retrieve()
    ok_r, fr = cap_r.retrieve()
    if not (ok_l and ok_r):
        return None, None
    return fl, fr


KEYS = ["mtx_left", "dist_left", "mtx_right", "dist_right", "R", "T", "E", "F",
        "R1", "R2", "P1", "P2", "Q"]


def save_calibration(path, size, **mats):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_WRITE)
    for k in KEYS:
        fs.write(k, np.asarray(mats[k], dtype=np.float64))
    fs.write("image_size", np.array(size, dtype=np.float64).reshape(2, 1))
    for k, v in mats.items():          
        if k not in KEYS:
            fs.write(k, float(v))
    fs.release()


def load_calibration(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        sys.exit(f"Tidak bisa membuka {path}")
    c = {k: fs.getNode(k).mat() for k in KEYS}
    c["size"] = tuple(int(x) for x in fs.getNode("image_size").mat().ravel())
    fs.release()
    return c
