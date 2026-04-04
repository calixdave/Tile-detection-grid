import cv2
import numpy as np
import os
import sys
import time
import traceback
import joblib
import json
import tempfile
import subprocess
from collections import defaultdict, Counter

# =============================================================================
# DEBUG
# =============================================================================
DEBUG_MODE = False
DEBUG_SAVE_TEST_FRAME = False
DEBUG_TEST_FRAME_PATH = os.path.join(os.path.expanduser("~"), "Downloads", "test_frame.jpg")

ARUCO_DEBUG_USE_SUBPROCESS = True
ARUCO_PROBE_VERBOSE = False
ARUCO_DEBUG_TMP_DIR = os.path.join(os.path.expanduser("~"), "Downloads", "aruco_debug_tmp")
os.makedirs(ARUCO_DEBUG_TMP_DIR, exist_ok=True)



def dbg(tag, *parts):
    if DEBUG_MODE:
        print(f"DEBUG {tag}: - grid_program_pi_runtime_still_capture_fixed_v2.py:29", *parts, flush=True)


def dbg_exc(tag):
    if DEBUG_MODE:
        print(f"DEBUG {tag}: EXCEPTION - grid_program_pi_runtime_still_capture_fixed_v2.py:34", flush=True)
        traceback.print_exc()
        sys.stdout.flush()


# =============================================================================
# TERMINAL-ONLY FAST SCAN + MATCH 9x10
# LINUX / RASPBERRY PI RUNTIME VERSION
# - no OpenCV windows
# - no live preview loop
# - still-frame burst capture after each Enter press
# - Linux-safe paths
# - Pi-safe camera backend
# - safe ArUco compatibility for older/newer OpenCV builds
# =============================================================================

# ------------------------------
# CAMERA / PROCESSING
# ------------------------------
CAMERA_INDEX = 0
CAMERA_FRAME_WIDTH = 800
CAMERA_FRAME_HEIGHT = 600
CAMERA_FPS = 30
PROCESS_WIDTH = 800

USE_CENTER_CROP = True
CENTER_CROP_FRAC = 0.68

CAPTURE_FRAMES_PER_HEADING = 4
CAPTURE_WARMUP_FRAMES = 2
CAPTURE_SLEEP_BETWEEN = 0.08
FRAME_SAMPLE_RATE = 1

# ------------------------------
# LOCAL ROBOT DIRECTIONS
# ------------------------------
LOCAL_DIRECTIONS_CW = ["FRONT", "RIGHT", "BACK", "LEFT"]
HEADING_TO_CELLS = {
    "FRONT": [(-1, +1), (0, +1), (+1, +1)],
    "RIGHT": [(+1, +1), (+1, 0), (+1, -1)],
    "BACK":  [(+1, -1), (0, -1), (-1, -1)],
    "LEFT":  [(-1, -1), (-1, 0), (-1, +1)],
}

# ------------------------------
# ROI for closest row
# ------------------------------
ROI_TOP_FRAC = 0.62
ROI_BOT_FRAC = 0.93

SLOT_PAD_X_FRAC_COLOR = 0.025
SLOT_PAD_Y_FRAC_COLOR = 0.07

SLOT_PAD_X_FRAC_OBJ = 0.005
SLOT_PAD_Y_FRAC_OBJ = 0.01
OBJ_EXPAND_X_FRAC = 0.08
OBJ_EXPAND_Y_FRAC = 0.08

# ------------------------------
# PATHS (LINUX / PI)
# ------------------------------
HOME_DIR = os.path.expanduser("~")
BASE_DIR = os.path.join(HOME_DIR, "Downloads")
MODEL_PATH = os.path.join(BASE_DIR, "tile_color_model.joblib")
OUTPUT_TXT_PATH = os.path.join(BASE_DIR, "scan_result_letters.txt")

# ------------------------------
# MODEL / UNKNOWN REJECTION
# ------------------------------
CONF_THRESH = 0.45
PATCH_CONF_MIN = 0.35
PATCH_WIN_FRAC = 0.28
SLOT_VOTE_FRACTION_MIN = 0.45
USE_NORMALIZE_LIGHTING = False

REGION_CONF_MIN = 0.55
TOP2_MARGIN_MIN = 0.18
PATCH_MIN_ACCEPTS = 3
HEADING_VOTE_MIN_FRAC = 0.50

DARK_V_MAX = 60
LOW_S_MAX = 40
WHITE_V_MIN = 190
FLAT_V_STD_MAX = 18

ALLOW_ROTATIONS = True
ALLOW_REFLECTIONS = False
MIN_KNOWN_NEIGHBORS = 6

# ------------------------------
# OBJECT STATES / ARUCO
# ------------------------------
STATE_UNKNOWN = 0
STATE_EMPTY   = 1
STATE_OBS     = 2
STATE_TARGET  = 3

TARGET_IDS   = {0}
OBSTACLE_IDS = {1}
ARUCO_DICT_NAME = "DICT_4X4_50"
MIN_STRONG_MARKER_HITS = 2

# ------------------------------
# BIG GRID (9x10) = COLOR ONLY
# ------------------------------
BIG_GRID = [
    ['B','Y','R','G','B','Y','Y','M','P','Y'],
    ['B','R','R','Y','P','B','R','R','M','M'],
    ['Y','G','B','B','G','G','Y','M','M','M'],
    ['R','B','P','G','M','Y','P','B','Y','P'],
    ['R','M','M','G','P','Y','G','M','Y','R'],
    ['G','P','G','R','B','P','G','Y','M','R'],
    ['R','B','G','P','M','G','Y','B','R','G'],
    ['R','P','B','P','M','M','R','Y','M','Y'],
    ['B','M','G','B','B','P','Y','P','Y','R'],
]

COLOR_TO_LETTER = {
    "BLUE": "B",
    "GREEN": "G",
    "RED": "R",
    "YELLOW": "Y",
    "PINK": "M",
    "PURPLE": "P",
    "UNK": "?",
    "UNKNOWN": "?",
    "AGENT": "A",
}


# =============================================================================
# Utilities
# =============================================================================
def resize_keep_aspect(frame, target_w):
    h, w = frame.shape[:2]
    if w == target_w:
        return frame
    s = target_w / float(w)
    return cv2.resize(frame, (target_w, int(h * s)), interpolation=cv2.INTER_AREA)



def normalize_lighting(frame_bgr):
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.equalizeHist(l)
    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)



def open_camera(index=0):
    dbg("CAM1", "trying V4L2 backend")
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        except Exception:
            pass
        return cap

    try:
        cap.release()
    except Exception:
        pass

    dbg("CAM2", "falling back to default backend")
    cap = cv2.VideoCapture(index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    return cap



def crop_center_view(frame_bgr):
    if not USE_CENTER_CROP:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    keep_w = max(3, int(CENTER_CROP_FRAC * w))
    keep_w = min(w, keep_w)
    x1 = max(0, (w - keep_w) // 2)
    x2 = min(w, x1 + keep_w)
    return frame_bgr[:, x1:x2]



def prepare_frame(frame_bgr):
    frame = resize_keep_aspect(frame_bgr, PROCESS_WIDTH)
    frame = crop_center_view(frame)
    if USE_NORMALIZE_LIGHTING:
        frame = normalize_lighting(frame)
    return frame



def get_front_roi(frame_bgr):
    h, w = frame_bgr.shape[:2]
    y1 = int(ROI_TOP_FRAC * h)
    y2 = int(ROI_BOT_FRAC * h)
    y1 = max(0, min(h - 2, y1))
    y2 = max(y1 + 2, min(h, y2))
    return y1, y2



def split_into_slots(frame_w, y1, y2, pad_x_frac, pad_y_frac):
    pad_x = int(pad_x_frac * frame_w)
    roi_w = frame_w - 2 * pad_x
    slot_w = roi_w // 3

    pad_y = int(pad_y_frac * (y2 - y1))
    sy1 = y1 + pad_y
    sy2 = y2 - pad_y
    sy2 = max(sy1 + 2, sy2)

    slots = []
    for i in range(3):
        x1 = pad_x + i * slot_w
        x2 = pad_x + (i + 1) * slot_w
        if i > 0:
            x1 -= int(0.03 * slot_w)
        if i < 2:
            x2 += int(0.03 * slot_w)
        x1 = max(0, x1)
        x2 = min(frame_w, x2)
        slots.append((x1, sy1, x2, sy2))
    return slots



def expand_rect(x1, y1, x2, y2, w, h, fx, fy):
    rw = x2 - x1
    rh = y2 - y1
    ex = int(fx * rw)
    ey = int(fy * rh)
    return (
        max(0, x1 - ex),
        max(0, y1 - ey),
        min(w, x2 + ex),
        min(h, y2 + ey),
    )



def state_char(s):
    return {
        STATE_UNKNOWN: "?",
        STATE_EMPTY:   "E",
        STATE_OBS:     "O",
        STATE_TARGET:  "T",
    }.get(int(s), "?")


# =============================================================================
# Model loading / validation
# =============================================================================
def load_model_bundle(model_path):
    print("Loading model bundle from: - grid_program_pi_runtime_still_capture_fixed_v2.py:296", model_path, flush=True)
    dbg("A", "enter load_model_bundle")

    bundle = joblib.load(model_path)
    dbg("B", "after joblib.load", type(bundle))

    if not isinstance(bundle, dict):
        raise RuntimeError("Expected joblib bundle dict with keys 'model' and 'classes'.")

    print("Bundle keys: - grid_program_pi_runtime_still_capture_fixed_v2.py:305", list(bundle.keys()), flush=True)
    dbg("C", "bundle keys ok")

    if "model" not in bundle:
        raise RuntimeError("Model bundle missing key: 'model'")
    if "classes" not in bundle:
        raise RuntimeError("Model bundle missing key: 'classes'")

    clf = bundle["model"]
    classes = bundle["classes"]
    dbg("D", "extracted model/classes")

    if clf is None:
        raise RuntimeError("Loaded classifier is None")
    if not hasattr(clf, "predict"):
        raise RuntimeError("Loaded classifier has no .predict()")
    if not hasattr(clf, "predict_proba"):
        raise RuntimeError("Loaded classifier has no .predict_proba()")

    if not isinstance(classes, (list, tuple, np.ndarray)):
        raise RuntimeError("Loaded classes is not list/tuple/ndarray")

    classes = [str(c).upper() for c in classes]
    dbg("E", "normalized classes", classes)

    expected_features = None
    if hasattr(clf, "support_vectors_"):
        try:
            expected_features = int(clf.support_vectors_.shape[1])
        except Exception:
            expected_features = None
    elif hasattr(clf, "n_features_in_"):
        try:
            expected_features = int(clf.n_features_in_)
        except Exception:
            expected_features = None
    dbg("F", "expected_features", expected_features)

    print("Classifier type: - grid_program_pi_runtime_still_capture_fixed_v2.py:343", type(clf), flush=True)
    print("Loaded model classes: - grid_program_pi_runtime_still_capture_fixed_v2.py:344", classes, flush=True)
    print("Has predict: - grid_program_pi_runtime_still_capture_fixed_v2.py:345", hasattr(clf, "predict"), flush=True)
    print("Has predict_proba: - grid_program_pi_runtime_still_capture_fixed_v2.py:346", hasattr(clf, "predict_proba"), flush=True)
    print("Expected features: - grid_program_pi_runtime_still_capture_fixed_v2.py:347", expected_features, flush=True)

    test_cap = None
    try:
        dbg("G", "before test camera open")
        test_cap = open_camera(CAMERA_INDEX)
        dbg("H", "after test camera open", "isOpened=", test_cap.isOpened() if test_cap else None)

        if test_cap is not None and test_cap.isOpened():
            dbg("I", "before test camera read")
            ret, frame = test_cap.read()
            dbg("J", "after test camera read", "ret=", ret, "frame_none=", frame is None)

            if ret and frame is not None:
                dbg("K", "test frame shape", frame.shape)
                dbg("L", "before test prepare_frame")
                test_prepared = prepare_frame(frame)
                dbg("M", "after test prepare_frame", "shape=", test_prepared.shape if test_prepared is not None else None)
                dbg("N", "before tiny resize")
                test_small = cv2.resize(frame, (320, 240))
                dbg("O", "after tiny resize", test_small.shape)
                if DEBUG_SAVE_TEST_FRAME:
                    dbg("P", "before imwrite", DEBUG_TEST_FRAME_PATH)
                    ok = cv2.imwrite(DEBUG_TEST_FRAME_PATH, test_small)
                    dbg("Q", "after imwrite", ok)
            else:
                dbg("R", "test camera read failed")
        else:
            dbg("S", "test camera did not open")
    except Exception:
        dbg_exc("T")
    finally:
        if test_cap is not None:
            dbg("U", "before test camera release")
            test_cap.release()
            dbg("V", "after test camera release")

    dbg("W", "load_model_bundle done")
    dbg("X", "returning classifier bundle")
    dbg("Y", "load_model_bundle exit point")
    dbg("Z", "finished load_model_bundle")
    return clf, classes, expected_features


# =============================================================================
# Color model features / unknown rejection
# =============================================================================
def region_features(region_bgr):
    if region_bgr is None or region_bgr.size == 0:
        return None
    roi = cv2.resize(region_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    feats = []
    for arr in (lab, hsv):
        flat = arr.reshape(-1, 3).astype(np.float32)
        feats.extend(flat.mean(axis=0).tolist())
        feats.extend(flat.std(axis=0).tolist())
    return np.array(feats, dtype=np.float32).reshape(1, -1)



def reject_as_unknown(region_bgr):
    if region_bgr is None or region_bgr.size == 0:
        return True
    roi = cv2.resize(region_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    mean_s = float(np.mean(s))
    mean_v = float(np.mean(v))
    std_v = float(np.std(v))
    if mean_v < DARK_V_MAX:
        return True
    if mean_s < LOW_S_MAX and std_v < FLAT_V_STD_MAX:
        return True
    if mean_s < LOW_S_MAX and mean_v > WHITE_V_MIN:
        return True
    return False



def predict_region_label_conf(region_bgr, clf, classes, expected_features=None):
    if reject_as_unknown(region_bgr):
        return "UNK", 0.0

    feats = region_features(region_bgr)
    if feats is None:
        return "UNK", 0.0

    if expected_features is not None and feats.shape[1] != expected_features:
        dbg("PF", "feature mismatch", feats.shape[1], expected_features)
        return "UNK", 0.0

    probs = clf.predict_proba(feats)[0]
    order = np.argsort(probs)[::-1]
    k1 = int(order[0])
    top1 = float(probs[k1])
    lab1 = str(classes[k1]).upper()
    if len(order) > 1:
        top2 = float(probs[int(order[1])])
    else:
        top2 = 0.0
    margin = top1 - top2
    if top1 < REGION_CONF_MIN:
        return "UNK", top1
    if margin < TOP2_MARGIN_MIN:
        return "UNK", top1
    return lab1, top1



def get_color_patches(slot_bgr):
    h, w = slot_bgr.shape[:2]
    ph = max(8, int(PATCH_WIN_FRAC * h))
    pw = max(8, int(PATCH_WIN_FRAC * w))
    patches = [
        slot_bgr[0:ph, 0:pw],
        slot_bgr[0:ph, w-pw:w],
        slot_bgr[h-ph:h, 0:pw],
        slot_bgr[h-ph:h, w-pw:w],
    ]
    strip_h = max(6, int(0.15 * h))
    strip_w = max(6, int(0.15 * w))
    patches.extend([
        slot_bgr[0:strip_h, w//4:3*w//4],
        slot_bgr[h-strip_h:h, w//4:3*w//4],
        slot_bgr[h//4:3*h//4, 0:strip_w],
        slot_bgr[h//4:3*h//4, w-strip_w:w],
    ])
    return [p for p in patches if p is not None and p.size != 0]



def predict_slot_color_multiview(slot_bgr, clf, classes, expected_features=None):
    patches = get_color_patches(slot_bgr)
    weighted = defaultdict(float)
    hits = Counter()

    for p in patches:
        lab, conf = predict_region_label_conf(p, clf, classes, expected_features)
        if lab != "UNK" and conf >= PATCH_CONF_MIN:
            weighted[lab] += conf
            hits[lab] += 1

    if weighted:
        best_lab, best_w = max(weighted.items(), key=lambda kv: kv[1])
        total_w = sum(weighted.values())
        frac = best_w / max(1e-9, total_w)
        if hits[best_lab] >= PATCH_MIN_ACCEPTS and frac >= SLOT_VOTE_FRACTION_MIN:
            return best_lab, frac

    lab_full, conf_full = predict_region_label_conf(slot_bgr, clf, classes, expected_features)
    if lab_full != "UNK" and conf_full >= CONF_THRESH:
        return lab_full, conf_full

    return "UNK", 0.0


# =============================================================================
# ArUco setup / object pipeline
# =============================================================================
def _aruco_dict_constant(name):
    if not hasattr(cv2, "aruco"):
        return None
    return getattr(cv2.aruco, name, None)



def init_aruco():
    dbg("CH1", "enter init_aruco")
    if not hasattr(cv2, "aruco"):
        dbg("CH2", "cv2.aruco missing")
        return None, None

    dict_map = {
        "DICT_4X4_50": _aruco_dict_constant("DICT_4X4_50"),
        "DICT_4X4_100": _aruco_dict_constant("DICT_4X4_100"),
        "DICT_5X5_50": _aruco_dict_constant("DICT_5X5_50"),
        "DICT_5X5_100": _aruco_dict_constant("DICT_5X5_100"),
    }
    dkey = dict_map.get(ARUCO_DICT_NAME)
    if dkey is None:
        dkey = _aruco_dict_constant("DICT_4X4_50")
    if dkey is None:
        dbg("CH3", "no supported aruco dictionary constant found")
        return None, None

    dbg("CH4", "before dictionary build")
    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        aruco_dict = cv2.aruco.getPredefinedDictionary(dkey)
    elif hasattr(cv2.aruco, "Dictionary_get"):
        aruco_dict = cv2.aruco.Dictionary_get(dkey)
    else:
        dbg("CH5", "no dictionary getter available")
        return None, None
    dbg("CH6", "after dictionary build")

    dbg("CH7", "before DetectorParameters build")
    if hasattr(cv2.aruco, "DetectorParameters"):
        params = cv2.aruco.DetectorParameters()
    elif hasattr(cv2.aruco, "DetectorParameters_create"):
        params = cv2.aruco.DetectorParameters_create()
    else:
        dbg("CH8", "no DetectorParameters API available")
        return None, None
    dbg("CH9", "after DetectorParameters build")

    # IMPORTANT FOR THIS PI DEBUG PATH:
    # Do not set extra ArUco parameter properties here, and do not build
    # cv2.aruco.ArucoDetector(...). The crash is happening after CH9 on this Pi,
    # so we return immediately with the simplest legacy-compatible objects.
    dbg("CH10", "returning legacy aruco objects only")
    return None, (aruco_dict, params)




def _aruco_probe_result_path(tag):
    safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(tag))
    return os.path.join(ARUCO_DEBUG_TMP_DIR, f"aruco_probe_{safe}.json")


def run_aruco_probe_subprocess(gray, mode_tag="base"):
    dbg("D9", f"enter run_aruco_probe_subprocess mode={mode_tag}")
    img_path = os.path.join(ARUCO_DEBUG_TMP_DIR, f"aruco_probe_{mode_tag}.png")
    result_path = _aruco_probe_result_path(mode_tag)

    try:
        ok = cv2.imwrite(img_path, gray)
        dbg("E0", f"saved probe image={ok} path={img_path}")
        if not ok:
            return [], None
    except Exception:
        dbg_exc("E1")
        return [], None

    cmd = [sys.executable, __file__, "--aruco-probe", img_path, result_path]
    dbg("E2", "running subprocess:", " ".join(cmd))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except Exception:
        dbg_exc("E3")
        return [], None

    dbg("E4", f"subprocess returncode={proc.returncode}")
    if DEBUG_MODE:
        if proc.stdout.strip():
            print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n")
        if proc.stderr.strip():
            print(proc.stderr, end="" if proc.stderr.endswith("\n") else "\n")

    if proc.returncode != 0:
        dbg("E5", f"aruco probe failed/crashed mode={mode_tag}")
        return [], None

    if not os.path.exists(result_path):
        dbg("E6", f"missing result file mode={mode_tag} path={result_path}")
        return [], None

    try:
        payload = json.loads(Path(result_path).read_text())
    except Exception:
        dbg_exc("E7")
        return [], None

    ids = payload.get("ids", None)
    corners = payload.get("corners_count", 0)
    dbg("E8", f"probe payload ids={ids} corners_count={corners}")
    return [None] * int(corners), ids


def detect_aruco_corners(gray, detector, legacy_pack):
    if detector is None and legacy_pack is None:
        dbg("DA", "aruco detector unavailable")
        return [], None

    dbg("DA0", f"gray shape={getattr(gray, 'shape', None)} dtype={getattr(gray, 'dtype', None)}")
    if ARUCO_DEBUG_USE_SUBPROCESS:
        dbg("DA1", "using subprocess aruco probe")
        return run_aruco_probe_subprocess(gray, mode_tag="gray_base")

    try:
        if detector is not None:
            dbg("DA", "before detector.detectMarkers")
            corners, ids, _ = detector.detectMarkers(gray)
            dbg("DB", "after detector.detectMarkers")
        else:
            aruco_dict, params = legacy_pack
            dbg("DA", "before legacy detectMarkers")
            corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)
            dbg("DB", "after legacy detectMarkers")
    except Exception:
        dbg_exc("DC")
        return [], None
    return corners, ids


def aruco_gray_variants(roi_bgr):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    return [gray]



def ids_to_object_state(ids_list):
    if not ids_list:
        return None
    if any(i in TARGET_IDS for i in ids_list):
        return STATE_TARGET
    if any(i in OBSTACLE_IDS for i in ids_list):
        return STATE_OBS
    return None


# =============================================================================
# Vote grids
# =============================================================================
class VoteGrid3x3Labels:
    def __init__(self):
        self.votes = defaultdict(Counter)

    def add(self, gx, gy, label):
        if gx == 0 and gy == 0:
            return
        if gx < -1 or gx > 1 or gy < -1 or gy > 1:
            return
        self.votes[(gx, gy)][label] += 1

    def best(self, gx, gy):
        ctr = self.votes.get((gx, gy))
        if not ctr:
            return "UNK"
        return ctr.most_common(1)[0][0]

    def matrix(self):
        mat = [["UNK"] * 3 for _ in range(3)]
        mat[1][1] = "AGENT"
        for gy in (-1, 0, +1):
            for gx in (-1, 0, +1):
                if gx == 0 and gy == 0:
                    continue
                r = 1 - gy
                c = 1 + gx
                mat[r][c] = self.best(gx, gy)
        return mat


class VoteGrid3x3States:
    def __init__(self):
        self.votes = defaultdict(Counter)

    def add(self, gx, gy, state):
        if gx == 0 and gy == 0:
            return
        if gx < -1 or gx > 1 or gy < -1 or gy > 1:
            return
        self.votes[(gx, gy)][int(state)] += 1

    def best(self, gx, gy):
        ctr = self.votes.get((gx, gy))
        if not ctr:
            return STATE_EMPTY
        return ctr.most_common(1)[0][0]

    def matrix(self):
        mat = [[STATE_EMPTY] * 3 for _ in range(3)]
        mat[1][1] = STATE_EMPTY
        for gy in (-1, 0, +1):
            for gx in (-1, 0, +1):
                if gx == 0 and gy == 0:
                    continue
                r = 1 - gy
                c = 1 + gx
                mat[r][c] = self.best(gx, gy)
        return mat


# =============================================================================
# Detection helpers
# =============================================================================
def detect_three_color_slots(frame_bgr, clf, classes, expected_features=None):
    _, w = frame_bgr.shape[:2]
    y1, y2 = get_front_roi(frame_bgr)
    slots = split_into_slots(w, y1, y2, SLOT_PAD_X_FRAC_COLOR, SLOT_PAD_Y_FRAC_COLOR)

    labels = []
    confs = []
    for (x1, sy1, x2, sy2) in slots:
        roi = frame_bgr[sy1:sy2, x1:x2]
        if roi.size == 0:
            labels.append("UNK")
            confs.append(0.0)
            continue
        lab, conf = predict_slot_color_multiview(roi, clf, classes, expected_features)
        labels.append(lab)
        confs.append(conf)
    return labels, confs



def detect_three_object_slots(frame_bgr, aruco_detector, aruco_legacy):
    h, w = frame_bgr.shape[:2]
    y1, y2 = get_front_roi(frame_bgr)
    slots_obj = split_into_slots(w, y1, y2, SLOT_PAD_X_FRAC_OBJ, SLOT_PAD_Y_FRAC_OBJ)

    exp_slots = [expand_rect(x1, sy1, x2, sy2, w, h, OBJ_EXPAND_X_FRAC, OBJ_EXPAND_Y_FRAC)
                 for (x1, sy1, x2, sy2) in slots_obj]

    slot_ids = [[], [], []]
    if aruco_detector is not None or aruco_legacy is not None:
        fx1 = min(s[0] for s in exp_slots)
        fy1 = min(s[1] for s in exp_slots)
        fx2 = max(s[2] for s in exp_slots)
        fy2 = max(s[3] for s in exp_slots)
        full_roi = frame_bgr[fy1:fy2, fx1:fx2]

        if full_roi.size != 0:
            seen = set()
            for gray in aruco_gray_variants(full_roi):
                corners, ids = detect_aruco_corners(gray, aruco_detector, aruco_legacy)
                if ids is None or len(ids) == 0:
                    continue
                for corner, marker_id in zip(corners, ids.flatten().tolist()):
                    pts = corner.reshape(-1, 2)
                    cx_local = float(np.mean(pts[:, 0]))
                    abs_cx = fx1 + cx_local
                    best_slot = min(range(3), key=lambda j: abs(abs_cx - 0.5 * (exp_slots[j][0] + exp_slots[j][2])))
                    key = (best_slot, int(marker_id))
                    if key not in seen:
                        slot_ids[best_slot].append(int(marker_id))
                        seen.add(key)

    obj_states = []
    for i in range(3):
        decoded_state = ids_to_object_state(slot_ids[i])
        if decoded_state is not None:
            obj_states.append(decoded_state)
        else:
            obj_states.append(STATE_EMPTY)
    return obj_states, slot_ids


# =============================================================================
# Capture one heading using one shared loop for both color + object
# =============================================================================
def capture_heading(cap, clf, classes, expected_features, aruco_detector, aruco_legacy, frames_per_heading=CAPTURE_FRAMES_PER_HEADING):
    color_votes = [Counter(), Counter(), Counter()]
    object_votes = [Counter(), Counter(), Counter()]
    used_frames = 0

    # Small warmup so the camera settles after each turn
    warmups = 0
    while warmups < CAPTURE_WARMUP_FRAMES:
        ret, _frame = cap.read()
        if ret and _frame is not None:
            warmups += 1
        time.sleep(0.03)

    attempts = 0
    max_attempts = max(int(frames_per_heading) * 3, 8)

    while used_frames < int(frames_per_heading) and attempts < max_attempts:
        attempts += 1
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.03)
            continue

        prepared = prepare_frame(frame)
        labels, _ = detect_three_color_slots(prepared, clf, classes, expected_features)
        obj_states, slot_ids = detect_three_object_slots(prepared, aruco_detector, aruco_legacy)

        for i in range(3):
            color_votes[i][labels[i]] += 1
            if len(slot_ids[i]) > 0:
                object_votes[i][obj_states[i]] += 2
            else:
                object_votes[i][STATE_EMPTY] += 1

        used_frames += 1
        if CAPTURE_SLEEP_BETWEEN > 0:
            time.sleep(CAPTURE_SLEEP_BETWEEN)

    colors_out = []
    objs_out = []

    for i in range(3):
        if not color_votes[i]:
            colors_out.append("UNK")
        else:
            best_lab, best_cnt = color_votes[i].most_common(1)[0]
            total_cnt = sum(color_votes[i].values())
            if best_lab == "UNK":
                colors_out.append("UNK")
            elif (best_cnt / max(1, total_cnt)) < HEADING_VOTE_MIN_FRAC:
                colors_out.append("UNK")
            else:
                colors_out.append(best_lab)

        ctr = object_votes[i]
        if not ctr:
            objs_out.append(STATE_EMPTY)
            continue

        target_hits = ctr.get(STATE_TARGET, 0)
        obs_hits = ctr.get(STATE_OBS, 0)
        if target_hits >= MIN_STRONG_MARKER_HITS and target_hits >= obs_hits:
            objs_out.append(STATE_TARGET)
        elif obs_hits >= MIN_STRONG_MARKER_HITS:
            objs_out.append(STATE_OBS)
        else:
            objs_out.append(STATE_EMPTY)

    return colors_out, objs_out, used_frames


# =============================================================================
# Matching / fusion / output
# =============================================================================
def labels_3x3_to_letters(mat_labels):
    out = [["?"] * 3 for _ in range(3)]
    for r in range(3):
        for c in range(3):
            out[r][c] = COLOR_TO_LETTER.get(mat_labels[r][c], "?")
    out[1][1] = "A"
    return out



def flatten_letters_row(mat_3x3):
    return [mat_3x3[r][c] for r in range(3) for c in range(3)]



def normalize_local_direction_name(name):
    s = str(name).strip().lower()
    aliases = {
        "f": "FRONT", "front": "FRONT",
        "r": "RIGHT", "right": "RIGHT",
        "b": "BACK",  "back": "BACK",
        "l": "LEFT",  "left": "LEFT",
    }
    return aliases.get(s)



def build_scan_sequence(start_local, sweep_dir):
    start_local = normalize_local_direction_name(start_local)
    if start_local is None:
        raise ValueError("Invalid starting local direction")
    sweep = str(sweep_dir).strip().lower()
    if sweep not in ("cw", "ccw"):
        raise ValueError("Sweep must be 'cw' or 'ccw'")
    idx0 = LOCAL_DIRECTIONS_CW.index(start_local)
    step = 1 if sweep == "cw" else -1
    return [LOCAL_DIRECTIONS_CW[(idx0 + step * k) % 4] for k in range(4)]



def count_known_neighbors(small_letters_3x3):
    known = 0
    for r in range(3):
        for c in range(3):
            if r == 1 and c == 1:
                continue
            v = small_letters_3x3[r][c]
            if v not in ("?", "A"):
                known += 1
    return known



def rotate_3x3(mat):
    return [
        [mat[2][0], mat[1][0], mat[0][0]],
        [mat[2][1], mat[1][1], mat[0][1]],
        [mat[2][2], mat[1][2], mat[0][2]],
    ]



def flip_lr_3x3(mat):
    return [list(reversed(row)) for row in mat]



def all_pattern_variants(small_letters):
    variants = [(small_letters, 0, False)]
    if ALLOW_ROTATIONS:
        cur = small_letters
        for deg in (90, 180, 270):
            cur = rotate_3x3(cur)
            variants.append((cur, deg, False))
    if ALLOW_REFLECTIONS:
        flipped = flip_lr_3x3(small_letters)
        variants.append((flipped, 0, True))
        if ALLOW_ROTATIONS:
            cur = flipped
            for deg in (90, 180, 270):
                cur = rotate_3x3(cur)
                variants.append((cur, deg, True))
    return variants



def score_at(big, small, r, c):
    matches, known = 0, 0
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            sr, sc = dr + 1, dc + 1
            if sr == 1 and sc == 1:
                continue
            s = small[sr][sc]
            if s in ("?", "A"):
                continue
            known += 1
            if big[r + dr][c + dc] == s:
                matches += 1
    return matches, known



def find_locations(big, small_letters, min_known=6):
    H, W = len(big), len(big[0])
    variants = all_pattern_variants(small_letters)
    strict = []
    best = []
    best_score = -1
    for pat, deg, flipped in variants:
        for r in range(1, H - 1):
            for c in range(1, W - 1):
                m, k = score_at(big, pat, r, c)
                if k < min_known:
                    continue
                if m == k and k > 0:
                    strict.append((r, c, deg, flipped, m, k))
                if m > best_score:
                    best_score = m
                    best = [(r, c, deg, flipped, m, k)]
                elif m == best_score:
                    best.append((r, c, deg, flipped, m, k))
    return strict, best



def semantic_state_from_color_object(color_label, raw_obj_state):
    if raw_obj_state == STATE_TARGET:
        return STATE_TARGET
    if raw_obj_state == STATE_OBS:
        return STATE_OBS
    if color_label in ("UNK", "UNKNOWN"):
        return STATE_UNKNOWN
    return STATE_EMPTY



def build_state_grid(color_mat, raw_obj_mat):
    mat = [[STATE_UNKNOWN] * 3 for _ in range(3)]
    mat[1][1] = STATE_EMPTY
    for r in range(3):
        for c in range(3):
            if r == 1 and c == 1:
                continue
            mat[r][c] = semantic_state_from_color_object(color_mat[r][c], raw_obj_mat[r][c])
    return mat



def rotation_deg_to_map_facing(rot_deg):
    mapping = {0: "UP", 90: "LEFT", 180: "DOWN", 270: "RIGHT"}
    return mapping.get(int(rot_deg) % 360, f"ROT_{int(rot_deg) % 360}")



def rotation_deg_to_front_label(rot_deg):
    return f"{rotation_deg_to_map_facing(rot_deg)} in BIG_GRID view"



def robot_move_needed_for_map_command(robot_facing_map, desired_map_direction):
    dirs = ["UP", "RIGHT", "DOWN", "LEFT"]
    rel = ["FORWARD", "RIGHT", "BACK", "LEFT"]
    facing = str(robot_facing_map).strip().upper()
    desired = str(desired_map_direction).strip().upper()
    if facing not in dirs or desired not in dirs:
        return "UNKNOWN"
    delta = (dirs.index(desired) - dirs.index(facing)) % 4
    return rel[delta]



def movement_translation_table(robot_facing_map):
    return {
        "UP": robot_move_needed_for_map_command(robot_facing_map, "UP"),
        "RIGHT": robot_move_needed_for_map_command(robot_facing_map, "RIGHT"),
        "DOWN": robot_move_needed_for_map_command(robot_facing_map, "DOWN"),
        "LEFT": robot_move_needed_for_map_command(robot_facing_map, "LEFT"),
    }



def save_scan_result_txt(path, letters_row, final_state_mat, strict, best, known, start_local, sweep_dir):
    with open(path, "w", encoding="utf-8") as f:
        f.write("letters_row=" + ",".join(letters_row) + "\n")
        f.write("known_neighbors=" + str(known) + "\n")
        f.write(f"scan_start_local={start_local}\n")
        f.write(f"scan_sweep={sweep_dir}\n")

        state_row = []
        for r in range(3):
            for c in range(3):
                if r == 1 and c == 1:
                    state_row.append("A")
                else:
                    state_row.append(state_char(final_state_mat[r][c]))
        f.write("state_row=" + ",".join(state_row) + "\n")

        if strict and len(strict) == 1:
            r, c, deg, flipped, m, k = strict[0]
            facing_map = rotation_deg_to_map_facing(deg)
            moves = movement_translation_table(facing_map)
            f.write("match=unique_strict\n")
            f.write(f"center_row={r+1}\n")
            f.write(f"center_col={c+1}\n")
            f.write(f"rotation_ccw_deg={deg}\n")
            f.write(f"front_direction={rotation_deg_to_front_label(deg)}\n")
            f.write(f"robot_facing_map={facing_map}\n")
            f.write(f"flipped={flipped}\n")
            f.write(f"score={m}/{k}\n")
            f.write(f"map_UP_command_robot_should_do={moves['UP']}\n")
            f.write(f"map_RIGHT_command_robot_should_do={moves['RIGHT']}\n")
            f.write(f"map_DOWN_command_robot_should_do={moves['DOWN']}\n")
            f.write(f"map_LEFT_command_robot_should_do={moves['LEFT']}\n")
        elif strict:
            f.write(f"match=multiple_strict count={len(strict)}\n")
            for idx, (r, c, deg, flipped, m, k) in enumerate(strict[:10], start=1):
                facing_map = rotation_deg_to_map_facing(deg)
                f.write(
                    f"candidate_{idx}=row{r+1},col{c+1},rot{deg},front:{rotation_deg_to_front_label(deg)},"
                    f"robot_facing_map:{facing_map},flipped:{flipped},score:{m}/{k}\n"
                )
        elif best:
            f.write("match=no_strict_best_partial\n")
            for idx, (r, c, deg, flipped, m, k) in enumerate(best[:10], start=1):
                facing_map = rotation_deg_to_map_facing(deg)
                f.write(
                    f"candidate_{idx}=row{r+1},col{c+1},rot{deg},front:{rotation_deg_to_front_label(deg)},"
                    f"robot_facing_map:{facing_map},flipped:{flipped},score:{m}/{k}\n"
                )
        else:
            f.write("match=none\n")


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("SCRIPT FILE: - grid_program_pi_runtime_still_capture_fixed_v2.py:1103", __file__)
    print("HOME_DIR: - grid_program_pi_runtime_still_capture_fixed_v2.py:1104", HOME_DIR)
    print("BASE_DIR: - grid_program_pi_runtime_still_capture_fixed_v2.py:1105", BASE_DIR)
    print("MODEL_PATH: - grid_program_pi_runtime_still_capture_fixed_v2.py:1106", MODEL_PATH)
    print("OUTPUT_TXT_PATH: - grid_program_pi_runtime_still_capture_fixed_v2.py:1107", OUTPUT_TXT_PATH)

    if not os.path.exists(MODEL_PATH):
        print("ERROR: tile_color_model.joblib not found: - grid_program_pi_runtime_still_capture_fixed_v2.py:1110", MODEL_PATH)
        return

    dbg("CF", "before load_model_bundle")
    try:
        clf, classes, expected_features = load_model_bundle(MODEL_PATH)
        dbg("CG", "after load_model_bundle")
    except Exception as e:
        print("ERROR while loading model bundle: - grid_program_pi_runtime_still_capture_fixed_v2.py:1118", repr(e))
        return

    dbg("CH", "before init_aruco")
    aruco_detector, aruco_legacy = init_aruco()
    dbg("CI", "after init_aruco")
    print("Aruco enabled? - grid_program_pi_runtime_still_capture_fixed_v2.py:1124", (aruco_detector is not None or aruco_legacy is not None))
    print("Aruco dictionary: - grid_program_pi_runtime_still_capture_fixed_v2.py:1125", ARUCO_DICT_NAME)
    print("TARGET IDs: - grid_program_pi_runtime_still_capture_fixed_v2.py:1126", TARGET_IDS, " OBSTACLE IDs:", OBSTACLE_IDS)

    dbg("CJ", "before open_camera in main")
    cap = open_camera(CAMERA_INDEX)
    dbg("CK", "after open_camera in main", "isOpened=", cap.isOpened() if cap else None)
    if not cap.isOpened():
        print("ERROR: Cannot open camera. - grid_program_pi_runtime_still_capture_fixed_v2.py:1132")
        return

    color_grid = VoteGrid3x3Labels()
    raw_object_grid = VoteGrid3x3States()

    print("\nStillcapture scan mode - grid_program_pi_runtime_still_capture_fixed_v2.py:1138")
    print("No live preview windows are used. - grid_program_pi_runtime_still_capture_fixed_v2.py:1139")
    print(f"Camera frame: {CAMERA_FRAME_WIDTH}x{CAMERA_FRAME_HEIGHT} - grid_program_pi_runtime_still_capture_fixed_v2.py:1140")
    print(f"Processing width: {PROCESS_WIDTH} - grid_program_pi_runtime_still_capture_fixed_v2.py:1141")
    print(f"Frames captured per heading: {CAPTURE_FRAMES_PER_HEADING} - grid_program_pi_runtime_still_capture_fixed_v2.py:1142")
    print(f"Center crop enabled: {USE_CENTER_CROP}  fraction={CENTER_CROP_FRAC} - grid_program_pi_runtime_still_capture_fixed_v2.py:1143")
    print("\nYou can start the 4view scan from ANY robotrelative side. - grid_program_pi_runtime_still_capture_fixed_v2.py:1144")
    print("Choose which robotrelative side you will scan first: FRONT / RIGHT / BACK / LEFT - grid_program_pi_runtime_still_capture_fixed_v2.py:1145")
    print("Then choose whether each next scan turns CW or CCW around the robot. - grid_program_pi_runtime_still_capture_fixed_v2.py:1146")
    print("After you press Enter, the program grabs a short stillframe burst and votes the result. - grid_program_pi_runtime_still_capture_fixed_v2.py:1147")
    print("Type q then Enter to quit.\n - grid_program_pi_runtime_still_capture_fixed_v2.py:1148")

    dbg("CL", "before start_local prompt loop")
    while True:
        start_local_in = input("Start local side [front/right/back/left] (default front): ").strip()
        if start_local_in.lower() == "q":
            print("Quit. - grid_program_pi_runtime_still_capture_fixed_v2.py:1154")
            cap.release()
            return
        if start_local_in == "":
            start_local_in = "front"
        start_local = normalize_local_direction_name(start_local_in)
        if start_local is not None:
            break
        print("Invalid choice. Try again. - grid_program_pi_runtime_still_capture_fixed_v2.py:1162")

    dbg("CM", "before sweep prompt loop")
    while True:
        sweep_dir = input("Sweep direction [cw/ccw] (default cw): ").strip().lower()
        if sweep_dir == "q":
            print("Quit. - grid_program_pi_runtime_still_capture_fixed_v2.py:1168")
            cap.release()
            return
        if sweep_dir == "":
            sweep_dir = "cw"
        if sweep_dir in ("cw", "ccw"):
            break
        print("Invalid sweep. Try again. - grid_program_pi_runtime_still_capture_fixed_v2.py:1175")

    dbg("CN", "before build_scan_sequence", start_local, sweep_dir)
    scan_sequence = build_scan_sequence(start_local, sweep_dir)
    dbg("CO", "after build_scan_sequence", scan_sequence)
    print("\nPlanned local scan order: - grid_program_pi_runtime_still_capture_fixed_v2.py:1180", " -> ".join(scan_sequence))
    print("Example meaning: these are ROBOTrelative sides, not map directions.\n - grid_program_pi_runtime_still_capture_fixed_v2.py:1181")

    heading_index = 0
    dbg("CP", "before heading loop")
    while heading_index < 4:
        heading_name = scan_sequence[heading_index]
        cmd = input(f"Point camera to robot {heading_name}. Press Enter to scan: ").strip().lower()

        if cmd == "q":
            print("Quit. - grid_program_pi_runtime_still_capture_fixed_v2.py:1190")
            cap.release()
            return
        if cmd == "r":
            color_grid = VoteGrid3x3Labels()
            raw_object_grid = VoteGrid3x3States()
            heading_index = 0
            print("\n=== Scan reset ===\n - grid_program_pi_runtime_still_capture_fixed_v2.py:1197")
            continue

        dbg("CQ", "about to capture heading", heading_name)
        print(f"\n=== Capturing robotlocal side: {heading_name} === - grid_program_pi_runtime_still_capture_fixed_v2.py:1201")
        t0 = time.time()
        dbg("CR", "before capture_heading call")
        colors_3, objs_3, used_frames = capture_heading(
            cap, clf, classes, expected_features, aruco_detector, aruco_legacy,
            frames_per_heading=CAPTURE_FRAMES_PER_HEADING,
        )
        dt = time.time() - t0
        dbg("CS", "after capture_heading call", colors_3, objs_3, used_frames, round(dt, 3))

        print(f"Used frames: {used_frames} - grid_program_pi_runtime_still_capture_fixed_v2.py:1211")
        print(f"Elapsed: {dt:.2f} s - grid_program_pi_runtime_still_capture_fixed_v2.py:1212")
        print(f"Observed {heading_name} colors (L>R): {colors_3} - grid_program_pi_runtime_still_capture_fixed_v2.py:1213")
        print(f"Observed {heading_name} raw objects (L>R): {[state_char(s) for s in objs_3]} - grid_program_pi_runtime_still_capture_fixed_v2.py:1214")

        cells = HEADING_TO_CELLS[heading_name]
        for tlabel, raw_st, (gx, gy) in zip(colors_3, objs_3, cells):
            color_grid.add(gx, gy, tlabel)
            raw_object_grid.add(gx, gy, raw_st)

        heading_index += 1
        print(f"Scan step {heading_index}/4 done.\n - grid_program_pi_runtime_still_capture_fixed_v2.py:1222")

    dbg("CT", "before final matrix build")
    final_color_mat = color_grid.matrix()
    final_raw_obj_mat = raw_object_grid.matrix()
    dbg("CU", "after grid matrix build", final_color_mat, final_raw_obj_mat)
    final_state_mat = build_state_grid(final_color_mat, final_raw_obj_mat)

    dbg("CV", "before letters conversion")
    small_letters = labels_3x3_to_letters(final_color_mat)
    letters_row = flatten_letters_row(small_letters)
    dbg("CW", "letters row", letters_row)
    known = count_known_neighbors(small_letters)

    print("\n=== SCAN OVER === - grid_program_pi_runtime_still_capture_fixed_v2.py:1236")
    print("letters_row: - grid_program_pi_runtime_still_capture_fixed_v2.py:1237", ",".join(letters_row))
    print("known neighbors: - grid_program_pi_runtime_still_capture_fixed_v2.py:1238", f"{known}/8")

    dbg("CX", "before find_locations", "known=", known)
    if known >= MIN_KNOWN_NEIGHBORS:
        strict, best = find_locations(BIG_GRID, small_letters, min_known=MIN_KNOWN_NEIGHBORS)
        dbg("CY", "after find_locations", strict, best)
    else:
        strict, best = [], []
        print(f"Not enough known neighbors for reliable 9x10 match (need >= {MIN_KNOWN_NEIGHBORS}). - grid_program_pi_runtime_still_capture_fixed_v2.py:1246")

    if strict and len(strict) == 1:
        r, c, deg, flipped, m, k = strict[0]
        facing_map = rotation_deg_to_map_facing(deg)
        moves = movement_translation_table(facing_map)
        print(f"UNIQUE STRICT MATCH center=(Row={r+1}, Col={c+1}) - grid_program_pi_runtime_still_capture_fixed_v2.py:1252")
        print(f"rotation_ccw_deg={deg} - grid_program_pi_runtime_still_capture_fixed_v2.py:1253")
        print(f"front_direction={rotation_deg_to_front_label(deg)} - grid_program_pi_runtime_still_capture_fixed_v2.py:1254")
        print(f"robot_facing_map={facing_map} - grid_program_pi_runtime_still_capture_fixed_v2.py:1255")
        print(f"score={m}/{k}  flipped={flipped} - grid_program_pi_runtime_still_capture_fixed_v2.py:1256")
        print("\nMap command > robot should do: - grid_program_pi_runtime_still_capture_fixed_v2.py:1257")
        print(f"map UP    > {moves['UP']} - grid_program_pi_runtime_still_capture_fixed_v2.py:1258")
        print(f"map RIGHT > {moves['RIGHT']} - grid_program_pi_runtime_still_capture_fixed_v2.py:1259")
        print(f"map DOWN  > {moves['DOWN']} - grid_program_pi_runtime_still_capture_fixed_v2.py:1260")
        print(f"map LEFT  > {moves['LEFT']} - grid_program_pi_runtime_still_capture_fixed_v2.py:1261")
    elif strict:
        print(f"MULTIPLE STRICT MATCHES ({len(strict)}) - grid_program_pi_runtime_still_capture_fixed_v2.py:1263")
        for idx, (r, c, deg, flipped, m, k) in enumerate(strict[:10], start=1):
            print(f"{idx}. center=(Row={r+1}, Col={c+1}) rot={deg} flipped={flipped} ({m}/{k}) - grid_program_pi_runtime_still_capture_fixed_v2.py:1265")
    elif best:
        print("No strict match. - grid_program_pi_runtime_still_capture_fixed_v2.py:1267")
        print("Best partial match(es): - grid_program_pi_runtime_still_capture_fixed_v2.py:1268")
        for idx, (r, c, deg, flipped, m, k) in enumerate(best[:10], start=1):
            print(f"{idx}. center=(Row={r+1}, Col={c+1}) rot={deg} flipped={flipped} ({m}/{k}) - grid_program_pi_runtime_still_capture_fixed_v2.py:1270")
    else:
        print("match=none - grid_program_pi_runtime_still_capture_fixed_v2.py:1272")

    try:
        save_scan_result_txt(
            OUTPUT_TXT_PATH,
            letters_row,
            final_state_mat,
            strict,
            best,
            known,
            start_local,
            sweep_dir,
        )
        print("Saved result file: - grid_program_pi_runtime_still_capture_fixed_v2.py:1285", OUTPUT_TXT_PATH)
    except Exception:
        dbg_exc("CZ")

    cap.release()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user. - grid_program_pi_runtime_still_capture_fixed_v2.py:1296")
    except Exception:
        dbg_exc("MAIN")
        raise

def aruco_probe_once(image_path, result_path):
    if ARUCO_PROBE_VERBOSE:
        print("ARUCO PROBE: start - grid_program_pi_runtime_still_capture_fixed_v2.py:1303", flush=True)
        print("ARUCO PROBE image_path: - grid_program_pi_runtime_still_capture_fixed_v2.py:1304", image_path, flush=True)
        print("ARUCO PROBE result_path: - grid_program_pi_runtime_still_capture_fixed_v2.py:1305", result_path, flush=True)

    if not hasattr(cv2, "aruco"):
        Path(result_path).write_text(json.dumps({"ids": None, "corners_count": 0, "error": "cv2.aruco missing"}))
        return 0

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if ARUCO_PROBE_VERBOSE:
        print("ARUCO PROBE read image: - grid_program_pi_runtime_still_capture_fixed_v2.py:1313", None if img is None else img.shape, flush=True)
    if img is None:
        Path(result_path).write_text(json.dumps({"ids": None, "corners_count": 0, "error": "image read failed"}))
        return 2

    dkey = _aruco_dict_constant(ARUCO_DICT_NAME)
    if ARUCO_PROBE_VERBOSE:
        print("ARUCO PROBE dict const: - grid_program_pi_runtime_still_capture_fixed_v2.py:1320", dkey, flush=True)
    if dkey is None:
        Path(result_path).write_text(json.dumps({"ids": None, "corners_count": 0, "error": "dict const missing"}))
        return 3

    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        if ARUCO_PROBE_VERBOSE:
            print("ARUCO PROBE before getPredefinedDictionary - grid_program_pi_runtime_still_capture_fixed_v2.py:1327", flush=True)
        aruco_dict = cv2.aruco.getPredefinedDictionary(dkey)
    else:
        if ARUCO_PROBE_VERBOSE:
            print("ARUCO PROBE before Dictionary_get - grid_program_pi_runtime_still_capture_fixed_v2.py:1331", flush=True)
        aruco_dict = cv2.aruco.Dictionary_get(dkey)
    if ARUCO_PROBE_VERBOSE:
        print("ARUCO PROBE after dictionary - grid_program_pi_runtime_still_capture_fixed_v2.py:1334", flush=True)

    # Try the least risky call first: no parameters argument
    if ARUCO_PROBE_VERBOSE:
        print("ARUCO PROBE before detectMarkers noparams - grid_program_pi_runtime_still_capture_fixed_v2.py:1338", flush=True)
    corners, ids, _rej = cv2.aruco.detectMarkers(img, aruco_dict)
    if ARUCO_PROBE_VERBOSE:
        print("ARUCO PROBE after detectMarkers noparams - grid_program_pi_runtime_still_capture_fixed_v2.py:1341", flush=True)

    ids_out = None if ids is None else [int(x) for x in ids.flatten().tolist()]
    payload = {"ids": ids_out, "corners_count": len(corners)}
    Path(result_path).write_text(json.dumps(payload))
    if ARUCO_PROBE_VERBOSE:
        print("ARUCO PROBE wrote payload: - grid_program_pi_runtime_still_capture_fixed_v2.py:1347", payload, flush=True)
    return 0


