import cv2
import numpy as np
import os
import sys
import time
import json
import math
import tempfile
import subprocess
import traceback
import joblib
from collections import Counter, defaultdict

# =============================================================================
# PI RUNTIME VERSION
# - no live preview windows
# - still-capture per heading
# - faster color detection
# - one ArUco subprocess per heading (not per slot)
# - target ID = 0
# - obstacle ID = 1
# =============================================================================

# ------------------------------
# USER SETTINGS
# ------------------------------
CAMERA_INDEX = 0

# Keep camera modest for Pi 4
CAMERA_FRAME_WIDTH = 800
CAMERA_FRAME_HEIGHT = 600
CAMERA_FPS = 30

# Processing size
PROCESS_WIDTH = 800
USE_CENTER_CROP = True
CENTER_CROP_FRAC = 0.72

# Still-capture behavior
CAPTURE_WARMUP_FRAMES = 2
COLOR_FRAMES_PER_HEADING = 2
CAPTURE_SLEEP_BETWEEN = 0.06

# ROI for closest/front row
ROI_TOP_FRAC = 0.62
ROI_BOT_FRAC = 0.93

# Color slots
SLOT_PAD_X_FRAC_COLOR = 0.020
SLOT_PAD_Y_FRAC_COLOR = 0.055

# Object slots
SLOT_PAD_X_FRAC_OBJ = 0.005
SLOT_PAD_Y_FRAC_OBJ = 0.010
OBJ_EXPAND_X_FRAC = 0.10
OBJ_EXPAND_Y_FRAC = 0.10

# Paths
HOME_DIR = os.path.expanduser("~")
BASE_DIR = os.path.join(HOME_DIR, "Downloads")
MODEL_PATH = os.path.join(BASE_DIR, "tile_color_model.joblib")
OUTPUT_TXT_PATH = os.path.join(BASE_DIR, "scan_result_letters.txt")
ARUCO_TMP_DIR = os.path.join(BASE_DIR, "aruco_tmp")
os.makedirs(ARUCO_TMP_DIR, exist_ok=True)

# Unknown rejection / color tuning
USE_NORMALIZE_LIGHTING = True
CONF_THRESH = 0.45
TOP2_MARGIN_MIN = 0.12

# Simple appearance rejection
DARK_V_MAX = 55
LOW_S_MAX = 38
WHITE_V_MIN = 195
FLAT_V_STD_MAX = 17

# ArUco
ENABLE_ARUCO = True
ARUCO_DICT_NAME = "DICT_4X4_50"
TARGET_IDS = {0}
OBSTACLE_IDS = {1}

# Matching
ALLOW_ROTATIONS = True
MIN_KNOWN_NEIGHBORS = 6

DEBUG = False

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
# OBJECT STATES
# ------------------------------
STATE_UNKNOWN = 0
STATE_EMPTY   = 1
STATE_OBS     = 2
STATE_TARGET  = 3

# ------------------------------
# BIG GRID (9 x 10)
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

LETTER_TO_COLOR = {
    "B": "BLUE",
    "G": "GREEN",
    "R": "RED",
    "Y": "YELLOW",
    "M": "PINK",
    "P": "PURPLE",
    "?": "UNK",
    "A": "AGENT",
}

# =============================================================================
# DEBUG
# =============================================================================
def dbg(*parts):
    if DEBUG:
        print("DEBUG:", *parts, flush=True)

def dbg_exc():
    if DEBUG:
        traceback.print_exc()
        sys.stdout.flush()

# =============================================================================
# BASIC UTILS
# =============================================================================
def resize_keep_aspect(img, target_w):
    h, w = img.shape[:2]
    if w <= 0:
        return img
    if w == target_w:
        return img
    scale = float(target_w) / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (target_w, new_h), interpolation=cv2.INTER_AREA)

def crop_center_view(img):
    if not USE_CENTER_CROP:
        return img
    h, w = img.shape[:2]
    frac = max(0.30, min(1.0, CENTER_CROP_FRAC))
    cw = int(round(w * frac))
    x1 = max(0, (w - cw) // 2)
    x2 = min(w, x1 + cw)
    return img[:, x1:x2]

def normalize_lighting_bgr(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

def prepare_frame(frame_bgr):
    frame = resize_keep_aspect(frame_bgr, PROCESS_WIDTH)
    frame = crop_center_view(frame)
    if USE_NORMALIZE_LIGHTING:
        frame = normalize_lighting_bgr(frame)
    return frame

def get_front_roi(frame_bgr):
    h, _ = frame_bgr.shape[:2]
    y1 = int(ROI_TOP_FRAC * h)
    y2 = int(ROI_BOT_FRAC * h)
    y1 = max(0, min(h - 2, y1))
    y2 = max(y1 + 2, min(h, y2))
    return y1, y2

def split_into_slots(frame_w, y1, y2, pad_x_frac, pad_y_frac):
    pad_x = int(round(pad_x_frac * frame_w))
    roi_w = max(3, frame_w - 2 * pad_x)
    slot_w = roi_w // 3

    pad_y = int(round(pad_y_frac * (y2 - y1)))
    sy1 = y1 + pad_y
    sy2 = y2 - pad_y
    sy2 = max(sy1 + 2, sy2)

    slots = []
    for i in range(3):
        x1 = pad_x + i * slot_w
        x2 = pad_x + (i + 1) * slot_w
        overlap = int(0.03 * slot_w)
        if i > 0:
            x1 -= overlap
        if i < 2:
            x2 += overlap
        x1 = max(0, x1)
        x2 = min(frame_w, x2)
        slots.append((x1, sy1, x2, sy2))
    return slots

def expand_rect(x1, y1, x2, y2, w, h, fx, fy):
    rw = x2 - x1
    rh = y2 - y1
    ex = int(round(fx * rw))
    ey = int(round(fy * rh))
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

def pretty_matrix(mat):
    return "\n".join(" ".join(str(x) for x in row) for row in mat)

# =============================================================================
# CAMERA
# =============================================================================
def open_camera(index=0):
    cap = None
    try:
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    except Exception:
        cap = None

    if cap is None or not cap.isOpened():
        try:
            cap = cv2.VideoCapture(index)
        except Exception:
            cap = None

    if cap is None:
        raise RuntimeError("Could not create VideoCapture")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    return cap

# =============================================================================
# MODEL / COLOR
# =============================================================================
def extract_features(img_bgr):
    h, w = img_bgr.shape[:2]
    if h < 4 or w < 4:
        return np.zeros((12,), dtype=np.float32)

    y0, y1 = int(0.25 * h), int(0.75 * h)
    x0, x1 = int(0.25 * w), int(0.75 * w)
    roi = img_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        roi = img_bgr

    roi = cv2.resize(roi, (64, 64), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    feats = []
    for arr in (lab, hsv):
        flat = arr.reshape(-1, 3).astype(np.float32)
        feats.extend(np.mean(flat, axis=0).tolist())
        feats.extend(np.std(flat, axis=0).tolist())

    feats = np.asarray(feats, dtype=np.float32)
    if feats.shape[0] != 12:
        out = np.zeros((12,), dtype=np.float32)
        n = min(12, feats.shape[0])
        out[:n] = feats[:n]
        feats = out
    return feats

def simple_appearance_reject(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s_mean = float(np.mean(s))
    v_mean = float(np.mean(v))
    v_std = float(np.std(v))

    if v_mean < DARK_V_MAX:
        return True
    if s_mean < LOW_S_MAX and v_mean > WHITE_V_MIN:
        return True
    if v_std < FLAT_V_STD_MAX and s_mean < LOW_S_MAX:
        return True
    return False

def normalize_label(label):
    return str(label).strip().upper()

def predict_color_once(roi_bgr, clf, classes, expected_features):
    if roi_bgr is None or roi_bgr.size == 0:
        return "UNK", 0.0

    if simple_appearance_reject(roi_bgr):
        return "UNK", 0.0

    feats = extract_features(roi_bgr)
    if expected_features is not None and int(expected_features) > 0:
        if feats.shape[0] < expected_features:
            pad = np.zeros((expected_features,), dtype=np.float32)
            pad[:feats.shape[0]] = feats
            feats = pad
        elif feats.shape[0] > expected_features:
            feats = feats[:expected_features]

    X = feats.reshape(1, -1)

    try:
        proba = clf.predict_proba(X)[0]
    except Exception:
        return "UNK", 0.0

    if len(proba) != len(classes):
        return "UNK", 0.0

    idx = int(np.argmax(proba))
    conf = float(proba[idx])
    label = normalize_label(classes[idx])

    srt = np.sort(proba)[::-1]
    top2_margin = float(srt[0] - srt[1]) if len(srt) >= 2 else float(srt[0])

    if conf < CONF_THRESH:
        return "UNK", conf
    if top2_margin < TOP2_MARGIN_MIN:
        return "UNK", conf

    return label, conf

def predict_slot_color(roi_bgr, clf, classes, expected_features):
    if roi_bgr is None or roi_bgr.size == 0:
        return "UNK", 0.0

    views = [roi_bgr]

    # Center patch helps with edge clutter
    h, w = roi_bgr.shape[:2]
    y0, y1 = int(0.15 * h), int(0.85 * h)
    x0, x1 = int(0.15 * w), int(0.85 * w)
    center_roi = roi_bgr[y0:y1, x0:x1]
    if center_roi.size != 0:
        views.append(center_roi)

    votes = Counter()
    best_conf = 0.0
    best_label = "UNK"

    for view in views:
        label, conf = predict_color_once(view, clf, classes, expected_features)
        votes[label] += 1
        if conf > best_conf:
            best_conf = conf
            best_label = label

    if not votes:
        return "UNK", 0.0

    label = votes.most_common(1)[0][0]
    if label == "UNK":
        return best_label if best_label != "UNK" else "UNK", best_conf
    return label, best_conf

def detect_three_color_slots(frame_bgr, clf, classes, expected_features):
    _, w = frame_bgr.shape[:2]
    y1, y2 = get_front_roi(frame_bgr)
    slots = split_into_slots(w, y1, y2, SLOT_PAD_X_FRAC_COLOR, SLOT_PAD_Y_FRAC_COLOR)

    labels = []
    confs = []
    for (x1, sy1, x2, sy2) in slots:
        roi = frame_bgr[sy1:sy2, x1:x2]
        lab, conf = predict_slot_color(roi, clf, classes, expected_features)
        labels.append(lab)
        confs.append(conf)
    return labels, confs

def load_model_bundle(model_path):
    bundle = joblib.load(model_path)

    if not isinstance(bundle, dict):
        raise RuntimeError("Expected joblib bundle dict with keys 'model' and 'classes'.")

    if "model" not in bundle or "classes" not in bundle:
        raise RuntimeError("Model bundle must contain 'model' and 'classes'.")

    clf = bundle["model"]
    classes = [normalize_label(c) for c in bundle["classes"]]

    if not hasattr(clf, "predict_proba"):
        raise RuntimeError("Loaded model has no predict_proba().")

    expected_features = None
    if hasattr(clf, "n_features_in_"):
        try:
            expected_features = int(clf.n_features_in_)
        except Exception:
            expected_features = None

    return clf, classes, expected_features

# =============================================================================
# ARUCO
# =============================================================================
def _aruco_dict_constant(name):
    if not hasattr(cv2, "aruco"):
        return None
    return getattr(cv2.aruco, name, None)

def init_aruco_available():
    if not ENABLE_ARUCO:
        return False
    if not hasattr(cv2, "aruco"):
        return False
    dkey = _aruco_dict_constant(ARUCO_DICT_NAME)
    return dkey is not None

def _aruco_probe_result_path(tag):
    safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(tag))
    return os.path.join(ARUCO_TMP_DIR, f"aruco_probe_{safe}.json")

def run_aruco_probe_subprocess(gray_or_bgr_roi, slot_rects_relative, mode_tag="heading"):
    img_path = os.path.join(ARUCO_TMP_DIR, f"aruco_probe_{mode_tag}.png")
    result_path = _aruco_probe_result_path(mode_tag)

    try:
        ok = cv2.imwrite(img_path, gray_or_bgr_roi)
        if not ok:
            return [[], [], []]
    except Exception:
        return [[], [], []]

    payload = {
        "slot_rects": slot_rects_relative,
        "dict_name": ARUCO_DICT_NAME,
        "target_ids": sorted(int(x) for x in TARGET_IDS),
        "obstacle_ids": sorted(int(x) for x in OBSTACLE_IDS),
    }
    cfg_path = os.path.join(ARUCO_TMP_DIR, f"aruco_probe_{mode_tag}_cfg.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    cmd = [sys.executable, __file__, "--aruco-heading-probe", img_path, cfg_path, result_path]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except Exception:
        return [[], [], []]

    if proc.returncode != 0:
        return [[], [], []]

    if not os.path.exists(result_path):
        return [[], [], []]

    try:
        with open(result_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return [[], [], []]

    slot_ids = data.get("slot_ids", [[], [], []])
    out = []
    for ids in slot_ids:
        try:
            out.append([int(x) for x in ids])
        except Exception:
            out.append([])
    while len(out) < 3:
        out.append([])
    return out[:3]

def ids_to_object_state(ids_list):
    if not ids_list:
        return None
    if any(int(i) in TARGET_IDS for i in ids_list):
        return STATE_TARGET
    if any(int(i) in OBSTACLE_IDS for i in ids_list):
        return STATE_OBS
    return None

def detect_three_object_slots(frame_bgr, aruco_enabled):
    if not aruco_enabled:
        return [STATE_EMPTY, STATE_EMPTY, STATE_EMPTY], [[], [], []]

    h, w = frame_bgr.shape[:2]
    y1, y2 = get_front_roi(frame_bgr)
    slots_obj = split_into_slots(w, y1, y2, SLOT_PAD_X_FRAC_OBJ, SLOT_PAD_Y_FRAC_OBJ)
    exp_slots = [
        expand_rect(x1, sy1, x2, sy2, w, h, OBJ_EXPAND_X_FRAC, OBJ_EXPAND_Y_FRAC)
        for (x1, sy1, x2, sy2) in slots_obj
    ]

    fx1 = min(s[0] for s in exp_slots)
    fy1 = min(s[1] for s in exp_slots)
    fx2 = max(s[2] for s in exp_slots)
    fy2 = max(s[3] for s in exp_slots)

    full_roi = frame_bgr[fy1:fy2, fx1:fx2]
    if full_roi.size == 0:
        return [STATE_EMPTY, STATE_EMPTY, STATE_EMPTY], [[], [], []]

    gray = cv2.cvtColor(full_roi, cv2.COLOR_BGR2GRAY)

    # Slot rects relative to full_roi
    rel_slots = []
    for (x1, y1s, x2, y2s) in exp_slots:
        rel_slots.append([x1 - fx1, y1s - fy1, x2 - fx1, y2s - fy1])

    slot_ids = run_aruco_probe_subprocess(gray, rel_slots, mode_tag="heading")
    obj_states = []
    for ids in slot_ids:
        st = ids_to_object_state(ids)
        obj_states.append(st if st is not None else STATE_EMPTY)

    return obj_states, slot_ids

# =============================================================================
# VOTE GRIDS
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
        self.votes[(gx, gy)][state] += 1

    def best(self, gx, gy):
        ctr = self.votes.get((gx, gy))
        if not ctr:
            return STATE_EMPTY
        return ctr.most_common(1)[0][0]

    def matrix(self):
        mat = [[STATE_EMPTY] * 3 for _ in range(3)]
        for gy in (-1, 0, +1):
            for gx in (-1, 0, +1):
                if gx == 0 and gy == 0:
                    continue
                r = 1 - gy
                c = 1 + gx
                mat[r][c] = self.best(gx, gy)
        mat[1][1] = STATE_EMPTY
        return mat

# =============================================================================
# HEADING CAPTURE
# =============================================================================
def capture_heading(cap, clf, classes, expected_features, aruco_enabled):
    color_votes = [Counter(), Counter(), Counter()]
    used_frames = 0
    last_prepared = None

    # Warmup
    warmups = 0
    while warmups < CAPTURE_WARMUP_FRAMES:
        ret, frame = cap.read()
        if ret and frame is not None:
            warmups += 1
        time.sleep(0.03)

    attempts = 0
    max_attempts = max(COLOR_FRAMES_PER_HEADING * 3, 6)

    while used_frames < COLOR_FRAMES_PER_HEADING and attempts < max_attempts:
        attempts += 1
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.03)
            continue

        prepared = prepare_frame(frame)
        labels, _ = detect_three_color_slots(prepared, clf, classes, expected_features)
        for i in range(3):
            color_votes[i][labels[i]] += 1

        last_prepared = prepared
        used_frames += 1
        time.sleep(CAPTURE_SLEEP_BETWEEN)

    colors_out = []
    for i in range(3):
        if not color_votes[i]:
            colors_out.append("UNK")
        else:
            lab, _cnt = color_votes[i].most_common(1)[0]
            colors_out.append(lab)

    if last_prepared is None:
        obj_states = [STATE_EMPTY, STATE_EMPTY, STATE_EMPTY]
        slot_ids = [[], [], []]
    else:
        obj_states, slot_ids = detect_three_object_slots(last_prepared, aruco_enabled)

    return colors_out, obj_states, used_frames, slot_ids

# =============================================================================
# MATCHING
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
        start_local = "FRONT"

    sweep_dir = str(sweep_dir).strip().lower()
    base = list(LOCAL_DIRECTIONS_CW)
    idx = base.index(start_local)

    if sweep_dir == "ccw":
        seq = [base[(idx - k) % 4] for k in range(4)]
    else:
        seq = [base[(idx + k) % 4] for k in range(4)]
    return seq

def rotate_local_offsets(gx, gy, rot_deg):
    if rot_deg == 0:
        return gx, gy
    if rot_deg == 90:
        return gy, -gx
    if rot_deg == 180:
        return -gx, -gy
    if rot_deg == 270:
        return -gy, gx
    raise ValueError("Bad rotation")

def match_local_to_big(local_letters):
    # local_letters is 3x3, center is A
    rotations = [0, 90, 180, 270] if ALLOW_ROTATIONS else [0]
    results = []

    big_h = len(BIG_GRID)
    big_w = len(BIG_GRID[0])

    for center_r in range(big_h):
        for center_c in range(big_w):
            for rot in rotations:
                matches = 0
                known = 0

                for lr in range(3):
                    for lc in range(3):
                        if lr == 1 and lc == 1:
                            continue

                        letter = local_letters[lr][lc]
                        if letter == "?":
                            continue

                        gx = lc - 1
                        gy = 1 - lr
                        rgx, rgy = rotate_local_offsets(gx, gy, rot)

                        br = center_r - rgy
                        bc = center_c + rgx

                        if br < 0 or br >= big_h or bc < 0 or bc >= big_w:
                            continue

                        known += 1
                        if BIG_GRID[br][bc] == letter:
                            matches += 1

                if known >= MIN_KNOWN_NEIGHBORS:
                    results.append({
                        "center_row": center_r + 1,
                        "center_col": center_c + 1,
                        "rot_deg": rot,
                        "matches": matches,
                        "known": known,
                    })

    results.sort(key=lambda d: (-d["matches"], -d["known"], d["center_row"], d["center_col"], d["rot_deg"]))
    return results

# =============================================================================
# SAVE
# =============================================================================
def save_result_text(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

# =============================================================================
# ARUCO SUBPROCESS ENTRY
# =============================================================================
def aruco_heading_probe_once(image_path, cfg_path, result_path):
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception:
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump({"slot_ids": [[], [], []]}, f)
        return 2

    slot_rects = cfg.get("slot_rects", [])
    dict_name = cfg.get("dict_name", "DICT_4X4_50")

    if not hasattr(cv2, "aruco"):
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump({"slot_ids": [[], [], []]}, f)
        return 0

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump({"slot_ids": [[], [], []]}, f)
        return 3

    dkey = getattr(cv2.aruco, dict_name, None)
    if dkey is None:
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump({"slot_ids": [[], [], []]}, f)
        return 4

    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        aruco_dict = cv2.aruco.getPredefinedDictionary(dkey)
    else:
        aruco_dict = cv2.aruco.Dictionary_get(dkey)

    # Least risky call: no parameters
    corners, ids, _rej = cv2.aruco.detectMarkers(img, aruco_dict)

    slot_ids = [[], [], []]
    if ids is not None and len(ids) > 0:
        ids_flat = np.asarray(ids).reshape(-1).tolist()
        for corner, marker_id in zip(corners, ids_flat):
            try:
                pts = np.asarray(corner).reshape(-1, 2)
                cx = float(np.mean(pts[:, 0]))
                cy = float(np.mean(pts[:, 1]))
            except Exception:
                continue

            best_slot = None
            best_dist = None
            for i, rect in enumerate(slot_rects[:3]):
                x1, y1, x2, y2 = rect
                sx = 0.5 * (x1 + x2)
                sy = 0.5 * (y1 + y2)
                dist = (cx - sx) ** 2 + (cy - sy) ** 2
                if best_slot is None or dist < best_dist:
                    best_slot = i
                    best_dist = dist

            if best_slot is not None:
                slot_ids[best_slot].append(int(marker_id))

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump({"slot_ids": slot_ids}, f)

    return 0

# =============================================================================
# MAIN
# =============================================================================
def main():
    print("SCRIPT FILE:", __file__)
    print("HOME_DIR:", HOME_DIR)
    print("BASE_DIR:", BASE_DIR)
    print("MODEL_PATH:", MODEL_PATH)
    print("OUTPUT_TXT_PATH:", OUTPUT_TXT_PATH)

    if not os.path.exists(MODEL_PATH):
        print("ERROR: tile_color_model.joblib not found:", MODEL_PATH)
        return

    try:
        clf, classes, expected_features = load_model_bundle(MODEL_PATH)
    except Exception as e:
        print("ERROR while loading model bundle:", repr(e))
        return

    aruco_enabled = init_aruco_available()
    print("Loaded model classes:", classes)
    print("Expected features:", expected_features)
    print("Aruco enabled?", aruco_enabled)
    print("Aruco dictionary:", ARUCO_DICT_NAME)
    print("TARGET IDs:", TARGET_IDS, " OBSTACLE IDs:", OBSTACLE_IDS)

    try:
        cap = open_camera(CAMERA_INDEX)
    except Exception as e:
        print("ERROR: Cannot open camera:", repr(e))
        return

    if not cap.isOpened():
        print("ERROR: Camera opened False.")
        return

    color_grid = VoteGrid3x3Labels()
    raw_object_grid = VoteGrid3x3States()

    print("\nStill-capture scan mode")
    print("No live preview windows are used.")
    print(f"Camera frame: {CAMERA_FRAME_WIDTH}x{CAMERA_FRAME_HEIGHT}")
    print(f"Processing width: {PROCESS_WIDTH}")
    print(f"Color frames captured per heading: {COLOR_FRAMES_PER_HEADING}")
    print(f"Center crop enabled: {USE_CENTER_CROP}  fraction={CENTER_CROP_FRAC}")

    print("\nYou can start the 4-view scan from ANY robot-relative side.")
    print("Choose which robot-relative side you will scan first: FRONT / RIGHT / BACK / LEFT")
    print("Then choose whether each next scan turns CW or CCW around the robot.")
    print("After you press Enter, the program grabs a short still-frame burst and then checks markers once.")
    print("Type q then Enter to quit.\n")

    start_local_in = input("Start local side [front/right/back/left] (default front): ").strip()
    if start_local_in.lower() == "q":
        cap.release()
        return
    if not start_local_in:
        start_local_in = "front"

    sweep_dir = input("Sweep direction [cw/ccw] (default cw): ").strip().lower()
    if sweep_dir == "q":
        cap.release()
        return
    if sweep_dir not in ("cw", "ccw"):
        sweep_dir = "cw"

    scan_seq = build_scan_sequence(start_local_in, sweep_dir)
    print("\nPlanned local scan order:", " -> ".join(scan_seq))
    print("Example meaning: these are ROBOT-relative sides, not map directions.\n")

    all_heading_debug = []

    for heading in scan_seq:
        ask = input(f"Point camera to robot {heading}. Press Enter to scan: ")
        if ask.strip().lower() == "q":
            cap.release()
            return

        print(f"\n=== Capturing robot-local side: {heading} ===")

        try:
            colors_3, objs_3, used_frames, slot_ids = capture_heading(
                cap, clf, classes, expected_features, aruco_enabled
            )
        except Exception:
            print("ERROR during capture_heading")
            dbg_exc()
            cap.release()
            return

        print("Observed", heading, "colors (L->R):", colors_3)
        print("Observed", heading, "raw objects (L->R):", [state_char(x) for x in objs_3])
        print("Observed", heading, "marker IDs (L->R):", slot_ids)
        print("Used color frames:", used_frames)

        all_heading_debug.append((heading, colors_3, objs_3, slot_ids))

        cells = HEADING_TO_CELLS[heading]
        for i, (gx, gy) in enumerate(cells):
            color_grid.add(gx, gy, colors_3[i])
            raw_object_grid.add(gx, gy, objs_3[i])

        print()

    cap.release()

    label_mat = color_grid.matrix()
    obj_mat = raw_object_grid.matrix()
    letters = labels_3x3_to_letters(label_mat)
    letters_row = flatten_letters_row(letters)

    known_neighbors = sum(
        1
        for r in range(3)
        for c in range(3)
        if not (r == 1 and c == 1) and letters[r][c] != "?"
    )

    matches = match_local_to_big(letters)

    lines = []
    lines.append("=== SCAN RESULT ===")
    lines.append("")
    lines.append("Color label 3x3:")
    lines.append(pretty_matrix(label_mat))
    lines.append("")
    lines.append("Object state 3x3:")
    lines.append(pretty_matrix([[state_char(x) for x in row] for row in obj_mat]))
    lines.append("")
    lines.append("Letters 3x3:")
    lines.append(pretty_matrix(letters))
    lines.append("")
    lines.append("letters_row: " + ",".join(letters_row))
    lines.append(f"known_neighbors: {known_neighbors}/8")
    lines.append("")

    print("=== SCAN OVER ===")
    print("letters_row:", ",".join(letters_row))
    print(f"known_neighbors: {known_neighbors}/8")

    if matches:
        best = matches[0]
        strict = [m for m in matches if m["matches"] == 8 and m["known"] == 8]
        if len(strict) == 1:
            print("Unique strict match found:")
            print(strict[0])
            lines.append("Unique strict match found:")
            lines.append(str(strict[0]))
        else:
            print("Best partial match(es):")
            top = matches[:10]
            for i, m in enumerate(top, start=1):
                msg = (
                    f"{i}. center=(Row{m['center_row']}, Col{m['center_col']}) "
                    f"rot={m['rot_deg']} matches={m['matches']}/{m['known']}"
                )
                print(msg)
                lines.append(msg)
    else:
        print("No match candidates found.")
        lines.append("No match candidates found.")

    lines.append("")
    lines.append("Per-heading observations:")
    for heading, c3, o3, sid in all_heading_debug:
        lines.append(f"{heading}: colors={c3} objs={[state_char(x) for x in o3]} ids={sid}")

    out_text = "\n".join(lines)
    save_result_text(OUTPUT_TXT_PATH, out_text)
    print("\nSaved result file:", OUTPUT_TXT_PATH)

if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "--aruco-heading-probe":
        rc = aruco_heading_probe_once(sys.argv[2], sys.argv[3], sys.argv[4])
        sys.exit(rc)
    main()
