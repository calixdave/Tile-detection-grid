import cv2
import numpy as np
import os
import sys
import time
import math
import traceback
import joblib
from collections import Counter, defaultdict

# =============================================================================
# PI STILL-CAPTURE GRID MAPPER
# Object markers:
#   TARGET   = white box with black X
#   OBSTACLE = black box with white X
# No ArUco
# =============================================================================

# ------------------------------
# CAMERA / SPEED
# ------------------------------
CAMERA_INDEX = 0
CAMERA_FRAME_WIDTH = 800
CAMERA_FRAME_HEIGHT = 600
CAMERA_FPS = 30

PROCESS_WIDTH = 800
USE_CENTER_CROP = True
CENTER_CROP_FRAC = 0.72

CAPTURE_WARMUP_FRAMES = 2
FRAMES_PER_HEADING = 3
CAPTURE_SLEEP_BETWEEN = 0.05

# ------------------------------
# FRONT ROI
# ------------------------------
ROI_TOP_FRAC = 0.62
ROI_BOT_FRAC = 0.93

# Color slot crop
SLOT_PAD_X_FRAC_COLOR = 0.020
SLOT_PAD_Y_FRAC_COLOR = 0.055

# Object slot crop
SLOT_PAD_X_FRAC_OBJ = 0.010
SLOT_PAD_Y_FRAC_OBJ = 0.020
OBJ_EXPAND_X_FRAC = 0.08
OBJ_EXPAND_Y_FRAC = 0.08

# ------------------------------
# PATHS
# ------------------------------
HOME_DIR = os.path.expanduser("~")
BASE_DIR = os.path.join(HOME_DIR, "Downloads")
MODEL_PATH = os.path.join(BASE_DIR, "tile_color_model.joblib")
OUTPUT_TXT_PATH = os.path.join(BASE_DIR, "scan_result_letters.txt")

# ------------------------------
# COLOR SETTINGS
# ------------------------------
USE_NORMALIZE_LIGHTING = True
CONF_THRESH = 0.42
TOP2_MARGIN_MIN = 0.10

DARK_V_MAX = 55
LOW_S_MAX = 35
WHITE_V_MIN = 200
FLAT_V_STD_MAX = 17

# ------------------------------
# OBJECT STATES
# ------------------------------
STATE_UNKNOWN = 0
STATE_EMPTY   = 1
STATE_OBS     = 2
STATE_TARGET  = 3

# ------------------------------
# MATCH SETTINGS
# ------------------------------
ALLOW_ROTATIONS = True
MIN_KNOWN_NEIGHBORS = 6

# ------------------------------
# DEBUG
# ------------------------------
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
# BIG GRID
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
# DEBUG UTILS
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
def pretty_matrix(mat):
    return "\n".join(" ".join(str(x) for x in row) for row in mat)

def state_char(s):
    return {
        STATE_UNKNOWN: "?",
        STATE_EMPTY:   "E",
        STATE_OBS:     "O",
        STATE_TARGET:  "T",
    }.get(int(s), "?")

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
        cap = cv2.VideoCapture(index)

    if cap is None or not cap.isOpened():
        raise RuntimeError("Could not open camera")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    return cap

# =============================================================================
# MODEL / COLOR
# =============================================================================
def normalize_label(label):
    return str(label).strip().upper()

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
    _, s, v = cv2.split(hsv)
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

def build_ring_mask(h, w):
    mask = np.ones((h, w), dtype=np.uint8) * 255
    y0 = int(0.22 * h)
    y1 = int(0.78 * h)
    x0 = int(0.22 * w)
    x1 = int(0.78 * w)
    mask[y0:y1, x0:x1] = 0
    return mask

def masked_border_roi(roi_bgr):
    h, w = roi_bgr.shape[:2]
    if h < 12 or w < 12:
        return roi_bgr

    mask = build_ring_mask(h, w)
    ys, xs = np.where(mask > 0)
    if ys.size < 20:
        return roi_bgr

    pixels = roi_bgr[ys, xs]
    # Repack border pixels into image-like array for same feature extractor
    side = int(math.sqrt(len(pixels)))
    side = max(8, side)
    pixels = pixels[:side * side]
    if len(pixels) < 64:
        return roi_bgr
    return pixels.reshape(side, side, 3)

def predict_slot_color(roi_bgr, clf, classes, expected_features, object_present=False):
    if roi_bgr is None or roi_bgr.size == 0:
        return "UNK", 0.0

    views = []
    views.append(roi_bgr)

    h, w = roi_bgr.shape[:2]
    y0, y1 = int(0.15 * h), int(0.85 * h)
    x0, x1 = int(0.15 * w), int(0.85 * w)
    center_roi = roi_bgr[y0:y1, x0:x1]
    if center_roi.size != 0:
        views.append(center_roi)

    if object_present:
        border_roi = masked_border_roi(roi_bgr)
        if border_roi is not None and border_roi.size != 0:
            views.append(border_roi)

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

# =============================================================================
# OBJECT DETECTION: BOX WITH X
# =============================================================================
def diagonal_band_score(gray_roi, expect_dark_x):
    hh, ww = gray_roi.shape[:2]
    if hh < 10 or ww < 10:
        return 0.0

    yy, xx = np.indices((hh, ww)).astype(np.float32)

    # Two diagonal bands
    d1 = np.abs(yy - (hh / max(1.0, ww)) * xx)
    d2 = np.abs(yy - ((-hh / max(1.0, ww)) * xx + hh))

    band_thresh = 0.12 * hh
    band = (d1 < band_thresh) | (d2 < band_thresh)

    vals_diag = gray_roi[band]
    vals_all = gray_roi.reshape(-1)

    if vals_diag.size < 20 or vals_all.size < 20:
        return 0.0

    mean_diag = float(np.mean(vals_diag))
    mean_all = float(np.mean(vals_all))

    if expect_dark_x:
        return mean_all - mean_diag
    return mean_diag - mean_all

def best_box_candidate(gray, bright_box=True):
    h, w = gray.shape[:2]
    area_total = h * w
    if area_total < 200:
        return None

    if bright_box:
        _, mask = cv2.threshold(gray, 165, 255, cv2.THRESH_BINARY)
    else:
        _, mask = cv2.threshold(gray, 90, 255, cv2.THRESH_BINARY_INV)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_score = -1e18
    cx0 = w / 2.0
    cy0 = h / 2.0

    for c in cnts:
        area = cv2.contourArea(c)
        if area < 0.06 * area_total:
            continue

        x, y, bw, bh = cv2.boundingRect(c)
        if bw < 10 or bh < 10:
            continue

        rect_area = float(bw * bh)
        fill = float(area / max(1.0, rect_area))
        aspect = float(bw / max(1.0, bh))
        if aspect < 0.55 or aspect > 1.80:
            continue

        # box should be somewhat centered
        cxc = x + bw / 2.0
        cyc = y + bh / 2.0
        dist2 = (cxc - cx0) ** 2 + (cyc - cy0) ** 2

        score = 2.0 * area + 220.0 * fill - 0.015 * dist2
        if score > best_score:
            best_score = score
            best = (x, y, bw, bh)

    return best

def classify_box_x_object(slot_bgr):
    if slot_bgr is None or slot_bgr.size == 0:
        return STATE_EMPTY, {"kind": "empty"}

    gray = cv2.cvtColor(slot_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    white_box = best_box_candidate(gray, bright_box=True)
    black_box = best_box_candidate(gray, bright_box=False)

    best_state = STATE_EMPTY
    best_debug = {"kind": "empty"}
    best_strength = 0.0

    # White box + dark X => TARGET
    if white_box is not None:
        x, y, bw, bh = white_box
        roi = gray[y:y+bh, x:x+bw]
        if roi.size != 0:
            mean_box = float(np.mean(roi))
            x_score = float(diagonal_band_score(roi, expect_dark_x=True))
            # Prefer large clear white box with dark diagonals
            strength = (mean_box - 150.0) + 2.2 * x_score + 0.02 * (bw * bh)
            if mean_box > 145 and x_score > 12:
                if strength > best_strength:
                    best_strength = strength
                    best_state = STATE_TARGET
                    best_debug = {
                        "kind": "target",
                        "rect": (x, y, bw, bh),
                        "mean_box": round(mean_box, 1),
                        "x_score": round(x_score, 1),
                    }

    # Black box + bright X => OBSTACLE
    if black_box is not None:
        x, y, bw, bh = black_box
        roi = gray[y:y+bh, x:x+bw]
        if roi.size != 0:
            mean_box = float(np.mean(roi))
            x_score = float(diagonal_band_score(roi, expect_dark_x=False))
            strength = (110.0 - mean_box) + 2.2 * x_score + 0.02 * (bw * bh)
            if mean_box < 110 and x_score > 12:
                if strength > best_strength:
                    best_strength = strength
                    best_state = STATE_OBS
                    best_debug = {
                        "kind": "obstacle",
                        "rect": (x, y, bw, bh),
                        "mean_box": round(mean_box, 1),
                        "x_score": round(x_score, 1),
                    }

    return best_state, best_debug

def detect_three_object_slots(frame_bgr):
    h, w = frame_bgr.shape[:2]
    y1, y2 = get_front_roi(frame_bgr)
    slots = split_into_slots(w, y1, y2, SLOT_PAD_X_FRAC_OBJ, SLOT_PAD_Y_FRAC_OBJ)

    obj_states = []
    obj_debug = []
    for (x1, sy1, x2, sy2) in slots:
        ex1, ey1, ex2, ey2 = expand_rect(x1, sy1, x2, sy2, w, h, OBJ_EXPAND_X_FRAC, OBJ_EXPAND_Y_FRAC)
        roi = frame_bgr[ey1:ey2, ex1:ex2]
        state, dbg_info = classify_box_x_object(roi)
        obj_states.append(state)
        obj_debug.append(dbg_info)
    return obj_states, obj_debug

# =============================================================================
# COMBINED SLOT DETECTION
# =============================================================================
def detect_three_slots(frame_bgr, clf, classes, expected_features):
    # Detect object first
    obj_states, obj_debug = detect_three_object_slots(frame_bgr)

    _, w = frame_bgr.shape[:2]
    y1, y2 = get_front_roi(frame_bgr)
    color_slots = split_into_slots(w, y1, y2, SLOT_PAD_X_FRAC_COLOR, SLOT_PAD_Y_FRAC_COLOR)

    labels = []
    confs = []
    for i, (x1, sy1, x2, sy2) in enumerate(color_slots):
        roi = frame_bgr[sy1:sy2, x1:x2]
        object_present = (obj_states[i] != STATE_EMPTY)
        lab, conf = predict_slot_color(
            roi, clf, classes, expected_features,
            object_present=object_present
        )
        labels.append(lab)
        confs.append(conf)

    return labels, confs, obj_states, obj_debug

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
def capture_heading(cap, clf, classes, expected_features):
    color_votes = [Counter(), Counter(), Counter()]
    object_votes = [Counter(), Counter(), Counter()]
    last_obj_debug = [None, None, None]
    used_frames = 0

    # Warmup
    warmups = 0
    while warmups < CAPTURE_WARMUP_FRAMES:
        ret, frame = cap.read()
        if ret and frame is not None:
            warmups += 1
        time.sleep(0.03)

    attempts = 0
    max_attempts = max(FRAMES_PER_HEADING * 3, 6)

    while used_frames < FRAMES_PER_HEADING and attempts < max_attempts:
        attempts += 1
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.03)
            continue

        prepared = prepare_frame(frame)

        labels, confs, obj_states, obj_debug = detect_three_slots(
            prepared, clf, classes, expected_features
        )

        for i in range(3):
            # If object present, still allow color vote, but lower confidence in corrupted views
            if obj_states[i] != STATE_EMPTY:
                if labels[i] != "UNK":
                    color_votes[i][labels[i]] += 1
                else:
                    color_votes[i]["UNK"] += 1
            else:
                color_votes[i][labels[i]] += 1

            object_votes[i][obj_states[i]] += 1
            last_obj_debug[i] = obj_debug[i]

        used_frames += 1
        time.sleep(CAPTURE_SLEEP_BETWEEN)

    colors_out = []
    objs_out = []

    for i in range(3):
        if not color_votes[i]:
            colors_out.append("UNK")
        else:
            best_lab, _ = color_votes[i].most_common(1)[0]
            colors_out.append(best_lab)

        if not object_votes[i]:
            objs_out.append(STATE_EMPTY)
        else:
            best_obj, _ = object_votes[i].most_common(1)[0]
            objs_out.append(best_obj)

    return colors_out, objs_out, used_frames, last_obj_debug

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

    print("Loaded model classes:", classes)
    print("Expected features:", expected_features)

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
    print(f"Frames captured per heading: {FRAMES_PER_HEADING}")
    print(f"Center crop enabled: {USE_CENTER_CROP}  fraction={CENTER_CROP_FRAC}")

    print("\nObject markers expected:")
    print("  TARGET   = white box with black X")
    print("  OBSTACLE = black box with white X")

    print("\nYou can start the 4-view scan from ANY robot-relative side.")
    print("Choose which robot-relative side you will scan first: FRONT / RIGHT / BACK / LEFT")
    print("Then choose whether each next scan turns CW or CCW around the robot.")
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
    print("These are ROBOT-relative sides, not map directions.\n")

    all_heading_debug = []

    for heading in scan_seq:
        ask = input(f"Point camera to robot {heading}. Press Enter to scan: ")
        if ask.strip().lower() == "q":
            cap.release()
            return

        print(f"\n=== Capturing robot-local side: {heading} ===")

        try:
            colors_3, objs_3, used_frames, obj_debug = capture_heading(
                cap, clf, classes, expected_features
            )
        except Exception:
            print("ERROR during capture_heading")
            dbg_exc()
            cap.release()
            return

        print("Observed", heading, "colors (L->R):", colors_3)
        print("Observed", heading, "objects (L->R):", [state_char(x) for x in objs_3])
        print("Used frames:", used_frames)

        all_heading_debug.append((heading, colors_3, objs_3, obj_debug))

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
    for heading, c3, o3, od in all_heading_debug:
        lines.append(f"{heading}: colors={c3} objs={[state_char(x) for x in o3]} debug={od}")

    out_text = "\n".join(lines)
    save_result_text(OUTPUT_TXT_PATH, out_text)
    print("\nSaved result file:", OUTPUT_TXT_PATH)

if __name__ == "__main__":
    main()
