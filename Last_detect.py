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
# No ArUco
# TARGET   = white box with black X
# OBSTACLE = black box with white X
# Keeps 3x3 local logic + 4-heading scan + big-grid matching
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
CENTER_CROP_FRAC = 0.74

CAPTURE_WARMUP_FRAMES = 3
FRAMES_PER_HEADING = 6
CAPTURE_SLEEP_BETWEEN = 0.04

# ------------------------------
# FRONT ROI
# ------------------------------
ROI_TOP_FRAC = 0.62
ROI_BOT_FRAC = 0.93

# Color slot crop
SLOT_PAD_X_FRAC_COLOR = 0.020
SLOT_PAD_Y_FRAC_COLOR = 0.050

# Object slot crop
SLOT_PAD_X_FRAC_OBJ = 0.000
SLOT_PAD_Y_FRAC_OBJ = 0.005
OBJ_EXPAND_X_FRAC = 0.18
OBJ_EXPAND_Y_FRAC = 0.18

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
USE_GRAYWORLD = True

CONF_THRESH = 0.40
TOP2_MARGIN_MIN = 0.08

DARK_V_MAX = 45
LOW_S_MAX = 28
WHITE_V_MIN = 200
FLAT_V_STD_MAX = 15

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
    frac = max(0.35, min(1.0, CENTER_CROP_FRAC))
    cw = int(round(w * frac))
    x1 = max(0, (w - cw) // 2)
    x2 = min(w, x1 + cw)
    return img[:, x1:x2]

def gray_world_balance(img_bgr):
    img = img_bgr.astype(np.float32)
    b, g, r = cv2.split(img)
    mb = np.mean(b) + 1e-6
    mg = np.mean(g) + 1e-6
    mr = np.mean(r) + 1e-6
    avg = (mb + mg + mr) / 3.0
    b *= avg / mb
    g *= avg / mg
    r *= avg / mr
    out = cv2.merge([b, g, r])
    return np.clip(out, 0, 255).astype(np.uint8)

def normalize_lighting_bgr(img):
    if USE_GRAYWORLD:
        img = gray_world_balance(img)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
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
        overlap = int(0.04 * slot_w)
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
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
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
        return np.zeros((18,), dtype=np.float32)

    y0, y1 = int(0.18 * h), int(0.82 * h)
    x0, x1 = int(0.18 * w), int(0.82 * w)
    roi = img_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        roi = img_bgr

    roi = cv2.resize(roi, (64, 64), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    bgr = roi

    feats = []
    for arr in (lab, hsv, bgr):
        flat = arr.reshape(-1, 3).astype(np.float32)
        feats.extend(np.mean(flat, axis=0).tolist())
        feats.extend(np.std(flat, axis=0).tolist())

    return np.asarray(feats, dtype=np.float32)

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

def heuristic_color_hint(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(np.float32) * 2.0
    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)

    sat_mask = s > 40
    if np.count_nonzero(sat_mask) < 20:
        return "UNK"

    hh = h[sat_mask]
    ss = s[sat_mask]
    vv = v[sat_mask]

    mean_h = float(np.mean(hh))
    mean_s = float(np.mean(ss))
    mean_v = float(np.mean(vv))

    if mean_s < 45:
        return "UNK"

    if (mean_h >= 0 and mean_h <= 20) or (mean_h >= 340 and mean_h <= 360):
        return "RED"
    if mean_h > 20 and mean_h <= 42:
        return "YELLOW"
    if mean_h > 42 and mean_h <= 90:
        return "GREEN"
    if mean_h > 90 and mean_h <= 185:
        return "BLUE"
    if mean_h > 260 and mean_h <= 320:
        return "PINK" if mean_v > 120 else "PURPLE"
    if mean_h > 320 and mean_h < 340:
        return "PINK"

    return "UNK"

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

    heuristic = heuristic_color_hint(roi_bgr)

    if conf < CONF_THRESH or top2_margin < TOP2_MARGIN_MIN:
        if heuristic != "UNK":
            return heuristic, max(conf, 0.45)
        return "UNK", conf

    if label in ("RED", "PINK", "PURPLE") and heuristic in ("RED", "PINK", "PURPLE"):
        if conf < 0.60 or top2_margin < 0.18:
            label = heuristic

    return label, conf

def make_border_mask(h, w, inner_frac=0.58):
    mask = np.ones((h, w), dtype=np.uint8) * 255
    ih = int(h * inner_frac)
    iw = int(w * inner_frac)
    y0 = (h - ih) // 2
    x0 = (w - iw) // 2
    y1 = y0 + ih
    x1 = x0 + iw
    mask[y0:y1, x0:x1] = 0
    return mask

def crop_with_mask_pixels(roi_bgr, mask):
    ys, xs = np.where(mask > 0)
    if ys.size < 25:
        return roi_bgr
    pixels = roi_bgr[ys, xs]
    side = int(math.sqrt(len(pixels)))
    side = max(8, side)
    n = side * side
    if len(pixels) < n:
        return roi_bgr
    pixels = pixels[:n]
    return pixels.reshape(side, side, 3)

def remove_center_object_for_color(roi_bgr, object_rect_local=None):
    if roi_bgr is None or roi_bgr.size == 0:
        return roi_bgr

    h, w = roi_bgr.shape[:2]
    if h < 20 or w < 20:
        return roi_bgr

    if object_rect_local is None:
        mask = make_border_mask(h, w, inner_frac=0.54)
        return crop_with_mask_pixels(roi_bgr, mask)

    x, y, bw, bh = object_rect_local
    mask = np.ones((h, w), dtype=np.uint8) * 255

    ex = int(0.12 * bw)
    ey = int(0.12 * bh)
    x1 = max(0, x - ex)
    y1 = max(0, y - ey)
    x2 = min(w, x + bw + ex)
    y2 = min(h, y + bh + ey)
    mask[y1:y2, x1:x2] = 0

    cy1 = int(0.35 * h)
    cy2 = int(0.65 * h)
    cx1 = int(0.35 * w)
    cx2 = int(0.65 * w)
    mask[cy1:cy2, cx1:cx2] = 0

    return crop_with_mask_pixels(roi_bgr, mask)

def predict_slot_color(roi_bgr, clf, classes, expected_features, object_present=False, object_rect_local=None):
    if roi_bgr is None or roi_bgr.size == 0:
        return "UNK", 0.0

    views = [roi_bgr]

    h, w = roi_bgr.shape[:2]
    y0, y1 = int(0.12 * h), int(0.88 * h)
    x0, x1 = int(0.12 * w), int(0.88 * w)
    center_roi = roi_bgr[y0:y1, x0:x1]
    if center_roi.size != 0:
        views.append(center_roi)

    if object_present:
        masked = remove_center_object_for_color(roi_bgr, object_rect_local=object_rect_local)
        if masked is not None and masked.size != 0:
            views.append(masked)
    else:
        border_only = remove_center_object_for_color(roi_bgr, object_rect_local=None)
        if border_only is not None and border_only.size != 0:
            views.append(border_only)

    votes = Counter()
    conf_bank = defaultdict(float)

    for view in views:
        label, conf = predict_color_once(view, clf, classes, expected_features)
        votes[label] += 1
        conf_bank[label] = max(conf_bank[label], conf)

    if not votes:
        return "UNK", 0.0

    best_label, _ = votes.most_common(1)[0]
    return best_label, conf_bank.get(best_label, 0.0)

# =============================================================================
# OBJECT DETECTION (template-based)
# =============================================================================
TEMPLATE_SIZE = 96
OBJECT_SCORE_MIN = 0.62
OBJECT_BORDER_MARGIN = 10
OBJECT_X_MARGIN = 18
OBJECT_X_THICKNESS = 8

def order_box_points(pts):
    pts = np.array(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)

def warp_quad(gray, quad, out_size=TEMPLATE_SIZE):
    rect = order_box_points(quad)
    dst = np.array([
        [0, 0],
        [out_size - 1, 0],
        [out_size - 1, out_size - 1],
        [0, out_size - 1]
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(gray, M, (out_size, out_size))

def build_marker_templates(size=TEMPLATE_SIZE):
    target = np.full((size, size), 255, dtype=np.uint8)
    obstacle = np.zeros((size, size), dtype=np.uint8)

    cv2.rectangle(target, (0, 0), (size - 1, size - 1), 255, -1)
    cv2.rectangle(obstacle, (0, 0), (size - 1, size - 1), 0, -1)

    p1 = OBJECT_X_MARGIN
    p2 = size - 1 - OBJECT_X_MARGIN

    cv2.line(target, (p1, p1), (p2, p2), 0, OBJECT_X_THICKNESS)
    cv2.line(target, (p2, p1), (p1, p2), 0, OBJECT_X_THICKNESS)

    cv2.line(obstacle, (p1, p1), (p2, p2), 255, OBJECT_X_THICKNESS)
    cv2.line(obstacle, (p2, p1), (p1, p2), 255, OBJECT_X_THICKNESS)

    return target, obstacle

TARGET_TEMPLATE, OBSTACLE_TEMPLATE = build_marker_templates()

def normalized_gray(gray):
    g = gray.astype(np.float32)
    mn = np.min(g)
    mx = np.max(g)
    if mx - mn < 1e-6:
        return np.zeros_like(g, dtype=np.uint8)
    g = 255.0 * (g - mn) / (mx - mn)
    return np.clip(g, 0, 255).astype(np.uint8)

def threshold_local(gray):
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    th = cv2.adaptiveThreshold(
        g, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21, 7
    )
    return th

def make_candidate_masks(gray):
    masks = []

    # edge/contour mask
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 140)
    k = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, k, iterations=1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k)
    masks.append(edges)

    # bright mask
    _, th_bright = cv2.threshold(blur, 165, 255, cv2.THRESH_BINARY)
    th_bright = cv2.morphologyEx(th_bright, cv2.MORPH_OPEN, k)
    th_bright = cv2.morphologyEx(th_bright, cv2.MORPH_CLOSE, k)
    masks.append(th_bright)

    # dark mask
    _, th_dark = cv2.threshold(blur, 90, 255, cv2.THRESH_BINARY_INV)
    th_dark = cv2.morphologyEx(th_dark, cv2.MORPH_OPEN, k)
    th_dark = cv2.morphologyEx(th_dark, cv2.MORPH_CLOSE, k)
    masks.append(th_dark)

    # adaptive
    th_adapt = threshold_local(blur)
    th_adapt = cv2.morphologyEx(th_adapt, cv2.MORPH_CLOSE, k)
    masks.append(th_adapt)

    return masks

def quad_area(pts):
    pts = np.array(pts, dtype=np.float32)
    return abs(cv2.contourArea(pts))

def collect_square_candidates(gray):
    h, w = gray.shape[:2]
    area_total = h * w
    all_quads = []

    masks = make_candidate_masks(gray)

    for mask in masks:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 0.03 * area_total:
                continue

            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.03 * peri, True)

            if len(approx) == 4 and cv2.isContourConvex(approx):
                pts = approx.reshape(-1, 2).astype(np.float32)
            else:
                rect = cv2.minAreaRect(c)
                box = cv2.boxPoints(rect).astype(np.float32)
                pts = box

            rect = cv2.minAreaRect(pts)
            (_, _), (rw, rh), _ = rect
            if rw < 12 or rh < 12:
                continue

            aspect = max(rw, rh) / max(1.0, min(rw, rh))
            if aspect > 1.55:
                continue

            fill = area / max(1.0, rw * rh)
            if fill < 0.45:
                continue

            x, y, bw, bh = cv2.boundingRect(pts.astype(np.int32))
            cx = x + bw / 2.0
            cy = y + bh / 2.0
            dist_center = ((cx - w / 2.0) ** 2 + (cy - h / 2.0) ** 2) ** 0.5

            all_quads.append({
                "quad": pts,
                "area": float(area),
                "aspect": float(aspect),
                "fill": float(fill),
                "rect": (x, y, bw, bh),
                "dist_center": float(dist_center),
            })

    # dedupe by bounding box proximity
    deduped = []
    for cand in sorted(all_quads, key=lambda d: (-d["area"], d["aspect"], d["dist_center"])):
        x, y, bw, bh = cand["rect"]
        keep = True
        for old in deduped:
            ox, oy, obw, obh = old["rect"]
            if abs(x - ox) < 10 and abs(y - oy) < 10 and abs(bw - obw) < 10 and abs(bh - obh) < 10:
                keep = False
                break
        if keep:
            deduped.append(cand)

    return deduped[:10]

def binarize_for_template(gray_warp):
    g = normalized_gray(gray_warp)
    _, th1 = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th2 = threshold_local(g)

    # combine the two
    out = cv2.bitwise_and(th1, th2)
    return out

def template_similarity(bin_img, templ):
    a = bin_img.astype(np.float32) / 255.0
    b = templ.astype(np.float32) / 255.0
    diff = np.mean(np.abs(a - b))
    return 1.0 - float(diff)

def border_mean(gray_warp):
    s = gray_warp.shape[0]
    m = OBJECT_BORDER_MARGIN
    mask = np.zeros_like(gray_warp, dtype=np.uint8)
    cv2.rectangle(mask, (m, m), (s - 1 - m, s - 1 - m), 255, -1)
    vals = gray_warp[mask == 0]
    if vals.size == 0:
        return 0.0
    return float(np.mean(vals))

def x_contrast_measure(gray_warp):
    s = gray_warp.shape[0]
    mask_diag = np.zeros((s, s), dtype=np.uint8)
    cv2.line(mask_diag, (OBJECT_X_MARGIN, OBJECT_X_MARGIN), (s - 1 - OBJECT_X_MARGIN, s - 1 - OBJECT_X_MARGIN), 255, OBJECT_X_THICKNESS)
    cv2.line(mask_diag, (s - 1 - OBJECT_X_MARGIN, OBJECT_X_MARGIN), (OBJECT_X_MARGIN, s - 1 - OBJECT_X_MARGIN), 255, OBJECT_X_THICKNESS)

    mask_center = np.zeros((s, s), dtype=np.uint8)
    cv2.rectangle(mask_center, (18, 18), (s - 19, s - 19), 255, -1)

    diag_vals = gray_warp[(mask_diag > 0) & (mask_center > 0)]
    area_vals = gray_warp[mask_center > 0]

    if diag_vals.size == 0 or area_vals.size == 0:
        return 0.0

    return float(abs(np.mean(diag_vals) - np.mean(area_vals)))

def classify_box_x_object(slot_bgr):
    if slot_bgr is None or slot_bgr.size == 0:
        return STATE_EMPTY, {"kind": "empty", "rect": None}

    gray = cv2.cvtColor(slot_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    candidates = collect_square_candidates(gray)
    if not candidates:
        return STATE_EMPTY, {"kind": "empty", "rect": None}

    best_state = STATE_EMPTY
    best_info = {"kind": "empty", "rect": None}
    best_score = 0.0

    for cand in candidates:
        quad = cand["quad"]
        warped_gray = warp_quad(gray, quad, TEMPLATE_SIZE)
        warped_bin = binarize_for_template(warped_gray)

        score_target = template_similarity(warped_bin, TARGET_TEMPLATE)
        score_obstacle = template_similarity(warped_bin, OBSTACLE_TEMPLATE)

        bmean = border_mean(warped_gray)
        xcontrast = x_contrast_measure(warped_gray)

        # strengthen classification with brightness consistency
        if bmean >= 145:
            score_target += 0.05
        if bmean <= 110:
            score_obstacle += 0.05

        # require visible X contrast
        if xcontrast < 18.0:
            continue

        top_score = max(score_target, score_obstacle)
        if top_score < OBJECT_SCORE_MIN:
            continue

        x, y, bw, bh = cand["rect"]

        if score_target >= score_obstacle:
            state = STATE_TARGET
            kind = "target"
        else:
            state = STATE_OBS
            kind = "obstacle"

        # prefer bigger, centered candidates a bit
        final_score = top_score + 0.00001 * cand["area"] - 0.0004 * cand["dist_center"]

        if final_score > best_score:
            best_score = final_score
            best_state = state
            best_info = {
                "kind": kind,
                "rect": (x, y, bw, bh),
                "score_target": round(score_target, 3),
                "score_obstacle": round(score_obstacle, 3),
                "border_mean": round(bmean, 1),
                "xcontrast": round(xcontrast, 1),
                "area": round(cand["area"], 1),
            }

    return best_state, best_info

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
    obj_states, obj_debug = detect_three_object_slots(frame_bgr)

    _, w = frame_bgr.shape[:2]
    y1, y2 = get_front_roi(frame_bgr)
    color_slots = split_into_slots(w, y1, y2, SLOT_PAD_X_FRAC_COLOR, SLOT_PAD_Y_FRAC_COLOR)

    labels = []
    confs = []

    for i, (x1, sy1, x2, sy2) in enumerate(color_slots):
        roi = frame_bgr[sy1:sy2, x1:x2]

        object_present = (obj_states[i] != STATE_EMPTY)
        object_rect_local = None
        if object_present and obj_debug[i] is not None:
            object_rect_local = obj_debug[i].get("rect")

        lab, conf = predict_slot_color(
            roi,
            clf,
            classes,
            expected_features,
            object_present=object_present,
            object_rect_local=object_rect_local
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

    warmups = 0
    while warmups < CAPTURE_WARMUP_FRAMES:
        ret, frame = cap.read()
        if ret and frame is not None:
            warmups += 1
        time.sleep(0.03)

    attempts = 0
    max_attempts = max(FRAMES_PER_HEADING * 4, 10)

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
            if labels[i] == "UNK":
                color_votes[i]["UNK"] += 1
            else:
                if confs[i] >= 0.70:
                    color_votes[i][labels[i]] += 3
                elif confs[i] >= 0.55:
                    color_votes[i][labels[i]] += 2
                else:
                    color_votes[i][labels[i]] += 1

            if obj_states[i] == STATE_TARGET or obj_states[i] == STATE_OBS:
                object_votes[i][obj_states[i]] += 5
            else:
                object_votes[i][obj_states[i]] += 1

            last_obj_debug[i] = obj_debug[i]

        used_frames += 1
        time.sleep(CAPTURE_SLEEP_BETWEEN)

    colors_out = []
    objs_out = []

    for i in range(3):
        colors_out.append(color_votes[i].most_common(1)[0][0] if color_votes[i] else "UNK")
        objs_out.append(object_votes[i].most_common(1)[0][0] if object_votes[i] else STATE_EMPTY)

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
