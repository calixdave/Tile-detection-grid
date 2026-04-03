import cv2
import numpy as np
import os
import time
import joblib
from collections import defaultdict, Counter

# =============================================================================
# TERMINAL-ONLY FAST SCAN + MATCH 9x10
# - no OpenCV windows
# - no live preview loop
# - center-crops the camera view to reduce work
# - uses lower processing width to reduce strain
# - saves final letters as one row in a text file in the script folder
# - also saves matched location + facing/orientation information
# =============================================================================

# ------------------------------
# CAMERA / PROCESSING
# ------------------------------
CAMERA_INDEX = 0
CAMERA_FRAME_WIDTH = 960
CAMERA_FRAME_HEIGHT = 540
CAMERA_FPS = 30

# Width used for processing after capture
PROCESS_WIDTH = 960

# Crop the horizontal field of view to only the useful front region.
# 0.72 means keep the centered 72% of the frame width.
USE_CENTER_CROP = True
CENTER_CROP_FRAC = 0.72

# Capture timing
COLOR_CAPTURE_SECONDS = 1.1
OBJECT_CAPTURE_SECONDS = 1.3
HEADING_CAPTURE_SECONDS = max(COLOR_CAPTURE_SECONDS, OBJECT_CAPTURE_SECONDS)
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

# Color ROI = tighter
SLOT_PAD_X_FRAC_COLOR = 0.025
SLOT_PAD_Y_FRAC_COLOR = 0.07

# Object ROI = looser, but still reduced a bit for speed
SLOT_PAD_X_FRAC_OBJ = 0.005
SLOT_PAD_Y_FRAC_OBJ = 0.01
OBJ_EXPAND_X_FRAC = 0.08
OBJ_EXPAND_Y_FRAC = 0.08

# ------------------------------
# MODEL
# ------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "tile_color_model.joblib")
OUTPUT_TXT_PATH = os.path.join(os.path.dirname(__file__), "scan_result_letters.txt")

CONF_THRESH = 0.45
PATCH_CONF_MIN = 0.35
PATCH_WIN_FRAC = 0.28
SLOT_VOTE_FRACTION_MIN = 0.45
USE_NORMALIZE_LIGHTING = False

# Stronger unknown rejection
REGION_CONF_MIN = 0.55
TOP2_MARGIN_MIN = 0.18
PATCH_MIN_ACCEPTS = 3
HEADING_VOTE_MIN_FRAC = 0.50

# Quick reject for colors outside dataset
DARK_V_MAX = 60
LOW_S_MAX = 40
WHITE_V_MIN = 190
FLAT_V_STD_MAX = 18

# Match settings
ALLOW_ROTATIONS = True
ALLOW_REFLECTIONS = False
MIN_KNOWN_NEIGHBORS = 6

# ------------------------------
# OBJECT STATES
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

# # =============================================================================
# # Profiling
# # =============================================================================
# class LoopProfiler:
#     def __init__(self, name="PROFILER", report_every=None, enabled=True):
#         self.name = name
#         self.report_every = report_every
#         self.enabled = enabled
#         self.stats = {}
#         self.cycle_idx = 0
#         self.cycle_t0 = None
#         self.window_t0 = time.perf_counter()

#     def _ensure(self, name):
#         if name not in self.stats:
#             self.stats[name] = {"total": 0.0, "count": 0, "max": 0.0}

#     def add_sample(self, name, dt):
#         if not self.enabled:
#             return
#         self._ensure(name)
#         self.stats[name]["total"] += dt
#         self.stats[name]["count"] += 1
#         if dt > self.stats[name]["max"]:
#             self.stats[name]["max"] = dt

#     @contextmanager
#     def section(self, name):
#         if not self.enabled:
#             yield
#             return
#         t0 = time.perf_counter()
#         try:
#             yield
#         finally:
#             self.add_sample(name, time.perf_counter() - t0)

#     def start_cycle(self):
#         if not self.enabled:
#             return
#         self.cycle_t0 = time.perf_counter()

#     def end_cycle(self, total_name="TOTAL"):
#         if not self.enabled:
#             return
#         if self.cycle_t0 is not None:
#             self.add_sample(total_name, time.perf_counter() - self.cycle_t0)
#         self.cycle_idx += 1
#         if self.report_every and self.cycle_idx % self.report_every == 0:
#             self.report(reset=True)

#     def report(self, reset=False, header=None):
#         if not self.enabled or not self.stats:
#             return

#         elapsed = time.perf_counter() - self.window_t0
#         title = header if header else self.name
#         print("\n  grid_program_pi_friendly.py:208 - grid_program_last_withupdates.py:193" + "=" * 72)
#         print(f"[{title}] samples={self.cycle_idx} window={elapsed:.3f}s  grid_program_pi_friendly.py:209 - grid_program_last_withupdates.py:194")

#         total_keys = [k for k in self.stats if k.startswith("TOTAL")]
#         total_key = total_keys[0] if total_keys else None
#         total_sum = self.stats[total_key]["total"] if total_key else 0.0
#         if total_key and self.stats[total_key]["count"] > 0:
#             avg_total_ms = 1000.0 * self.stats[total_key]["total"] / self.stats[total_key]["count"]
#             fps = 1000.0 / avg_total_ms if avg_total_ms > 0 else 0.0
#             print(f"Avg {total_key}: {avg_total_ms:.2f} ms   (~{fps:.2f} FPS)  grid_program_pi_friendly.py:217 - grid_program_last_withupdates.py:202")
#         print("" * 72)

#         for name, s in sorted(self.stats.items(), key=lambda kv: kv[1]["total"], reverse=True):
#             avg_ms = 1000.0 * s["total"] / max(1, s["count"])
#             max_ms = 1000.0 * s["max"]
#             pct = (100.0 * s["total"] / total_sum) if (total_sum > 0 and name != total_key) else 0.0
#             if name == total_key:
#                 print(f"{name:24s} avg={avg_ms:8.2f} ms   max={max_ms:8.2f} ms  grid_program_pi_friendly.py:225 - grid_program_last_withupdates.py:210")
#             else:
#                 print(f"{name:24s} avg={avg_ms:8.2f} ms   max={max_ms:8.2f} ms   {pct:6.1f}%  grid_program_pi_friendly.py:227 - grid_program_last_withupdates.py:212")
#         print("=  grid_program_pi_friendly.py:228 - grid_program_last_withupdates.py:213" * 72 + "\n")

#         if reset:
#             self.reset()

#     def reset(self):
#         self.stats = {}
#         self.window_t0 = time.perf_counter()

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
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        return cap
    cap.release()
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
        min(h, y2 + ey)
    )


def state_char(s):
    return {
        STATE_UNKNOWN: "?",
        STATE_EMPTY:   "E",
        STATE_OBS:     "O",
        STATE_TARGET:  "T",
    }.get(int(s), "?")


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


def predict_region_label_conf(region_bgr, clf, classes):
    if reject_as_unknown(region_bgr):
        return "UNK", 0.0

    feats = region_features(region_bgr)
    if feats is None:
        return "UNK", 0.0

    probs = clf.predict_proba(feats)[0]
    order = np.argsort(probs)[::-1]

    k1 = int(order[0])
    top1 = float(probs[k1])
    lab1 = str(classes[k1]).upper()

    if len(order) > 1:
        k2 = int(order[1])
        top2 = float(probs[k2])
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

    patches = []
    patches.append(slot_bgr[0:ph, 0:pw])
    patches.append(slot_bgr[0:ph, w-pw:w])
    patches.append(slot_bgr[h-ph:h, 0:pw])
    patches.append(slot_bgr[h-ph:h, w-pw:w])

    strip_h = max(6, int(0.15 * h))
    strip_w = max(6, int(0.15 * w))
    patches.append(slot_bgr[0:strip_h, w//4:3*w//4])
    patches.append(slot_bgr[h-strip_h:h, w//4:3*w//4])
    patches.append(slot_bgr[h//4:3*h//4, 0:strip_w])
    patches.append(slot_bgr[h//4:3*h//4, w-strip_w:w])

    return [p for p in patches if p is not None and p.size != 0]


def predict_slot_color_multiview(slot_bgr, clf, classes):
    patches = get_color_patches(slot_bgr)

    weighted = defaultdict(float)
    hits = Counter()

    for p in patches:
        lab, conf = predict_region_label_conf(p, clf, classes)
        if lab != "UNK" and conf >= PATCH_CONF_MIN:
            weighted[lab] += conf
            hits[lab] += 1

    if weighted:
        best_lab, best_w = max(weighted.items(), key=lambda kv: kv[1])
        total_w = sum(weighted.values())
        frac = best_w / max(1e-9, total_w)
        if hits[best_lab] >= PATCH_MIN_ACCEPTS and frac >= SLOT_VOTE_FRACTION_MIN:
            return best_lab, frac

    lab_full, conf_full = predict_region_label_conf(slot_bgr, clf, classes)
    if lab_full != "UNK" and conf_full >= CONF_THRESH:
        return lab_full, conf_full

    return "UNK", 0.0


# =============================================================================
# ArUco setup / object pipeline
# =============================================================================
def init_aruco():
    if not hasattr(cv2, "aruco"):
        return None, None

    dict_map = {
        "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
        "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
        "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
        "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    }
    dkey = dict_map.get(ARUCO_DICT_NAME, cv2.aruco.DICT_4X4_50)
    aruco_dict = cv2.aruco.getPredefinedDictionary(dkey)

    if hasattr(cv2.aruco, "DetectorParameters"):
        params = cv2.aruco.DetectorParameters()
    else:
        params = cv2.aruco.DetectorParameters_create()

    if hasattr(params, "detectInvertedMarker"):
        params.detectInvertedMarker = True
    if hasattr(params, "cornerRefinementMethod"):
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    if hasattr(params, "adaptiveThreshWinSizeMin"):
        params.adaptiveThreshWinSizeMin = 5
        params.adaptiveThreshWinSizeMax = 31
        params.adaptiveThreshWinSizeStep = 4
    if hasattr(params, "minMarkerPerimeterRate"):
        params.minMarkerPerimeterRate = 0.03
    if hasattr(params, "maxMarkerPerimeterRate"):
        params.maxMarkerPerimeterRate = 3.0
    if hasattr(params, "polygonalApproxAccuracyRate"):
        params.polygonalApproxAccuracyRate = 0.05

    if hasattr(cv2.aruco, "ArucoDetector"):
        return cv2.aruco.ArucoDetector(aruco_dict, params), None
    return None, (aruco_dict, params)


def detect_aruco_corners(gray, detector, legacy_pack):
    if detector is None and legacy_pack is None:
        return [], None

    if detector is not None:
        corners, ids, _ = detector.detectMarkers(gray)
    else:
        aruco_dict, params = legacy_pack
        corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)
    return corners, ids


def aruco_gray_variants(roi_bgr):
    # Use a smaller set than before to reduce cost.
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return [gray, clahe]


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
        if (gx, gy) not in self.votes or not self.votes[(gx, gy)]:
            return "UNK"
        return self.votes[(gx, gy)].most_common(1)[0][0]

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
        if (gx, gy) not in self.votes or not self.votes[(gx, gy)]:
            return STATE_EMPTY
        return int(self.votes[(gx, gy)].most_common(1)[0][0])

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
def detect_three_color_slots(frame_bgr, clf, classes):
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
        lab, conf = predict_slot_color_multiview(roi, clf, classes)
        labels.append(lab)
        confs.append(conf)
    return labels, confs


def detect_three_object_slots(frame_bgr, aruco_detector, aruco_legacy):
    h, w = frame_bgr.shape[:2]
    y1, y2 = get_front_roi(frame_bgr)
    slots_obj = split_into_slots(w, y1, y2, SLOT_PAD_X_FRAC_OBJ, SLOT_PAD_Y_FRAC_OBJ)

    exp_slots = []
    for (x1, sy1, x2, sy2) in slots_obj:
        exp_slots.append(expand_rect(x1, sy1, x2, sy2, w, h, OBJ_EXPAND_X_FRAC, OBJ_EXPAND_Y_FRAC))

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

                    best_slot = min(
                        range(3),
                        key=lambda j: abs(abs_cx - 0.5 * (exp_slots[j][0] + exp_slots[j][2]))
                    )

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
def capture_heading(cap, clf, classes, aruco_detector, aruco_legacy, seconds=HEADING_CAPTURE_SECONDS):
    color_votes = [Counter(), Counter(), Counter()]
    object_votes = [Counter(), Counter(), Counter()]

    t0 = time.time()
    frame_i = 0
    used_frames = 0

    while time.time() - t0 < seconds:
        ok, frame = cap.read()
        if not ok:
            continue

        frame_i += 1
        if FRAME_SAMPLE_RATE > 1 and (frame_i % FRAME_SAMPLE_RATE != 0):
            continue

        frame = prepare_frame(frame)
        used_frames += 1

        labels, _ = detect_three_color_slots(frame, clf, classes)
        obj_states, slot_ids = detect_three_object_slots(frame, aruco_detector, aruco_legacy)

        for i in range(3):
            color_votes[i][labels[i]] += 1
            if len(slot_ids[i]) > 0:
                object_votes[i][obj_states[i]] += 2
            else:
                object_votes[i][STATE_EMPTY] += 1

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
# Matching / fusion / saved output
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
    seq = []
    for k in range(4):
        seq.append(LOCAL_DIRECTIONS_CW[(idx0 + step * k) % 4])
    return seq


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
    # This is a 90-degree counterclockwise rotation.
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
    # rot_deg here is the counterclockwise rotation needed to align
    # the robot-local scan with the BIG_GRID display.
    mapping = {
        0:   "UP",
        90:  "LEFT",
        180: "DOWN",
        270: "RIGHT",
    }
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
            f.write(f"match=unique_strict\n")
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
    if not os.path.exists(MODEL_PATH):
        print("ERROR: tile_color_model.joblib not found:  grid_program_terminal_oriented.py:879 - grid_program_last_withupdates.py:965", MODEL_PATH)
        return

    pack = joblib.load(MODEL_PATH)
    clf = pack["model"]
    classes = pack["classes"]
    print("Loaded model classes:  grid_program_terminal_oriented.py:885 - grid_program_last_withupdates.py:971", classes)

    aruco_detector, aruco_legacy = init_aruco()
    print("Aruco enabled?  grid_program_terminal_oriented.py:888 - grid_program_last_withupdates.py:974", (aruco_detector is not None or aruco_legacy is not None))
    print("Aruco dictionary:  grid_program_terminal_oriented.py:889 - grid_program_last_withupdates.py:975", ARUCO_DICT_NAME)
    print("TARGET IDs:  grid_program_terminal_oriented.py:890 - grid_program_last_withupdates.py:976", TARGET_IDS, " OBSTACLE IDs:", OBSTACLE_IDS)

    cap = open_camera(CAMERA_INDEX)
    if not cap.isOpened():
        print("ERROR: Cannot open camera.  grid_program_terminal_oriented.py:894 - grid_program_last_withupdates.py:980")
        return

    color_grid = VoteGrid3x3Labels()
    raw_object_grid = VoteGrid3x3States()

    print("\nTerminalonly scan mode  grid_program_terminal_oriented.py:900 - grid_program_last_withupdates.py:986")
    print("No OpenCV display windows are used.  grid_program_terminal_oriented.py:901 - grid_program_last_withupdates.py:987")
    print(f"Camera frame: {CAMERA_FRAME_WIDTH}x{CAMERA_FRAME_HEIGHT}  grid_program_terminal_oriented.py:902 - grid_program_last_withupdates.py:988")
    print(f"Processing width: {PROCESS_WIDTH}  grid_program_terminal_oriented.py:903 - grid_program_last_withupdates.py:989")
    print(f"Center crop enabled: {USE_CENTER_CROP}  fraction={CENTER_CROP_FRAC}  grid_program_terminal_oriented.py:904 - grid_program_last_withupdates.py:990")
    print("\nYou can start the 4view scan from ANY robotrelative side.  grid_program_terminal_oriented.py:905 - grid_program_last_withupdates.py:991")
    print("Choose which robotrelative side you will scan first: FRONT / RIGHT / BACK / LEFT  grid_program_terminal_oriented.py:906 - grid_program_last_withupdates.py:992")
    print("Then choose whether each next scan turns CW or CCW around the robot.  grid_program_terminal_oriented.py:907 - grid_program_last_withupdates.py:993")
    print("Type q then Enter to quit.\n  grid_program_terminal_oriented.py:908 - grid_program_last_withupdates.py:994")

    while True:
        start_local_in = input("Start local side [front/right/back/left] (default front): ").strip()
        if start_local_in.lower() == 'q':
            print("Quit.  grid_program_terminal_oriented.py:913 - grid_program_last_withupdates.py:999")
            cap.release()
            return
        if start_local_in == "":
            start_local_in = "front"
        start_local = normalize_local_direction_name(start_local_in)
        if start_local is not None:
            break
        print("Invalid choice. Try again.  grid_program_terminal_oriented.py:921 - grid_program_last_withupdates.py:1007")

    while True:
        sweep_dir = input("Sweep direction [cw/ccw] (default cw): ").strip().lower()
        if sweep_dir == 'q':
            print("Quit.  grid_program_terminal_oriented.py:926 - grid_program_last_withupdates.py:1012")
            cap.release()
            return
        if sweep_dir == "":
            sweep_dir = "cw"
        if sweep_dir in ("cw", "ccw"):
            break
        print("Invalid sweep. Try again.  grid_program_terminal_oriented.py:933 - grid_program_last_withupdates.py:1019")

    scan_sequence = build_scan_sequence(start_local, sweep_dir)

    print("\nPlanned local scan order:  grid_program_terminal_oriented.py:937 - grid_program_last_withupdates.py:1023", " -> ".join(scan_sequence))
    print("Example meaning: these are ROBOTrelative sides, not map directions.\n  grid_program_terminal_oriented.py:938 - grid_program_last_withupdates.py:1024")

    heading_index = 0

    while heading_index < 4:
        heading_name = scan_sequence[heading_index]
        cmd = input(f"Point camera to robot {heading_name}. Press Enter to scan: ").strip().lower()

        if cmd == 'q':
            print("Quit.  grid_program_terminal_oriented.py:947 - grid_program_last_withupdates.py:1033")
            cap.release()
            return

        if cmd == 'r':
            color_grid = VoteGrid3x3Labels()
            raw_object_grid = VoteGrid3x3States()
            heading_index = 0
            print("\n=== Scan reset ===\n  grid_program_terminal_oriented.py:955 - grid_program_last_withupdates.py:1041")
            continue

        print(f"\n=== Capturing robotlocal side: {heading_name} ===  grid_program_terminal_oriented.py:958 - grid_program_last_withupdates.py:1044")
        t0 = time.time()
        colors_3, objs_3, used_frames = capture_heading(
            cap, clf, classes, aruco_detector, aruco_legacy, seconds=HEADING_CAPTURE_SECONDS
        )
        dt = time.time() - t0

        print(f"Used frames: {used_frames}  grid_program_terminal_oriented.py:965 - grid_program_last_withupdates.py:1051")
        print(f"Elapsed: {dt:.2f} s  grid_program_terminal_oriented.py:966 - grid_program_last_withupdates.py:1052")
        print(f"Observed {heading_name} colors (L>R): {colors_3}  grid_program_terminal_oriented.py:967 - grid_program_last_withupdates.py:1053")
        print(f"Observed {heading_name} raw objects (L>R): {[state_char(s) for s in objs_3]}  grid_program_terminal_oriented.py:968 - grid_program_last_withupdates.py:1054")

        cells = HEADING_TO_CELLS[heading_name]
        for tlabel, raw_st, (gx, gy) in zip(colors_3, objs_3, cells):
            color_grid.add(gx, gy, tlabel)
            raw_object_grid.add(gx, gy, raw_st)

        heading_index += 1
        print(f"Scan step {heading_index}/4 done.\n  grid_program_terminal_oriented.py:976 - grid_program_last_withupdates.py:1062")

    final_color_mat = color_grid.matrix()
    final_raw_obj_mat = raw_object_grid.matrix()
    final_state_mat = build_state_grid(final_color_mat, final_raw_obj_mat)

    small_letters = labels_3x3_to_letters(final_color_mat)
    letters_row = flatten_letters_row(small_letters)
    known = count_known_neighbors(small_letters)

    print("\n=== SCAN OVER ===  grid_program_terminal_oriented.py:986 - grid_program_last_withupdates.py:1072")
    print("letters_row:  grid_program_terminal_oriented.py:987 - grid_program_last_withupdates.py:1073", ",".join(letters_row))
    print("known neighbors:  grid_program_terminal_oriented.py:988 - grid_program_last_withupdates.py:1074", f"{known}/8")

    if known >= MIN_KNOWN_NEIGHBORS:
        strict, best = find_locations(BIG_GRID, small_letters, min_known=MIN_KNOWN_NEIGHBORS)
    else:
        strict, best = [], []
        print(f"Not enough known neighbors for reliable 9x10 match (need >= {MIN_KNOWN_NEIGHBORS}).  grid_program_terminal_oriented.py:994 - grid_program_last_withupdates.py:1080")

    if strict and len(strict) == 1:
        r, c, deg, flipped, m, k = strict[0]
        facing_map = rotation_deg_to_map_facing(deg)
        moves = movement_translation_table(facing_map)
        print(f"UNIQUE STRICT MATCH center=(Row={r+1}, Col={c+1})  grid_program_terminal_oriented.py:1000 - grid_program_last_withupdates.py:1086")
        print(f"rotation_ccw_deg={deg}  grid_program_terminal_oriented.py:1001 - grid_program_last_withupdates.py:1087")
        print(f"front_direction={rotation_deg_to_front_label(deg)}  grid_program_terminal_oriented.py:1002 - grid_program_last_withupdates.py:1088")
        print(f"robot_facing_map={facing_map}  grid_program_terminal_oriented.py:1003 - grid_program_last_withupdates.py:1089")
        print(f"score={m}/{k}  flipped={flipped}  grid_program_terminal_oriented.py:1004 - grid_program_last_withupdates.py:1090")
        print("\nMap command > robot should do:  grid_program_terminal_oriented.py:1005 - grid_program_last_withupdates.py:1091")
        print(f"map UP    > {moves['UP']}  grid_program_terminal_oriented.py:1006 - grid_program_last_withupdates.py:1092")
        print(f"map RIGHT > {moves['RIGHT']}  grid_program_terminal_oriented.py:1007 - grid_program_last_withupdates.py:1093")
        print(f"map DOWN  > {moves['DOWN']}  grid_program_terminal_oriented.py:1008 - grid_program_last_withupdates.py:1094")
        print(f"map LEFT  > {moves['LEFT']}  grid_program_terminal_oriented.py:1009 - grid_program_last_withupdates.py:1095")
    elif strict:
        print(f"MULTIPLE STRICT MATCHES ({len(strict)})  grid_program_terminal_oriented.py:1011 - grid_program_last_withupdates.py:1097")
        for idx, (r, c, deg, flipped, m, k) in enumerate(strict[:10], start=1):
            print(
                f"{idx}. center=(Row={r+1}, Col={c+1}) rot={deg} front={rotation_deg_to_front_label(deg)} "
                f"robot_facing_map={rotation_deg_to_map_facing(deg)} flipped={flipped} score={m}/{k}"
            )
    elif best:
        print("No strict match. Best partial match(es):  grid_program_terminal_oriented.py:1018 - grid_program_last_withupdates.py:1104")
        for idx, (r, c, deg, flipped, m, k) in enumerate(best[:10], start=1):
            print(
                f"{idx}. center=(Row={r+1}, Col={c+1}) rot={deg} front={rotation_deg_to_front_label(deg)} "
                f"robot_facing_map={rotation_deg_to_map_facing(deg)} flipped={flipped} score={m}/{k}"
            )

    save_scan_result_txt(OUTPUT_TXT_PATH, letters_row, final_state_mat, strict, best, known, start_local, sweep_dir)
    print(f"\nSaved text result to: {OUTPUT_TXT_PATH}  grid_program_terminal_oriented.py:1026 - grid_program_last_withupdates.py:1112")
    print("\a  grid_program_terminal_oriented.py:1027 - grid_program_last_withupdates.py:1113")  # terminal bell on some systems

    cap.release()


if __name__ == "__main__":
    main()
