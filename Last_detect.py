import cv2
import numpy as np
import joblib
import time
from collections import Counter

# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "tile_color_model.joblib"

CAMERA_INDEX = 0
VIEW_WIDTH = 640
VIEW_HEIGHT = 480

CAPTURE_SECONDS = 1.2
FRAME_SAMPLE_GAP = 1

CONF_THRESH = 0.00   # keep low for debugging first

ROI_TOP_FRAC = 0.62
ROI_BOT_FRAC = 0.93
SLOT_PAD_X_FRAC = 0.02
SLOT_PAD_Y_FRAC = 0.06

ALLOW_ROTATIONS = True
ALLOW_REFLECTIONS = False
MIN_KNOWN_NEIGHBORS = 6

SHOW_DEBUG_PRED = True

# ============================================================
# BIG GRID
# Replace with your exact map if needed
# ============================================================

BIG_GRID = [
    ['B','Y','R','G','B','Y','Y','M','P','Y'],
    ['B','R','R','Y','P','B','R','R','M','M'],
    ['Y','G','B','B','G','G','Y','M','M','M'],
    ['R','B','P','G','M','Y','P','B','Y','P'],
    ['R','M','M','G','P','Y','G','R','B','G'],
    ['Y','P','G','R','B','M','M','Y','G','R'],
    ['P','B','Y','M','R','G','B','P','Y','B'],
    ['G','Y','R','P','M','B','G','Y','R','M'],
    ['B','M','G','Y','P','R','M','G','B','Y']
]

# ============================================================
# LABEL MAP
# ============================================================

LABEL_TO_CHAR = {
    "BLUE": "B",
    "GREEN": "G",
    "RED": "R",
    "YELLOW": "Y",
    "PINK": "M",
    "PURPLE": "P",
    "UNKNOWN": "?"
}

HEADING_TO_CELLS = {
    "FRONT": [(-1, +1), (0, +1), (+1, +1)],
    "RIGHT": [(+1, +1), (+1, 0), (+1, -1)],
    "BACK":  [(+1, -1), (0, -1), (-1, -1)],
    "LEFT":  [(-1, -1), (-1, 0), (-1, +1)],
}

HEADING_SEQUENCE = ["FRONT", "RIGHT", "BACK", "LEFT"]

# ============================================================
# HELPERS
# ============================================================

def pretty_matrix(mat):
    return "\n".join(" ".join(row) for row in mat)

def empty_local_grid():
    g = [["?" for _ in range(3)] for _ in range(3)]
    g[1][1] = "A"
    return g

def rotate_grid_90_ccw(grid):
    arr = np.array(grid)
    return arr.T[::-1].tolist()

def reflect_grid_lr(grid):
    return [row[::-1] for row in grid]

def transform_grid(grid, rot_ccw=0, flip=False):
    g = [row[:] for row in grid]
    if flip:
        g = reflect_grid_lr(g)
    for _ in range(rot_ccw % 4):
        g = rotate_grid_90_ccw(g)
    return g

def get_window(big, center_r, center_c):
    H = len(big)
    W = len(big[0])
    out = [["#" for _ in range(3)] for _ in range(3)]
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            rr = center_r + dr
            cc = center_c + dc
            if 0 <= rr < H and 0 <= cc < W:
                out[dr + 1][dc + 1] = big[rr][cc]
    out[1][1] = "A"
    return out

def score_match(local3, win3):
    known = 0
    matched = 0
    for r in range(3):
        for c in range(3):
            if (r, c) == (1, 1):
                continue
            a = local3[r][c]
            b = win3[r][c]
            if a == "?" or b == "#":
                continue
            known += 1
            if a == b:
                matched += 1
    return matched, known

def find_best_match(local3):
    candidates = []

    transforms = [(0, False)]
    if ALLOW_ROTATIONS:
        transforms = []
        for rot in [0, 1, 2, 3]:
            transforms.append((rot, False))
            if ALLOW_REFLECTIONS:
                transforms.append((rot, True))

    H = len(BIG_GRID)
    W = len(BIG_GRID[0])

    for rot, flip in transforms:
        test_grid = transform_grid(local3, rot_ccw=rot, flip=flip)

        for r in range(H):
            for c in range(W):
                win = get_window(BIG_GRID, r, c)
                matched, known = score_match(test_grid, win)
                if known >= MIN_KNOWN_NEIGHBORS:
                    candidates.append({
                        "center_row": r,
                        "center_col": c,
                        "rotation_ccw_deg": rot * 90,
                        "flipped": flip,
                        "matched": matched,
                        "known": known,
                        "window": win,
                        "local_used": test_grid
                    })

    if not candidates:
        return None

    candidates.sort(key=lambda x: (x["matched"], x["known"]), reverse=True)
    best = candidates[0]
    ties = sum(
        1 for c in candidates
        if c["matched"] == best["matched"] and c["known"] == best["known"]
    )
    best["match_type"] = "unique_strict" if ties == 1 else "ambiguous"
    return best

# ============================================================
# MODEL LOAD
# ============================================================

def extract_model_from_loaded(loaded):
    if not isinstance(loaded, dict):
        return loaded

    print("[DEBUG] Loaded object is a dict.")
    print("[DEBUG] Dict keys:", list(loaded.keys()))

    candidate_keys = [
        "model", "clf", "classifier", "svc", "svm", "net"
    ]

    for key in candidate_keys:
        if key in loaded:
            print(f"[DEBUG] Using model from dict key: {key}")
            return loaded[key]

    # fallback: first value that looks like a model
    for key, value in loaded.items():
        if hasattr(value, "predict") or hasattr(value, "predict_proba"):
            print(f"[DEBUG] Using first model-like dict value from key: {key}")
            return value

    return None

def load_model(model_path):
    loaded = joblib.load(model_path)

    print("[DEBUG] Loaded object type:", type(loaded))

    model = extract_model_from_loaded(loaded)

    if model is None:
        print("ERROR: Could not find classifier inside loaded joblib file.")
        print("Please re-copy the correct tile_color_model.joblib from your working computer.")
        raise SystemExit(1)

    print("[DEBUG] Final model type:", type(model))

    if hasattr(model, "classes_"):
        print("[DEBUG] Model classes:", model.classes_)
    else:
        print("[DEBUG] Model has no classes_ attribute")

    if not (hasattr(model, "predict") or hasattr(model, "predict_proba")):
        print("ERROR: Loaded object is not a usable classifier.")
        raise SystemExit(1)

    return model

# ============================================================
# FEATURE EXTRACTION
# Must match training style
# ============================================================

def extract_features(img):
    h, w = img.shape[:2]
    y0, y1 = int(0.25 * h), int(0.75 * h)
    x0, x1 = int(0.25 * w), int(0.75 * w)

    roi = img[y0:y1, x0:x1]
    if roi.size == 0:
        return None

    roi = cv2.resize(roi, (64, 64), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    feats = []
    for arr in (lab, hsv):
        flat = arr.reshape(-1, 3).astype(np.float32)
        feats.extend(flat.mean(axis=0))
        feats.extend(flat.std(axis=0))

    return np.array(feats, dtype=np.float32).reshape(1, -1)

def predict_color(model, img, conf_thresh=CONF_THRESH):
    feats = extract_features(img)
    if feats is None:
        return "UNKNOWN", 0.0

    label = "UNKNOWN"
    conf = 0.0

    if hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(feats)[0]
            idx = int(np.argmax(probs))
            conf = float(probs[idx])

            if hasattr(model, "classes_"):
                label = str(model.classes_[idx]).upper()
            else:
                pred = model.predict(feats)[0]
                label = str(pred).upper()

            if SHOW_DEBUG_PRED:
                print(f"[DEBUG] predict_proba -> label={label}, conf={conf:.3f}, probs={probs}")

        except Exception as e:
            print("[DEBUG] predict_proba failed:", e)

    if label == "UNKNOWN" and hasattr(model, "predict"):
        try:
            pred = model.predict(feats)[0]
            label = str(pred).upper()
            conf = 1.0
            if SHOW_DEBUG_PRED:
                print(f"[DEBUG] predict -> label={label}, conf={conf:.3f}")
        except Exception as e:
            print("[DEBUG] predict failed:", e)
            return "UNKNOWN", 0.0

    if conf < conf_thresh:
        if SHOW_DEBUG_PRED:
            print(f"[DEBUG] below threshold -> label={label}, conf={conf:.3f}, thresh={conf_thresh}")
        return "UNKNOWN", conf

    if label not in LABEL_TO_CHAR:
        if SHOW_DEBUG_PRED:
            print(f"[DEBUG] label not in LABEL_TO_CHAR -> {label}")
        return "UNKNOWN", conf

    return label, conf

# ============================================================
# CAMERA
# ============================================================

def open_camera(camera_index=CAMERA_INDEX):
    tried = []

    # Try V4L2 first on Pi
    for idx in [camera_index, 1, 2]:
        tried.append(f"V4L2 index {idx}")
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIEW_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIEW_HEIGHT)
            ok, frame = cap.read()
            if ok and frame is not None:
                print(f"[INFO] Opened camera with V4L2 at index {idx}")
                print("[INFO] First frame shape:", frame.shape)
                return cap, idx
            cap.release()

    # Fallback default backend
    for idx in [camera_index, 1, 2]:
        tried.append(f"default index {idx}")
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIEW_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIEW_HEIGHT)
            ok, frame = cap.read()
            if ok and frame is not None:
                print(f"[INFO] Opened camera with default backend at index {idx}")
                print("[INFO] First frame shape:", frame.shape)
                return cap, idx
            cap.release()

    print("ERROR: Could not open camera.")
    print("Tried:", tried)
    return None, None

# ============================================================
# ROI / DRAW
# ============================================================

def roi_slots(frame):
    h, w = frame.shape[:2]

    y0 = int(h * ROI_TOP_FRAC)
    y1 = int(h * ROI_BOT_FRAC)

    slot_w = w // 3
    boxes = []

    for i in range(3):
        x0 = i * slot_w
        x1 = (i + 1) * slot_w

        pad_x = int((x1 - x0) * SLOT_PAD_X_FRAC)
        pad_y = int((y1 - y0) * SLOT_PAD_Y_FRAC)

        bx0 = max(0, x0 + pad_x)
        by0 = max(0, y0 + pad_y)
        bx1 = min(w, x1 - pad_x)
        by1 = min(h, y1 - pad_y)

        boxes.append((bx0, by0, bx1, by1))

    return boxes

def draw_roi_slots(frame, labels=None):
    out = frame.copy()
    boxes = roi_slots(frame)

    for i, (x0, y0, x1, y1) in enumerate(boxes):
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 0), 2)
        if labels and i < len(labels):
            cv2.putText(out, labels[i], (x0 + 8, y0 + 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return out

# ============================================================
# CAPTURE HEADING
# ============================================================

def capture_heading(cap, model, heading):
    start = time.time()
    frame_count = 0

    slot_votes = [Counter(), Counter(), Counter()]
    last_labels = ["", "", ""]

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        frame = cv2.resize(frame, (VIEW_WIDTH, VIEW_HEIGHT))

        if frame_count % FRAME_SAMPLE_GAP == 0:
            boxes = roi_slots(frame)
            current_labels = []

            for i, (x0, y0, x1, y1) in enumerate(boxes):
                crop = frame[y0:y1, x0:x1]
                label, conf = predict_color(model, crop, CONF_THRESH)
                slot_votes[i][label] += 1
                current_labels.append(f"{label[:1]} {conf:.2f}")

            last_labels = current_labels

        shown = draw_roi_slots(frame, last_labels)

        elapsed = time.time() - start
        remain = max(0.0, CAPTURE_SECONDS - elapsed)

        cv2.putText(shown, f"Heading: {heading}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.putText(shown, f"Capturing... {remain:.1f}s", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(shown, "Q=quit", (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        cv2.imshow("Color Grid Detection", shown)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            return None

        if elapsed >= CAPTURE_SECONDS:
            break

        frame_count += 1

    final_labels = []
    for i in range(3):
        if not slot_votes[i]:
            final_labels.append("UNKNOWN")
        else:
            final_labels.append(slot_votes[i].most_common(1)[0][0])

    print(f"[INFO] Observed {heading} colors (L->R): {final_labels}")
    print(f"[INFO] Used frames: {frame_count + 1}")

    return final_labels

# ============================================================
# MAIN
# ============================================================

def main():
    model = load_model(MODEL_PATH)

    cap, cam_idx = open_camera(CAMERA_INDEX)
    if cap is None:
        return

    local3 = empty_local_grid()
    step = 0

    print("\n===================================")
    print("COLOR ONLY GRID DETECTION + MAPPING")
    print("===================================")
    print(f"Using camera index: {cam_idx}")
    print("Order: FRONT -> RIGHT -> BACK -> LEFT")
    print("Press C to capture current heading")
    print("Press M to map current 3x3 grid")
    print("Press R to reset local grid")
    print("Press Q to quit\n")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            frame = cv2.resize(frame, (VIEW_WIDTH, VIEW_HEIGHT))
            preview = draw_roi_slots(frame)

            cv2.putText(preview, f"Ready for: {HEADING_SEQUENCE[step]}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.putText(preview, "C=capture  M=map  R=reset  Q=quit", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow("Color Grid Detection", preview)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break

            elif key == ord('r'):
                local3 = empty_local_grid()
                step = 0
                print("\n[INFO] Local grid reset.")
                print(pretty_matrix(local3))

            elif key == ord('c'):
                heading = HEADING_SEQUENCE[step]
                result = capture_heading(cap, model, heading)

                if result is None:
                    break

                coords = HEADING_TO_CELLS[heading]

                for i, (dx, dy) in enumerate(coords):
                    rr = 1 - dy
                    cc = 1 + dx
                    label = result[i]
                    ch = LABEL_TO_CHAR.get(label, "?")
                    local3[rr][cc] = ch

                print(f"\n[INFO] Current local 3x3 grid after {heading}:")
                print(pretty_matrix(local3))

                step += 1
                if step >= 4:
                    step = 0
                    print("\n[INFO] All four headings captured. Press M to map.")

            elif key == ord('m'):
                print("\n=== SCAN OVER ===")
                letters_row = ",".join(local3[0] + local3[1] + local3[2])
                known_neighbors = sum(
                    1 for r in range(3) for c in range(3)
                    if (r, c) != (1, 1) and local3[r][c] != "?"
                )
                print("letters_row:", letters_row)
                print(f"known_neighbors: {known_neighbors}/8")

                match = find_best_match(local3)

                if match is None:
                    print("No valid match found in BIG_GRID.")
                else:
                    print("\nBest match:")
                    print(f"match_type: {match['match_type']}")
                    print(f"center=(Row{match['center_row']}, Col{match['center_col']})")
                    print(f"rotation_ccw_deg={match['rotation_ccw_deg']}")
                    print(f"flipped={match['flipped']}")
                    print(f"score={match['matched']}/{match['known']}")

                    print("\nWindow used:")
                    print(pretty_matrix(match["window"]))

                    print("\nLocal grid used for match:")
                    print(pretty_matrix(match["local_used"]))

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
