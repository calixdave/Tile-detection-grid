import cv2
import numpy as np
import joblib
import time
from collections import Counter

# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "/home/ucanlab/Downloads/tile_color_model.joblib"   # change if needed
CAMERA_INDEX_CANDIDATES = [0, 1, 2]

VIEW_WIDTH = 640
VIEW_HEIGHT = 480

CAPTURE_SECONDS = 1.2
FRAME_SAMPLE_GAP = 1
CONF_THRESH = 0.40

ROI_TOP_FRAC = 0.62
ROI_BOT_FRAC = 0.93
SLOT_PAD_X_FRAC = 0.02
SLOT_PAD_Y_FRAC = 0.06

ALLOW_ROTATIONS = True
ALLOW_REFLECTIONS = False
MIN_KNOWN_NEIGHBORS = 6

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
# LOAD MODEL
# ============================================================

loaded = joblib.load(MODEL_PATH)

# Fix: handle dict vs real model
if isinstance(loaded, dict):
    model = loaded.get("model", None)
    if model is None:
        print("ERROR: Model not found inside dict!")
        exit()
else:
    model = loaded

print("Loaded model type:", type(model))

# ============================================================
# FEATURE EXTRACTION
# Must match your training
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

def predict_color(img, conf_thresh=CONF_THRESH):
    feats = extract_features(img)
    if feats is None:
        return "UNKNOWN", 0.0

    try:
        probs = model.predict_proba(feats)[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        label = str(model.classes_[idx]).upper()
    except Exception:
        label = str(model.predict(feats)[0]).upper()
        conf = 1.0

    if label not in LABEL_TO_CHAR:
        return "UNKNOWN", conf

    if conf < conf_thresh:
        return "UNKNOWN", conf

    return label, conf

# ============================================================
# CAMERA OPENING
# Pi-safer opening block
# ============================================================

def open_camera():
    tried = []

    for idx in CAMERA_INDEX_CANDIDATES:
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)

        if not cap.isOpened():
            tried.append(f"index {idx} with CAP_V4L2: failed to open")
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIEW_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIEW_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, 30)

        # warm up
        ok = False
        frame = None
        for _ in range(12):
            ret, frm = cap.read()
            if ret and frm is not None and frm.size > 0:
                ok = True
                frame = frm
                break
            time.sleep(0.05)

        if ok:
            print(f"[INFO] Camera opened successfully at index {idx} using CAP_V4L2")
            print(f"[INFO] First frame shape: {frame.shape}")
            return cap, idx

        tried.append(f"index {idx} with CAP_V4L2: opened but no valid frames")
        cap.release()

    print("[ERROR] Could not open any camera.")
    for msg in tried:
        print(" -", msg)
    return None, None

# ============================================================
# GRID HELPERS
# ============================================================

def empty_local_grid():
    grid = [["?" for _ in range(3)] for _ in range(3)]
    grid[1][1] = "A"
    return grid

def pretty_matrix(mat):
    return "\n".join(" ".join(row) for row in mat)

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

def draw_preview(frame, labels=None, heading_text=""):
    out = frame.copy()
    boxes = roi_slots(frame)

    for i, (x0, y0, x1, y1) in enumerate(boxes):
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 0), 2)
        if labels and i < len(labels):
            cv2.putText(
                out, labels[i], (x0 + 8, y0 + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2
            )

    if heading_text:
        cv2.putText(
            out, heading_text, (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2
        )

    return out

# ============================================================
# MAPPING HELPERS
# ============================================================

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
    matched = 0
    known = 0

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

    num_best = sum(
        1 for c in candidates
        if c["matched"] == best["matched"] and c["known"] == best["known"]
    )

    best["match_type"] = "unique_strict" if num_best == 1 else "ambiguous"
    return best

# ============================================================
# CAPTURE ONE HEADING
# ============================================================

def capture_heading(cap, heading):
    start = time.time()
    frame_count = 0
    slot_votes = [Counter(), Counter(), Counter()]
    last_text = ["", "", ""]

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        frame = cv2.resize(frame, (VIEW_WIDTH, VIEW_HEIGHT))

        if frame_count % FRAME_SAMPLE_GAP == 0:
            boxes = roi_slots(frame)
            temp_text = []

            for i, (x0, y0, x1, y1) in enumerate(boxes):
                crop = frame[y0:y1, x0:x1]
                label, conf = predict_color(crop, CONF_THRESH)
                slot_votes[i][label] += 1
                temp_text.append(f"{label[:1]} {conf:.2f}")

            last_text = temp_text

        elapsed = time.time() - start
        remain = max(0.0, CAPTURE_SECONDS - elapsed)

        shown = draw_preview(
            frame,
            labels=last_text,
            heading_text=f"Capturing {heading} | {remain:.1f}s"
        )

        cv2.putText(
            shown, "Q = quit", (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
        )

        cv2.imshow("Color Grid Only", shown)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            return None

        if elapsed >= CAPTURE_SECONDS:
            break

        frame_count += 1

    final_labels = []
    for i in range(3):
        if len(slot_votes[i]) == 0:
            final_labels.append("UNKNOWN")
        else:
            final_labels.append(slot_votes[i].most_common(1)[0][0])

    return final_labels

# ============================================================
# MAIN
# ============================================================

def main():
    cap, cam_idx = open_camera()
    if cap is None:
        return

    local3 = empty_local_grid()
    step = 0

    print("\n====================================")
    print("COLOR ONLY GRID DETECTION + MAPPING")
    print("====================================")
    print(f"Using camera index: {cam_idx}")
    print("Order: FRONT -> RIGHT -> BACK -> LEFT")
    print("Press C to capture current heading")
    print("Press M to map current 3x3 grid")
    print("Press R to reset local grid")
    print("Press Q to quit\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            frame = cv2.resize(frame, (VIEW_WIDTH, VIEW_HEIGHT))
            heading = HEADING_SEQUENCE[step]

            preview = draw_preview(frame, heading_text=f"Ready: {heading}")
            cv2.putText(
                preview, "C=capture  M=map  R=reset  Q=quit", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
            )

            cv2.imshow("Color Grid Only", preview)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break

            elif key == ord('r'):
                local3 = empty_local_grid()
                step = 0
                print("\n[INFO] Local grid reset.")
                print(pretty_matrix(local3))

            elif key == ord('c'):
                result = capture_heading(cap, heading)
                if result is None:
                    break

                coords = HEADING_TO_CELLS[heading]
                for i, (dx, dy) in enumerate(coords):
                    rr = 1 - dy
                    cc = 1 + dx
                    ch = LABEL_TO_CHAR.get(result[i], "?")
                    local3[rr][cc] = ch

                print(f"\nCaptured {heading}: {result}")
                print("Current local 3x3:")
                print(pretty_matrix(local3))

                step = (step + 1) % 4

            elif key == ord('m'):
                print("\nFinal local 3x3:")
                print(pretty_matrix(local3))

                match = find_best_match(local3)

                if match is None:
                    print("\nNo valid match found.")
                else:
                    print("\nMATCH RESULT")
                    print("----------------------")
                    print(f"match_type       = {match['match_type']}")
                    print(f"center_row       = {match['center_row']}")
                    print(f"center_col       = {match['center_col']}")
                    print(f"rotation_ccw_deg = {match['rotation_ccw_deg']}")
                    print(f"flipped          = {match['flipped']}")
                    print(f"score            = {match['matched']}/{match['known']}")
                    print("\nWindow used:")
                    print(pretty_matrix(match["window"]))
                    print("\nLocal used:")
                    print(pretty_matrix(match["local_used"]))

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
