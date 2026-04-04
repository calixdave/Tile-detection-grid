import cv2
import numpy as np
import joblib
import time
from collections import Counter

# ============================================================
# USER SETTINGS
# ============================================================

MODEL_PATH = "tile_color_model.joblib"   # change path if needed
CAM_INDEX = 0

VIEW_WIDTH = 960
VIEW_HEIGHT = 540

CAPTURE_SECONDS = 1.2
FRAME_SAMPLE_GAP = 1   # use every frame; increase to 2 if Pi is slow

CONF_THRESH = 0.40

ROI_TOP_FRAC = 0.62
ROI_BOT_FRAC = 0.93
SLOT_PAD_X_FRAC = 0.02
SLOT_PAD_Y_FRAC = 0.06

ALLOW_ROTATIONS = True
ALLOW_REFLECTIONS = False
MIN_KNOWN_NEIGHBORS = 6

# ============================================================
# BIG GRID (same style as before)
# Put your exact 9x10 map here if you want your original one.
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
# COLOR LABEL MAPPING
# ============================================================

LABEL_TO_CHAR = {
    "BLUE":   "B",
    "GREEN":  "G",
    "RED":    "R",
    "YELLOW": "Y",
    "PINK":   "M",
    "PURPLE": "P",
    "UNKNOWN":"?"
}

DISPLAY_ORDER = ["BLUE", "GREEN", "RED", "YELLOW", "PINK", "PURPLE", "UNKNOWN"]

# ============================================================
# LOCAL GRID / HEADING MAPPING
# Agent stays at center = (1,1)
# For each heading, the 3 visible slots are the nearest row
# ============================================================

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

model = joblib.load(MODEL_PATH)

# ============================================================
# FEATURE EXTRACTION
# Must match training style from our earlier code:
# center crop -> resize 64x64 -> LAB + HSV means/stds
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
        pred = model.predict(feats)[0]
        label = str(pred).upper()
        conf = 1.0

    if conf < conf_thresh:
        return "UNKNOWN", conf

    if label not in LABEL_TO_CHAR:
        return "UNKNOWN", conf

    return label, conf

# ============================================================
# HELPERS
# ============================================================

def pretty_matrix(mat):
    return "\n".join([" ".join(row) for row in mat])

def empty_local_grid():
    g = [["?" for _ in range(3)] for _ in range(3)]
    g[1][1] = "A"
    return g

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
            txt = labels[i]
            cv2.putText(out, txt, (x0 + 8, y0 + 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return out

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

def local_neighbors_only(local3):
    vals = []
    for r in range(3):
        for c in range(3):
            if (r, c) == (1, 1):
                continue
            vals.append(local3[r][c])
    return vals

def get_window(big, center_r, center_c):
    H = len(big)
    W = len(big[0])

    out = [["#" for _ in range(3)] for _ in range(3)]
    for dr in [-1, 0, +1]:
        for dc in [-1, 0, +1]:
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
            if a == "?":
                continue
            if b == "#":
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
                        "score": (matched, known),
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
    last_labels = ["", "", ""]

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        frame = cv2.resize(frame, (VIEW_WIDTH, VIEW_HEIGHT))

        boxes = roi_slots(frame)

        if frame_count % FRAME_SAMPLE_GAP == 0:
            current_labels = []

            for i, (x0, y0, x1, y1) in enumerate(boxes):
                crop = frame[y0:y1, x0:x1]
                label, conf = predict_color(crop, CONF_THRESH)
                slot_votes[i][label] += 1
                current_labels.append(f"{label[:1]} {conf:.2f}")

            last_labels = current_labels

        shown = draw_roi_slots(frame, last_labels)

        elapsed = time.time() - start
        remain = max(0.0, CAPTURE_SECONDS - elapsed)

        cv2.putText(shown, f"Heading: {heading}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(shown, f"Capturing... {remain:.1f}s", (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.putText(shown, "Press Q to quit", (20, 115),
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

    return final_labels

# ============================================================
# MAIN
# ============================================================

def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIEW_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIEW_HEIGHT)

    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        return

    local3 = empty_local_grid()

    print("\n===================================")
    print("COLOR-ONLY GRID DETECTION + MAPPING")
    print("===================================")
    print("Instructions:")
    print("1. Put robot/camera facing FRONT view")
    print("2. Press C to start FRONT capture")
    print("3. Then rotate camera/robot clockwise and repeat")
    print("4. Order must be: FRONT -> RIGHT -> BACK -> LEFT")
    print("5. Press Q anytime to quit\n")

    step = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            frame = cv2.resize(frame, (VIEW_WIDTH, VIEW_HEIGHT))
            preview = draw_roi_slots(frame)

            cv2.putText(preview, f"Ready for: {HEADING_SEQUENCE[step]}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.putText(preview, "Press C to capture this heading", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(preview, "Press M to map now | Q to quit", (20, 115),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            cv2.imshow("Color Grid Detection", preview)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break

            elif key == ord('c'):
                heading = HEADING_SEQUENCE[step]
                result = capture_heading(cap, heading)

                if result is None:
                    break

                coords = HEADING_TO_CELLS[heading]

                for i, (dx, dy) in enumerate(coords):
                    rr = 1 - dy
                    cc = 1 + dx
                    label = result[i]
                    ch = LABEL_TO_CHAR.get(label, "?")
                    local3[rr][cc] = ch

                print(f"\nCaptured {heading}: {result}")
                print("\nCurrent local 3x3 grid:")
                print(pretty_matrix(local3))

                step += 1
                if step >= 4:
                    print("\nAll 4 headings captured. Press M to map, or Q to quit.")
                    step = 0

            elif key == ord('m'):
                print("\nFinal local 3x3 grid:")
                print(pretty_matrix(local3))

                match = find_best_match(local3)

                if match is None:
                    print("\nNo valid match found in BIG_GRID.")
                else:
                    print("\nMATCH RESULT")
                    print("-----------------------------")
                    print(f"match_type          = {match['match_type']}")
                    print(f"center_row          = {match['center_row']}")
                    print(f"center_col          = {match['center_col']}")
                    print(f"rotation_ccw_deg    = {match['rotation_ccw_deg']}")
                    print(f"flipped             = {match['flipped']}")
                    print(f"score               = {match['matched']}/{match['known']}")
                    print("\nWindow used:")
                    print(pretty_matrix(match["window"]))

                    print("\nLocal grid after transform used in match:")
                    print(pretty_matrix(match["local_used"]))

                    # reset for a new scan
                    local3 = empty_local_grid()
                    print("\nLocal grid reset for next run.")

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
