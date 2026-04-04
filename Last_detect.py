def classify_box_x_object(slot_bgr):
    if slot_bgr is None or slot_bgr.size == 0:
        return STATE_EMPTY

    gray = cv2.cvtColor(slot_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    h, w = gray.shape[:2]
    area_total = h * w
    if area_total < 200:
        return STATE_EMPTY

    # Binary masks
    _, white_mask = cv2.threshold(gray, 170, 255, cv2.THRESH_BINARY)
    _, black_mask = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)

    # Find strong central bright blob (candidate white box)
    cnts_w, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts_b, _ = cv2.findContours(black_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    def best_box_candidate(contours):
        best = None
        best_score = -1e9
        cx0 = w / 2.0
        cy0 = h / 2.0

        for c in contours:
            area = cv2.contourArea(c)
            if area < 0.05 * area_total:
                continue

            x, y, bw, bh = cv2.boundingRect(c)
            if bw < 8 or bh < 8:
                continue

            rect_area = bw * bh
            fill = area / max(1.0, rect_area)
            aspect = bw / max(1.0, bh)
            if aspect < 0.55 or aspect > 1.80:
                continue

            cxc = x + bw / 2.0
            cyc = y + bh / 2.0
            dist2 = (cxc - cx0) ** 2 + (cyc - cy0) ** 2

            # prefer larger, fuller, centered box
            score = 2.0 * area + 200.0 * fill - 0.01 * dist2
            if score > best_score:
                best_score = score
                best = (x, y, bw, bh)

        return best

    white_box = best_box_candidate(cnts_w)
    black_box = best_box_candidate(cnts_b)

    def diagonal_band_score(gray_roi, expect_dark_x):
        hh, ww = gray_roi.shape[:2]
        if hh < 8 or ww < 8:
            return 0.0

        yy, xx = np.indices((hh, ww))
        d1 = np.abs(yy - (hh / max(1, ww)) * xx)
        d2 = np.abs(yy - ((-hh / max(1, ww)) * xx + hh))

        band = (d1 < 0.12 * hh) | (d2 < 0.12 * hh)
        if np.count_nonzero(band) < 10:
            return 0.0

        vals = gray_roi[band]
        if vals.size == 0:
            return 0.0

        mean_diag = float(np.mean(vals))
        mean_all = float(np.mean(gray_roi))

        if expect_dark_x:
            return mean_all - mean_diag   # positive if diagonals are darker
        else:
            return mean_diag - mean_all   # positive if diagonals are brighter

    # Check white box with dark X => TARGET
    if white_box is not None:
        x, y, bw, bh = white_box
        roi = gray[y:y+bh, x:x+bw]
        if roi.size != 0:
            mean_box = float(np.mean(roi))
            x_score = diagonal_band_score(roi, expect_dark_x=True)
            if mean_box > 150 and x_score > 18:
                return STATE_TARGET

    # Check black box with bright X => OBSTACLE
    if black_box is not None:
        x, y, bw, bh = black_box
        roi = gray[y:y+bh, x:x+bw]
        if roi.size != 0:
            mean_box = float(np.mean(roi))
            x_score = diagonal_band_score(roi, expect_dark_x=False)
            if mean_box < 105 and x_score > 18:
                return STATE_OBS

    return STATE_EMPTY
