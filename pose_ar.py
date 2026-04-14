import cv2
import numpy as np
import os

# --- Config ---
CALIB_PATH = "../Check_Calibration/calibration_result.npz"
VIDEO_PATH = "./data/sample.mp4"
CHESSBOARD_SIZE = (6, 4)   # inner corners (cols, rows) — sample2.mp4 기준
SQUARE_SIZE = 1.0           # 단위: 체스보드 한 칸

# 미니 도시 건물 배치: (x, y, width, depth, height, BGR_color)
# 6x4 inner corners → 유효 범위 (0,0) ~ (5,3)
BUILDINGS = [
    # x,   y,   w,   d,   h,    color (BGR)
    (0.1, 0.1, 0.8, 0.8, 3.0, (200, 100,  50)),
    (1.1, 0.1, 0.8, 0.8, 1.5, ( 50, 200, 100)),
    (2.1, 0.1, 0.8, 0.8, 2.5, (100,  50, 200)),
    (3.1, 0.1, 0.8, 0.8, 1.0, (200, 200,  50)),
    (4.1, 0.1, 0.8, 0.8, 3.5, ( 50, 200, 200)),
    (0.1, 1.1, 0.8, 0.8, 1.8, (200,  50, 200)),
    (1.1, 1.1, 1.8, 0.8, 0.6, (160, 160, 200)),
    (3.1, 1.1, 0.8, 0.8, 2.2, (100, 200, 150)),
    (4.1, 1.1, 0.8, 0.8, 1.4, (200, 150, 100)),
    (0.1, 2.1, 0.8, 0.8, 1.2, ( 80, 120, 220)),
    (1.1, 2.1, 0.8, 0.8, 2.8, (220,  80, 120)),
    (2.1, 2.1, 0.8, 1.8, 1.5, (120, 220,  80)),
    (4.1, 2.1, 0.8, 0.8, 2.0, (220, 220, 220)),
]


def load_calibration(path: str):
    data = np.load(path)
    return data['camera_matrix'].astype(np.float64), data['dist_coeffs'].astype(np.float64)


def make_obj_points(chessboard_size, square_size):
    cols, rows = chessboard_size
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, 0] = np.tile(np.arange(cols), rows) * square_size
    objp[:, 1] = np.repeat(np.arange(rows), cols) * square_size
    return objp


def project(pts_3d: np.ndarray, rvec, tvec, K, dist) -> np.ndarray:
    pts_2d, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, dist)
    return pts_2d.reshape(-1, 2).astype(int)


def draw_building(img, x, y, w, d, h, color, rvec, tvec, K, dist):
    """체스보드 좌표계에서 직육면체(건물)를 그린다. Z 음수 = 보드 위쪽."""
    corners_3d = np.float32([
        [x,     y,      0], [x + w, y,      0],   # bottom face
        [x + w, y + d,  0], [x,     y + d,  0],
        [x,     y,     -h], [x + w, y,     -h],   # top face
        [x + w, y + d, -h], [x,     y + d, -h],
    ])
    c = project(corners_3d, rvec, tvec, K, dist)

    # 면 정의 (인덱스, 밝기 계수)
    faces = [
        ([4, 5, 6, 7], 1.00),   # 윗면 (가장 밝음)
        ([0, 1, 5, 4], 0.70),   # 앞면
        ([1, 2, 6, 5], 0.55),   # 오른면 (가장 어두움)
        ([2, 3, 7, 6], 0.75),   # 뒷면
        ([3, 0, 4, 7], 0.65),   # 왼면
    ]
    for idx, brightness in faces:
        pts = np.array([c[i] for i in idx], dtype=np.int32)
        face_color = tuple(int(v * brightness) for v in color)
        cv2.fillPoly(img, [pts], face_color)
        cv2.polylines(img, [pts], True, (30, 30, 30), 1)


def main():
    K, dist = load_calibration(CALIB_PATH)
    objp = make_obj_points(CHESSBOARD_SIZE, SQUARE_SIZE)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    cb_flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    os.makedirs("demo", exist_ok=True)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"비디오를 열 수 없습니다: {VIDEO_PATH}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 세로 영상이면 가로/세로 스왑
    w, h = (raw_h, raw_w) if raw_h > raw_w else (raw_w, raw_h)

    out = cv2.VideoWriter("demo/demo.mp4",
                          cv2.VideoWriter_fourcc(*"mp4v"),
                          fps, (w, h))

    print(f"처리 중... ({total}프레임, {w}x{h})")
    detected_count = 0
    saved_screenshot = False

    for fi in range(total):
        ret, frame = cap.read()
        if not ret:
            break

        # 세로 영상이면 가로로 회전
        if frame.shape[0] > frame.shape[1]:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

        gray = clahe.apply(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        found, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE, cb_flags)

        if found:
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            ok, rvec, tvec = cv2.solvePnP(objp, corners2, K, dist)

            if ok:
                cv2.drawFrameAxes(frame, K, dist, rvec, tvec, SQUARE_SIZE * 1.5)
                for (x, y, wd, d, ht, color) in BUILDINGS:
                    draw_building(frame, x, y, wd, d, ht, color, rvec, tvec, K, dist)
                cv2.putText(frame, "AR Miny City", (10, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 100), 2)
                detected_count += 1

                # 첫 번째 감지 프레임을 스크린샷으로 저장
                if not saved_screenshot:
                    cv2.imwrite("demo/demo.png", frame)
                    print(f"  스크린샷 저장: demo/demo.png (frame {fi})")
                    saved_screenshot = True
        else:
            cv2.putText(frame, "Chessboard not detected", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        out.write(frame)

        if fi % 50 == 0:
            print(f"  {fi}/{total} 프레임 처리 중... (감지: {detected_count})")

    cap.release()
    out.release()
    print(f"\n완료! 총 {detected_count}프레임에서 AR 감지")
    print("결과: demo/demo.mp4, demo/demo.png")


if __name__ == "__main__":
    main()
