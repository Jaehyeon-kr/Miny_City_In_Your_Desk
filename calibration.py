import cv2
import numpy as np

CHESSBOARD_SIZE = (4, 4)   # 4x4 inner corners
SQUARE_SIZE = 1.0

MIN_SAMPLES = 10            # 최소 캡처 수


def calibrate_camera():
    cols, rows = CHESSBOARD_SIZE
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, 0] = np.tile(np.arange(cols), rows) * SQUARE_SIZE
    objp[:, 1] = np.repeat(np.arange(rows), cols) * SQUARE_SIZE

    obj_points = []
    img_points = []

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    cb_flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("카메라를 열 수 없습니다.")
        return

    print("[c] 현재 프레임 캡처  |  [q] 캘리브레이션 실행 후 종료")
    print(f"목표: {MIN_SAMPLES}장 이상 캡처")

    gray = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE, cb_flags)

        display = frame.copy()
        if found:
            cv2.drawChessboardCorners(display, CHESSBOARD_SIZE, corners, found)
            cv2.putText(display, "Detected! Press [c] to capture", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        else:
            cv2.putText(display, "Not detected", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        cv2.putText(display, f"Captured: {len(obj_points)}/{MIN_SAMPLES}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)

        cv2.imshow("Calibration", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('c') and found:
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_points.append(objp)
            img_points.append(corners2)
            print(f"  캡처 완료 ({len(obj_points)}장)")

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(obj_points) < 3:
        print("캡처 수가 너무 적습니다. 최소 3장 필요.")
        return

    if len(obj_points) < MIN_SAMPLES:
        print(f"Warning: {len(obj_points)}장만 캡처됨 — 정확도가 낮을 수 있습니다.")

    h, w = gray.shape
    print(f"\n캘리브레이션 실행 중... ({len(obj_points)}장, {w}x{h})")

    rmse, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
        obj_points, img_points, (w, h), None, None
    )

    print("\n========== Camera Calibration Results ==========")
    print(f"  fx = {camera_matrix[0,0]:.4f}")
    print(f"  fy = {camera_matrix[1,1]:.4f}")
    print(f"  cx = {camera_matrix[0,2]:.4f}")
    print(f"  cy = {camera_matrix[1,2]:.4f}")
    print(f"  RMSE = {rmse:.4f} pixels")
    print("================================================\n")

    np.savez("calibration_result.npz",
             camera_matrix=camera_matrix,
             dist_coeffs=dist_coeffs,
             rmse=rmse)
    print("저장 완료: calibration_result.npz")

    return camera_matrix, dist_coeffs, rmse


if __name__ == "__main__":
    calibrate_camera()
