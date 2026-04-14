# AR Miny City on Chessboard

Estimates camera pose from a chessboard pattern and renders a 3D mini city as an AR overlay using OpenCV.

## Features

- **Camera pose estimation** via `cv2.solvePnP()` using a calibrated camera
- **AR object visualization**: 3D buildings (mini city) rendered on a chessboard — different from the reference example
- Works on both video files and live webcam input

## Demo

![AR Miny City Demo](demo/demo.png)

## Requirements

```bash
pip install opencv-python numpy
```

## Usage

### 1. Camera Calibration (if not yet done)
```bash
python calibration.py
```

### 2. Run AR
```bash
python pose_ar.py
```

Point the camera at a 6×4 inner-corner chessboard. 3D buildings will appear on top of it.

## How It Works

1. Detect chessboard corners with `cv2.findChessboardCorners()`
2. Estimate camera pose (rotation `rvec`, translation `tvec`) with `cv2.solvePnP()`
3. Project 3D building vertices onto the image plane with `cv2.projectPoints()`
4. Draw filled polygons for each building face with shading

## File Structure

```
├── pose_ar.py              # Main AR script
├── calibration.py          # Camera calibration script
├── calibration_result.npz  # Saved camera intrinsics
└── demo/
    └── demo.png            # Result screenshot
```
