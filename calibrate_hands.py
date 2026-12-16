#!/usr/bin/env python3
"""Calibration recording. Shows the camera with instructions and logs hand and face
tracking numbers (no images) to a JSON-lines file, to tune gesture thresholds.

  .venv/bin/python calibrate_hands.py OUT.jsonl
"""
import json
import math
import subprocess
import sys
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget

import hand_gestures as hg

PHASES = [  # (name, seconds, instruction)
    ("ready", 10, "Get ready: sit as you normally do"),
    ("two", 5, "ONE hand: 2 fingers up ✌ (reading scroll down)"),
    ("three", 5, "ONE hand: 3 fingers up 🤟 (scroll up)"),
    ("pinch", 6, "Pinch thumb + index together, a few times 👌"),
    ("both_two", 5, "BOTH hands: 2 fingers ✌✌"),
    ("open_fist", 5, "Open hand ✋ then fist ✊, twice"),
    ("middle", 4, "Middle finger up 🖕 (close gesture)"),
    ("random", 25, "NO gestures now: rest, type, touch your face, move your hands naturally"),
]


def hand_info(lm, handed, aspect):
    def ang(a, b, c):
        return hg._angle(lm[a], lm[b], lm[c])
    # palm normal (z of index-base x pinky-base, from the wrist): sign says palm or back
    # toward the camera, flipped for left/right hands
    v1 = ((lm[5].x - lm[0].x) * aspect, lm[5].y - lm[0].y)
    v2 = ((lm[17].x - lm[0].x) * aspect, lm[17].y - lm[0].y)
    cross = v1[0] * v2[1] - v1[1] * v2[0]
    return {
        "handed": handed[0].category_name, "score": round(handed[0].score, 2),
        "pose": hg.classify(lm), "strict_two": hg.strict_two(lm),
        "bend": [round(hg._bend(lm, a, a + 1, a + 2)) for a in (5, 9, 13, 17)],
        "thumb": round((180 - ang(1, 2, 3)) + (180 - ang(2, 3, 4))),
        "pinch": round(hg._d3(lm[4], lm[8]) / hg._d(lm[0], lm[9]), 2),
        "wrist": [round(lm[0].x, 3), round(lm[0].y, 3)],
        "tips_y": round(min(lm[i].y for i in (8, 12, 16, 20)), 3),
        "palm_len": round(math.hypot((lm[0].x - lm[9].x) * aspect, lm[0].y - lm[9].y), 3),
        "palm_w": round(math.hypot((lm[5].x - lm[17].x) * aspect, lm[5].y - lm[17].y), 3),
        "cross": round(cross / (math.hypot(*v1) * math.hypot(*v2) or 1), 2),
        "thumb_gap": round(math.hypot(lm[4].x - sum(lm[k].x for k in (0, 5, 9, 13, 17)) / 5,
                                      lm[4].y - sum(lm[k].y for k in (0, 5, 9, 13, 17)) / 5)
                           / hg._d(lm[0], lm[9]), 2),
    }


class Rec(QWidget):
    def __init__(self, out):
        super().__init__()
        self.setWindowTitle("Hand calibration")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
        self.text = QLabel()
        self.text.setStyleSheet("font-size: 30px; font-weight: 600; padding: 8px;")
        self.text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.text.setWordWrap(True)
        self.view = QLabel()
        lay = QVBoxLayout(self)
        lay.addWidget(self.text)
        lay.addWidget(self.view)
        self.cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        subprocess.run(["v4l2-ctl", "-d", "/dev/video0", "-c", "exposure_dynamic_framerate=0"],
                       capture_output=True)
        c = hg.HAND_CONFIDENCE
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(hg.MODEL)),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=c, min_hand_presence_confidence=c,
            min_tracking_confidence=c))
        self.faces = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(hg.HERE / "face_detector.tflite")),
            running_mode=vision.RunningMode.VIDEO, min_detection_confidence=0.5))
        self.out = open(out, "w", buffering=1)
        self.t0 = time.monotonic()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.step)
        self.timer.start(0)

    def phase(self, t):
        for name, secs, msg in PHASES:
            if t < secs:
                return name, msg, secs - t
            t -= secs
        return None, "", 0

    def step(self):
        ok, img = self.cap.read()
        if not ok:
            return
        t = time.monotonic() - self.t0
        name, msg, left = self.phase(t)
        if name is None:
            self.out.close()
            self.text.setText("Done, thanks!")
            self.timer.stop()
            QTimer.singleShot(1200, QApplication.quit)
            return
        img = cv2.flip(img, 1)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        bright = float(rgb.mean())
        if bright < hg.DARK_FRAME:          # same input as the app
            rgb = cv2.LUT(rgb, hg.BRIGHTEN)
        h, w, _ = rgb.shape
        mpi = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int(t * 1000)
        hr = self.hands.detect_for_video(mpi, ts)
        fr = self.faces.detect_for_video(mpi, ts)
        faces = [{"w": round(d.bounding_box.width / h, 3), "h": round(d.bounding_box.height / h, 3),
                  "cx": round((d.bounding_box.origin_x + d.bounding_box.width / 2) / w, 3),
                  "cy": round((d.bounding_box.origin_y + d.bounding_box.height / 2) / h, 3),
                  "score": round(d.categories[0].score, 2)} for d in fr.detections]
        rec = {"t": round(t, 3), "phase": name, "bright": round(bright, 1), "faces": faces,
               "hands": [hand_info(lm, hd, w / h) for lm, hd in zip(hr.hand_landmarks, hr.handedness)]}
        self.out.write(json.dumps(rec) + "\n")
        self.text.setText(f"{msg}   ({left:.0f}s)")
        for lm in hr.hand_landmarks:
            for p in lm:
                cv2.circle(rgb, (int(p.x * w), int(p.y * h)), 3, (0, 255, 120), -1)
        for d in fr.detections:
            b = d.bounding_box
            cv2.rectangle(rgb, (b.origin_x, b.origin_y),
                          (b.origin_x + b.width, b.origin_y + b.height), (255, 150, 0), 2)
        self.view.setPixmap(QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    r = Rec(sys.argv[1])
    r.show()
    app.exec()
