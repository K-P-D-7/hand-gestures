#!/usr/bin/env python3
"""Calibration recording for two-hand reading scroll. Shows the camera with
instructions, and logs hand-tracking numbers (no images) to a JSON-lines file.

  .venv/bin/python calibrate_hands.py OUT.jsonl
"""
import json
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
    ("ready", 6, "Get ready: sit as you normally do when reading"),
    ("one_two", 3, "ONE hand: 2 fingers up ✌"),
    ("add_two", 6, "Keep it up, and ADD the other hand: 2 fingers ✌✌"),
    ("rest1", 3, "Rest: lower both hands"),
    ("both_two", 6, "Raise BOTH hands together: 2 fingers ✌✌"),
    ("rest2", 3, "Rest: lower both hands"),
    ("both_three", 6, "Raise BOTH hands together: 3 fingers 🤟🤟"),
]
import numpy as np
BRIGHTEN = np.array([255 * (i / 255) ** 0.5 for i in range(256)], np.uint8)  # gamma 2


def landmarker(conf):
    return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(hg.MODEL)),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=conf, min_hand_presence_confidence=conf,
        min_tracking_confidence=min(conf, 0.5)))


def hand_info(lm, handed):
    return {
        "handed": handed[0].category_name, "score": round(handed[0].score, 2),
        "pose": hg.classify(lm), "strict_two": hg.strict_two(lm),
        "bend": [round(hg._bend(lm, a, a + 1, a + 2)) for a in (5, 9, 13, 17)],
        "up": hg.fingers_up(lm),
        "pinch": round(hg._d3(lm[4], lm[8]) / hg._d(lm[0], lm[9]), 2),
        "wrist": [round(lm[0].x, 3), round(lm[0].y, 3)],
        "palm": round(hg._d(lm[0], lm[9]), 3),
    }


class Rec(QWidget):
    def __init__(self, out):
        super().__init__()
        self.setWindowTitle("Hand calibration")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
        self.text = QLabel()
        self.text.setStyleSheet("font-size: 30px; font-weight: 600; padding: 8px;")
        self.text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view = QLabel()
        lay = QVBoxLayout(self)
        lay.addWidget(self.text)
        lay.addWidget(self.view)
        self.cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        subprocess.run(["v4l2-ctl", "-d", "/dev/video0", "-c", "exposure_dynamic_framerate=0"],
                       capture_output=True)
        self.lm_app, self.lm_low = landmarker(0.4), landmarker(0.4)  # raw vs brightened frames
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
        ts = int(t * 1000)
        mpi = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        a = self.lm_app.detect_for_video(mpi, ts)
        b = self.lm_low.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.LUT(rgb, BRIGHTEN)), ts)
        rec = {"t": round(t, 3), "phase": name,
               "hands": [hand_info(lm, h) for lm, h in zip(a.hand_landmarks, a.handedness)],
               "n_low": len(b.hand_landmarks),
               "poses_low": [hg.classify(lm) for lm in b.hand_landmarks],
               "bright": round(float(rgb.mean()), 1)}
        self.out.write(json.dumps(rec) + "\n")
        self.text.setText(f"{msg}   ({left:.0f}s)")
        for lm in a.hand_landmarks:
            for p in lm:
                cv2.circle(rgb, (int(p.x * 640), int(p.y * 480)), 3, (0, 255, 120), -1)
        h, w, _ = rgb.shape
        self.view.setPixmap(QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    r = Rec(sys.argv[1])
    r.show()
    app.exec()
