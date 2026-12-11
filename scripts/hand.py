import os
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


class Hand:
    WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP = 0, 4, 5, 8, 9, 17

    def __init__(self, landmarks, frame_shape, world_landmarks):
        h, w = frame_shape[:2]
        self.w, self.h = w, h
        self.norm = np.array([[l.x, l.y] for l in landmarks])   # 0..1
        self.px = self.norm * [w, h]                             # pixels
        self.world = np.array([[l.x, l.y, l.z] for l in world_landmarks])   # metres

    @property
    def roll(self):
        """Rotation of the palm around the finger direction, in rad.

        0 = palm (or back of the hand) facing the camera, +/- pi/2 = palm edge-on.
        Returns None when the fingers point at the camera and it is undefined.
        """
        w = self.world
        a = w[self.MIDDLE_MCP] - w[self.WRIST]
        a /= np.linalg.norm(a)
        n = np.cross(w[self.INDEX_MCP] - w[self.WRIST], w[self.PINKY_MCP] - w[self.WRIST])
        n /= np.linalg.norm(n)

        ref = np.array([0.0, 0.0, 1.0])            # camera axis
        ref = ref - (ref @ a) * a                  # remove the part along the fingers
        if np.linalg.norm(ref) < 0.3:              # fingers pointing at the camera
            return None
        ref /= np.linalg.norm(ref)
        side = np.cross(a, ref)

        s = n @ ref
        return float(np.arctan2((n @ side) * np.copysign(1.0, s), abs(s)))

    def dist(self, i, j):
        """Distance between two landmarks, in pixels."""
        return float(np.linalg.norm(self.px[i] - self.px[j]))

    @property
    def palm_center(self):
        """Approximate palm center, normalized (x, y)."""
        return 0.5 * (self.norm[self.WRIST] + self.norm[self.MIDDLE_MCP])

    @property
    def size(self):
        """Apparent palm size as a fraction of the frame width."""
        d = [self.dist(0, 9), self.dist(0, 5), self.dist(0, 17), self.dist(5, 17)]
        return sum(d) / 4 / self.w

    @property
    def pinch_ratio(self):
        """Thumb-index distance relative to palm size (small = pinched)."""
        return self.dist(self.THUMB_TIP, self.INDEX_TIP) / (self.size * self.w)

    def draw(self, frame):
        pts = [tuple(p.astype(int)) for p in self.px]
        for a, b in CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)
        for pt in pts:
            cv2.circle(frame, pt, 4, (0, 0, 255), -1)
        # highlight the pinch points
        cv2.line(frame, pts[self.THUMB_TIP], pts[self.INDEX_TIP], (0, 255, 255), 2)

    @property
    def roll(self):
        """Tilt of the hand in the image (rad): 0 = fingers up, + = tilted to the right."""
        v = self.px[self.MIDDLE_MCP] - self.px[self.WRIST]
        return float(np.arctan2(v[0], -v[1]))

    @property
    def pitch(self):
        """Elevazione della direzione di puntamento (rad): +pi/2 dita in su, 0 di lato, -pi/2 in giù."""
        v = self.px[self.MIDDLE_MCP] - self.px[self.WRIST]
        return float(np.arctan2(-v[1], abs(v[0])))


class HandTracker:
    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            print("Downloading hand_landmarker.task ...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.t0 = time.perf_counter()

    def detect(self, frame_bgr):
        """Returns a Hand, or None if no hand is visible."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int((time.perf_counter() - self.t0) * 1000)
        result = self.landmarker.detect_for_video(mp_image, ts_ms)
        if not result.hand_landmarks:
            return None
        return Hand(result.hand_landmarks[0], frame_bgr.shape, result.hand_world_landmarks[0])

    def close(self):
        self.landmarker.close()