"""Headless detector for the menu bar app.

Reuses DoomScrollDetector's detection as is, without the OpenCV window.
stdout: one JSON object per line. stdin: "add" (save the current position), "clear",
"poses <json>" (restore saved positions), "desk on|off" (writing or reading),
"preview on|off" (adds a small JPEG of each frame to the output).
Closing stdin ends the process, so the camera never outlives the app.

    python engine.py [camera]     run, on camera 0 unless told otherwise
    python engine.py --selftest   check the logic without a camera
"""
import base64
import json
import math
import os
import sys
import threading
import time
from collections import namedtuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # yolov8n.pt lives here

import cv2  # noqa: E402

from doom_scroll_detector import DetectionState, DoomScrollDetector  # noqa: E402

FPS = 10             # plenty for posture; the window version runs flat out
PREVIEW_WIDTH = 480
WIDTH = 640          # frames are scaled to this before detection
PHONE_EVERY = 5      # run YOLO on every Nth frame, reuse the answer between
SETTLE_SECONDS = 2   # time to look from the menu back to the screen
ADD_SECONDS = 5      # time to get into a position being added
SAME_POSITION = 0.25  # how much further than the nearest still counts as sitting there
SAMPLE_SECONDS = 2   # how long neutral is averaged over
CAMERA_SECONDS = 10  # OpenCV gives each read 1s; an iPhone can take longer to wake
DESK_SECONDS = 120   # writing/reading ends after looking up for this long
NO_FACE_SECONDS = 15  # say so after calibrating this long without a face


def emit(**msg):
    print(json.dumps(msg), flush=True)


# size is the width between the eyes; size, x and y are fractions of the frame
Face = namedtuple("Face", "pitch gaze closed size x y")


class Engine:
    def __init__(self, detector):
        self.d = detector
        self.frame_no = 0
        self.yolo_phone = False
        self.phone_box = None
        self.preview = False
        self.poses = []
        self.desk_until = 0
        self.start_calibration(time.time())

    def start_calibration(self, now, settle=SETTLE_SECONDS):
        """Learn one more position. The ones already saved are kept."""
        self.d.state = DetectionState(sound_enabled=False)  # the app makes the sound
        self.calibration_start = now
        self.settle = settle
        self.samples = []

    def calibrate(self, face, now):
        """Average the pose being held. `face` is a Face or None."""
        since = now - self.calibration_start
        if face and since >= self.settle and not face.closed:
            self.samples.append((face.pitch, face.gaze, face.size, face.x, face.y))
        wait = {"state": "calibrating", "wait": max(0, math.ceil(self.settle - since))}
        if since < self.settle + SAMPLE_SECONDS:
            return wait
        if len(self.samples) < FPS // 2:
            if since < self.settle + NO_FACE_SECONDS:
                return wait
            self.d.state.calibrated = bool(self.poses)  # keep going with what we have
            return {"state": "noface"}
        self.poses.append([sum(v) / len(v) for v in zip(*self.samples)])
        self.d.state.calibrated = True
        return {"state": "watching", "poses": self.poses}

    def set_desk(self, on, now):
        """Writing or reading at the table: a lowered head is fine, a phone isn't."""
        self.desk_until = now + DESK_SECONDS if on else 0
        s = self.d.state
        s.looking_down_start = None
        s.warning_level = s.last_warning_level = 0
        s.consecutive_down_frames = s.phone_detected_frames = 0

    def neutral(self, face):
        """(pitch, gaze) to compare with: the saved position you're sitting in.

        Positions are told apart by where the face is and how big it is. When
        several are about as close, the one allowing the lowest head wins, so
        taking notes can be saved as fine alongside sitting up.
        """
        def distance(p):
            return math.hypot(math.log(face.size / p[2]), 2 * (face.x - p[3]), 2 * (face.y - p[4]))
        nearest = min(map(distance, self.poses))
        return max(p[:2] for p in self.poses if distance(p) <= nearest + SAME_POSITION)

    def judge(self, face, phone, grip, now=None):
        """Same rules as DoomScrollDetector.run(). Returns (head, eyes, phone)."""
        d, s = self.d, self.d.state
        head = eyes = False
        self.tilt = 0
        if face:
            pitch, gaze = self.neutral(face)
            self.tilt = d.smooth_value(s.pitch_buffer, face.pitch) - pitch
            gaze = d.smooth_value(s.gaze_y_buffer, face.gaze) - gaze
            head, eyes = d.is_looking_down(self.tilt, gaze, face.closed, phone)
        now = now or time.time()
        if now < self.desk_until:
            if head or eyes or not face:  # bent right over the page, the face can vanish
                self.desk_until = now + DESK_SECONDS
            if not phone:                 # a pen looks like a phone grip, so ignore grips
                head = eyes = grip = False
        phone = phone or (grip and (head or eyes))
        d.update_state(head or eyes, phone)
        return head, eyes, phone

    def step(self, frame, now):
        d, s = self.d, self.d.state
        h, w = frame.shape[:2]
        frame = cv2.flip(cv2.resize(frame, (WIDTH, WIDTH * h // w)), 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        face = lm = None
        found = d.face_mesh.process(rgb).multi_face_landmarks
        if found:
            lm = found[0].landmark
            a, b = lm[33], lm[263]  # outer eye corners
            face = Face(d.get_head_pitch(lm, frame.shape), d.get_gaze_direction(lm)[1], d.detect_blink(lm),
                        max(math.hypot(a.x - b.x, (a.y - b.y) * h / w), 1e-3), (a.x + b.x) / 2, (a.y + b.y) / 2)

        if not s.calibrated:
            return {**self.calibrate(face, now), **self.picture(frame, lm, False)}

        if self.frame_no % PHONE_EVERY == 0:
            self.yolo_phone, self.phone_box = d.detect_phone_yolo(frame)
        self.frame_no += 1
        hands = d.hands.process(rgb).multi_hand_landmarks
        grip = d.detect_phone_hands(hands, frame.shape)

        head, eyes, phone = self.judge(face, self.yolo_phone, grip, now)
        start = s.looking_down_start
        return {"state": "watching", "face": bool(face),
                "head": bool(head), "eyes": bool(eyes), "phone": bool(phone),
                "level": s.warning_level,
                "tilt": round(self.tilt),
                "seconds": int(time.time() - start) if start else 0,
                "alert_in": self.alert_in(), "desk": now < self.desk_until,
                **self.picture(frame, lm, head or eyes)}

    def alert_in(self):
        """Seconds until the next warning level, or 0 if none is coming."""
        d, s = self.d, self.d.state
        if not s.looking_down_start or s.warning_level >= 3:
            return 0
        due = d.WARNING_DELAY_SECONDS + s.warning_level * d.ESCALATION_SECONDS
        return max(1, math.ceil(due - (time.time() - s.looking_down_start)))

    def picture(self, frame, lm, down):
        """The frame with a face outline and phone box, for the viewfinder."""
        if not self.preview:
            return {}
        h, w = frame.shape[:2]
        colour = (0, 149, 255) if down else (255, 255, 255)
        if lm:
            for a, b in self.d.mp_face_mesh.FACEMESH_FACE_OVAL:
                cv2.line(frame, (int(lm[a].x * w), int(lm[a].y * h)),
                         (int(lm[b].x * w), int(lm[b].y * h)), colour, 1, cv2.LINE_AA)
        if self.phone_box:
            x1, y1, x2, y2 = self.phone_box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 149, 255), 2, cv2.LINE_AA)
        small = cv2.resize(frame, (PREVIEW_WIDTH, PREVIEW_WIDTH * h // w), interpolation=cv2.INTER_AREA)
        jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])[1]
        return {"image": base64.b64encode(jpeg).decode()}


def read_commands(commands):
    for line in sys.stdin:
        commands.append(line.strip())
    os._exit(0)  # the app went away; the OS releases the camera


def main():
    commands = []
    threading.Thread(target=read_commands, args=(commands,), daemon=True).start()

    cap = cv2.VideoCapture(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    if not cap.isOpened():
        emit(state="error", message="Could not open the camera")
        return 1
    engine = Engine(DoomScrollDetector())

    last = None
    last_frame = time.time()
    while True:
        began = time.time()
        while commands:
            c = commands.pop(0)
            if c == "add":
                engine.start_calibration(began, ADD_SECONDS)
            elif c == "clear":
                engine.poses = []
                engine.start_calibration(began)
            elif c in ("desk on", "desk off"):
                engine.set_desk(c == "desk on", began)
            elif c.startswith("poses "):
                engine.poses = json.loads(c[6:])
                engine.d.state.calibrated = bool(engine.poses)
            elif c in ("preview on", "preview off"):
                engine.preview = c == "preview on"

        ok, frame = cap.read()
        if not ok:
            if time.time() - last_frame < CAMERA_SECONDS:
                time.sleep(0.05)
                continue
            emit(state="error", message="The camera stopped")
            return 1
        last_frame = time.time()
        msg = engine.step(frame, began)
        if msg != last:
            emit(**msg)
            last = msg
        time.sleep(max(0, 1 / FPS - (time.time() - began)))


def selftest():
    d = DoomScrollDetector(use_yolo=False)
    e = Engine(d)

    def sitting(pitch, gaze=-0.1):
        return Face(pitch, gaze, False, 0.10, 0.5, 0.4)

    def reclined(pitch):
        return Face(pitch, -0.1, False, 0.05, 0.5, 0.7)

    def save(face):
        t = e.calibration_start + e.settle
        for i in range(19):
            assert e.calibrate(face, t + 0.05 + i / 10)["state"] == "calibrating"
        return e.calibrate(face, t + 2.1)

    def hold(face, phone=False, grip=False):
        for _ in range(60):
            seen = e.judge(face, phone, grip)
        return seen

    # The glance at the menu while settling must not count.
    assert e.calibrate(sitting(-20), e.calibration_start + 1) == {"state": "calibrating", "wait": 1}
    assert len(save(sitting(5))["poses"]) == 1
    assert abs(e.poses[0][0] - 5) < 1e-6

    fine, down = (False, False, False), (True, False, False)
    assert hold(sitting(5), grip=True) == fine   # a grip alone is not a phone
    assert hold(sitting(10)) == fine
    assert hold(sitting(5, gaze=0.4)) == fine    # nor are lowered eyes alone
    assert d.state.looking_down_start is None
    assert hold(sitting(5, gaze=0.4), phone=True) == (False, True, True)
    hold(sitting(5))

    assert hold(sitting(30), grip=True) == (True, False, True)
    for ago, level, due in ((5, 0, 5), (11, 1, 14), (26, 2, 14), (41, 3, 0)):
        d.state.looking_down_start = time.time() - ago
        e.judge(sitting(30), False, False)
        assert (d.state.warning_level, e.alert_in()) == (level, due), ago
    hold(sitting(5))
    assert d.state.warning_level == 0

    # A second position is fine too, and has its own idea of down.
    assert hold(reclined(25)) == down
    e.start_calibration(time.time(), ADD_SECONDS)
    assert not d.state.sound_enabled
    assert len(save(reclined(25))["poses"]) == 2
    assert hold(reclined(25)) == hold(sitting(5)) == fine
    assert hold(reclined(45)) == hold(sitting(25)) == down

    # Taking notes: same seat, lower head.
    e.start_calibration(time.time(), ADD_SECONDS)
    save(sitting(22))
    assert hold(sitting(5)) == hold(sitting(22)) == fine
    assert hold(sitting(40)) == down

    # Writing: a lowered head and a pen grip are fine, a phone still isn't.
    t = time.time()
    hold(sitting(40))
    e.set_desk(True, t)
    assert d.state.looking_down_start is None
    for i in range(300):
        assert e.judge(sitting(40), False, True, t + i) == fine
    assert hold(sitting(40), phone=True) == (True, False, True)
    e.set_desk(True, t)
    e.judge(sitting(5), False, False, t + DESK_SECONDS - 1)
    assert e.judge(sitting(40), False, False, t + DESK_SECONDS + 1) is not None
    for i in range(20):
        seen = e.judge(sitting(40), False, False, t + DESK_SECONDS + 2)
    assert seen == down                          # looked up long enough: back to normal

    # Nobody there: give up and carry on with the saved positions.
    e.start_calibration(time.time(), ADD_SECONDS)
    assert e.calibrate(None, e.calibration_start + 30) == {"state": "noface"}
    assert d.state.calibrated and len(e.poses) == 3
    print("selftest ok")
    return 0


if __name__ == "__main__":
    sys.exit(selftest() if "--selftest" in sys.argv else main())
