"""
###########################################################
###   DOOM SCROLL DETECTOR v2                           ###
###   Antony O'Neill | AOneill.co.uk                    ###
###   Last Updated: 19-01-2026                          ###
###########################################################

Doom Scroll Detector v2
=======================
A real-time computer vision application that monitors posture
and phone usage to help break the doom scrolling habit.

Features:
- Calibration for neutral monitor position
- Smoothed head tracking with exponential moving average
- YOLO-based phone detection (optional)
- Hand tracking with visual joint display
- Escalating audio/visual warnings
"""

# ===== Imports =====
import cv2
import mediapipe as mp
import numpy as np
import time
import subprocess
import platform
from dataclasses import dataclass, field
from typing import Optional, Tuple, List

# ===== Optional YOLO Import =====
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("Note: YOLO not installed. Using hand-based phone detection.")
    print("For better phone detection, run: pip install ultralytics")


# ===== Data Classes =====

@dataclass
class DetectionState:
    """
    Tracks the current detection state and timing.

    Attributes:
        looking_down_start: Timestamp when doom scrolling started
        warning_level: Current warning level (0-3)
        calibrated: Whether neutral position has been set
        sound_enabled: Toggle for audio alerts
    """
    looking_down_start: Optional[float] = None
    warning_level: int = 0
    last_warning_level: int = 0
    flash_state: bool = False
    consecutive_down_frames: int = 0
    phone_detected_frames: int = 0

    # Calibration
    calibrated: bool = False
    neutral_pitch: float = 0.0
    neutral_nose_y: float = 0.5

    # Smoothing buffers
    pitch_buffer: List[float] = field(default_factory=list)
    nose_y_buffer: List[float] = field(default_factory=list)

    # Sound
    sound_enabled: bool = True
    last_sound_time: float = 0.0


# ===== Main Detector Class =====

class DoomScrollDetector:
    """
    Detects doom scrolling behaviour using webcam.

    Uses MediaPipe for face/hand tracking and optional YOLO
    for phone detection. Provides escalating warnings when
    user looks down at phone for extended periods.
    """

    # ===== Configuration Constants =====
    TILT_THRESHOLD = 0.08           # How much nose must drop below neutral
    WARNING_DELAY_SECONDS = 10      # Seconds before first warning
    ESCALATION_SECONDS = 15         # Seconds between warning levels
    FRAME_BUFFER = 15               # Frames for hysteresis
    SMOOTHING_WINDOW = 10           # Frames for moving average

    # ===== Warning Messages =====
    WARNINGS = {
        1: "Posture check - looking down for a while!",
        2: "Time for a break? You've been scrolling...",
        3: "BREAK TIME! Look up and stretch!"
    }

    # ===== Initialization =====

    def __init__(self, use_yolo: bool = True):
        """
        Initialize the detector with MediaPipe and optional YOLO.

        Args:
            use_yolo: Whether to use YOLO for phone detection
        """
        # Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Initialize MediaPipe Hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Initialize YOLO for phone detection
        self.yolo_model = None
        if use_yolo and YOLO_AVAILABLE:
            try:
                print("Loading YOLO model for phone detection...")
                self.yolo_model = YOLO('yolov8n.pt')
                print("YOLO loaded successfully!")
            except Exception as e:
                print(f"Could not load YOLO: {e}")
                self.yolo_model = None

        self.state = DetectionState()

    # ===== Audio Alerts =====

    def play_alert_sound(self, level: int):
        """
        Play alert sound based on warning level.

        Uses platform-specific sound APIs:
        - macOS: afplay with system sounds
        - Windows: winsound.Beep
        - Linux: paplay

        Args:
            level: Warning level (1=gentle, 2=moderate, 3=urgent)
        """
        if not self.state.sound_enabled:
            return

        current_time = time.time()
        if current_time - self.state.last_sound_time < 2.0:
            return

        self.state.last_sound_time = current_time

        try:
            if platform.system() == "Darwin":  # macOS
                sounds = {
                    1: "/System/Library/Sounds/Tink.aiff",
                    2: "/System/Library/Sounds/Purr.aiff",
                    3: "/System/Library/Sounds/Sosumi.aiff"
                }
                sound_file = sounds.get(level, sounds[1])
                subprocess.Popen(["afplay", sound_file],
                               stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
            elif platform.system() == "Windows":
                import winsound
                frequencies = {1: 440, 2: 880, 3: 1200}
                winsound.Beep(frequencies.get(level, 440), 200)
            else:  # Linux
                subprocess.Popen(["paplay", "/usr/share/sounds/freedesktop/stereo/bell.oga"],
                               stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
        except Exception:
            pass

    # ===== Head Pose Detection =====

    def get_face_tilt(self, landmarks, frame_shape) -> Tuple[float, float, float]:
        """
        Calculate head tilt using simple landmark positions.

        More stable than PnP for this use case. Tracks nose position
        relative to forehead and chin to determine if user is looking down.

        Args:
            landmarks: MediaPipe face landmarks
            frame_shape: Shape of the video frame

        Returns:
            Tuple of (nose_y, tilt_ratio, face_center_y)
        """
        h, w = frame_shape[:2]

        # Key landmarks
        nose_tip = landmarks[1]
        forehead = landmarks[10]
        chin = landmarks[152]
        left_eye = landmarks[33]
        right_eye = landmarks[263]

        # Nose Y position (normalized 0-1)
        nose_y = nose_tip.y

        # Calculate face tilt ratio
        nose_to_chin = chin.y - nose_tip.y
        nose_to_forehead = nose_tip.y - forehead.y

        if nose_to_chin > 0.01:
            tilt_ratio = nose_to_forehead / nose_to_chin
        else:
            tilt_ratio = 1.0

        # Eye line Y position
        eye_y = (left_eye.y + right_eye.y) / 2

        # Face center
        face_center_y = (forehead.y + chin.y) / 2

        return nose_y, tilt_ratio, face_center_y

    # ===== Signal Processing =====

    def smooth_value(self, buffer: List[float], new_value: float) -> float:
        """
        Apply exponential moving average smoothing.

        Reduces jitter in pose estimation by averaging recent values
        with exponential weighting (newer values weighted more).

        Args:
            buffer: List of recent values
            new_value: New value to add

        Returns:
            Smoothed value
        """
        buffer.append(new_value)
        if len(buffer) > self.SMOOTHING_WINDOW:
            buffer.pop(0)

        if len(buffer) < 2:
            return new_value

        # Exponential moving average
        alpha = 0.3
        smoothed = buffer[0]
        for val in buffer[1:]:
            smoothed = alpha * val + (1 - alpha) * smoothed
        return smoothed

    # ===== Phone Detection =====

    def detect_phone_yolo(self, frame) -> Tuple[bool, Optional[Tuple]]:
        """
        Detect phone using YOLOv8.

        Uses COCO dataset class 67 (cell phone) for detection.
        This is the primary, high-confidence detection method.

        Args:
            frame: Video frame to process

        Returns:
            Tuple of (detected: bool, bbox: Optional[Tuple])
        """
        if self.yolo_model is None:
            return False, None

        results = self.yolo_model(frame, verbose=False, classes=[67])

        if len(results) > 0 and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            if len(boxes) > 0:
                box = boxes[0]
                conf = float(box.conf[0])
                if conf > 0.3:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    return True, (x1, y1, x2, y2)

        return False, None

    def detect_phone_hands(self, hand_landmarks_list, frame_shape) -> bool:
        """
        Detect phone-holding posture from hand landmarks.

        Secondary detection method. Only triggers if user is also
        looking down to reduce false positives from other grips.

        Args:
            hand_landmarks_list: MediaPipe hand landmarks
            frame_shape: Shape of the video frame

        Returns:
            True if phone grip detected
        """
        if not hand_landmarks_list:
            return False

        h, w = frame_shape[:2]

        for hand_landmarks in hand_landmarks_list:
            wrist = hand_landmarks.landmark[0]
            index_mcp = hand_landmarks.landmark[5]
            pinky_mcp = hand_landmarks.landmark[17]

            # Phone grip: lower-center frame, fingers together
            if wrist.y > 0.35 and 0.2 < wrist.x < 0.8:
                finger_spread = abs(index_mcp.x - pinky_mcp.x)
                if finger_spread < 0.12:
                    return True

        return False

    # ===== Calibration =====

    def calibrate(self, frame) -> bool:
        """
        Run calibration to set neutral head position.

        User should look at monitor during calibration. This position
        becomes the baseline for detecting "looking down".

        Args:
            frame: Video frame for face detection

        Returns:
            True if calibration successful
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_results = self.face_mesh.process(rgb_frame)

        if face_results.multi_face_landmarks:
            landmarks = face_results.multi_face_landmarks[0].landmark
            nose_y, tilt_ratio, face_center_y = self.get_face_tilt(landmarks, frame.shape)

            self.state.neutral_nose_y = nose_y
            self.state.neutral_pitch = tilt_ratio
            self.state.calibrated = True
            return True
        return False

    # ===== State Management =====

    def update_state(self, looking_down: bool, phone_detected: bool):
        """
        Update detection state with hysteresis.

        Uses frame counters to prevent flickering between states.
        Escalates warning level based on duration of doom scrolling.

        Args:
            looking_down: Whether user is looking down
            phone_detected: Whether phone is detected
        """
        current_time = time.time()

        # Update frame counters with hysteresis
        if looking_down:
            self.state.consecutive_down_frames = min(
                self.state.consecutive_down_frames + 2,
                self.FRAME_BUFFER * 2
            )
        else:
            self.state.consecutive_down_frames = max(
                self.state.consecutive_down_frames - 1,
                0
            )

        if phone_detected:
            self.state.phone_detected_frames = min(
                self.state.phone_detected_frames + 2,
                self.FRAME_BUFFER * 2
            )
        else:
            self.state.phone_detected_frames = max(
                self.state.phone_detected_frames - 1,
                0
            )

        # Doom scrolling detection logic
        doom_scrolling = (
            self.state.consecutive_down_frames >= self.FRAME_BUFFER or
            (self.state.phone_detected_frames >= self.FRAME_BUFFER // 2 and
             self.state.consecutive_down_frames >= self.FRAME_BUFFER // 3)
        )

        # Update warning level based on duration
        if doom_scrolling:
            if self.state.looking_down_start is None:
                self.state.looking_down_start = current_time

            elapsed = current_time - self.state.looking_down_start

            if elapsed > self.WARNING_DELAY_SECONDS + 2 * self.ESCALATION_SECONDS:
                self.state.warning_level = 3
            elif elapsed > self.WARNING_DELAY_SECONDS + self.ESCALATION_SECONDS:
                self.state.warning_level = 2
            elif elapsed > self.WARNING_DELAY_SECONDS:
                self.state.warning_level = 1
            else:
                self.state.warning_level = 0
        else:
            self.state.looking_down_start = None
            self.state.warning_level = 0

        # Flash effect for urgent warnings
        if self.state.warning_level >= 3:
            self.state.flash_state = not self.state.flash_state
        else:
            self.state.flash_state = False

        # Play sound when warning level increases
        if self.state.warning_level > self.state.last_warning_level:
            self.play_alert_sound(self.state.warning_level)
        self.state.last_warning_level = self.state.warning_level

    # ===== UI Rendering =====

    def draw_overlay(self, frame, nose_y: float, tilt_diff: float,
                     phone_detected: bool, phone_bbox: Optional[Tuple] = None):
        """
        Draw detection overlay and warnings on frame.

        Displays:
        - Status bar (color-coded by warning level)
        - Head tilt indicator with visual bar
        - Phone detection status
        - Warning messages
        - Sound toggle status

        Args:
            frame: Video frame to draw on
            nose_y: Current nose Y position
            tilt_diff: Difference from neutral position
            phone_detected: Whether phone is detected
            phone_bbox: Bounding box for detected phone

        Returns:
            Frame with overlay drawn
        """
        h, w = frame.shape[:2]

        # ===== Status Colors =====
        if self.state.warning_level == 0:
            status_color = (0, 255, 0)  # Green
            status_text = "OK"
        elif self.state.warning_level == 1:
            status_color = (0, 255, 255)  # Yellow
            status_text = "Attention"
        elif self.state.warning_level == 2:
            status_color = (0, 165, 255)  # Orange
            status_text = "Warning"
        else:
            status_color = (0, 0, 255)  # Red
            status_text = "URGENT"

        # ===== Status Bar =====
        cv2.rectangle(frame, (0, 0), (w, 45), status_color, -1)
        cv2.putText(frame, f"Status: {status_text}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

        # ===== Metrics Panel =====
        panel_y = 55
        cv2.rectangle(frame, (5, panel_y), (280, panel_y + 100), (0, 0, 0), -1)
        cv2.rectangle(frame, (5, panel_y), (280, panel_y + 100), (100, 100, 100), 1)

        # Tilt text
        cv2.putText(frame, f"Head Tilt: {tilt_diff:+.3f}", (15, panel_y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # ===== Tilt Indicator Bar =====
        bar_x = 15
        bar_y = panel_y + 35
        bar_width = 250
        bar_height = 15

        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height),
                      (50, 50, 50), -1)

        center_x = bar_x + bar_width // 2
        cv2.line(frame, (center_x, bar_y), (center_x, bar_y + bar_height), (255, 255, 255), 2)

        tilt_pos = int(center_x + (tilt_diff * bar_width * 5))
        tilt_pos = max(bar_x, min(bar_x + bar_width, tilt_pos))
        indicator_color = (0, 255, 0) if abs(tilt_diff) < self.TILT_THRESHOLD else (0, 0, 255)
        cv2.circle(frame, (tilt_pos, bar_y + bar_height // 2), 8, indicator_color, -1)

        # Threshold markers
        thresh_left = int(center_x - self.TILT_THRESHOLD * bar_width * 5)
        thresh_right = int(center_x + self.TILT_THRESHOLD * bar_width * 5)
        cv2.line(frame, (thresh_left, bar_y), (thresh_left, bar_y + bar_height), (0, 255, 255), 1)
        cv2.line(frame, (thresh_right, bar_y), (thresh_right, bar_y + bar_height), (0, 255, 255), 1)

        # ===== Phone Detection Status =====
        phone_color = (0, 255, 0) if not phone_detected else (0, 0, 255)
        phone_text = "Phone: Not Detected" if not phone_detected else "Phone: DETECTED"
        cv2.putText(frame, phone_text, (15, panel_y + 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, phone_color, 1)

        # Detection method
        method = "YOLO + Hands" if self.yolo_model else "Hand Pose"
        cv2.putText(frame, f"Detection: {method}", (15, panel_y + 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

        # ===== Phone Bounding Box =====
        if phone_bbox:
            x1, y1, x2, y2 = phone_bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(frame, "PHONE", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # ===== Duration Timer =====
        if self.state.looking_down_start:
            elapsed = time.time() - self.state.looking_down_start
            cv2.putText(frame, f"Duration: {elapsed:.1f}s", (w - 150, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # ===== Warning Message =====
        if self.state.warning_level > 0:
            warning_msg = self.WARNINGS[self.state.warning_level]

            font_scale = 0.7 if self.state.warning_level < 3 else 0.9
            thickness = 2

            (text_w, text_h), _ = cv2.getTextSize(
                warning_msg, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )

            box_y = h - 70
            padding = 15

            if self.state.flash_state:
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), -1)
                cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

            cv2.rectangle(frame,
                         (w//2 - text_w//2 - padding, box_y - text_h - padding),
                         (w//2 + text_w//2 + padding, box_y + padding),
                         status_color, -1)

            cv2.putText(frame, warning_msg,
                       (w//2 - text_w//2, box_y),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)

        # ===== Sound Status =====
        sound_status = "ON" if self.state.sound_enabled else "OFF"
        sound_color = (0, 255, 0) if self.state.sound_enabled else (100, 100, 100)
        cv2.putText(frame, f"Sound: {sound_status}", (w - 120, panel_y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, sound_color, 1)

        # ===== Instructions =====
        cv2.putText(frame, "q=quit | r=reset | c=recalibrate | s=sound",
                    (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        return frame

    # ===== Main Loop =====

    def run(self):
        """
        Main detection loop.

        Opens webcam, runs calibration, then continuously processes
        frames for doom scroll detection until user quits.

        Controls:
        - SPACE: Calibrate neutral position
        - c: Recalibrate
        - r: Reset warnings
        - s: Toggle sound
        - q: Quit
        """
        print("\n" + "=" * 50)
        print("  DOOM SCROLL DETECTOR v2")
        print("=" * 50)

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("\nStarting calibration...")
        print("Look at your MONITOR and press SPACE to calibrate.")
        print("(This sets your neutral head position)\n")

        calibration_mode = True
        calibration_samples = []

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # ===== Process Face =====
                face_results = self.face_mesh.process(rgb_frame)

                nose_y = 0.5
                tilt_diff = 0.0
                looking_down = False
                phone_detected = False
                phone_bbox = None

                if face_results.multi_face_landmarks:
                    landmarks = face_results.multi_face_landmarks[0].landmark

                    raw_nose_y, tilt_ratio, face_center_y = self.get_face_tilt(
                        landmarks, frame.shape
                    )

                    nose_y = self.smooth_value(self.state.nose_y_buffer, raw_nose_y)

                    if calibration_mode:
                        # Calibration UI
                        cv2.rectangle(frame, (0, 0), (frame.shape[1], 60), (255, 165, 0), -1)
                        cv2.putText(frame, "CALIBRATION: Look at your monitor, press SPACE",
                                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
                        cv2.putText(frame, f"Nose Y: {nose_y:.3f}", (20, 90),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                        self.mp_drawing.draw_landmarks(
                            frame, face_results.multi_face_landmarks[0],
                            self.mp_face_mesh.FACEMESH_CONTOURS,
                            landmark_drawing_spec=None
                        )
                    else:
                        # Normal detection mode
                        tilt_diff = nose_y - self.state.neutral_nose_y
                        looking_down = tilt_diff > self.TILT_THRESHOLD

                        self.mp_drawing.draw_landmarks(
                            frame, face_results.multi_face_landmarks[0],
                            self.mp_face_mesh.FACEMESH_CONTOURS,
                            landmark_drawing_spec=None
                        )

                # ===== Process Hands =====
                hand_results = self.hands.process(rgb_frame)
                if hand_results.multi_hand_landmarks:
                    for hand_landmarks in hand_results.multi_hand_landmarks:
                        self.mp_drawing.draw_landmarks(
                            frame,
                            hand_landmarks,
                            self.mp_hands.HAND_CONNECTIONS,
                            self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                            self.mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2)
                        )

                # ===== Phone Detection =====
                if not calibration_mode:
                    # YOLO detection (high confidence - triggers alone)
                    if self.yolo_model:
                        phone_detected, phone_bbox = self.detect_phone_yolo(frame)

                    # Hand grip detection (only triggers if also looking down)
                    hand_grip_detected = False
                    if hand_results.multi_hand_landmarks:
                        hand_grip_detected = self.detect_phone_hands(
                            hand_results.multi_hand_landmarks, frame.shape
                        )

                    # Detection Logic:
                    # - YOLO alone triggers (high confidence)
                    # - Hand grip only triggers if ALSO looking down
                    if not phone_detected and hand_grip_detected and looking_down:
                        phone_detected = True

                    # Update state
                    self.update_state(looking_down, phone_detected)

                    # Draw overlay
                    frame = self.draw_overlay(frame, nose_y, tilt_diff,
                                              phone_detected, phone_bbox)

                cv2.imshow('Doom Scroll Detector', frame)

                # ===== Handle Input =====
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord(' ') and calibration_mode:
                    if face_results.multi_face_landmarks:
                        self.state.neutral_nose_y = nose_y
                        self.state.calibrated = True
                        calibration_mode = False
                        print(f"Calibrated! Neutral nose Y: {nose_y:.3f}")
                        print("Detection started. Looking down will trigger warnings.")
                elif key == ord('c'):
                    calibration_mode = True
                    self.state = DetectionState()
                    print("Recalibrating... Look at monitor and press SPACE")
                elif key == ord('r'):
                    self.state.looking_down_start = None
                    self.state.warning_level = 0
                    self.state.consecutive_down_frames = 0
                    self.state.phone_detected_frames = 0
                    print("Warnings reset!")
                elif key == ord('s'):
                    self.state.sound_enabled = not self.state.sound_enabled
                    status = "ON" if self.state.sound_enabled else "OFF"
                    print(f"Sound: {status}")

        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.face_mesh.close()
            self.hands.close()


# ===== Entry Point =====

def main():
    """Application entry point with startup message."""
    print("\n" + "=" * 50)
    print("  DOOM SCROLL DETECTOR v2")
    print("=" * 50)
    print("""
Improvements in v2:
- Calibration for YOUR monitor position
- Smoothed head tracking (less jittery)
- YOLO phone detection (if installed)
- Visual tilt indicator
- Sound alerts (toggleable)

Controls:
- SPACE: Calibrate neutral position
- c: Recalibrate
- r: Reset warnings
- s: Toggle sound
- q: Quit
""")

    detector = DoomScrollDetector(use_yolo=True)
    detector.run()


if __name__ == "__main__":
    main()
