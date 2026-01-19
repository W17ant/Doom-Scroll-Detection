```
###########################################################
###   DOOM SCROLL DETECTOR                              ###
###   Antony O'Neill | AOneill.co.uk                    ###
###   Last Updated: 19-01-2026                          ###
###########################################################
```

# Doom Scroll Detector

A real-time computer vision application that monitors your posture and phone usage to help break the doom scrolling habit. Uses your webcam to detect when you're looking down at your phone and provides escalating alerts to encourage healthier screen habits.

---

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-orange)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Optional-yellow)

---

## Features

| Feature | Description |
|---------|-------------|
| **Head Pose Tracking** | Detects when you're looking down using facial landmark analysis |
| **Hand Tracking** | Real-time hand skeleton visualization with 21 joints per hand |
| **Phone Detection** | Uses YOLOv8 to detect phones in frame (with bounding box) |
| **Grip Detection** | Identifies phone-holding posture from hand landmarks |
| **Personal Calibration** | Calibrates to YOUR neutral monitor-viewing position |
| **Smoothed Tracking** | Exponential moving average reduces jitter and false positives |
| **Escalating Warnings** | Gentle → Moderate → Urgent alerts with visual and audio cues |
| **Sound Alerts** | Toggleable audio notifications (uses system sounds) |
| **Visual Feedback** | Real-time tilt indicator, status bar, and detection metrics |

---

## Demo

```
┌─────────────────────────────────────────────┐
│ Status: OK                          [GREEN] │
├─────────────────────────────────────────────┤
│ Head Tilt: +0.012                           │
│ [====|====●====|====]  ← Tilt indicator     │
│ Phone: Not Detected                         │
│ Detection: YOLO                  Sound: ON  │
│                                             │
│              [ Webcam Feed ]                │
│                                             │
│   q=quit | r=reset | c=recalibrate | s=sound│
└─────────────────────────────────────────────┘
```

---

## Installation

### Prerequisites

- Python 3.8 - 3.12 (3.11 recommended)
- Webcam
- macOS, Windows, or Linux

### Quick Start

```bash
# Clone the repository
git clone https://github.com/yourusername/doom-scroll-detector.git
cd doom-scroll-detector

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the detector
python doom_scroll_detector.py
```

### macOS Notes

If you're on macOS with Homebrew Python and get an "externally-managed-environment" error, use a virtual environment as shown above.

For Apple Silicon Macs, all dependencies have native ARM support.

---

## Usage

### Controls

| Key | Action |
|-----|--------|
| `SPACE` | Calibrate neutral position (look at monitor first) |
| `s` | Toggle sound on/off |
| `c` | Recalibrate |
| `r` | Reset warnings |
| `q` | Quit |

### Calibration

1. Launch the application
2. Position yourself as you normally sit at your computer
3. Look at your **monitor** (not down)
4. Press `SPACE` to calibrate
5. The detector will now alert you when your head drops below this position

### Warning Levels

| Level | Trigger | Visual | Audio |
|-------|---------|--------|-------|
| **OK** | Normal posture | Green status bar | None |
| **Attention** | 10 seconds looking down | Yellow bar | Soft chime |
| **Warning** | 25 seconds | Orange bar | Alert tone |
| **Urgent** | 40 seconds | Flashing red screen | Alarm sound |

---

## How It Works

### Head Pose Detection

Instead of complex 3D pose estimation (which can be jittery), this app uses a simpler and more robust approach:

1. **MediaPipe Face Mesh** detects 468 facial landmarks
2. We track the **nose tip Y position** relative to the face
3. During calibration, we record your "neutral" nose position
4. When your nose drops below the threshold, you're "looking down"

```
Neutral (looking at monitor):     Looking down (at phone):

        o   o                             o   o
          |                                 |
          *  <-- nose here                  |
         ___                                *  <-- nose lower
                                           ___
```

### Phone Detection

Both detection methods run simultaneously with smart logic:

1. **YOLOv8** (Primary) - Object detection for phones
   - Uses the COCO dataset class 67 (cell phone)
   - Draws bounding box around detected phones
   - **Triggers alone** - high confidence detection
   - Requires `ultralytics` package

2. **Hand Tracking** (Secondary) - Grip detection as confirmation
   - Uses MediaPipe Hands to track 21 landmarks per hand
   - Draws skeleton with joints (green) and connections (white)
   - Detects phone-holding grip posture
   - **Only triggers if also looking down** - reduces false positives

```
Detection Logic:
├── YOLO sees phone? → PHONE DETECTED (high confidence)
└── Hand grip detected?
    └── Also looking down? → PHONE DETECTED (confirmed by posture)
    └── Not looking down? → No detection (could be holding cup, typing, etc.)
```

### Hysteresis (Noise Reduction)

To prevent flickering alerts, the detector uses frame buffers:

- Detection requires N consecutive positive frames to trigger
- Clearing requires N consecutive negative frames
- This creates smooth, stable state transitions

---

## Configuration

Edit these values in `doom_scroll_detector.py` to customize behavior:

```python
class DoomScrollDetector:
    TILT_THRESHOLD = 0.08      # How far nose must drop (0.05 = sensitive, 0.12 = lenient)
    WARNING_DELAY_SECONDS = 10  # Seconds before first warning
    ESCALATION_SECONDS = 15     # Seconds between warning levels
    FRAME_BUFFER = 15           # Frames for hysteresis (higher = more stable)
    SMOOTHING_WINDOW = 10       # Frames for moving average
```

---

## Project Structure

```
doom-scroll-detector/
├── doom_scroll_detector.py   # Main application
├── requirements.txt          # Python dependencies
├── tutorial.html             # Detailed technical tutorial
├── LICENSE                   # MIT License
└── README.md                 # This file
```

---

## Requirements

```
opencv-python>=4.8.0
mediapipe>=0.10.0
numpy>=1.24.0
ultralytics>=8.0.0  # Optional, for YOLO phone detection
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `python: command not found` | Use `python3` instead |
| `externally-managed-environment` | Create a virtual environment (see Installation) |
| MediaPipe `solutions` error | Use Python 3.11 (not 3.13+) |
| Webcam not opening | Check camera permissions in System Settings |
| Low frame rate | Reduce resolution in code: `cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)` |
| False positives | Increase `TILT_THRESHOLD` or `FRAME_BUFFER` |
| YOLO model download fails | Check internet connection, model downloads on first run |

---

## Technical Details

### ML Concepts Demonstrated

| Concept | Implementation |
|---------|----------------|
| **Convolutional Neural Networks** | MediaPipe and YOLO use CNNs internally |
| **Object Detection** | YOLOv8 for phone detection |
| **Landmark Detection** | MediaPipe Face Mesh (468 points) |
| **Signal Smoothing** | Exponential moving average |
| **Hysteresis Filtering** | State machine with thresholds |
| **Real-time Inference** | ~30 FPS on modern hardware |

### Dependencies

| Library | Purpose |
|---------|---------|
| **OpenCV** | Webcam capture, image processing, UI rendering |
| **MediaPipe** | Google's ML framework for face/hand tracking |
| **NumPy** | Numerical operations |
| **Ultralytics** | YOLOv8 implementation (optional) |

---

## Future Improvements

- [ ] Session logging and statistics
- [ ] 20-20-20 rule timer (every 20 min, look 20ft away for 20s)
- [ ] Multiple person tracking
- [ ] Custom notification sounds
- [ ] System tray integration
- [ ] Mobile app companion
- [ ] Eye gaze tracking for more precise attention detection

---

## Contributing

Contributions are welcome! Feel free to:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- [MediaPipe](https://github.com/google-ai-edge/mediapipe) - Google's ML framework
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) - Object detection
- [OpenCV](https://opencv.org/) - Computer vision library

---

**Remember:** Technology should serve you, not the other way around. Take breaks, go outside, and be present.
