# BlinkLock
BlinkLock is a computer vision application that applies hardware-style state machine logic and signal debouncing to facial landmarks. It counts rapid blinks using the Eye Aspect Ratio (EAR) to trigger a screen lock state, and uses a slow, deliberate wink (or a fallback PIN) to unlock.


## Features 
* **Real-time EAR Calculation**: Measures eye closure using MediaPipe FaceMesh.
* **Software Debouncing**: Implements hysteresis (separate open/close thresholds) so partial or micro-fluctuations don't trigger false blinks.
* **Multi-Event Sequencing**: Requires exactly 3 blinks within a 2-second timeout window.
* **Deliberate Wink Unlock**: Compares left vs. right EAR continuously for 1 second to verify intent.
* **PIN Fallback**: Captures keyboard strokes as a fail-safe unlock mechanism.
* **Safe Overlay**: Uses an OpenCV screen overlay instead of an OS-level lock (avoiding `sudo` requirements and OS lockouts during debugging).

## Tech Stack 
* Python 3.x
* OpenCV (`cv2`) - Camera capture, UI overlay, and keyboard event handling.
* MediaPipe (`mediapipe`) - 468-point 3D face meshing.
* NumPy & Math - Euclidean distance calculation for EAR.

## Installation
1. Clone the repository:
   ```bash
   git clone [https://github.com/yourusername/BlinkLock.git](https://github.com/yourusername/BlinkLock.git)
   cd BlinkLock