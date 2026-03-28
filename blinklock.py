"""
BlinkLock — EAR-based blink detection with debounce-style state machine.
Three rapid blinks within 2s show LOCKED overlay; slow wink, keypress, or PIN unlocks.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import IntEnum, auto
from typing import Any, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

# --- Landmarks for EAR (MediaPipe Face Mesh) ---
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Spec: avoid partial closures — use 0.25 not 0.20
EAR_CLOSED = 0.25
# Eye considered clearly open (for wink: other eye must stay above this)
EAR_OPEN = 0.28

# Debounce: consecutive frames before confirming transition (button-style firmware pattern)
FRAMES_CLOSED_CONFIRM = 3
FRAMES_OPEN_CONFIRM = 2

# Spec: 2 second window for three rapid blinks
RAPID_BLINK_WINDOW_SEC = 2.0
RAPID_BLINKS_NEEDED = 3

# Slow deliberate wink: one eye closed while other stays open
WINK_CLOSED_FRAMES = 15  # ~0.5s at 30 FPS

DEFAULT_PIN = "1234"


class EyeDebounceState(IntEnum):
    """Hardware-style debounce: avoid counting noise as presses."""

    OPEN = auto()
    MAYBE_CLOSED = auto()
    CLOSED = auto()
    MAYBE_OPEN = auto()


class AppState(IntEnum):
    """Application states (≥3 required)."""

    UNLOCKED = auto()
    RAPID_COUNT = auto()
    LOCKED = auto()
    PIN_ENTRY = auto()


def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def eye_aspect_ratio(pts: List[Tuple[float, float]]) -> float:
    """EAR from six eye contour points: outer, top-outer, top-inner, inner, bottom-inner, bottom-outer."""
    p0, p1, p2, p3, p4, p5 = pts
    vert1 = _dist(p1, p2)
    vert2 = _dist(p4, p5)
    horiz = _dist(p0, p3)
    if horiz < 1e-6:
        return 1.0
    return (vert1 + vert2) / (2.0 * horiz)


def landmarks_to_xy(lm: Any, w: int, h: int, indices: List[int]) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for i in indices:
        p = lm.landmark[i]
        out.append((p.x * w, p.y * h))
    return out


@dataclass
class BilateralBlinkDebouncer:
    """
    Both eyes = one logical button (bilateral blink).
    Four-state debounce (same idea as firmware: filter bounce / noise).
    """

    state: EyeDebounceState = EyeDebounceState.OPEN
    streak: int = 0

    def update(self, left_ear: float, right_ear: float) -> bool:
        """True once per debounced blink (confirmed close then confirmed open)."""
        both_closed = left_ear < EAR_CLOSED and right_ear < EAR_CLOSED
        both_open = left_ear > EAR_CLOSED and right_ear > EAR_CLOSED
        fired = False

        if self.state == EyeDebounceState.OPEN:
            if both_closed:
                self.state = EyeDebounceState.MAYBE_CLOSED
                self.streak = 1
            else:
                self.streak = 0

        elif self.state == EyeDebounceState.MAYBE_CLOSED:
            if both_closed:
                self.streak += 1
                if self.streak >= FRAMES_CLOSED_CONFIRM:
                    self.state = EyeDebounceState.CLOSED
                    self.streak = 0
            else:
                self.state = EyeDebounceState.OPEN
                self.streak = 0

        elif self.state == EyeDebounceState.CLOSED:
            if both_open:
                self.state = EyeDebounceState.MAYBE_OPEN
                self.streak = 1
            else:
                self.streak = 0

        elif self.state == EyeDebounceState.MAYBE_OPEN:
            if both_open:
                self.streak += 1
                if self.streak >= FRAMES_OPEN_CONFIRM:
                    self.state = EyeDebounceState.OPEN
                    self.streak = 0
                    fired = True
            else:
                self.state = EyeDebounceState.CLOSED
                self.streak = 0

        return fired

    def reset(self) -> None:
        self.state = EyeDebounceState.OPEN
        self.streak = 0


@dataclass
class WinkDetector:
    """Slow deliberate wink: one eye below EAR_CLOSED for WINK_CLOSED_FRAMES, other above EAR_OPEN."""

    left_low: int = 0
    right_low: int = 0

    def update(self, left_ear: float, right_ear: float) -> bool:
        if left_ear < EAR_CLOSED and right_ear > EAR_OPEN:
            self.left_low += 1
            self.right_low = 0
        elif right_ear < EAR_CLOSED and left_ear > EAR_OPEN:
            self.right_low += 1
            self.left_low = 0
        else:
            self.left_low = 0
            self.right_low = 0

        if self.left_low >= WINK_CLOSED_FRAMES or self.right_low >= WINK_CLOSED_FRAMES:
            self.left_low = 0
            self.right_low = 0
            return True
        return False

    def reset(self) -> None:
        self.left_low = 0
        self.right_low = 0


@dataclass
class BlinkLockApp:
    app_state: AppState = AppState.UNLOCKED
    blink_debouncer: BilateralBlinkDebouncer = field(default_factory=BilateralBlinkDebouncer)
    wink_detector: WinkDetector = field(default_factory=WinkDetector)
    rapid_window_start: Optional[float] = None
    blink_count: int = 0
    pin_buffer: str = ""
    correct_pin: str = DEFAULT_PIN

    def reset_rapid_window(self) -> None:
        self.rapid_window_start = None
        self.blink_count = 0
        if self.app_state == AppState.RAPID_COUNT:
            self.app_state = AppState.UNLOCKED

    def on_debounced_blink(self, now: float) -> None:
        if self.app_state != AppState.UNLOCKED and self.app_state != AppState.RAPID_COUNT:
            return

        if self.rapid_window_start is None:
            self.rapid_window_start = now
            self.blink_count = 1
            self.app_state = AppState.RAPID_COUNT
            return

        elapsed = now - self.rapid_window_start
        if elapsed > RAPID_BLINK_WINDOW_SEC:
            self.rapid_window_start = now
            self.blink_count = 1
            self.app_state = AppState.RAPID_COUNT
            return

        self.blink_count += 1
        if self.blink_count >= RAPID_BLINKS_NEEDED:
            self.app_state = AppState.LOCKED
            self.rapid_window_start = None
            self.blink_count = 0

    def tick_rapid_window(self, now: float) -> None:
        if self.app_state != AppState.RAPID_COUNT or self.rapid_window_start is None:
            return
        if now - self.rapid_window_start > RAPID_BLINK_WINDOW_SEC:
            self.reset_rapid_window()

    def unlock(self) -> None:
        self.app_state = AppState.UNLOCKED
        self.reset_rapid_window()
        self.pin_buffer = ""
        self.blink_debouncer.reset()
        self.wink_detector.reset()

    def handle_key(self, key: int, now: float) -> None:
        if key == -1:
            return
        ch = chr(key & 0xFF).lower() if key < 256 else ""

        if self.app_state == AppState.PIN_ENTRY:
            if ch.isdigit():
                self.pin_buffer += ch
            elif key in (13, 10):  # Enter
                if self.pin_buffer == self.correct_pin:
                    self.unlock()
                else:
                    self.pin_buffer = ""
                    self.app_state = AppState.LOCKED
            elif key == 27:  # Esc
                self.pin_buffer = ""
                self.app_state = AppState.LOCKED
            return

        if self.app_state == AppState.LOCKED:
            if ch == "u":
                self.unlock()
            elif ch == "p":
                self.pin_buffer = ""
                self.app_state = AppState.PIN_ENTRY


def draw_overlay_bar(frame: np.ndarray, lines: List[str], bg_alpha: float = 0.65) -> None:
    h, w = frame.shape[:2]
    overlay = frame.copy()
    y0 = 8
    for i, line in enumerate(lines):
        y = y0 + i * 28
        cv2.putText(overlay, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 40), 3)
        cv2.putText(overlay, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
    roi = overlay[0 : min(40 + len(lines) * 28, h), 0:w]
    cv2.addWeighted(roi, bg_alpha, frame[0 : roi.shape[0], 0:w], 1 - bg_alpha, 0, frame[0 : roi.shape[0], 0:w])


def draw_locked_banner(frame: np.ndarray) -> None:
    h, w = frame.shape[:2]
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    overlay[:] = (20, 20, 60)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    msg = "LOCKED"
    tw, th = cv2.getTextSize(msg, cv2.FONT_HERSHEY_DUPLEX, 2.2, 4)[0]
    cx, cy = (w - tw) // 2, (h + th) // 2
    cv2.putText(frame, msg, (cx, cy), cv2.FONT_HERSHEY_DUPLEX, 2.2, (0, 0, 0), 6)
    cv2.putText(frame, msg, (cx, cy), cv2.FONT_HERSHEY_DUPLEX, 2.2, (80, 80, 255), 2)
    sub = "Slow wink  |  U = unlock  |  P = PIN"
    t2, _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
    cv2.putText(frame, sub, ((w - t2) // 2, cy + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open camera (index 0).")

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    app = BlinkLockApp()
    prev_time = time.perf_counter()

    win = "BlinkLock"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        now = time.perf_counter()
        dt = now - prev_time
        prev_time = now
        fps = 1.0 / dt if dt > 1e-6 else 0.0

        left_ear = right_ear = 0.0
        results = face_mesh.process(rgb)

        if results.multi_face_landmarks:
            lm = results.multi_face_landmarks[0]
            lx = landmarks_to_xy(lm, w, h, LEFT_EYE)
            rx = landmarks_to_xy(lm, w, h, RIGHT_EYE)
            left_ear = eye_aspect_ratio(lx)
            right_ear = eye_aspect_ratio(rx)
            ear_mean = (left_ear + right_ear) / 2.0

            if app.app_state != AppState.LOCKED and app.app_state != AppState.PIN_ENTRY:
                if app.blink_debouncer.update(left_ear, right_ear):
                    app.on_debounced_blink(now)
            app.tick_rapid_window(now)

            if app.app_state == AppState.LOCKED:
                if app.wink_detector.update(left_ear, right_ear):
                    app.unlock()

            for i in LEFT_EYE + RIGHT_EYE:
                p = lm.landmark[i]
                cx, cy = int(p.x * w), int(p.y * h)
                cv2.circle(frame, (cx, cy), 1, (0, 255, 180), -1)
        else:
            ear_mean = 0.0
            app.blink_debouncer.reset()
            app.tick_rapid_window(now)

        # HUD
        state_name = app.app_state.name
        hud = [
            f"EAR L={left_ear:.3f}  R={right_ear:.3f}  mean={ear_mean:.3f}",
            f"State: {state_name}  |  FPS: {fps:.0f}",
        ]
        if app.app_state == AppState.RAPID_COUNT:
            remain = 0.0
            if app.rapid_window_start is not None:
                remain = max(0.0, RAPID_BLINK_WINDOW_SEC - (now - app.rapid_window_start))
            hud.append(f"Rapid blinks: {app.blink_count}/{RAPID_BLINKS_NEEDED}  ({remain:.1f}s left)")
        if app.app_state == AppState.UNLOCKED:
            hud.append("Triple blink (fast, <2s) to lock")

        draw_overlay_bar(frame, hud)

        if app.app_state == AppState.LOCKED:
            draw_locked_banner(frame)
        elif app.app_state == AppState.PIN_ENTRY:
            hint = "PIN: " + "*" * len(app.pin_buffer) + "  Enter=submit  Esc=cancel"
            tsize = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0][0]
            x = (w - tsize) // 2
            y = h // 2 + 80
            cv2.putText(frame, hint, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
            cv2.putText(frame, hint, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 200), 2)

        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break
        app.handle_key(key, now)

    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()


if __name__ == "__main__":
    main()
