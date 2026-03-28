# BlinkLock (Day 4)

Small OpenCV + **MediaPipe Face Mesh** demo: **Eye Aspect Ratio (EAR)** drives a **debounced** blink detector. **Three rapid blinks** (within **2 seconds**) show a **LOCKED** full-screen overlay (no OS screen lock — portable on Linux/Windows). **Slow wink**, **`U` key**, or **PIN** unlocks.

## Requirements

- Python 3.10+
- Webcam
- Windows, Linux, or macOS

## Setup

```bash
cd blinklock
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python blinklock.py
```

- **`Q` / Esc** — quit  
- When **LOCKED**: **slow wink** (one eye closed ~0.5s, other stays open), **`U`** — unlock, **`P`** — PIN entry (default **`1234`**, then Enter)

## What you should see

- **EAR L / R / mean** on the HUD (computed each frame from six landmarks per eye).
- After **three debounced bilateral blinks** inside a **2 s** window, a red **LOCKED** banner and dim overlay.
- Unlock via **wink**, **U**, or **P** + PIN.

## State machine

### App states (4)

| State        | Meaning |
|-------------|---------|
| `UNLOCKED`  | Normal; not inside a rapid-blink counting window. |
| `RAPID_COUNT` | At least one blink in the current **2 s** window; counting toward 3. |
| `LOCKED`    | Overlay shown; wink / U / P allowed. |
| `PIN_ENTRY` | Typing PIN; Enter submits, Esc cancels. |

### Bilateral blink debounce (4 states — firmware-style)

The “button” is **both eyes closed** (one bilateral blink). Transitions filter short spikes, like **switch bounce**:

`OPEN` → `MAYBE_CLOSED` → `CLOSED` → `MAYBE_OPEN` → `OPEN` (**one blink counted** on the last edge).

Frame thresholds: **3** consecutive closed samples to confirm closure, **2** open samples to confirm open (see `FRAMES_CLOSED_CONFIRM` / `FRAMES_OPEN_CONFIRM`).

## Tuning (common fixes)

| Issue | What to change |
|-------|----------------|
| Partial blinks / false triggers | **`EAR_CLOSED`** is **0.25** (not 0.20). Raise slightly if needed. |
| Never reaches three blinks | **`RAPID_BLINK_WINDOW_SEC`** is **2.0** s — increase if your blinks are slower. |
| Linux “real” lock needs `sudo` | This app **does not** call `xlock`/`loginctl`; it only draws **LOCKED** on the preview. |

## Files

- `blinklock.py` — main loop, EAR, debounce, app FSM, overlay UI  
- `requirements.txt` — `mediapipe`, `opencv-python`, `numpy`

## v2.0 teaser

The same **debounce state pattern** maps directly to a **GPIO pushbutton** in firmware: noisy edges → **MAYBE** states → stable **pressed / released**.
