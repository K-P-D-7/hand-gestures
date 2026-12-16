# Hand Gestures

Control your computer with hand gestures through your webcam: scroll pages and
switch tabs without touching the mouse. Runs on **Linux** (Wayland and X11, tested on
CachyOS / KDE Plasma) and **Windows 10/11**.

## Gestures

| Gesture | Action |
|---|---|
| ✌️ Hold index + middle finger out (ring finger folded) for a moment, then wave up / down. Works upright, tilted, or pointing at the screen | Scroll. Bigger waves scroll more; small finger flicks scroll a little |
| 📖 **Reading mode** on: hold up 2 fingers / 3 fingers, anywhere (keep your wrists in view) | Slow steady scroll down / up, for reading articles and books. Do it with **both hands** to scroll about 6× faster. Stops when you lower your hand or change pose |
| 🤟 Index + middle + ring finger up, swipe right / left | Next / previous tab (Ctrl+Tab), or window (Alt+Tab) |
| 👌 Pinch index finger and thumb together briefly | Play / pause videos and music (in **reading mode**: Alt+Tab to switch windows) |
| 🖐️✊🖐️✊ Open and close all five fingers twice | Stop / resume gestures |
| Flash four fingers (thumb tucked in) twice | Minimize to the bubble, or expand it back |
| ✕ Cross your two index fingers into an X and hold for a moment | Close the app |
| 🖕 Hold up just your middle finger for a second | Close the app |

Scrolling follows how you naturally flick: the flick is fast and bringing your hand
back is slower, so only the flick scrolls. Once you've scrolled one way, keep flicking
that way; moving back never scrolls. To scroll the other way, rest for a moment (the
**Return lock** setting) or flick clearly faster than before. Bigger waves scroll more
than small finger flicks.

Only your hands count: the app finds your face (the one closest to the camera) and
ignores hands that belong to people around or behind you. Relaxed, half-bent fingers
don't match any gesture, so resting or typing doesn't trigger anything.

Good lighting matters: in a dim room webcams blur fast movements and lose the hand.

## Control window

A small floating window that stays on top. Drag it anywhere and it remembers its
position. It shows what the camera sees and has:

- **Stop / Resume** button
- **–** button minimizes it to a small round bubble (green ring = active, amber = paused).
  Click the bubble or flash four fingers twice to expand it again; drag it to move it
- **Reading mode** toggle and **Reading speed**: 2 fingers scroll down, 3 fingers scroll up,
  wherever your hand is (3-finger tab swiping is off while it's on)
- Swipe mode: browser tabs (Ctrl+Tab) or windows (Alt+Tab)
- Scroll style: smooth (pages, documents) or **one step per flick** (YouTube Shorts,
  Reels, TikTok: each flick moves exactly one video)
- **Pinch play/pause** checkbox turns the pinch gesture off entirely
- Pinch: **auto** pauses whatever media player is playing, or resumes the one it paused,
  directly over D-Bus (MPRIS); with no player (some streaming sites) it presses Space.
  Or force the media key or Space
- Scroll speed, return lock, reverse scroll direction
- Optional camera preview with the tracked hand points

## Install on Linux

Requires Python 3, a webcam, and `curl`.

```sh
git clone https://github.com/K-P-D-7/hand-gestures.git
cd hand-gestures
./install.sh
```

`install.sh` creates a virtual environment, downloads the MediaPipe hand model, adds
a udev rule so your session can use `/dev/uinput` (asks for sudo), and adds
**Hand Gestures** to your app menu. Log out and back in if it reports no permission
for `/dev/uinput`.

Launch **Hand Gestures** from the app menu, or:

```sh
./run.sh              # default camera
./run.sh --camera 2   # pick another camera
```

## Install on Windows

1. Install [Python 3](https://www.python.org/downloads/) and tick
   **Add python.exe to PATH** in the installer.
2. Download this repo (**Code → Download ZIP**, then extract it) or `git clone` it.
3. Double-click **`install.bat`**.

The installer sets up a virtual environment, downloads the hand model, and adds
**Hand Gestures** shortcuts to the Start menu and desktop. You can also start it with
`run.bat` (for another camera: `run.bat --camera 1`).

On Windows, Alt+Tab mode can't switch to apps running as administrator unless Hand
Gestures also runs as administrator (a Windows security rule).

## Tuning

The constants at the top of `hand_gestures.py` control sensitivity, for example
`SCROLL_ACCEL` (how much more big waves scroll than small ones), `SWIPE_DISTANCE`
and `TOGGLE_WINDOW`.

## License

MIT. Hand tracking uses Google's [MediaPipe](https://github.com/google-ai-edge/mediapipe)
hand landmarker model (Apache 2.0), downloaded during install.
