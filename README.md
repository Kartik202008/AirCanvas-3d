# AirCanvas 4.0 — KRE8ECH

Real-time webcam hand-tracking, air drawing, and 3D holographic studio built for Instagram Reels.

## Features

- **Hand-Activated 3D Modes (Earth & Robot)**
  1. **Closed Fist (`MAGIC READY`)**: Charges a plasma orb on your hand.
  2. **Open Palm Facing Camera**: Summons the 3D Earth or AI Robot above your palm with shockwave rings, light rays, and particle burst.
  3. **Palm Tracking**: Move left, right, up, down, or closer/farther to guide the floating 3D object smoothly.
  4. **Close Fist Again**: Collapses the object into swirling particles.
- **Finger Air-Drawing & Two-Hand 3D Rotation (`Draw` Mode & Earth/Robot Modes)**
  - **Index Finger Up**: Draw glowing quadratic Bezier strokes in the air at your fingertip.
  - **Two Fingers Up (Index + Middle)**: Lift the pen and move the cursor without drawing (`Draw` mode).
  - **Automatic Butterflies**: Finish drawing and pause briefly (`~0.7s`) — 3D iridescent butterflies automatically emerge from your strokes.
  - **Two-Hand 3D Rotate**: After completing your drawing, bring **both hands** into the camera to lift the drawing into a layered 3D glowing sculpture. Move your hands left, right, up, or down to rotate in 3D, tilt to roll, and spread/pinch apart to scale (`R` resets back to 2D).
  - **Palm Chalk Eraser**: Rub one open palm over drawn lines to wipe touched segments away like chalk on a blackboard, scattering falling chalk dust.
  - **Brush Tools**: Palette swatches (`#BE5CA9`, `#4D3A4D`, `#D59CC5`, `#E87461`, `#FFFFFF`), 3 stroke widths (`Thin`, `Medium`, `Bold`), `Undo` (`Z`), `Reset 3D` (`R`), and `Clear` (`C`).
- **Reel Recording (`MediaRecorder`)**
  - `16:9` landscape and `9:16` vertical Reel layouts.
  - Clean `Hide UI` (`H`) and `Fullscreen` (`F`) modes.
  - Composites the mirrored webcam, finger drawings, and 3D overlay into a downloadable `.webm` video.

## Palette

- Background: `#EADADA`
- Primary: `#4D3A4D`
- Secondary: `#BE5CA9`
- Tertiary: `#D59CC5`

## How to Run (VS Code Live Server)

1. Open `/Users/apple/Desktop/3D Air` in **VS Code**.
2. Right-click `index.html` and select **Open with Live Server**.
3. Open the `localhost` / `127.0.0.1` URL in **Google Chrome** and allow webcam access.

## Shortcuts

- `H` — Hide / show UI
- `F` — Fullscreen
- `Z` — Undo last stroke (in Draw mode)
- `C` — Clear all strokes (in Draw mode)
- `Esc` — Restore UI when hidden
