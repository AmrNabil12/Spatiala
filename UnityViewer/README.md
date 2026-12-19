# Galactic stage for SpatialViewer

On Windows, double-click **SpatialViewer.pyw** at the repository root to open the newest GLB in `unity_export/`. You can also drop a GLB onto the launcher or run `python hand_gesture_bridge.py --glb "path/to/mesh.glb"`. To generate and open a new model, run `python generate.py examples/chair.png`. The viewer opens in one borderless full-screen window. Opening another model reuses that window.

The first Windows launch builds a standalone player using Unity 6000.6.10f1. Shader compilation can take several minutes. The build is cached in `UnityViewer/Build/` and refreshed when project assets, packages or settings change. The local webcam starts after the model loads. The first run downloads the MediaPipe gesture model. No webcam preview or separate terminal opens. Use `--no-gestures` with generation to skip tracking.

| Control | Action |
| --- | --- |
| Right drag | Orbit the camera, with elevation limited to 4–72° |
| Left drag | Rotate the exhibit independently |
| Scroll | Zoom by scaling the exhibit and its platform together |
| Space | Toggle turntable |
| Left or right arrow | Switch GLBs and reframe |
| R | Return to the starting pose and camera |
| X, Y and Z buttons | Click or point and hold to enable or disable each rotation axis. A lit underline means enabled. |
| H | Show or hide diagnostics |
| Esc or Alt+F4 | Close the player and release the webcam |
| F12 | Save a clean PNG at twice the viewer resolution under %USERPROFILE%\AppData\LocalLow\Spatiala\SpatialViewer. |

The scene starts with diagnostics hidden. Leave them hidden for clean captures. The watcher assumes a +Z-facing GLB. For models facing −Z, clear **Faces Positive Z** on the SpatialViewer object's **Glb Folder Watcher** component and reload.

## Hand tracking

The readout below X/Y/Z shows the detected hand count. With both hands visible, spread them apart to zoom in or bring them together to zoom out. Neither hand needs to pinch. Twist the pair to roll. The zoom percentage shows the model scale. With one hand, pinch and move to rotate or make a V to pan. Hold a thumbs-up to toggle spin, a thumbs-down for precision, or the I-love-you sign to reset. Raise one index finger and guide the on-screen ring onto X, Y or Z. Hold for 0.38 seconds, then move off the button before selecting it again. The other axes stay unchanged. The bridge exits when the viewer closes and also stops if the viewer stops responding for two seconds.

Tracking covers the full mirrored webcam image. When fewer than two hands are found, the tracker checks two overlapping regions with extra space around their edges. Keep the palm and the fingers that form the sign inside the camera frame. You can reach the screen corners with your index finger before it reaches the edge of the camera image.

## Launch troubleshooting

- Use Unity Editor 6000.6.10f1. The bundled project uses URP, glTFast and the Input System. If Unity Hub installed the editor outside the usual Windows location, set `UNITY_EDITOR_PATH` in your local `.env`.
- If the project is already open and a build is needed, select **SpatialViewer > Build Windows Player** in Unity. For development, open `Assets/Scenes/SpatialViewer.unity` and press Play. The Editor keeps its own panes. The automatic Windows launcher uses the standalone player.
- For an external viewer, use the same `Assets/Scripts`, `Assets/GalacticStage` and matching scene. Older projects without `SpatialViewerBuild.cs` and non-Windows platforms use Editor Play mode. The client writes a local watch path in that project's `UserSettings` directory.
- Save changes in other scenes before switching. The viewer listens on the local machine only. If UDP 5055 is busy, the automatic launcher uses the alternate port Unity reports. Press H to check the port and packet count.
- If launch fails, check `UnityViewer/Logs/player-build.log`, the Unity player log and `unity_export/gesture_bridge.log`. Check camera access and close other apps using the webcam. Retry with an existing GLB to avoid another generation charge.
