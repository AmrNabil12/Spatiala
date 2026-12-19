# Galactic stage for SpatialViewer

Run `python generate.py examples/chair.png` from the repository root to generate and view a new model. To open a file you already downloaded without a new RunPod job, run `python hand_gesture_bridge.py --glb "path/to/mesh.glb"`. Both commands use the installed Unity Editor and local webcam. The first launch may take several minutes while Unity imports the project and MediaPipe downloads its model.

For manual use, open `Assets/Scenes/SpatialViewer.unity` and press Play. The stage builds at runtime around the latest GLB in the viewer's watch folder. It also works with the pipeline's existing automatic launch and hot reload. The viewer needs a MainCamera, a directional light, Unity 6000.6, URP with HDR and additional lights, glTFast, and the Input System.

| Control | Action |
| --- | --- |
| Right drag | Orbit the camera, with elevation limited to 4–72° |
| Left drag | Rotate the exhibit independently |
| Scroll | Zoom by scaling the exhibit and its platform together |
| Space | Toggle turntable |
| Left or right arrow | Switch GLBs and reframe |
| R | Return to the starting pose and camera |
| H | Show or hide the gesture diagnostics and rotation axes |
| F12 | Save a PNG at twice the Game view resolution. Unity logs its path in the Console. |

The scene starts with diagnostics hidden. Leave them hidden for clean captures. The watcher assumes a +Z-facing GLB. For models facing −Z, clear **Faces Positive Z** on the SpatialViewer object's **Glb Folder Watcher** component and reload.

## Hand tracking

Pinch and move to rotate, make a V to pan, or spread and twist two hands to zoom and roll. Hold a thumbs-up to toggle spin, a thumbs-down for precision, or the I-love-you sign to reset. Point at the X, Y or Z checkboxes to constrain rotation. Press Q or Escape in the preview to stop the bridge. An automatically launched bridge releases the camera after ten seconds without viewer replies.

## Launch troubleshooting

- Use Unity Editor 6000.6.10f1. The bundled project uses URP, glTFast and the Input System. If Unity Hub installed the editor outside the usual Windows location, set `UNITY_EDITOR_PATH` in your local `.env`.
- For an external viewer, use the same `Assets/Scripts`, `Assets/GalacticStage` and matching scene. The client writes a local watch path in that project's `UserSettings` directory.
- Save changes in other scenes before switching. Stop unrelated Play Mode sessions using UDP 5055. The viewer accepts packets from the local machine only.
- If launch fails, check the Unity Console and `unity_export/gesture_bridge.log`. Check camera access and close other apps using the webcam. Retry with an existing GLB to avoid another generation charge.
