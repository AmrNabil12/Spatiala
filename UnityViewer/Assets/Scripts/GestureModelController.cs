using System;
using System.Collections.Concurrent;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

namespace SpatialViewer
{
    [Serializable]
    public class GesturePacket
    {
        public string gesture;     // rotate | pan | zoom | reset | reload | next_model | prev_model | toggle_turntable | toggle_precision | toggle_axis | idle
        public float rotX;         // pitch delta (degrees)
        public float rotY;         // yaw delta (degrees)
        public float rotZ;         // roll delta (degrees)
        public float panX;         // horizontal pan delta (Unity units)
        public float panY;         // vertical pan delta (Unity units)
        public float zoomDelta;    // scale delta
        public bool axisX = true;
        public bool axisY = true;
        public bool axisZ = true;
        public int hands;
        public int axesVersion;
        public int viewerRevision;
        public bool pointing;
        public float pointX, pointY, hoverProgress;
        public string hoverAxis;
        public bool precision;
        public bool turntable;
        public float confidence;
        public string rawGesture;
        public double ts;
    }

    /// <summary>
    /// Receives real-time hand-gesture UDP packets from hand_gesture_bridge.py
    /// and applies smooth rotation, pan, Z-roll, zoom, inertia, turntable, and model switching to ModelRoot.
    /// Also supports mouse drag + scroll wheel + keyboard fallback.
    /// </summary>
    public class GestureModelController : MonoBehaviour
    {
        [Header("Target & Watcher")]
        public GlbFolderWatcher watcher;
        public Transform target;

        [Header("UDP Listener")]
        public int udpPort = 5055;

        [Header("Sensitivity & Limits")]
        public float rotateSensitivity = 1.0f;
        public float panSensitivity = 1.0f;
        public float zoomSensitivity = 1.0f;
        public float minScale = 0.25f;
        public float maxScale = 4.0f;
        public float maxPanX = 1.6f;
        public float maxPanY = 1.1f;
        public float smoothSpeed = 16f;

        [Header("Inertia & Auto Modes")]
        public bool enableInertia = true;
        public float inertiaDamping = 6.5f;
        public float turntableSpeed = 40f;
        public float mousePrecisionMultiplier = 0.25f;

        [Header("Mouse Fallback (when testing without webcam)")]
        public bool enableMouseFallback = true;
        public float mouseRotateSpeed = 0.35f;
        public float mouseZoomSpeed = 0.15f;

        private UdpClient _udpClient;
        private Thread _listenThread;
        private volatile bool _running;
        private bool _udpBound;
        public bool Listening => _udpBound && _running;
        private bool _showDiagnostics;
        private bool _logTracking;
        private float _nextTrackingLog;
        private bool _trackingRequested;
        private float _trackingSince;
        private float _lastPacketTime = -10f;
        private int _hands;
        private string _trackingAction;
        private float _actionUntil;

        public void ExpectTracking(bool enabled)
        {
            _trackingRequested = enabled;
            _trackingSince = Time.unscaledTime;
        }
        private readonly ConcurrentQueue<string> _incomingJson = new ConcurrentQueue<string>();
        private int _receivedPackets;

        private Quaternion _desiredRotation = Quaternion.identity;
        private Vector3 _desiredPosition = Vector3.zero;
        private float _desiredScale = 1f;
        private float _angularVelX;
        private float _angularVelY;
        private float _angularVelZ;
        private float _lastRotateTime = -10f;

#if !ENABLE_INPUT_SYSTEM && ENABLE_LEGACY_INPUT_MANAGER
        private Vector3 _lastMousePos;
#endif
        private string _activeGesture = "idle";
        private bool _precisionMode;
        private bool _turntableActive;
        private readonly RotationAxes _axes = new RotationAxes();
        private bool _allowRotX => _axes.X;
        private bool _allowRotY => _axes.Y;
        private bool _allowRotZ => _axes.Z;
        private bool _axisClick;
        private volatile IPEndPoint _lastPeer;

        private void Start()
        {
            Application.runInBackground = true;
            _logTracking = Environment.GetEnvironmentVariable("SPATIALVIEWER_DIAGNOSTICS") == "1";

            if (watcher == null)
                watcher = GetComponent<GlbFolderWatcher>();
            if (target == null && watcher != null)
                target = watcher.modelRoot;

            if (target != null)
            {
                _desiredRotation = target.localRotation;
                _desiredPosition = target.localPosition;
                _desiredScale = target.localScale.x;
            }

            _axes.Layout();
            StartUdpListener();
        }

        private void Update()
        {
            if (target == null && watcher != null)
                target = watcher.modelRoot;
            if (target == null)
                return;

            _axes.Layout();
            while (_incomingJson.TryDequeue(out var json))
            {
                GesturePacket packet;
                try
                {
                    packet = JsonUtility.FromJson<GesturePacket>(json);
                }
                catch
                {
                    continue;
                }

                if (packet == null)
                    continue;

                _receivedPackets++;
                _lastPacketTime = Time.unscaledTime;
                _hands = packet.hands;
                _activeGesture = packet.gesture ?? "idle";
                _precisionMode = packet.precision;

                _axes.Receive(packet);
                if (_activeGesture != "idle")
                {
                    _trackingAction = _activeGesture;
                    _actionUntil = Time.unscaledTime + (_activeGesture.StartsWith("toggle_") || _activeGesture == "reset" ? .8f : .16f);
                }

                if (_activeGesture == "reset")
                {
                    if (TryGetComponent<GalacticStage>(out var stage)) stage.ResetOrbit();
                    _desiredRotation = Quaternion.identity;
                    _desiredPosition = Vector3.zero;
                    _desiredScale = 1f;
                    _angularVelX = 0f;
                    _angularVelY = 0f;
                    _angularVelZ = 0f;
                    _precisionMode = false;
                    _turntableActive = false;
                }
                else if (_activeGesture == "idle" && (packet.rawGesture == "Open_Palm" || packet.rawGesture == "Closed_Fist"))
                {
                    _angularVelX = _angularVelY = _angularVelZ = 0f;
                }
                else if (_activeGesture == "reload" && watcher != null)
                {
                    _angularVelX = 0f;
                    _angularVelY = 0f;
                    _angularVelZ = 0f;
                    watcher.LoadNewestAvailable();
                }
                else if (_activeGesture == "next_model" && watcher != null)
                {
                    _desiredPosition = Vector3.zero;
                    _angularVelX = 0f;
                    _angularVelY = 0f;
                    _angularVelZ = 0f;
                    watcher.LoadRelativeModel(1);
                }
                else if (_activeGesture == "prev_model" && watcher != null)
                {
                    _desiredPosition = Vector3.zero;
                    _angularVelX = 0f;
                    _angularVelY = 0f;
                    _angularVelZ = 0f;
                    watcher.LoadRelativeModel(-1);
                }
                else if (_activeGesture == "toggle_turntable")
                {
                    _turntableActive = packet.turntable;
                    _angularVelX = 0f;
                    _angularVelY = 0f;
                    _angularVelZ = 0f;
                }
                else if (_activeGesture == "toggle_precision")
                {
                    _precisionMode = packet.precision;
                }
                else if (_activeGesture == "rotate")
                {
                    _turntableActive = false;
                    float pitch = _allowRotX ? packet.rotX * rotateSensitivity : 0f;
                    float yaw = _allowRotY ? packet.rotY * rotateSensitivity : 0f;
                    float roll = _allowRotZ ? packet.rotZ * rotateSensitivity : 0f;

                    if (Mathf.Abs(pitch) > 0.0001f || Mathf.Abs(yaw) > 0.0001f || Mathf.Abs(roll) > 0.0001f)
                    {
                        _desiredRotation =
                            Quaternion.AngleAxis(roll, Vector3.forward) *
                            Quaternion.AngleAxis(-yaw, Vector3.up) *
                            Quaternion.AngleAxis(pitch, Vector3.right) *
                            _desiredRotation;

                        float dtSafe = Mathf.Max(Time.unscaledDeltaTime, 1f / 120f);
                        _angularVelX = _allowRotX ? Mathf.Lerp(_angularVelX, Mathf.Clamp(pitch / dtSafe, -360f, 360f), 0.35f) : 0f;
                        _angularVelY = _allowRotY ? Mathf.Lerp(_angularVelY, Mathf.Clamp(yaw / dtSafe, -360f, 360f), 0.35f) : 0f;
                        _angularVelZ = _allowRotZ ? Mathf.Lerp(_angularVelZ, Mathf.Clamp(roll / dtSafe, -360f, 360f), 0.35f) : 0f;
                        _lastRotateTime = Time.unscaledTime;
                    }
                    else
                    {
                        _angularVelX = 0f;
                        _angularVelY = 0f;
                        _angularVelZ = 0f;
                    }
                }
                else if (_activeGesture == "pan")
                {
                    _angularVelX = 0f;
                    _angularVelY = 0f;
                    _angularVelZ = 0f;
                    _desiredPosition.x = Mathf.Clamp(_desiredPosition.x + packet.panX * panSensitivity, -maxPanX, maxPanX);
                    _desiredPosition.y = Mathf.Clamp(_desiredPosition.y + packet.panY * panSensitivity, -maxPanY, maxPanY);
                }
                else if (_activeGesture == "zoom")
                {
                    _angularVelX = 0f;
                    _angularVelY = 0f;
                    _angularVelZ = 0f;
                    if (Mathf.Abs(packet.zoomDelta) > 0.0001f)
                    {
                        _desiredScale = Mathf.Clamp(
                            _desiredScale + packet.zoomDelta * zoomSensitivity,
                            minScale,
                            maxScale
                        );
                    }
                    if (_allowRotZ && Mathf.Abs(packet.rotZ) > 0.001f)
                    {
                        _desiredRotation =
                            Quaternion.AngleAxis(packet.rotZ * rotateSensitivity, Vector3.forward) *
                            _desiredRotation;
                    }
                }
            }

            if (enableMouseFallback)
            {
                HandleMouseFallback();
            }

            if (!_allowRotX) _angularVelX = 0f;
            if (!_allowRotY) _angularVelY = 0f;
            if (!_allowRotZ) _angularVelZ = 0f;
            if (_turntableActive && _allowRotY)
            {
                float spinSpeed = _precisionMode ? turntableSpeed * mousePrecisionMultiplier : turntableSpeed;
                _desiredRotation =
                    Quaternion.AngleAxis(spinSpeed * Time.deltaTime, Vector3.up) *
                    _desiredRotation;
            }
            else if (enableInertia && (Time.unscaledTime - _lastRotateTime) > 0.04f)
            {
                float ix = _allowRotX ? _angularVelX : 0f;
                float iy = _allowRotY ? _angularVelY : 0f;
                float iz = _allowRotZ ? _angularVelZ : 0f;
                if (Mathf.Abs(ix) > 0.5f || Mathf.Abs(iy) > 0.5f || Mathf.Abs(iz) > 0.5f)
                {
                    _desiredRotation =
                        Quaternion.AngleAxis(iz * Time.deltaTime, Vector3.forward) *
                        Quaternion.AngleAxis(-iy * Time.deltaTime, Vector3.up) *
                        Quaternion.AngleAxis(ix * Time.deltaTime, Vector3.right) *
                        _desiredRotation;
                    float decay = Mathf.Exp(-inertiaDamping * Time.deltaTime);
                    _angularVelX = ix * decay;
                    _angularVelY = iy * decay;
                    _angularVelZ = iz * decay;
                }
                else
                {
                    _angularVelX = 0f;
                    _angularVelY = 0f;
                    _angularVelZ = 0f;
                }
            }

            float t = 1f - Mathf.Exp(-smoothSpeed * Time.deltaTime);
            target.localRotation = Quaternion.Slerp(target.localRotation, _desiredRotation, t);
            target.localPosition = Vector3.Lerp(target.localPosition, _desiredPosition, t);
            float currentScale = Mathf.Lerp(target.localScale.x, _desiredScale, t);
            target.localScale = Vector3.one * currentScale;
            if (_logTracking && Time.unscaledTime >= _nextTrackingLog)
            {
                _nextTrackingLog = Time.unscaledTime + .5f;
                Debug.Log($"[Tracking] {TrackingStatus()}  scale={currentScale:F3}  packets={_receivedPackets}");
            }
        }

        public void ResetPose()
        {
            while (_incomingJson.TryDequeue(out _)) { }
            _precisionMode = false;
            _desiredRotation = Quaternion.identity;
            _desiredPosition = Vector3.zero;
            _desiredScale = 1f;
            _angularVelX = _angularVelY = _angularVelZ = 0f;
            _turntableActive = false;
            if (target != null)
            {
                target.SetLocalPositionAndRotation(Vector3.zero, Quaternion.identity);
                target.localScale = Vector3.one;
            }
        }

        private void ApplyMouseDragRotation(Vector2 delta, float sens)
        {
            if (!_allowRotX && !_allowRotY && !_allowRotZ)
                return;

            float pitch = _allowRotX ? delta.y * mouseRotateSpeed * sens : 0f;
            float yaw = _allowRotY ? delta.x * mouseRotateSpeed * sens : 0f;
            float roll = 0f;
            if (_allowRotZ)
            {
                if (!_allowRotY)
                    roll = delta.x * mouseRotateSpeed * sens;
                else if (!_allowRotX)
                    roll = delta.y * mouseRotateSpeed * sens;
            }

            _desiredRotation =
                Quaternion.AngleAxis(roll, Vector3.forward) *
                Quaternion.AngleAxis(-yaw, Vector3.up) *
                Quaternion.AngleAxis(pitch, Vector3.right) *
                _desiredRotation;
        }

        private void HandleMouseFallback()
        {
            float sens = _precisionMode ? mousePrecisionMultiplier : 1f;
#if ENABLE_INPUT_SYSTEM
            var mouse = Mouse.current;
            if (mouse != null)
            {
                if (mouse.leftButton.wasPressedThisFrame)
                    _axisClick = _axes.Click(mouse.position.ReadValue());
                if (mouse.leftButton.isPressed && !_axisClick)
                {
                    _turntableActive = false;
                    ApplyMouseDragRotation(mouse.delta.ReadValue(), sens);
                }

                float scroll = mouse.scroll.ReadValue().y;
                if (Mathf.Abs(scroll) > 0.001f)
                {
                    float scrollStep = Mathf.Abs(scroll) > 10f ? scroll / 120f : scroll;
                    _desiredScale = Mathf.Clamp(_desiredScale + scrollStep * mouseZoomSpeed * sens, minScale, maxScale);
                }
            }

            var kb = Keyboard.current;
            if (kb != null)
            {
                if (kb.escapeKey.wasPressedThisFrame) ExitViewer();
                if (kb.hKey.wasPressedThisFrame) _showDiagnostics = !_showDiagnostics;
                if (kb.rKey.wasPressedThisFrame)
                {
                    _desiredRotation = Quaternion.identity;
                    _desiredPosition = Vector3.zero;
                    _desiredScale = 1f;
                    _angularVelX = 0f;
                    _angularVelY = 0f;
                    _angularVelZ = 0f;
                    _precisionMode = false;
                    _turntableActive = false;
                }
                else if (kb.spaceKey.wasPressedThisFrame)
                {
                    _turntableActive = !_turntableActive;
                }
                else if (kb.pKey.wasPressedThisFrame)
                {
                    _precisionMode = !_precisionMode;
                }
                else if (kb.rightArrowKey.wasPressedThisFrame && watcher != null)
                {
                    watcher.LoadRelativeModel(1);
                }
                else if (kb.leftArrowKey.wasPressedThisFrame && watcher != null)
                {
                    watcher.LoadRelativeModel(-1);
                }
            }
#elif ENABLE_LEGACY_INPUT_MANAGER
            if (Input.GetMouseButtonDown(0))
            {
                _lastMousePos = Input.mousePosition;
                _axisClick = _axes.Click(_lastMousePos);
            }

            if (Input.GetMouseButton(0))
            {
                _turntableActive = false;
                Vector3 delta = Input.mousePosition - _lastMousePos;
                _lastMousePos = Input.mousePosition;
                if (!_axisClick)
                {
                    ApplyMouseDragRotation(new Vector2(delta.x, delta.y), sens);
                }
            }

            float scroll = Input.mouseScrollDelta.y;
            if (Mathf.Abs(scroll) > 0.001f)
            {
                _desiredScale = Mathf.Clamp(_desiredScale + scroll * mouseZoomSpeed * sens, minScale, maxScale);
            }

            if (Input.GetKeyDown(KeyCode.Escape)) ExitViewer();
            if (Input.GetKeyDown(KeyCode.H)) _showDiagnostics = !_showDiagnostics;
            if (Input.GetKeyDown(KeyCode.R))
            {
                _desiredRotation = Quaternion.identity;
                _desiredPosition = Vector3.zero;
                _desiredScale = 1f;
                _angularVelX = 0f;
                _angularVelY = 0f;
                _angularVelZ = 0f;
                _precisionMode = false;
                _turntableActive = false;
            }
            else if (Input.GetKeyDown(KeyCode.Space))
            {
                _turntableActive = !_turntableActive;
            }
            else if (Input.GetKeyDown(KeyCode.P))
            {
                _precisionMode = !_precisionMode;
            }
            else if (Input.GetKeyDown(KeyCode.RightArrow) && watcher != null)
            {
                watcher.LoadRelativeModel(1);
            }
            else if (Input.GetKeyDown(KeyCode.LeftArrow) && watcher != null)
            {
                watcher.LoadRelativeModel(-1);
            }
#endif
        }

        private static void ExitViewer()
        {
#if UNITY_EDITOR
            UnityEditor.EditorApplication.ExitPlaymode();
#else
            Application.Quit();
#endif
        }

        private string TrackingStatus()
        {
            if (Time.unscaledTime - _lastPacketTime > 1f)
            {
                if (!_trackingRequested) return null;
                if (!Listening || _receivedPackets > 0 || Time.unscaledTime - _trackingSince > 12f)
                    return "Tracking offline";
                return "Starting camera...";
            }
            if (_hands == 0) return "No hands detected";
            if (_hands >= 2) return $"2 hands   Zoom {Mathf.RoundToInt(_desiredScale * 100)}%";
            if (Time.unscaledTime < _actionUntil)
            {
                switch (_trackingAction)
                {
                    case "rotate": return "1 hand   Rotate";
                    case "pan": return "1 hand   Pan";
                    case "toggle_turntable": return _turntableActive ? "Spin on" : "Spin off";
                    case "toggle_precision": return _precisionMode ? "Precision on" : "Precision off";
                    case "reset": return "View reset";
                }
            }
            return _precisionMode ? "1 hand   Precision" : "1 hand detected";
        }

        private void OnGUI()
        {
#if ENABLE_INPUT_SYSTEM
            if (Keyboard.current != null && Keyboard.current.f12Key.wasPressedThisFrame) return;
#endif
            if (Event.current.type == EventType.Repaint) _axes.Draw(TrackingStatus());
            if (!_showDiagnostics) return;
            var style = new GUIStyle(GUI.skin.box)
            {
                fontSize = 14,
                alignment = TextAnchor.MiddleLeft
            };
            string modelPart = (watcher != null && !string.IsNullOrEmpty(watcher.CurrentModelPath))
                ? Path.GetFileName(watcher.CurrentModelPath)
                : "No model";
            string flags = string.Empty;
            if (_turntableActive)
            {
                float spinDeg = _precisionMode ? turntableSpeed * mousePrecisionMultiplier : turntableSpeed;
                flags += $" [SPIN {spinDeg:0} deg/s]";
            }
            if (_precisionMode) flags += " [SLOW]";

            string axesText = (_allowRotX ? "X" : "") + (_allowRotY ? "Y" : "") + (_allowRotZ ? "Z" : "");
            if (string.IsNullOrEmpty(axesText))
                axesText = "NONE";

            string gesturePart = $"Gesture: {_activeGesture.ToUpper()}{flags} | Axes: {axesText}";
            string udpPart = !_udpBound
                ? "UDP BIND FAILED"
                : (_receivedPackets == 0 ? $"UDP :{udpPort} (waiting...)" : $"UDP :{udpPort} ({_receivedPackets} pkts)");
            GUI.Box(new Rect(14, Screen.height - 66, 560, 52), $"{modelPart} | {gesturePart}\n{udpPart}", style);
        }

        private void StartUdpListener()
        {
            try
            {
                _udpClient = new UdpClient();
                try
                {
                    _udpClient.Client.Bind(new IPEndPoint(IPAddress.Loopback, udpPort));
                }
                catch (SocketException ex) when (ex.SocketErrorCode == SocketError.AddressAlreadyInUse ||
                                                 ex.SocketErrorCode == SocketError.AccessDenied)
                {
                    // Another app may own 5055. Report the chosen port with the GLB confirmation.
                    _udpClient.Client.Bind(new IPEndPoint(IPAddress.Loopback, 0));
                }
                udpPort = ((IPEndPoint)_udpClient.Client.LocalEndPoint).Port;
                _udpClient.Client.ReceiveTimeout = 500;
                _udpBound = true;
                _running = true;
                _listenThread = new Thread(ListenLoop) { IsBackground = true };
                _listenThread.Start();
                Debug.Log($"[GestureModelController] Listening for gestures on UDP :{udpPort}");
            }
            catch (Exception ex)
            {
                _udpBound = false;
                Debug.LogWarning($"[GestureModelController] Failed to bind UDP :{udpPort}: {ex.Message}");
            }
        }

        private void ListenLoop()
        {
            var remote = new IPEndPoint(IPAddress.Loopback, 0);
            while (_running)
            {
                try
                {
                    byte[] data = _udpClient.Receive(ref remote);
                    if (data.Length > 2048) continue;
                    _lastPeer = remote;
                    byte[] ack = _axes.Reply;
                    _udpClient.Send(ack, ack.Length, remote);
                    while (_incomingJson.Count >= 30) _incomingJson.TryDequeue(out _);
                    string json = Encoding.UTF8.GetString(data);
                    if (!string.IsNullOrEmpty(json))
                    {
                        _incomingJson.Enqueue(json);
                    }
                }
                catch (SocketException)
                {
                    // Receive timeout or socket closed on shutdown
                }
                catch (ObjectDisposedException)
                {
                    break;
                }
                catch
                {
                    // Keep listener loop alive without calling Unity APIs from background thread
                }
            }
        }

        private void OnDestroy()
        {
            _running = false;
            var peer = _lastPeer;
            if (peer != null)
            {
                var goodbye = Encoding.ASCII.GetBytes("SpatialViewer:closed");
                try { _udpClient.Send(goodbye, goodbye.Length, peer); }
                catch (SocketException) { } // The bridge also has a heartbeat timeout.
            }
            try
            {
                _udpClient?.Close();
                _udpClient?.Dispose();
            }
            catch
            {
                // Ignore shutdown close exceptions
            }
            _listenThread?.Join(600);
            _udpClient = null;
        }
    }
}
