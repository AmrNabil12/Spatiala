using System;
using System.Collections.Concurrent;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using GLTFast;
using UnityEngine;

namespace SpatialViewer
{
    [Serializable]
    internal class ViewerRequest
    {
        public string glb;
        public string project;
        public string request_id;
        public double loaded_at;
        public string error;
        public bool gestures;
        public int udp_port;
        public bool standalone;

        // The standalone player lives under <project>/Build, one level deeper than Assets.
        internal static string Project => Application.isEditor
            ? Directory.GetParent(Application.dataPath).FullName
            : Path.GetFullPath(Path.Combine(Application.dataPath, "..", ".."));
        internal static string ExportDirectory()
        {
            string config = Path.Combine(Project, "UserSettings", "SpatialViewerExport.txt");
            return File.Exists(config) ? File.ReadAllText(config).Trim()
                : Path.GetFullPath(Path.Combine(Project, "..", "unity_export"));
        }

        internal static ViewerRequest Pending()
        {
            try
            {
                var directory = ExportDirectory();
                string path = Path.Combine(directory, ".open_request");
                if (!File.Exists(path)) return null;
                var request = JsonUtility.FromJson<ViewerRequest>(File.ReadAllText(path));
                bool runningAsPlayer = !Application.isEditor;
                if (request == null || request.standalone != runningAsPlayer ||
                    string.IsNullOrWhiteSpace(request.request_id) ||
                    !string.Equals(request.project, Project, StringComparison.OrdinalIgnoreCase) ||
                    !string.Equals(Path.GetDirectoryName(request.glb), directory, StringComparison.OrdinalIgnoreCase) ||
                    !request.glb.EndsWith(".glb", StringComparison.OrdinalIgnoreCase))
                    return null;
                return request;
            }
            catch (IOException) { return null; } // Replaced while polling. Retry next tick.
            catch (ArgumentException) { return null; }
        }
    }

    /// <summary>
    /// Watches a shared export folder for new .glb files and loads the latest model at runtime via glTFast.
    /// </summary>
    public class GlbFolderWatcher : MonoBehaviour
    {
        [Header("Folders")]
        [Tooltip("Primary folder watched for new .glb files.")]
        public string watchFolder;

        [Tooltip("Fallback folder checked on Start if watchFolder has no .glb files.")]
        public string fallbackOutputFolder;

        [Header("Display")]
        [Tooltip("Target longest dimension (in Unity units) after normalizing scale.")]
        public float targetSize = 1.6f;

        [Tooltip("Turn +Z-facing glTF models toward the viewer. Disable for assets facing -Z.")]
        public bool facesPositiveZ = true;

        [Tooltip("Root transform that GestureModelController rotates and scales.")]
        public Transform modelRoot;

        public string CurrentModelPath { get; private set; }

        private FileStream _playerLock;
        private GalacticStage _stage;
        private FileSystemWatcher _watcher;
        private readonly ConcurrentQueue<string> _pendingFiles = new ConcurrentQueue<string>();
        private bool _isLoading;
        private float _nextPoll;
        private GltfImport _currentImport;
        private DateTime _loadedVersion;
        private string _processedRequest;

        private void Awake()
        {
#if UNITY_STANDALONE_WIN && !UNITY_EDITOR
            _playerLock = File.Open(Path.Combine(ViewerRequest.Project, "Build", "SpatialViewer.lock"),
                                    FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
            Screen.SetResolution(Display.main.systemWidth, Display.main.systemHeight, FullScreenMode.FullScreenWindow);
#endif
            _stage = gameObject.AddComponent<GalacticStage>();
            if (modelRoot == null)
            {
                var rootGo = new GameObject("ModelRoot");
                rootGo.transform.SetParent(transform, false);
                modelRoot = rootGo.transform;
            }
        }

        private void Start()
        {
            var request = ViewerRequest.Pending();
            if (request != null || string.IsNullOrWhiteSpace(watchFolder))
                watchFolder = ViewerRequest.ExportDirectory();
            if (string.IsNullOrWhiteSpace(fallbackOutputFolder))
                fallbackOutputFolder = Path.GetFullPath(Path.Combine(watchFolder, "..", "output"));
            EnsureFolderAndWatcher();
            if (request == null) LoadNewestAvailable();
        }

        private void Update()
        {
            if (_isLoading || Time.unscaledTime < _nextPoll) return;
            _nextPoll = Time.unscaledTime + .2f;
            var request = ViewerRequest.Pending();
            string latest = null;
            while (_pendingFiles.TryDequeue(out var path)) latest = path;

            // Prefer the explicitly requested file over filesystem event order,
            // including when the editor is already playing or an event was lost.
            if (request != null && request.request_id != _processedRequest)
            {
                _processedRequest = request.request_id;
                var folder = Path.GetDirectoryName(request.glb);
                if (watchFolder != folder)
                {
                    _watcher?.Dispose();
                    watchFolder = folder;
                    EnsureFolderAndWatcher();
                }
                if (AlreadyLoaded(request.glb)) WriteLoadedMarker(request);
                else _ = LoadGlbWithRetryAsync(request);
            }
            else if (latest != null && !AlreadyLoaded(latest))
                _ = LoadGlbWithRetryAsync(new ViewerRequest { glb = latest });
        }

        private bool AlreadyLoaded(string path) =>
            CurrentModelPath == path && File.GetLastWriteTimeUtc(path) == _loadedVersion;

        public void LoadNewestAvailable()
        {
            _loadedVersion = default;
            string newest = FindNewestGlb(watchFolder);
            if (string.IsNullOrEmpty(newest))
                newest = FindNewestGlb(fallbackOutputFolder);

            if (!string.IsNullOrEmpty(newest))
            {
                _pendingFiles.Enqueue(newest);
            }
            else
            {
                Debug.Log($"[GlbFolderWatcher] No .glb files found in '{watchFolder}' or '{fallbackOutputFolder}'.");
            }
        }

        public void LoadRelativeModel(int step)
        {
            string folder = !string.IsNullOrWhiteSpace(watchFolder) && Directory.Exists(watchFolder)
                ? watchFolder
                : fallbackOutputFolder;
            if (string.IsNullOrWhiteSpace(folder) || !Directory.Exists(folder))
                return;

            var files = Directory.EnumerateFiles(folder, "*.glb", SearchOption.AllDirectories)
                .Select(p => new FileInfo(p))
                .OrderByDescending(f => f.LastWriteTimeUtc)
                .Select(f => f.FullName)
                .ToList();

            if (files.Count == 0 && !string.IsNullOrWhiteSpace(fallbackOutputFolder) && Directory.Exists(fallbackOutputFolder))
            {
                files = Directory.EnumerateFiles(fallbackOutputFolder, "*.glb", SearchOption.AllDirectories)
                    .Select(p => new FileInfo(p))
                    .OrderByDescending(f => f.LastWriteTimeUtc)
                    .Select(f => f.FullName)
                    .ToList();
            }

            if (files.Count == 0)
            {
                Debug.Log($"[GlbFolderWatcher] No .glb files available for relative switch.");
                return;
            }

            int currentIndex = 0;
            if (!string.IsNullOrEmpty(CurrentModelPath))
            {
                string currentFull = Path.GetFullPath(CurrentModelPath);
                int idx = files.FindIndex(f => string.Equals(Path.GetFullPath(f), currentFull, StringComparison.OrdinalIgnoreCase));
                if (idx >= 0)
                    currentIndex = idx;
            }

            int nextIndex = ((currentIndex + step) % files.Count + files.Count) % files.Count;
            _pendingFiles.Enqueue(files[nextIndex]);
            Debug.Log($"[GlbFolderWatcher] Switching model ({step:+#;-#;0}) -> {Path.GetFileName(files[nextIndex])}");
        }

        private void EnsureFolderAndWatcher()
        {
            if (string.IsNullOrWhiteSpace(watchFolder))
                return;

            Directory.CreateDirectory(watchFolder);
            _watcher = new FileSystemWatcher(watchFolder, "*.glb")
            {
                IncludeSubdirectories = true,
                NotifyFilter = NotifyFilters.FileName | NotifyFilters.LastWrite | NotifyFilters.Size
            };
            _watcher.Created += OnGlbChanged;
            _watcher.Changed += OnGlbChanged;
            _watcher.Renamed += (_, args) => OnGlbPath(args.FullPath);
            _watcher.EnableRaisingEvents = true;
        }

        private void OnGlbChanged(object sender, FileSystemEventArgs e)
        {
            OnGlbPath(e.FullPath);
        }

        private void OnGlbPath(string fullPath)
        {
            if (!string.IsNullOrEmpty(fullPath) && fullPath.EndsWith(".glb", StringComparison.OrdinalIgnoreCase))
            {
                _pendingFiles.Enqueue(fullPath);
            }
        }

        private static string FindNewestGlb(string folder)
        {
            if (string.IsNullOrWhiteSpace(folder) || !Directory.Exists(folder))
                return null;

            return Directory.EnumerateFiles(folder, "*.glb", SearchOption.AllDirectories)
                .Select(p => new FileInfo(p))
                .OrderByDescending(f => f.LastWriteTimeUtc)
                .FirstOrDefault()
                ?.FullName;
        }

        private async Task LoadGlbWithRetryAsync(ViewerRequest request)
        {
            _isLoading = true;
            string filePath = request.glb;
            GameObject holder = null;
            GltfImport gltf = null;
            try
            {
                for (int i = 0; i < 10 && !IsFileReady(filePath); i++) await Task.Delay(150);
                if (!this) return;
                if (!IsFileReady(filePath)) throw new IOException($"File unavailable: {filePath}");
                DateTime version = File.GetLastWriteTimeUtc(filePath);
                gltf = new GltfImport();
                if (!await gltf.Load(new Uri(filePath).AbsoluteUri))
                    throw new InvalidDataException($"glTFast could not import {filePath}");
                if (!this) return;

                holder = new GameObject(Path.GetFileNameWithoutExtension(filePath));
                holder.transform.SetParent(modelRoot, false);
                holder.SetActive(false);
                if (!await gltf.InstantiateMainSceneAsync(holder.transform) || !this ||
                    holder.GetComponentInChildren<Renderer>(true) == null)
                {
                    throw new InvalidDataException($"No displayable model in {filePath}");
                }

                // Keep the last good model on screen until the replacement is ready.
                for (int i = modelRoot.childCount - 1; i >= 0; i--)
                {
                    var old = modelRoot.GetChild(i).gameObject;
                    if (old != holder) Destroy(old);
                }
                _currentImport?.Dispose();
                _currentImport = gltf;
                gltf = null;
                holder.SetActive(true);
                _stage.Present(holder.transform, targetSize, facesPositiveZ);
                holder = null;
                if (TryGetComponent<GestureModelController>(out var controls)) controls.ResetPose();
                CurrentModelPath = filePath;
                _loadedVersion = version;
                await Awaitable.NextFrameAsync();
                if (!this) return;
                WriteLoadedMarker(request);
                Debug.Log($"[GlbFolderWatcher] Loaded: {filePath}");
            }
            catch (Exception ex)
            {
                Debug.LogException(ex);
                if (this && request.request_id != null)
                {
                    request.error = ex.Message;
                    WriteLoadedMarker(request);
                }
            }
            finally
            {
                if (holder) Destroy(holder);
                gltf?.Dispose();
                _isLoading = false;
            }
        }

        private void WriteLoadedMarker(ViewerRequest request)
        {
            try
            {
                var pending = ViewerRequest.Pending();
                if (pending != null && request.request_id != pending.request_id) return;
                request.loaded_at = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0;
                if (TryGetComponent<GestureModelController>(out var receiver))
                {
                    if (receiver.Listening) request.udp_port = receiver.udpPort;
                    if (request.request_id != null) receiver.ExpectTracking(request.gestures);
                }
                if (request.gestures && string.IsNullOrEmpty(request.error) && request.udp_port == 0)
                    request.error = "Could not start the local gesture receiver.";
                string marker = Path.Combine(watchFolder, string.IsNullOrEmpty(request.error) ? ".model_loaded" : ".model_failed");
                string temp = marker + ".tmp";
                File.WriteAllText(temp, JsonUtility.ToJson(request));
                if (File.Exists(marker)) File.Replace(temp, marker, null);
                else File.Move(temp, marker);
                if (pending != null && ViewerRequest.Pending()?.request_id == request.request_id)
                    File.Delete(Path.Combine(watchFolder, ".open_request"));
            }
            catch (IOException ex)
            {
                _processedRequest = null;
                Debug.LogWarning($"[GlbFolderWatcher] Retrying load confirmation: {ex.Message}");
            }
        }

        private static bool IsFileReady(string path)
        {
            try
            {
                using var stream = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.Read);
                return stream.Length > 0;
            }
            catch
            {
                return false;
            }
        }

        private void OnDestroy()
        {
            _playerLock?.Dispose();
            _currentImport?.Dispose();
            if (_watcher != null)
            {
                _watcher.EnableRaisingEvents = false;
                _watcher.Dispose();
                _watcher = null;
            }
        }
    }
}
