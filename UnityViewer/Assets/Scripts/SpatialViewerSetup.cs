#if UNITY_EDITOR
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace SpatialViewer.Editor
{
    public static class SpatialViewerSetup
    {
        [MenuItem("SpatialViewer/Create Viewer Scene")]
        public static void CreateViewerScene()
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);

            var cam = Camera.main;
            if (cam != null)
            {
                cam.transform.position = new Vector3(0f, 0.15f, -2.6f);
                cam.transform.LookAt(Vector3.zero);
                cam.clearFlags = CameraClearFlags.SolidColor;
                cam.backgroundColor = new Color(0.06f, 0.06f, 0.08f, 1f);
            }

            var viewerGo = new GameObject("SpatialViewer");
            var watcher = viewerGo.AddComponent<GlbFolderWatcher>();
            var controller = viewerGo.AddComponent<GestureModelController>();
            controller.watcher = watcher;

            string scenePath = "Assets/Scenes/SpatialViewer.unity";
            EditorSceneManager.SaveScene(scene, scenePath);
            AssetDatabase.Refresh();
            Debug.Log($"[SpatialViewer] Created viewer scene at {scenePath}. Press Play to view!");
        }
    }
}
#endif
