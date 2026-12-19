#if UNITY_EDITOR
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace SpatialViewer.Editor
{
    [InitializeOnLoad]
    public static class SpatialViewerAutoPlay
    {
        private const string ViewerScenePath = "Assets/Scenes/SpatialViewer.unity";
        private static double nextPoll;

        static SpatialViewerAutoPlay()
        {
            EditorApplication.update += Poll;
            OpenAndPlay();
        }

        // -executeMethod can run before the startup assembly reload. Leave
        // the request intact until the play-mode watcher can consume it.
        public static void OpenAndPlay() => nextPoll = EditorApplication.timeSinceStartup + 4;

        private static void Poll()
        {
            if (EditorApplication.timeSinceStartup < nextPoll ||
                EditorApplication.isPlayingOrWillChangePlaymode ||
                EditorApplication.isCompiling || EditorApplication.isUpdating)
                return;
            nextPoll = EditorApplication.timeSinceStartup + .5;
            if (ViewerRequest.Pending() == null) return;

            if (SceneManager.GetActiveScene().path != ViewerScenePath)
            {
                for (int i = 0; i < SceneManager.sceneCount; i++)
                {
                    if (!SceneManager.GetSceneAt(i).isDirty) continue;
                    Debug.LogWarning("Save your open scenes to allow SpatialViewer to start.");
                    nextPoll += 10;
                    return;
                }
                if (File.Exists(ViewerScenePath)) EditorSceneManager.OpenScene(ViewerScenePath);
                else SpatialViewerSetup.CreateViewerScene();
            }
            EditorApplication.EnterPlaymode();
        }
    }
}
#endif
