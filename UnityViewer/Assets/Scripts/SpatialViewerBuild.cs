#if UNITY_EDITOR
using System;
using System.IO;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEngine;

namespace SpatialViewer.Editor
{
    public static class SpatialViewerBuild
    {
        [MenuItem("SpatialViewer/Build Windows Player")]
        public static void BuildWindows()
        {
            var output = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "Build", "SpatialViewer.exe"));
            var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
            {
                scenes = new[] { "Assets/Scenes/SpatialViewer.unity" },
                locationPathName = output,
                target = BuildTarget.StandaloneWindows64,
                options = BuildOptions.None
            });
            if (report.summary.result != BuildResult.Succeeded)
                throw new InvalidOperationException($"SpatialViewer build failed with {report.summary.totalErrors} errors.");
            File.WriteAllText(Path.ChangeExtension(output, ".built"), Application.unityVersion);
        }
    }
}
#endif
