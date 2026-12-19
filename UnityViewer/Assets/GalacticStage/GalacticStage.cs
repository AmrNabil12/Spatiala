using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

namespace SpatialViewer
{
    // The stage lives outside ModelRoot so replacing a GLB never destroys the set.
    [DisallowMultipleComponent]
    public sealed class GalacticStage : MonoBehaviour
    {
        const float HomePitch = 9;
        const float FieldOfView = 36;
        readonly List<Object> owned = new();
        Camera view;
        Transform deck, meridian, rig;
        Light key;
        Transform subject;
        Vector3 extent = Vector3.one * .8f;
        float yaw, pitch = HomePitch, revealTime, distance;
        float stageRadius = 1;
        float homeElevation = HomePitch;
        Material previousSky;
        Texture previousReflection;
        DefaultReflectionMode previousMode;
        AmbientMode previousAmbient;
        Color previousSkyColor, previousEquator, previousGround;
        float previousReflectionStrength;

        T Own<T>(T resource) where T : Object
        {
            owned.Add(resource);
            return resource;
        }

        Transform Child(string label)
        {
            var child = new GameObject(label).transform;
            child.SetParent(transform, false);
            return child;
        }

        Material Surface(string resource)
        {
            return Own(new Material(Resources.Load<Shader>("Observatory/" + resource)));
        }

        Transform Geometry(Mesh mesh, float haze)
        {
            var node = Child(mesh.name);
            node.gameObject.AddComponent<MeshFilter>().sharedMesh = Own(mesh);
            var renderer = node.gameObject.AddComponent<MeshRenderer>();
            renderer.shadowCastingMode = ShadowCastingMode.Off;
            var material = Surface("Alloy");
            material.SetFloat("_DistanceFade", haze);
            renderer.sharedMaterial = material;
            return node;
        }

        void Start()
        {
            view = Camera.main;
            if (!view)
            {
                Debug.LogError("GalacticStage needs a camera tagged MainCamera.", this);
                enabled = false;
                return;
            }
            view.clearFlags = CameraClearFlags.Skybox;
            view.fieldOfView = FieldOfView;
            view.nearClipPlane = .035f;
            view.farClipPlane = 200;
            view.allowHDR = true;
            var data = view.GetUniversalAdditionalCameraData();
            data.renderPostProcessing = true;
            data.antialiasing = AntialiasingMode.SubpixelMorphologicalAntiAliasing;
            var volume = Child("Lens").gameObject.AddComponent<Volume>();
            volume.isGlobal = true;
            volume.sharedProfile = Own(ScriptableObject.CreateInstance<VolumeProfile>());
            var bloom = volume.sharedProfile.Add<Bloom>();
            bloom.intensity.Override(.52f);
            bloom.threshold.Override(.76f);
            bloom.scatter.Override(.74f);
            volume.sharedProfile.Add<Tonemapping>().mode.Override(TonemappingMode.Neutral);
            volume.sharedProfile.Add<Vignette>().intensity.Override(.21f);

            previousSky = RenderSettings.skybox;
            previousMode = RenderSettings.defaultReflectionMode;
            previousReflection = RenderSettings.customReflectionTexture;
            previousReflectionStrength = RenderSettings.reflectionIntensity;
            previousAmbient = RenderSettings.ambientMode;
            previousSkyColor = RenderSettings.ambientSkyColor;
            previousEquator = RenderSettings.ambientEquatorColor;
            previousGround = RenderSettings.ambientGroundColor;
            var sky = Surface("Firmament");
            sky.SetTexture("_Veil", Resources.Load<Texture2D>("Observatory/Veil"));
            RenderSettings.skybox = sky;
            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = new Color(.48f,.55f,.68f);
            RenderSettings.ambientEquatorColor = new Color(.34f,.39f,.49f);
            RenderSettings.ambientGroundColor = new Color(.25f,.29f,.38f);
            RenderSettings.defaultReflectionMode = DefaultReflectionMode.Custom;
            RenderSettings.customReflectionTexture = Own(StudioReflection());
            RenderSettings.reflectionIntensity = .72f;

            rig = Child("Portrait lights");
            key = RenderSettings.sun;
            if (!key)
            {
                foreach (var candidate in FindObjectsByType<Light>())
                    if (candidate.type == LightType.Directional) { key = candidate; break; }
            }
            if (!key) key = Child("Key").gameObject.AddComponent<Light>();
            key.type = LightType.Directional;
            key.color = new Color(1,.935f,.84f);
            key.intensity = 1.48f;
            key.shadows = LightShadows.Soft;
            key.shadowStrength = .68f;
            key.shadowNormalBias = .2f;
            RenderSettings.sun = key;
            SideLight("Glacier rim", new Vector3(1.25f,1.1f,2.3f), new Color(.39f,.74f,1), 2.3f);
            SideLight("Pearl fill", new Vector3(2,-.15f,-1.45f), new Color(.76f,.84f,1), .54f);
            deck = Geometry(StageMesh.Dais(),0);
            meridian = Geometry(StageMesh.Meridian(),1);
            Dust();
        }

        void SideLight(string label, Vector3 source, Color color, float intensity)
        {
            var lamp = Child(label).gameObject.AddComponent<Light>();
            lamp.transform.SetParent(rig,false);
            lamp.type = LightType.Directional;
            lamp.transform.localRotation = Quaternion.LookRotation(-source);
            lamp.color = color;
            lamp.intensity = intensity;
        }

        // A small HDR environment with broad softboxes gives even polished metal a readable shape.
        static Cubemap StudioReflection()
        {
            const int size = 32;
            var map = new Cubemap(size, TextureFormat.RGBAHalf, true);
            var faces = new[] { Vector3.right, Vector3.left, Vector3.up, Vector3.down, Vector3.forward, Vector3.back };
            var pixels = new Color[size*size];
            for (int f = 0; f < faces.Length; f++)
            {
                Vector3 forward = faces[f];
                Vector3 up = f == 2 ? Vector3.back : f == 3 ? Vector3.forward : Vector3.up;
                Vector3 right = Vector3.Cross(up, forward);
                for (int y = 0; y < size; y++)
                for (int x = 0; x < size; x++)
                {
                    Vector3 d = (forward + right*((x+.5f)*2/size-1) + up*(1-(y+.5f)*2/size)).normalized;
                    float strip = Mathf.Pow(Mathf.Abs(d.x),12);
                    var tint = Color.Lerp(new Color(.045f,.064f,.11f),new Color(.46f,.55f,.71f),d.y*.5f+.5f);
                    pixels[y*size+x] = tint + new Color(1.5f,1.95f,2.3f)*strip + Color.white*Mathf.Pow(Mathf.Max(0,d.y),8);
                }
                map.SetPixels(pixels,(CubemapFace)f);
            }
            map.Apply(true,true);
            return map;
        }

        void Dust()
        {
            var dust = Child("Drifting ice").gameObject.AddComponent<ParticleSystem>();
            dust.Stop(true, ParticleSystemStopBehavior.StopEmittingAndClear);
            var main = dust.main;
            main.startLifetime = 14;
            main.startSize = new ParticleSystem.MinMaxCurve(.009f,.037f);
            main.startSpeed = 0;
            main.prewarm = true;
            main.maxParticles = 260;
            main.startColor = new ParticleSystem.MinMaxGradient(new Color(.32f,.72f,1,.62f),new Color(1,.72f,.45f,.75f));
            var shape = dust.shape;
            shape.shapeType = ParticleSystemShapeType.Box;
            shape.scale = new Vector3(9,4,4);
            shape.position = new Vector3(0,-1.3f,2.8f);
            var motion = dust.velocityOverLifetime;
            motion.enabled = true;
            motion.y = .096f;
            motion.x = .025f;
            var emission = dust.emission;
            emission.rateOverTime = 17;
            var fade = dust.colorOverLifetime;
            fade.enabled = true;
            var gradient = new Gradient();
            gradient.SetKeys(new[] { new GradientColorKey(Color.white,0),new GradientColorKey(Color.white,1) },
                new[] { new GradientAlphaKey(0,0),new GradientAlphaKey(1,.23f),new GradientAlphaKey(0,1) });
            fade.color = gradient;
            dust.GetComponent<ParticleSystemRenderer>().sharedMaterial = Surface("Motes");
            dust.Play();
        }

        // Evaluate nested renderer bounds in the holder's space even when a previous model was
        // zoomed, panned or rotated. Scale the offset as well as the mesh.
        public void Present(Transform holder, float targetSize, bool facesPositiveZ = true)
        {
            var renderers = holder.GetComponentsInChildren<Renderer>();
            if (renderers.Length == 0) return;
            subject = holder.parent;
            var bounds = new Bounds();
            bool first = true;
            foreach (var renderer in renderers)
            {
                var local = renderer.localBounds;
                var matrix = holder.worldToLocalMatrix * renderer.localToWorldMatrix;
                for (int i=0; i<8; i++)
                {
                    var corner = new Vector3((i&1)==0 ? -1:1, (i&2)==0 ? -1:1, (i&4)==0 ? -1:1);
                    var point = matrix.MultiplyPoint3x4(local.center + Vector3.Scale(corner,local.extents));
                    if (first) bounds = new Bounds(point,Vector3.zero);
                    else bounds.Encapsulate(point);
                    first = false;
                }
            }
            float size = Mathf.Max(bounds.size.x, Mathf.Max(bounds.size.y,bounds.size.z));
            float scale = size > 1e-5f ? targetSize / size : 1;
            holder.localScale = Vector3.one * scale;
            // The viewer camera starts on -Z. glTF assets conventionally face +Z.
            holder.localRotation = facesPositiveZ ? Quaternion.Euler(0,180,0) : Quaternion.identity;
            holder.localPosition = holder.localRotation * (-bounds.center * scale);
            extent = bounds.extents * scale;
            stageRadius = Mathf.Max(.9f, new Vector2(extent.x,extent.z).magnitude * 1.05f);
            // Look down further on low, broad exhibits so their top surface is visible.
            float flatness = 1 - Mathf.Clamp01(extent.y / Mathf.Max(.001f,extent.z));
            homeElevation = HomePitch + 20 * flatness;
            ResetOrbit();
            revealTime = Time.time;
            distance = 0;
        }

        public void ResetOrbit()
        {
            pitch = homeElevation;
            yaw = 0;
        }

        void Orbit()
        {
#if ENABLE_INPUT_SYSTEM
            var mouse = Mouse.current;
            if (mouse != null && mouse.rightButton.isPressed)
            {
                Vector2 delta = mouse.delta.ReadValue();
                yaw += delta.x * .22f;
                pitch = Mathf.Clamp(pitch - delta.y * .18f, 4, 72);
            }
            if (Keyboard.current != null && Keyboard.current.f12Key.wasPressedThisFrame)
            {
                string file = $"SpatialViewer-{System.DateTime.Now:yyyyMMdd-HHmmss-fff}.png";
                string path = System.IO.Path.Combine(Application.persistentDataPath,file);
                ScreenCapture.CaptureScreenshot(path,2);
                Debug.Log($"[GalacticStage] Capturing {path}");
            }
            if (Keyboard.current != null && Keyboard.current.rKey.wasPressedThisFrame)
                ResetOrbit();
#endif
        }

        void LateUpdate()
        {
            Orbit();
            var rot = subject ? subject.rotation : Quaternion.identity;
            var center = subject ? subject.position : Vector3.zero;
            float scale = subject ? subject.lossyScale.x : 1;
            float bottom = Mathf.Abs((rot*Vector3.right).y)*extent.x +
                           Mathf.Abs((rot*Vector3.up).y)*extent.y +
                           Mathf.Abs((rot*Vector3.forward).y)*extent.z;
            deck.position = center - Vector3.up*(bottom+.065f)*scale;
            deck.localScale = Vector3.one*(stageRadius*scale);

            float intro = 1-Mathf.SmoothStep(0,1,(Time.time-revealTime)/1.65f);
            var orbit = Quaternion.Euler(pitch+intro*3,yaw-intro*9,0);
            var aim = Vector3.down * (bottom * .27f);
            float tan = Mathf.Tan(FieldOfView*Mathf.Deg2Rad*.5f);
            float horizontal = 1.36f * stageRadius / (tan * view.aspect);
            // Project the lowest front bevel, including its depth toward the camera.
            float elevation = pitch * Mathf.Deg2Rad;
            float height = bottom + .065f + .17f * stageRadius + aim.y;
            float radius = stageRadius * 1.11f;
            float y = height * Mathf.Cos(elevation) + radius * Mathf.Sin(elevation);
            float z = radius * Mathf.Cos(elevation) - height * Mathf.Sin(elevation);
            float needed = Mathf.Max(3.8f, Mathf.Max(horizontal, z + y / (.88f * tan)));
            // Fit the unzoomed object in camera space, including thin and off-axis models.
            Quaternion toCamera = Quaternion.Inverse(orbit);
            for (int i=0; i<8; i++)
            {
                Vector3 signs = new Vector3((i&1)==0 ? -1:1, (i&2)==0 ? -1:1, (i&4)==0 ? -1:1);
                Vector3 corner = toCamera * (rot * Vector3.Scale(signs,extent) - aim);
                float limit = Mathf.Max(Mathf.Abs(corner.x)/view.aspect, Mathf.Abs(corner.y));
                needed = Mathf.Max(needed,limit / (.93f*tan) - corner.z);
            }
            // Keep deliberate zoom available, but never allow the eye inside a large mesh.
            needed = Mathf.Max(needed,extent.magnitude*scale+.22f);
            distance = Mathf.Max(needed, Mathf.Lerp(distance,needed,1-Mathf.Exp(-5*Time.deltaTime)));
            float dolly = distance + intro*.68f;
            view.transform.SetPositionAndRotation(aim-orbit*Vector3.forward*dolly,orbit);
            rig.rotation = Quaternion.Euler(0,yaw,0);
            key.transform.rotation = rig.rotation * Quaternion.LookRotation(new Vector3(.56f,-.72f,1));
            meridian.SetPositionAndRotation(aim+orbit*Vector3.forward*(14-dolly),
                orbit*Quaternion.Euler(90,0,0)*Quaternion.Euler(0,Time.time*.34f,0));
        }

        void OnDestroy()
        {
            if (view)
            {
                RenderSettings.skybox = previousSky;
                RenderSettings.defaultReflectionMode = previousMode;
                RenderSettings.customReflectionTexture = previousReflection;
                RenderSettings.reflectionIntensity = previousReflectionStrength;
                RenderSettings.ambientMode = previousAmbient;
                RenderSettings.ambientSkyColor = previousSkyColor;
                RenderSettings.ambientEquatorColor = previousEquator;
                RenderSettings.ambientGroundColor = previousGround;
            }
            foreach (var resource in owned) Destroy(resource);
        }
    }
}
