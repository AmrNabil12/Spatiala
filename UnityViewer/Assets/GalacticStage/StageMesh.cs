using System.Collections.Generic;
using UnityEngine;

namespace SpatialViewer
{
    // Each strip joins two points on a radial cross section. Separate vertices preserve bevel edges.
    internal sealed class StageMesh
    {
        enum Finish { Metal, Glass, Energy, Brass, Trace, Beacon }

        readonly List<Vector3> points = new();
        readonly List<Vector3> normals = new();
        readonly List<Vector3> polar = new();
        readonly List<int> triangles = new();

        void Strip(float r0, float y0, float r1, float y1, Finish finish,
                   float start = 0, float sweep = 360)
        {
            int segments = Mathf.Max(2, Mathf.CeilToInt(sweep * .8f));
            for (int i = 0; i <= segments; i++)
            {
                float turns = (start + sweep * i / segments) / 360f;
                float angle = turns * Mathf.PI * 2;
                var radial = new Vector3(Mathf.Sin(angle), 0, Mathf.Cos(angle));
                var normal = ((y0-y1) * radial + (r1-r0) * Vector3.up).normalized;
                int k = points.Count;
                points.Add(radial * r0 + Vector3.up * y0);
                points.Add(radial * r1 + Vector3.up * y1);
                normals.Add(normal);
                normals.Add(normal);
                polar.Add(new Vector3(turns, r0, (int)finish));
                polar.Add(new Vector3(turns, r1, (int)finish));
                if (i == 0) continue;
                triangles.Add(k-2); triangles.Add(k); triangles.Add(k-1);
                triangles.Add(k-1); triangles.Add(k); triangles.Add(k+1);
            }
        }

        Mesh Build(string name)
        {
            var mesh = new Mesh { name = name };
            mesh.SetVertices(points);
            mesh.SetNormals(normals);
            mesh.SetUVs(0, polar);
            mesh.SetTriangles(triangles, 0);
            return mesh;
        }

        public static Mesh Dais()
        {
            var m = new StageMesh();
            m.Strip(0, 0, 1.01f, 0, Finish.Glass);
            m.Strip(1.01f, 0, 1.018f, 0, Finish.Brass);
            m.Strip(1.018f, 0, 1.064f, 0, Finish.Metal);
            m.Strip(1.064f, 0, 1.076f, 0, Finish.Energy);
            m.Strip(1.076f, 0, 1.106f, -.016f, Finish.Metal);
            m.Strip(1.106f, -.016f, 1.106f, -.042f, Finish.Metal);
            m.Strip(1.106f, -.042f, 1.084f, -.051f, Finish.Brass);
            m.Strip(1.084f, -.051f, 1.084f, -.08f, Finish.Trace);
            m.Strip(1.084f, -.08f, 1.11f, -.08f, Finish.Metal);
            m.Strip(1.11f, -.08f, 1.11f, -.126f, Finish.Metal);
            m.Strip(1.11f, -.126f, 1.054f, -.157f, Finish.Metal);
            m.Strip(1.054f, -.157f, .94f, -.157f, Finish.Brass);
            m.Strip(.94f, -.157f, .94f, -.17f, Finish.Energy);
            m.Strip(.94f, -.17f, .84f, -.204f, Finish.Metal);
            m.Strip(.84f, -.204f, 0, -.204f, Finish.Metal);
            m.Strip(1.165f, -.012f, 1.17f, -.012f, Finish.Trace);
            for (int i = 0; i < 12; i++)
            {
                float a = i*30;
                m.Strip(1.085f, -.056f, 1.085f, -.072f, Finish.Energy, a+2, 26);
                m.Strip(1.111f, -.092f, 1.111f, -.109f, Finish.Beacon, a-.9f, 1.8f);
                m.Strip(1.205f, .014f, 1.215f, .014f, Finish.Trace, a+3, 24);
                m.Strip(1.16f, -.012f, 1.218f, -.012f, Finish.Beacon, a-.22f, .44f);
            }
            return m.Build("Exhibition plinth");
        }

        public static Mesh Meridian()
        {
            var m = new StageMesh();
            for (int i = 0; i < 12; i++)
            {
                float a = i*30;
                m.Strip(6.94f, 0, 6.97f, 0, Finish.Trace, a, 29.8f);
                m.Strip(7.15f, -.16f, 7.15f, .12f, Finish.Metal, a, 29.6f);
                m.Strip(7.15f, -.16f, 7.2f, -.2f, Finish.Brass, a, 29.6f);
                m.Strip(7.2f, -.2f, 7.54f, -.2f, Finish.Metal, a, 29.6f);
                m.Strip(7.54f, -.2f, 7.59f, -.17f, Finish.Brass, a, 29.6f);
                m.Strip(7.32f, -.21f, 7.35f, -.21f, Finish.Energy, a+2, 16);
                m.Strip(7.32f, -.21f, 7.35f, -.21f, Finish.Beacon, a+26, 1.2f);
                m.Strip(7.86f, 0, 7.92f, 0, Finish.Brass, a, 29.8f);
                for (int j = 0; j < 15; j++)
                    m.Strip(7.62f, 0, j%5==0 ? 7.82f : 7.7f, 0, Finish.Trace, a+j*2, .16f);
            }
            return m.Build("Segmented meridian");
        }
    }
}
