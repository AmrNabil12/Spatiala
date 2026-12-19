using System;
using System.Text;
using UnityEngine;

namespace SpatialViewer
{
    // One layout for rendering, mouse input and the mirrored webcam pointer.
    internal sealed class RotationAxes
    {
        static readonly Color[] Colors = {
            new Color(.28f, .89f, 1f), new Color(.39f, 1f, .78f), new Color(.78f, .68f, 1f)
        };
        static readonly string[] Labels = { "X", "Y", "Z" };
        readonly Rect[] buttons = new Rect[3];
        GUIStyle label, statusLabel;
        float scale;
        int width, height;
        int revision;
        int mask = 7;
        int lastVersion = -1;
        float pointerUntil;
        Vector2 pointer;
        string hover;
        float progress;
        public volatile byte[] Reply = Encoding.ASCII.GetBytes("SpatialViewer");
        public bool X => (mask & 1) != 0;
        public bool Y => (mask & 2) != 0;
        public bool Z => (mask & 4) != 0;

        public void Layout()
        {
            if (width == Screen.width && height == Screen.height) return;
            width = Mathf.Max(Screen.width, 1);
            height = Mathf.Max(Screen.height, 1);
            scale = Mathf.Clamp(Mathf.Min(width / 1500f, height / 900f), .72f, 3f);
            for (int i = 0; i < 3; ++i)
                buttons[i] = new Rect((32 + 82 * i) * scale, 30 * scale, 74 * scale, 54 * scale);
            Publish();
        }

        void Publish(bool changedByViewer = true)
        {
            if (changedByViewer) revision++;
            var b = buttons[0];
            float step = (buttons[1].x - b.x) / width;
            Reply = Encoding.ASCII.GetBytes(FormattableString.Invariant(
                $"SpatialViewer|{revision}|{mask}|{b.x / width}|{b.y / height}|{b.width / width}|{b.height / height}|{step}"));
        }

        public bool Click(Vector2 position)
        {
            position.y = height - position.y;
            for (int i = 0; i < 3; ++i)
            {
                if (!buttons[i].Contains(position)) continue;
                mask ^= 1 << i;
                Publish();
                return true;
            }
            return false;
        }

        public void Receive(GesturePacket packet)
        {
            // Ignore frames in flight from before a click or a resolution change.
            if (packet.viewerRevision != revision) return;
            pointerUntil = packet.pointing ? Time.unscaledTime + .18f : 0;
            pointer = new Vector2(packet.pointX * width, packet.pointY * height);
            hover = packet.hoverAxis;
            progress = Mathf.Clamp01(packet.hoverProgress);
            if (lastVersion == packet.axesVersion) return;
            lastVersion = packet.axesVersion;
            int next = (packet.axisX ? 1 : 0) | (packet.axisY ? 2 : 0) | (packet.axisZ ? 4 : 0);
            if (mask == next) return;
            mask = next;
            Publish(false);
        }

        static void Paint(Rect rect, Color color, float radius, float stroke = 0)
        {
            GUI.DrawTexture(rect, Texture2D.whiteTexture, ScaleMode.StretchToFill, true, 0, color, stroke, radius);
        }

        public void Draw(string trackingStatus)
        {
            if (Event.current.type != EventType.Repaint) return;
            label ??= new GUIStyle(GUI.skin.label) {
                alignment = TextAnchor.MiddleCenter, fontStyle = FontStyle.Bold, padding = new RectOffset()
            };
            label.fontSize = Mathf.RoundToInt(22 * scale);
            bool pointing = Time.unscaledTime < pointerUntil;
            for (int i = 0; i < 3; ++i)
            {
                Rect b = buttons[i];
                bool on = (mask & (1 << i)) != 0;
                bool focus = pointing ? hover == Labels[i] : b.Contains(Event.current.mousePosition);
                Color tint = on ? Colors[i] : new Color(.58f, .65f, .75f);
                float radius = 14 * scale;
                Paint(b, new Color(.015f, .037f, .092f, .87f), radius);
                Paint(b, new Color(tint.r, tint.g, tint.b, focus ? .28f : on ? .11f : .015f), radius);
                Paint(b, new Color(tint.r, tint.g, tint.b, focus ? 1f : on ? .67f : .28f), radius, 1.35f * scale);
                label.normal.textColor = tint;
                GUI.Label(new Rect(b.x, b.y - 2 * scale, b.width, b.height), Labels[i], label);
                if (on)
                    Paint(new Rect(b.center.x - 9 * scale, b.yMax - 10 * scale, 18 * scale, 2 * scale), tint, scale);
                if (focus && pointing && progress > 0)
                    Paint(new Rect(b.x, b.yMax + 5 * scale, b.width * progress, 3 * scale), Color.white, scale);
            }
            if (!string.IsNullOrEmpty(trackingStatus))
            {
                statusLabel ??= new GUIStyle(label) { fontStyle = FontStyle.Normal };
                statusLabel.fontSize = Mathf.RoundToInt(15 * scale);
                statusLabel.normal.textColor = new Color(.78f, .93f, 1f);
                var status = new Rect(buttons[0].x, buttons[0].yMax + 12 * scale,
                                      buttons[2].xMax - buttons[0].x, 30 * scale);
                Paint(status, new Color(.015f, .037f, .092f, .76f), 12 * scale);
                GUI.Label(status, trackingStatus, statusLabel);
            }
            if (!pointing) return;
            float r = 11 * scale;
            Paint(new Rect(pointer.x - r, pointer.y - r, 2*r, 2*r), Color.white, r, 2 * scale);
            Paint(new Rect(pointer.x - 3*scale, pointer.y - 3*scale, 6*scale, 6*scale), Colors[0], 3 * scale);
        }
    }
}
