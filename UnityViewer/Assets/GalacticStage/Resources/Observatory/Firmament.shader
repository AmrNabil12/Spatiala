Shader "Observatory/Firmament"
{
    Properties { _Veil ("Nebula", 2D) = "black" {} }
    SubShader
    {
        Tags { "Queue"="Background" "RenderType"="Background" "PreviewType"="Skybox" }
        Cull Off ZWrite Off
        Pass
        {
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 3.5
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            TEXTURE2D(_Veil);
            SAMPLER(sampler_Veil);
            struct Varyings { float4 pos : SV_POSITION; float3 ray : TEXCOORD0; };
            Varyings vert(float3 p : POSITION)
            {
                Varyings o;
                o.pos = TransformObjectToHClip(p);
                o.ray = p;
                return o;
            }

            float3 hash(float2 id)
            {
                float3 p = frac(id.xyx * float3(.1031,.1030,.0973));
                p += dot(p, p.yxz + 33.33);
                return frac((p.xxy + p.yzz) * p.zyx);
            }

            float3 stars(float2 uv, float density, float size)
            {
                float2 grid = uv * density;
                float3 seed = hash(floor(grid));
                float2 d = abs(frac(grid) - .15 - seed.xy * .7);
                float radius = max(.001, size * density);
                float core = exp2(-dot(d,d) / (radius*radius));
                float flare = exp2(-(d.x+d.y + min(d.x,d.y)*12) / (radius*2));
                float luma = pow(seed.z, 18) * (.86 + .14*sin(_Time.y + seed.y*90));
                float sparkle = smoothstep(.98,1,seed.z)*saturate(size*22000-1.3);
                return lerp(float3(.39,.66,1),float3(1,.78,.6),seed.x) * (core + flare*.28*sparkle) * luma;
            }

            // Project the view onto the planet's tangent plane, then shade the visible hemisphere.
            float3 planet(float3 sky, float3 ray, float3 center, float radius, float3 tint)
            {
                center = normalize(center);
                float3 east = normalize(cross(float3(0,1,0),center));
                float3 north = cross(center,east);
                float2 p = float2(dot(ray,east),dot(ray,north)) / radius;
                float r = length(p);
                float aa = max(fwidth(r), .0001);
                if (dot(ray,center)<0 || r>1.7) return sky;
                float3 n = float3(p,sqrt(saturate(1-dot(p,p))));
                float light = dot(n,float3(-.77,.52,-.37));
                float sun = saturate(light * 1.6 + .16);
                float2 uv = .5 + (p / (1+n.z)) * .35;
                float cloud = SAMPLE_TEXTURE2D_LOD(_Veil,sampler_Veil,uv,1).g;
                float3 surface = float3(.004,.008,.023) + tint * sun * (.18+cloud*1.5);
                surface += tint * pow(1-n.z, 3) * (.09+1.7*sun);
                sky += tint * (.035+sun*.28) * exp2(-abs(r-1)*16);
                return lerp(surface,sky,smoothstep(1-aa,1+aa,r));
            }

            half4 frag(Varyings i) : SV_Target
            {
                float3 ray = normalize(i.ray);
                float2 angle = float2(atan2(ray.x,ray.z),asin(clamp(ray.y,-1,1)));
                float2 uv = angle * float2(3.0/TWO_PI, 1.04) + float2(.495,.66);
                float t = _Time.y;
                uv += float2(sin(t*.023)*.016,cos(t*.031)*.011);
                float edge = smoothstep(0,.09,min(frac(uv.x),1-frac(uv.x)));
                float band = smoothstep(0,.18,min(uv.y,1-uv.y));
                float3 dust = SAMPLE_TEXTURE2D(_Veil,sampler_Veil,uv).rgb * edge*band;
                float2 fogUV = float2(1-uv.x,uv.y) + float2(.012*sin(t*.05),.055);
                float fog = SAMPLE_TEXTURE2D_LOD(_Veil,sampler_Veil,fogUV,4).b * edge*band;
                float3 sky = float3(.0009,.0017,.008) + float3(.58,.56,.93)*dust/(1+1.3*dust);
                sky += float3(.009,.018,.085) * fog;
                float2 starUV = angle/TWO_PI;
                sky += stars(starUV, 790, .000050)*.61 + stars(starUV, 178, .00012)*1.8;
                sky = planet(sky,ray,float3(.344,.006,1),.064,float3(.55,.46,1));
                sky = planet(sky,ray,float3(.249,-.03,1),.015,float3(.85,.53,.34));
                sky = planet(sky,ray,float3(-.31,-.13,-1),.12,float3(.19,.65,1));
                sky = planet(sky,ray,float3(.92,-.24,.23),.06,float3(.97,.52,.24));

                // A soft pool of scattered light keeps dark subjects readable as the camera orbits.
                float2 screen = GetNormalizedScreenSpaceUV(i.pos) - .5;
                screen.x *= _ScaledScreenParams.x/_ScaledScreenParams.y;
                float falloff = dot(screen,screen);
                float beam = screen.x - screen.y*.35 + .37;
                float shafts = exp2(-60*beam*beam) * (.6+.4*sin(beam*72+t*.09));
                sky *= .34+.66*smoothstep(.035,.25,falloff);
                sky += float3(.013,.036,.082) * exp2(-falloff*10);
                sky += float3(.006,.013,.025) * shafts;
                return half4(sky,1);
            }
            ENDHLSL
        }
    }
}
