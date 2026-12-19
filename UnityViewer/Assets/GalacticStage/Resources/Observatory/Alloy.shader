Shader "Observatory/Alloy"
{
    Properties { _DistanceFade ("Haze", Range(0,1)) = 0 }
    SubShader
    {
        Tags { "RenderType"="Opaque" "RenderPipeline"="UniversalPipeline" }
        Pass
        {
            Cull Off
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 3.5
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            float _DistanceFade;
            struct Varyings
            {
                float4 pos : SV_POSITION;
                float3 normal : TEXCOORD0;
                float3 world : TEXCOORD1;
                float3 polar : TEXCOORD2;
            };
            Varyings vert(float3 p : POSITION, float3 normal : NORMAL, float3 polar : TEXCOORD0)
            {
                Varyings o;
                o.world = TransformObjectToWorld(p);
                o.pos = TransformWorldToHClip(o.world);
                o.normal = TransformObjectToWorldNormal(normal);
                o.polar = polar;
                return o;
            }
            float stripe(float x, float width)
            {
                float aa = max(fwidth(x),.00001)*.55;
                return 1-smoothstep(width-aa,width+aa,abs(x));
            }
            float ticks(float turns, float count, float width)
            {
                return stripe(frac(turns*count+.5)-.5, width);
            }
            half4 frag(Varyings i) : SV_Target
            {
                float3 v = normalize(GetWorldSpaceViewDir(i.world));
                float3 n = normalize(i.normal);
                float3 reflection = reflect(-v,n);
                float edge = pow(1-abs(dot(n,v)),4);
                float band = pow(abs(reflection.x),10);
                float glint = pow(saturate(dot(reflection,normalize(float3(-.36,.55,.75)))),36);
                float a = i.polar.x, r = i.polar.y, surface = i.polar.z;
                float t = _Time.y;
                float3 ice = float3(.064,.62,1);
                float3 amber = float3(1,.52,.16);
                float pulse = .95 + .07*sin(t*1.6) + .085*cos(a*12.566-t*.63);
                float sheen = pow(abs(cos(a*12.566+.96)),14);
                float3 alloy = float3(.01,.017,.033) * (.5+.5*n.y);
                alloy += float3(.24,.38,.61) * (.22*band+.25*edge+glint+.34*sheen);
                float3 c = alloy;
                if (surface > 4.5) c = amber*2.6;
                else if (surface > 3.5) c = ice*pulse*.37;
                else if (surface > 2.5) c = float3(.12,.063,.032)+float3(1,.72,.34)*alloy.b*1.8;
                else if (surface > 1.5) c = ice*pulse*5.4;
                else if (surface > .5)
                {
                    // Brushed glass with a soft pool of occlusion under the exhibit.
                    float radial = saturate(r);
                    c = alloy * (.08+.45*radial) + float3(.006,.014,.029)*radial;
                    c += ice * (.12*exp2(-abs(r-.865)*33) + .084*exp2(-abs(r-1.02)*24))*pulse;
                    c += ice * (.31*stripe(r-.864,.003)+.09*stripe(r-.838,.0015));
                    c += ice * .14 * stripe(r-.63,.0015) * ticks(a+t*.001, 6,.39);
                    c += ice * .13 * stripe(r-.55,.001) * ticks(a-t*.003,48,.25);
                    c += ice * stripe(r-.93,.02) * ticks(a,180,.047)*.3;
                    c += amber * stripe(r-.93,.036) * ticks(a,12,.006);
                    c += ice * stripe(r-.775,.005) * ticks(a-t*.008,3,.066) * pulse;
                    c *= 1-.55*exp2(-r*r*5);
                }
                else
                {
                    c *= 1-.78*ticks(a,24,.012);
                    c += ice*.065*exp2(-abs(r-1.09)*40);
                }
                float highlight = pow(abs(sin(a*9.4248+1.3)),14);
                float3 distant = c*(.066+.29*highlight) + float3(.003,.007,.022);
                distant += float3(.07,.16,.28)*highlight*exp2(-abs(r-7.2)*24);
                c = lerp(c, distant,_DistanceFade);
                return half4(c,1);
            }
            ENDHLSL
        }
    }
}
