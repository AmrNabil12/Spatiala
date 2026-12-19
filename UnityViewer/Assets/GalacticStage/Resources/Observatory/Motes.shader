Shader "Observatory/Motes"
{
    SubShader
    {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" }
        Blend One One
        ZWrite Off Cull Off
        Pass
        {
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            struct Varyings { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; half4 color : COLOR; };
            Varyings vert(float3 p : POSITION, float2 uv : TEXCOORD0, half4 color : COLOR)
            {
                Varyings o;
                o.pos = TransformObjectToHClip(p);
                o.uv = uv*2-1;
                o.color = color;
                return o;
            }
            half4 frag(Varyings i) : SV_Target
            {
                float r2 = dot(i.uv,i.uv);
                return half4(i.color.rgb * i.color.a * (exp2(-22*r2)+.13*exp2(-5*r2)),0);
            }
            ENDHLSL
        }
    }
}
