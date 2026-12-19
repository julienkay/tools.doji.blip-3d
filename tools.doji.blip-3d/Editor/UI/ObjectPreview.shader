// Draws an object in the BLIP-3D window, without the render pipeline of the project. The lights follow the camera.
Shader "Hidden/Doji/Blip3D/ObjectPreview" {
    Properties {
        _ColorMap ("Base color", 2D) = "white" {}
        _SurfaceMap ("Roughness (G), metallic (B)", 2D) = "white" {}
    }

    CGINCLUDE
    #include "UnityCG.cginc"

    sampler2D _ColorMap, _SurfaceMap;
    float4 _UVTransform;
    float4 _Eye;
    float4 _Right, _Up, _Back;
    // x: 1 for an object without textures, y: 1 for the normals of the faces instead of those of the vertices.
    float4 _Mode;

    struct Input {
        float4 vertex : POSITION;
        float3 normal : NORMAL;
        float2 uv : TEXCOORD0;
    };

    struct Varyings {
        float4 position : SV_POSITION;
        float3 world : TEXCOORD0;
        float3 normal : TEXCOORD1;
        float2 uv : TEXCOORD2;
    };

    Varyings Vert(Input v) {
        Varyings o;
        float4 world = mul(unity_ObjectToWorld, float4(v.vertex.xyz, 1));
        o.position = mul(UNITY_MATRIX_VP, world);
        o.world = world.xyz;
        o.normal = mul((float3x3)unity_ObjectToWorld, v.normal);
        o.uv = v.uv * _UVTransform.xy + _UVTransform.zw;
        return o;
    }

    float3 ToLinear(float3 color) {
    #ifdef UNITY_COLORSPACE_GAMMA
        return GammaToLinearSpace(color);
    #else
        return color;
    #endif
    }

    float3 ToTarget(float3 color) {
    #ifdef UNITY_COLORSPACE_GAMMA
        return LinearToGammaSpace(color);
    #else
        return color;
    #endif
    }

    // A studio: a bright ceiling, a dark floor, and two soft boxes beside the camera.
    float3 Studio(float3 d, float roughness) {
        float3 light = lerp(float3(0.10, 0.10, 0.11), float3(0.62, 0.64, 0.68), smoothstep(-0.5, 1.0, d.y));
        float soft = lerp(0.06, 0.7, roughness);
        float left = dot(d, normalize(-0.8 * _Right.xyz + 0.5 * _Up.xyz + 0.5 * _Back.xyz));
        float right = dot(d, normalize(0.9 * _Right.xyz + 0.2 * _Up.xyz - 0.1 * _Back.xyz));
        light += lerp(2.6, 0.5, roughness) * smoothstep(0.86 - soft, 0.86 + soft, left);
        light += lerp(1.2, 0.25, roughness) * smoothstep(0.9 - soft, 0.9 + soft, right);
        return light;
    }

    float3 Light(float3 n, float3 v, float3 l, float3 color, float3 diffuse, float3 f0, float roughness) {
        float3 h = normalize(l + v);
        float nl = saturate(dot(n, l)), nv = saturate(dot(n, v)) + 1e-3, nh = saturate(dot(n, h)), vh = saturate(dot(v, h));
        float a = roughness * roughness, a2 = a * a;
        float d = nh * nh * (a2 - 1) + 1;
        float k = (roughness + 1) * (roughness + 1) / 8;
        float visibility = 0.25 / ((nl * (1 - k) + k) * (nv * (1 - k) + k));
        float3 fresnel = f0 + (1 - f0) * pow(1 - vh, 5);
        return color * nl * (diffuse + fresnel * a2 / (d * d) * visibility);
    }

    // Rolls bright colors off below 1 without a change of hue.
    float3 Compress(float3 color) {
        const float knee = 0.6;
        float peak = max(max(color.r, color.g), max(color.b, 1e-4));
        float rolled = peak < knee ? peak : knee + (1 - knee) * (1 - exp((knee - peak) / (1 - knee)));
        return color * rolled / peak;
    }

    float4 Frag(Varyings i) : SV_Target {
        float3 v = normalize(_Eye.xyz - i.world);
        float3 n = _Mode.y > 0.5 ? normalize(cross(ddx(i.world), ddy(i.world))) : normalize(i.normal);
        n = dot(n, v) < 0 ? -n : n;

        float4 color = float4(0.42, 0.43, 0.45, 1);
        float roughness = 0.65, metallic = 0;
        if (_Mode.x < 0.5) {
            color = tex2D(_ColorMap, i.uv);
            color.rgb = ToLinear(color.rgb);
            float4 surface = tex2D(_SurfaceMap, i.uv);
            roughness = clamp(surface.g, 0.08, 1);
            metallic = surface.b;
        }
        float3 diffuse = color.rgb * (1 - metallic), f0 = lerp(0.04, color.rgb, metallic);

        float3 key = normalize(-0.6 * _Right.xyz + 0.8 * _Up.xyz + 0.7 * _Back.xyz);
        float3 rim = normalize(0.8 * _Right.xyz + 0.4 * _Up.xyz - 0.7 * _Back.xyz);
        float3 result = Light(n, v, key, 1.0, diffuse, f0, roughness) + Light(n, v, rim, 0.5, diffuse, f0, roughness);

        float nv = saturate(dot(n, v));
        float3 fresnel = f0 + (max(1 - roughness, f0) - f0) * pow(1 - nv, 5);
        result += diffuse * lerp(0.22, 0.55, n.y * 0.5 + 0.5);
        result += fresnel * Studio(reflect(-v, n), roughness);
        return float4(ToTarget(Compress(result)), color.a);
    }

    float4 FragShadow(Varyings i) : SV_Target {
        float d = saturate(1 - length(i.uv * 2 - 1));
        return float4(0, 0, 0, 0.45 * d * d * (3 - 2 * d));
    }
    ENDCG

    SubShader {
        Pass {
            Name "Opaque"
            Cull Back
            CGPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            ENDCG
        }
        Pass {
            Name "BothSides"
            Cull Off
            CGPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            ENDCG
        }
        Pass {
            Name "Transparent"
            Cull Off
            ZWrite Off
            Blend SrcAlpha OneMinusSrcAlpha, One OneMinusSrcAlpha
            CGPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            ENDCG
        }
        Pass {
            Name "Shadow"
            Cull Back
            ZWrite Off
            Blend SrcAlpha OneMinusSrcAlpha, One OneMinusSrcAlpha
            CGPROGRAM
            #pragma vertex Vert
            #pragma fragment FragShadow
            ENDCG
        }
    }
}
