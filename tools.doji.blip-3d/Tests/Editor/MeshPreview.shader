// The vertex colors of a mesh, with depth and back faces culled, for MeshPreview. A back face that shows in the
// preview is a triangle with the wrong winding.
Shader "Hidden/Doji/Blip3D/MeshPreview" {
    SubShader {
        Tags { "RenderType" = "Opaque" "Queue" = "Geometry" }
        Cull Back
        ZWrite On
        ZTest LEqual
        Pass {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            struct appdata {
                float4 vertex : POSITION;
                float4 color : COLOR;
            };

            struct v2f {
                float4 position : SV_POSITION;
                float4 color : COLOR;
            };

            v2f vert(appdata v) {
                v2f o;
                o.position = UnityObjectToClipPos(v.vertex);
                o.color = v.color;
                return o;
            }

            float4 frag(v2f i) : SV_Target {
                return float4(i.color.rgb, 1);
            }
            ENDCG
        }
    }
}
