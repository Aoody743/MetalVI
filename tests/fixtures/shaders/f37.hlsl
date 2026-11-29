// F37 fixtures: a rectangle list drawn through the rectangle stage
// (victory_shader::emit::rect_list_gs), for the Metal backend tests and
// crates/victory-metal/src/bin/rectangle_probe.rs case 2. Our own test code,
// written from what those tests expect; nothing here comes from a title.
// Built by scripts/macos/build-fixtures.sh into F37_DXIL_DIR: vs_a.dxil,
// ps_a.dxil, and rect_gs_a.dxil made from those two.
//
// Nine vertices, no vertex buffers: three rectangles of 16 x 16 pixels on a
// 64 x 64 target, x in [4, 20), [24, 40), [44, 60) and y in [8, 24). Each
// comes as three corners; the corner between the other two is the first,
// the second and the third vertex in turn. uv runs 0..1 over a rectangle
// (linear); tag (flat) is 40, 80 and 120.

struct Corner
{
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint tag : TAG;
};

Corner vs_a(uint id : SV_VertexID)
{
    // Corners as (u, v): top left, top right, bottom left.
    static const float2 orders[9] = {
        float2(0, 0), float2(0, 1), float2(1, 0), // corner first: TL, BL, TR
        float2(0, 0), float2(0, 1), float2(1, 1), // corner second: TL, BL, BR
        float2(0, 1), float2(1, 0), float2(0, 0), // corner third: BL, TR, TL
    };
    uint rect = id / 3;
    float2 uv = orders[id];
    float2 pixel = float2(4 + 20 * rect, 8) + uv * 16;
    Corner o;
    o.pos = float4(pixel.x / 32 - 1, 1 - pixel.y / 32, 0, 1);
    o.uv = uv;
    o.tag = 40 * (rect + 1);
    return o;
}

// Red: the tag; green: v; blue: u.
float4 ps_a(Corner i) : SV_Target0
{
    return float4(i.tag / 255.0, i.uv.y, i.uv.x, 1);
}
