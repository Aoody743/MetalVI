// F85 fixtures: small shaders the Metal backend tests run through Metal
// Shader Converter (crates/victory-gpu/src/backend/*_tests.rs). Our own
// test code, written from what the tests expect; nothing here comes from a
// title. Built by scripts/macos/build-fixtures.sh into F85_DXIL_DIR.
//
// Root signature the compute tests give MSC:
//   0: 4 root constants  b0 space0
//   1: root UAV          u0 space1
// The pixel shader: 4 root constants b0 space0, static sampler s0 space0,
// the resource heap and the sampler heap (SM 6.6, read by index).

cbuffer Root : register(b0, space0)
{
    uint4 k;
};

RWByteAddressBuffer Out : register(u0, space1);

// cs_order.dxil: out[0] = out[0] * 3 + k.x, one thread. Dispatches only give
// the CPU's value when they run in order and none is lost.
[numthreads(1, 1, 1)]
void cs_order()
{
    Out.Store(0, Out.Load(0) * 3 + k.x);
}

// cs_slow.dxil: busy for a while (k.x scales it), then out[0] = k.x. For the
// GPU-time fuse test, which runs only with VICTORY_METAL_FUSE_MS=1.
[numthreads(64, 1, 1)]
void cs_slow(uint tid : SV_GroupIndex)
{
    uint x = tid;
    [loop]
    for (uint i = 0; i < k.x * 200000u; ++i)
    {
        x = x * 1664525u + 1013904223u;
    }
    // The compare on x keeps the loop from being optimised away.
    if (tid == 0)
    {
        Out.Store(0, x == 0x7FFFFFFFu ? 0u : k.x);
    }
}

SamplerState Point : register(s0, space0);

// cs_static.dxil: samples the heap texture k.x at the centre with the static
// sampler s0; writes the float4 to out.
[numthreads(1, 1, 1)]
void cs_static()
{
    Texture2D<float4> t = ResourceDescriptorHeap[k.x];
    Out.Store4(0, asuint(t.SampleLevel(Point, float2(0.5, 0.5), 0)));
}

// cs_heap_sampler.dxil: the same through the sampler heap's first sampler.
[numthreads(1, 1, 1)]
void cs_heap_sampler()
{
    Texture2D<float4> t = ResourceDescriptorHeap[k.x];
    SamplerState s = SamplerDescriptorHeap[0];
    Out.Store4(0, asuint(t.SampleLevel(s, float2(0.5, 0.5), 0)));
}

// vs_main.dxil: one triangle over the whole target, from the vertex number.
float4 vs_main(uint id : SV_VertexID) : SV_Position
{
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}

// ps_static.dxil: k.w == 0: the heap texture k.x as it is (an R8 view gives
// red and alpha 1). k.w == 1: Y, U, V from heap textures k.x, k.y, k.z,
// limited-range BT.601 to RGB, alpha 1. Static sampler s0.
float4 ps_static(float4 pos : SV_Position) : SV_Target0
{
    float2 uv = float2(0.5, 0.5);
    Texture2D<float4> a = ResourceDescriptorHeap[k.x];
    if (k.w == 0)
    {
        return a.Sample(Point, uv);
    }
    Texture2D<float4> b = ResourceDescriptorHeap[k.y];
    Texture2D<float4> c = ResourceDescriptorHeap[k.z];
    float y = 1.164 * (a.Sample(Point, uv).r - 16.0 / 255.0);
    float u = b.Sample(Point, uv).r - 0.5;
    float v = c.Sample(Point, uv).r - 0.5;
    return float4(saturate(float3(y + 1.596 * v, y - 0.813 * v - 0.391 * u, y + 2.018 * u)), 1);
}

struct GradientVertex
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

GradientVertex vs_gradient(float3 position : POSITION, float2 uv : TEXCOORD0)
{
    GradientVertex result;
    result.position = float4(position, 1.0);
    result.uv = uv;
    return result;
}

float4 ps_gradient(GradientVertex input) : SV_Target0
{
    Texture2D<float4> tex = ResourceDescriptorHeap[k.x];
    SamplerState heap_sampler = SamplerDescriptorHeap[k.y];
    return float4(tex.Sample(Point, input.uv).r,
                  tex.Sample(heap_sampler, input.uv).r, input.uv);
}
