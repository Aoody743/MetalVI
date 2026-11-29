// F59 fixture: descriptor_coverage.dxil for
// crates/victory-gpu/src/backend/metal_texture/descriptor_coverage.rs. Our
// own test code, written from what that test expects; nothing here comes
// from a title. Built by scripts/macos/build-fixtures.sh (F59_DXIL).
//
// Root signature the test gives MSC: 8 root constants b0 space0
// (kind, heap slot, x, y, z, lod, -, -) and a root UAV u0 space1, where the
// first thread writes what it read as a float4. The view is the resource
// heap's entry `slot`; the sampler is the sampler heap's first.

cbuffer Root : register(b0, space0)
{
    uint kind;
    uint slot;
    uint x;
    uint y;
    uint z;
    uint lod;
};

RWByteAddressBuffer Out : register(u0, space1);

float3 face_direction(uint face)
{
    switch (face)
    {
    case 0: return float3(1, 0, 0);
    case 1: return float3(-1, 0, 0);
    case 2: return float3(0, 1, 0);
    case 3: return float3(0, -1, 0);
    case 4: return float3(0, 0, 1);
    default: return float3(0, 0, -1);
    }
}

// 2 x 2: kind 15 samples with implicit derivatives, which take a quad.
[numthreads(2, 2, 1)]
void main(uint tid : SV_GroupIndex)
{
    SamplerState s = SamplerDescriptorHeap[0];
    float2 corner = float2(0.01, 0.01);
    float4 r = 0;
    switch (kind)
    {
    case 0: { Texture1D<float4> t = ResourceDescriptorHeap[slot]; r = t.Load(int2(x, lod)); break; }
    case 1: { Texture1DArray<float4> t = ResourceDescriptorHeap[slot]; r = t.Load(int3(x, z, lod)); break; }
    case 2: { Texture2D<float4> t = ResourceDescriptorHeap[slot]; r = t.Load(int3(x, y, lod)); break; }
    case 3: { Texture2DArray<float4> t = ResourceDescriptorHeap[slot]; r = t.Load(int4(x, y, z, lod)); break; }
    case 4: { Texture3D<float4> t = ResourceDescriptorHeap[slot]; r = t.Load(int4(x, y, z, lod)); break; }
    case 5: { TextureCube<float4> t = ResourceDescriptorHeap[slot]; r = t.SampleLevel(s, face_direction(x), 0); break; }
    case 6: { TextureCubeArray<float4> t = ResourceDescriptorHeap[slot]; r = t.SampleLevel(s, float4(face_direction(x), z), 0); break; }
    case 7: { Texture2DMS<float4> t = ResourceDescriptorHeap[slot]; r = t.Load(int2(x, y), z); break; }
    case 8: { Texture2D<uint4> t = ResourceDescriptorHeap[slot]; r = float4(t.Load(int3(x, y, lod))); break; }
    case 9:
    {
        // y == 0: an explicit level (x); else explicit gradients of zero.
        Texture2D<float4> t = ResourceDescriptorHeap[slot];
        r = y == 0 ? t.SampleLevel(s, corner, x) : t.SampleGrad(s, corner, float2(0, 0), float2(0, 0));
        break;
    }
    case 10: { RWTexture1D<float4> t = ResourceDescriptorHeap[slot]; r = t[x]; break; }
    case 11: { RWTexture1DArray<float4> t = ResourceDescriptorHeap[slot]; r = t[int2(x, y)]; break; }
    case 12: { RWTexture2D<float4> t = ResourceDescriptorHeap[slot]; r = t[int2(x, y)]; break; }
    case 13: { RWTexture2DArray<float4> t = ResourceDescriptorHeap[slot]; r = t[int3(x, y, z)]; break; }
    case 14: { RWTexture3D<float4> t = ResourceDescriptorHeap[slot]; r = t[int3(x, y, z)]; break; }
    case 15:
    {
        // Implicit derivatives: the whole quad samples the same place, so
        // the level is 0 before the view's clamp.
        Texture2D<float4> t = ResourceDescriptorHeap[slot];
        r = t.Sample(s, corner);
        break;
    }
    }
    if (tid == 0)
    {
        Out.Store4(0, asuint(r));
    }
}
