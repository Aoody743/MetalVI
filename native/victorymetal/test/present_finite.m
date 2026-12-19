// Native present check: non-finite texels become black, finite ones stay.
// Compiles crates/victory-metal/src/present/convert.metal. No Wine, no game.
// Texels are read, not filtered, so a NaN is not blended with its neighbour.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <math.h>
#include <stdio.h>

struct Options {
  uint32_t source_mode;
  uint32_t srgb_target;
  float exposure;
};

static int fail(const char *msg) {
  fprintf(stderr, "present_finite: %s\n", msg);
  return 1;
}

int main(int argc, char **argv) {
  if (argc != 2) return fail("usage: present_finite <convert.metal>");
  @autoreleasepool {
    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
    if (!src) return fail("cannot read convert.metal");
    src = [src stringByAppendingString:
      @"\nkernel void present_finite_probe(texture2d<float> source [[texture(0)]],"
       " device uchar4 *out [[buffer(0)]], constant Options &opts [[buffer(1)]],"
       " uint x [[thread_position_in_grid]]) {\n"
       "  float3 rgb = convert_rgb(source.read(uint2(x, 0)).rgb, opts);\n"
       "  out[x] = uchar4(uchar(rint(saturate(rgb.r) * 255.0)),"
       " uchar(rint(saturate(rgb.g) * 255.0)),"
       " uchar(rint(saturate(rgb.b) * 255.0)), 255);\n"
       "}\n"];
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) return fail("no Metal device");
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
    if (!lib) {
      fprintf(stderr, "present_finite: metal compile: %s\n", err.localizedDescription.UTF8String);
      return 1;
    }
    id<MTLComputePipelineState> pso =
        [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"present_finite_probe"] error:&err];
    if (!pso) return fail("pipeline");

    const uint32_t width = 4;
    MTLTextureDescriptor *sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                               width:width height:1 mipmapped:NO];
    sd.usage = MTLTextureUsageShaderRead;
    sd.storageMode = MTLStorageModeShared;
    id<MTLTexture> source = [device newTextureWithDescriptor:sd];
    float texels[16] = {
      NAN, 0.25f, 0.25f, 1.f,
      INFINITY, 0.25f, 0.25f, 1.f,
      -INFINITY, 0.25f, 0.25f, 1.f,
      0.5f, 0.5f, 0.5f, 1.f,
    };
    [source replaceRegion:MTLRegionMake2D(0, 0, width, 1) mipmapLevel:0 withBytes:texels bytesPerRow:width * 16];

    id<MTLBuffer> out = [device newBufferWithLength:width * 4 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    struct Options opts = {0, 0, 1.f};
    [enc setComputePipelineState:pso];
    [enc setTexture:source atIndex:0];
    [enc setBuffer:out offset:0 atIndex:0];
    [enc setBytes:&opts length:sizeof(opts) atIndex:1];
    [enc dispatchThreads:MTLSizeMake(width, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return fail("command buffer");

    const uint8_t *px = out.contents;
    for (uint32_t x = 0; x < 3; x++) {
      const uint8_t *p = px + x * 4;
      if (p[0] != 0 || p[1] != 0 || p[2] != 0) {
        fprintf(stderr, "present_finite: texel %u stayed %u %u %u, want black\n", x, p[0], p[1], p[2]);
        return 1;
      }
    }
    const uint8_t *finite = px + 12;
    if (finite[0] < 120 || finite[0] > 136) {
      fprintf(stderr, "present_finite: finite texel became %u, want about 128\n", finite[0]);
      return 1;
    }
    printf("present_finite: non-finite texels black, finite texel %u\n", finite[0]);
  }
  return 0;
}
