// GPUs without 64-bit texture atomics abort if an RG32Uint texture asks for
// MTLTextureUsageShaderAtomic. R32Uint with that bit is accepted. MetalVI
// therefore leaves ShaderAtomic off; this check records the device rule.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <stdio.h>

static id<MTLTexture> make(id<MTLDevice> device, MTLPixelFormat format, MTLTextureUsage usage) {
  MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:8 height:8 mipmapped:NO];
  d.usage = usage;
  d.storageMode = MTLStorageModePrivate;
  return [device newTextureWithDescriptor:d];
}

int main(void) {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      fprintf(stderr, "texture_atomic_usage: no Metal device\n");
      return 1;
    }
    MTLTextureUsage base = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    if (!make(device, MTLPixelFormatRG32Uint, base)) {
      fprintf(stderr, "texture_atomic_usage: RG32Uint without ShaderAtomic failed\n");
      return 1;
    }
    if (!make(device, MTLPixelFormatR32Uint, base | MTLTextureUsageShaderAtomic)) {
      fprintf(stderr, "texture_atomic_usage: R32Uint with ShaderAtomic failed\n");
      return 1;
    }
    BOOL apple9 = [device supportsFamily:MTLGPUFamilyApple9];
    printf("texture_atomic_usage: RG32Uint plain ok, R32Uint atomic ok, apple9=%d\n", apple9);
    if (apple9) {
      if (!make(device, MTLPixelFormatRG32Uint, base | MTLTextureUsageShaderAtomic)) {
        fprintf(stderr, "texture_atomic_usage: Apple9 refused RG32Uint ShaderAtomic\n");
        return 1;
      }
      printf("texture_atomic_usage: RG32Uint ShaderAtomic ok on Apple9\n");
    } else {
      printf("texture_atomic_usage: skipped RG32Uint ShaderAtomic (device is not Apple9)\n");
    }
  }
  return 0;
}
