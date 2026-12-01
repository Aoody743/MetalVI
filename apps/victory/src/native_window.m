#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <stdbool.h>

@interface VictoryContentView : NSView
- (void)resizeDrawable;
@end

@implementation VictoryContentView
- (CALayer *)makeBackingLayer {
    CAMetalLayer *layer = [CAMetalLayer layer];
    layer.device = MTLCreateSystemDefaultDevice();
    layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    CGColorSpaceRef colorSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    layer.colorspace = colorSpace;
    CGColorSpaceRelease(colorSpace);
    return layer;
}

- (void)layout {
    [super layout];
    [self resizeDrawable];
}

- (void)viewDidChangeBackingProperties {
    [super viewDidChangeBackingProperties];
    [self resizeDrawable];
}

- (void)resizeDrawable {
    CAMetalLayer *layer = (CAMetalLayer *)self.layer;
    NSSize pixels = [self convertSizeToBacking:self.bounds.size];
    layer.contentsScale = self.window.backingScaleFactor;
    layer.drawableSize = CGSizeMake(MAX(1, pixels.width), MAX(1, pixels.height));
}
@end

void *victory_window_open(void) {
    @autoreleasepool {
        if (![NSThread isMainThread]) return NULL;
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        NSRect rect = NSMakeRect(0, 0, 1280, 720);
        NSWindow *window = [[NSWindow alloc] initWithContentRect:rect
            styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                      NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable
            backing:NSBackingStoreBuffered defer:NO];
        VictoryContentView *view = [[VictoryContentView alloc] initWithFrame:rect];
        view.wantsLayer = YES;
        if (!((CAMetalLayer *)view.layer).device) return NULL;
        window.releasedWhenClosed = NO;
        window.title = @"Victory";
        window.contentView = view;
        [view resizeDrawable];
        [app finishLaunching];
        [window center];
        [window makeKeyAndOrderFront:nil];
        [app activateIgnoringOtherApps:YES];
        return (__bridge_retained void *)window;
    }
}

bool victory_window_poll(void *handle) {
    @autoreleasepool {
        NSWindow *window = (__bridge NSWindow *)handle;
        NSEvent *event = [NSApp nextEventMatchingMask:NSEventMaskAny
            untilDate:[NSDate dateWithTimeIntervalSinceNow:0.016]
            inMode:NSDefaultRunLoopMode dequeue:YES];
        if (event) [NSApp sendEvent:event];
        [NSApp updateWindows];
        return window.visible || window.miniaturized;
    }
}

void *victory_window_layer(void *handle) {
    NSWindow *window = (__bridge NSWindow *)handle;
    return (__bridge void *)window.contentView.layer;
}

void victory_window_close(void *handle) {
    @autoreleasepool {
        NSWindow *window = (__bridge_transfer NSWindow *)handle;
        [window close];
    }
}

void *victory_activity_begin(void) {
    @autoreleasepool {
        id activity = [NSProcessInfo.processInfo
            beginActivityWithOptions:NSActivityUserInitiatedAllowingIdleSystemSleep
            reason:@"Running a title"];
        return (__bridge_retained void *)activity;
    }
}

void victory_activity_end(void *handle) {
    @autoreleasepool {
        id activity = (__bridge_transfer id)handle;
        [NSProcessInfo.processInfo endActivity:activity];
    }
}

#ifdef VICTORY_WINDOW_SMOKE
static bool present_test_frame(CAMetalLayer *layer) {
    id<CAMetalDrawable> drawable = [layer nextDrawable];
    id<MTLCommandQueue> queue = [layer.device newCommandQueue];
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    if (!drawable || !commands) return false;

    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = drawable.texture;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0.2, 0.4, 0.8, 1);
    id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
    if (!encoder) return false;
    [encoder endEncoding];
    [commands presentDrawable:drawable];
    [commands commit];
    [commands waitUntilCompleted];
    return commands.status == MTLCommandBufferStatusCompleted;
}

int main(void) {
    @autoreleasepool {
        void *handle = victory_window_open();
        if (!handle) return 1;
        NSWindow *window = (__bridge NSWindow *)handle;
        CAMetalLayer *layer = (CAMetalLayer *)window.contentView.layer;
        CGSize before = layer.drawableSize;
        bool presented = present_test_frame(layer);
        [window setContentSize:NSMakeSize(640, 360)];
        [window.contentView layoutSubtreeIfNeeded];
        victory_window_poll(handle);
        CGSize after = layer.drawableSize;
        NSSize expected = [window.contentView convertSizeToBacking:window.contentView.bounds.size];
        bool resized = !CGSizeEqualToSize(before, after) && CGSizeEqualToSize(after, expected);
        victory_window_close(handle);
        return presented && resized ? 0 : 2;
    }
}
#endif
