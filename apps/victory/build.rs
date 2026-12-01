fn main() {
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64")
        || std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos")
    {
        return;
    }
    println!("cargo:rerun-if-changed=src/native_window.m");
    cc::Build::new()
        .file("src/native_window.m")
        .flag("-fobjc-arc")
        .compile("victory_native_window");
    for framework in ["AppKit", "CoreGraphics", "Metal", "QuartzCore"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}
