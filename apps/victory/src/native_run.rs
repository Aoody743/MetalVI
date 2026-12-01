//! Native x86-64 macOS launch through the PE loader and POSIX HLE.

use std::path::Path;

use anyhow::{Context, Result};
use victory_hle::{HleResolver, HostPolicy, posix, runtime};
use victory_loader::native::dll::{self, WithTitleDlls};
use victory_loader::native::{self, NativeImage, teb};
use victory_loader::{ImportResolver, UnimplementedPolicy};

use crate::{Console, Unimplemented};

pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Console,
    title_args: &[String],
) -> Result<()> {
    let exe = exe
        .canonicalize()
        .with_context(|| format!("locating {}", exe.display()))?;
    let title_dir = exe.parent().context("title executable has no parent")?;
    let bytes = std::fs::read(&exe).with_context(|| format!("reading {}", exe.display()))?;
    let image = NativeImage::map(&bytes, None)?;
    drop(bytes);

    let resolver = runtime::NATIVE_TITLE_RESOLVER.get_or_init(|| {
        HleResolver::new(if strict {
            HostPolicy::none()
        } else {
            HostPolicy::default()
        })
    });
    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let dlls = dll::map_title_dlls(image.info(), title_dir, &|name| {
        !victory_hle::registry()
            .iter()
            .any(|module| module.serves(name))
    })?;
    let chain = WithTitleDlls { inner: resolver };
    for dll in &dlls {
        bind(&dll.name, &dll.image, &chain, policy)?;
        runtime::set_image_path(dll.image.base(), &dll.path);
    }
    let name = exe.file_name().unwrap_or_default().to_string_lossy();
    if let Some(tls) = image.tls() {
        teb::register_tls(tls);
    }
    bind(&name, &image, &chain, policy)?;
    if !execute {
        return Ok(());
    }

    let config = victory_core::Config::load()?;
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let mut title = runtime::Title::from_manifest(&manifest);
    title.storage = config.data_subdir(&format!("{:08X}/storage", title.id))?;
    let temp = config.data_subdir(&format!("{:08X}/temp", title.id))?;
    posix::mount_at('G', title_dir);
    posix::mount_at('T', &temp);
    runtime::set_title(title);
    victory_hle::console::set(match console {
        Console::SeriesX => victory_hle::console::Console::SeriesX,
        Console::SeriesS => victory_hle::console::Console::SeriesS,
    });
    println!("console        {}", victory_hle::console::current().name());
    let mut args = vec![format!("G:\\{name}")];
    args.extend_from_slice(title_args);
    posix::set_command_line(&args);
    victory_gpu::fence::set_event_hook(posix::set_event);
    runtime::set_main_image(image.base());
    runtime::set_image_path(image.base(), &exe);

    // TLS templates and callbacks refer to the image for the process lifetime.
    let image = Box::leak(Box::new(image));
    // SAFETY: every image is bound and finalized, with TLS registered by the loader.
    let code = unsafe { native::run_entry_with(image, &dlls) }?;
    anyhow::ensure!(code == 0, "title exited with {code:#010x}");
    Ok(())
}

fn bind(
    name: &str,
    image: &NativeImage,
    resolver: &dyn ImportResolver,
    policy: UnimplementedPolicy,
) -> Result<()> {
    let report =
        native::bind_imports(image, resolver, policy).with_context(|| format!("binding {name}"))?;
    image
        .finalize()
        .with_context(|| format!("protecting {name}"))?;
    println!(
        "bound          {name}: {} hle, {} host, {} title, {} missing",
        report.hle,
        report.host,
        report.title,
        report.missing.len()
    );
    for missing in report.missing {
        println!("  missing      {}!{}", missing.dll, missing.symbol);
    }
    Ok(())
}
