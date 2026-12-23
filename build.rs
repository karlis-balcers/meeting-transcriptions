use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    #[cfg(windows)]
    describe();
    // A PC without a Vulkan driver must still be able to start the app.
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg=/DELAYLOAD:vulkan-1.dll");
    } else if env::var("CARGO_CFG_TARGET_ABI").as_deref() == Ok("llvm") {
        println!("cargo:rustc-link-arg=-Wl,--delayload=vulkan-1.dll");
    } else {
        return;
    }
    println!("cargo:rustc-link-lib=delayimp");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    if let Some(sdk) = env::var_os("VULKAN_SDK") {
        let lib = PathBuf::from(sdk).join("Lib");
        println!("cargo:rustc-link-search=native={}", lib.display());
    }
}

/// The icon, name and version that Windows shows for the executable. The
/// installer and code signing read them too.
#[cfg(windows)]
fn describe() {
    println!("cargo:rerun-if-changed=packaging/icon.ico");
    winresource::WindowsResource::new()
        .set_icon("packaging/icon.ico")
        .set("ProductName", "Meeting Transcriptions")
        .set("FileDescription", "Meeting Transcriptions")
        .set("LegalCopyright", "MIT License")
        .compile()
        .expect("Could not add the Windows version information");
}
