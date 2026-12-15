// The rustup `windows-gnu` toolchain bundles a linker but not every Windows import
// library: `imm32` (used by the windowing layer) is missing. GNU ld can link straight
// against a DLL, so hand it the system copy. MSVC and other platforms skip this.
use std::{env, fs, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let abi = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if os != "windows" || abi != "gnu" {
        return;
    }
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let root = env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".into());
    let dll = PathBuf::from(root).join("System32").join("imm32.dll");
    if fs::copy(&dll, out.join("libimm32.a")).is_ok() {
        println!("cargo:rustc-link-search=native={}", out.display());
    }
}
