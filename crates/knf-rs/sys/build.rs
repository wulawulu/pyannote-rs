use cmake::Config;
use std::env;
use std::path::{ Path, PathBuf };

macro_rules! debug_log {
    ($($arg:tt)*) => {
        if std::env::var("BUILD_DEBUG").is_ok() {
            println!("cargo:warning=[DEBUG] {}", format!($($arg)*));
        }
    };
}

fn main() {
    let target = env::var("TARGET").expect("no target");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("no out dir"));
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("Failed to get CARGO_MANIFEST_DIR");
    let knfc_src = Path::new(&manifest_dir).join("knfc");
    let static_crt = env
        ::var("KNF_STATIC_CRT")
        .map(|v| v == "1")
        .unwrap_or(false);

    let profile = if cfg!(debug_assertions) { "Debug" } else { "Release" };

    debug_log!("TARGET: {}", target);
    debug_log!("CARGO_MANIFEST_DIR: {}", manifest_dir);
    debug_log!("OUT_DIR: {}", out_dir.display());

    // Bindings
    let bindings = bindgen::Builder
        ::default()
        .header("wrapper.hpp")
        .clang_arg(format!("-I{}", knfc_src.display()))
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("Failed to generate bindings");

    // Write the generated bindings to an output file
    let bindings_path = out_dir.join("bindings.rs");
    bindings.write_to_file(bindings_path).expect("Failed to write bindings");

    println!("cargo:rerun-if-changed=./knf");
    println!("cargo:rerun-if-changed=./knfc");
    println!("cargo:rerun-if-changed=wrapper.hpp");

    debug_log!("Bindings Created");

    let mut config = Config::new(&knfc_src);

    if cfg!(windows) {
        config.static_crt(static_crt);
        debug_log!("STATIC_CRT: {}", static_crt);
    }

    config
        .profile(profile)
        .define("CMAKE_POLICY_VERSION_MINIMUM", "3.5")
        .very_verbose(std::env::var("CMAKE_VERBOSE").is_ok()) // Not verbose by default
        .always_configure(true)
        .build();

    println!("cargo:rustc-link-search={}", out_dir.join("lib").display());

    // Link
    if cfg!(target_os = "macos") {
        println!("cargo:rustc-link-lib=c++");
    }

    if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-lib=stdc++");
    }

    println!("cargo:rustc-link-lib=static=knfc");
    println!("cargo:rustc-link-lib=static=kaldi-native-fbank-core");
}
