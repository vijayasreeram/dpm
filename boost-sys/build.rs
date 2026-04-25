fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").unwrap() == "windows" {
        let msys_path = "C:\\msys64\\mingw64";
        println!("cargo:rustc-link-search=native={}\\lib", msys_path);
        println!("cargo:include={}\\include", msys_path);

        // Link required Boost libraries with -mt suffix common in MSYS2
        println!("cargo:rustc-link-lib=boost_filesystem-mt");
        println!("cargo:rustc-link-lib=boost_thread-mt");
    } else {
        // Assume Linux/Unix standard paths or use pkg-config
        println!("cargo:rustc-link-search=native=/usr/lib");
        println!("cargo:rustc-link-search=native=/usr/local/lib");
        
        // Link required Boost libraries
        println!("cargo:rustc-link-lib=boost_system");
        println!("cargo:rustc-link-lib=boost_filesystem");
        println!("cargo:rustc-link-lib=boost_thread");
    }

    // Re-run build script if this file changes
    println!("cargo:rerun-if-changed=build.rs");
}