use anyhow::Context;
use std::{env, path::Path, path::PathBuf};

const CPP_FILES: &[&str] = &[
    "cpp/curve.cpp",
    "cpp/num.cpp",
    "cpp/point.cpp",
    "cpp/polygon_set.cpp",
    "cpp/polygon.cpp",
    "cpp/polygon_with_holes.cpp",
    "cpp/triangulation.cpp",
];

fn main() -> anyhow::Result<()> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    
    let msys_prefix = "mingw64";

    let gmp_include = PathBuf::from(format!("C:\\msys64\\{}\\include", msys_prefix));
    let gmp_lib = PathBuf::from(format!("C:\\msys64\\{}\\lib", msys_prefix));

    cxx_build::bridges(["src/lib.rs", "src/triangulation.rs"])
        .cpp(true)
        .flag("-std=gnu++17")
        .flag("-U__STRICT_ANSI__")
        .flag("-fext-numeric-literals")
        .flag("-D_UCRT")
        .flag("-D_GNU_SOURCE")
        .flag("-D_WIN32_WINNT=0x0601")
        .flag("-w")
        .files(CPP_FILES)
        .includes([
            &manifest_dir.join("include"),
            &boost_sys::headers(),
            &gmp_include,
        ])
        .std("c++17")
        .try_compile("cgal")
        .context("CGAL wrapper compilation failed")?;

    println!("cargo:rustc-link-search=native={}", gmp_lib.display());
    println!("cargo:rustc-link-lib=static=gmp");
    println!("cargo:rustc-link-lib=static=mpfr");
    
    println!("cargo:rerun-if-changed=cpp");

    Ok(())
}
