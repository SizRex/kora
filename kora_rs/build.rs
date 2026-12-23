#[cfg(any(feature = "cuda", feature = "cuda-sim"))]
fn build() {
    use std::{env, path::PathBuf, process::Command};
    let cuda = cfg!(feature = "cuda");
    assert!(
        !(cuda && cfg!(feature = "cuda-sim")),
        "cuda and cuda-sim are mutually exclusive"
    );
    for path in [
        "cuda/kora_cuda.cu",
        "cuda/kora_kernels.cuh",
        "cuda/kora_abi.h",
        "tests/kernels_cpu.cpp",
    ] {
        println!("cargo:rerun-if-changed={path}");
    }
    for var in ["CUDA_PATH", "CUDA_HOME", "KORA_CUDA_ARCH", "NVCC"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let windows = env::var("CARGO_CFG_TARGET_OS").unwrap() == "windows";
    let mut b = cc::Build::new();
    b.cpp(true).opt_level(3);
    if cuda {
        let home = PathBuf::from(
            env::var_os("CUDA_HOME")
                .or_else(|| env::var_os("CUDA_PATH"))
                .unwrap_or_else(|| "/usr/local/cuda".into()),
        );
        let arch = env::var("KORA_CUDA_ARCH").unwrap_or_else(|_| "80".into());
        assert!(
            (2..=3).contains(&arch.len()) && arch.bytes().all(|ch| ch.is_ascii_digit()),
            "expected CUDA arch (e.g. 80)"
        );
        let nvcc = env::var_os("NVCC").map(PathBuf::from).unwrap_or_else(|| {
            home.join("bin")
                .join(if windows { "nvcc.exe" } else { "nvcc" })
        });
        let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
        let obj = out.join(if windows {
            "kora_cuda.obj"
        } else {
            "kora_cuda.o"
        });
        // One translation unit. cc discovers MSVC/SDK paths and archives the
        // resulting host object. No CUDA compiler probes or device queries.
        let host = b.get_compiler();
        let mut cmd = Command::new(nvcc);
        for (k, v) in host.env() {
            cmd.env(k, v);
        }
        cmd.arg("-ccbin")
            .arg(host.path())
            .args(["-std=c++17", "-O3", "-lineinfo"])
            .arg(format!(
                "-gencode=arch=compute_{arch},code=[sm_{arch},compute_{arch}]"
            ))
            .arg("-I")
            .arg(home.join("include"))
            .arg(if windows {
                "-Xcompiler=/MD,/EHsc,/O2"
            } else {
                "-Xcompiler=-fPIC"
            })
            .args(["-c", "cuda/kora_cuda.cu", "-o"])
            .arg(&obj);
        let status = cmd
            .status()
            .expect("failed to start nvcc. Set CUDA_HOME, CUDA_PATH or NVCC");
        assert!(status.success(), "nvcc failed with {status}");
        b.object(obj).compile("kora_cuda");
        println!(
            "cargo:rustc-link-search=native={}",
            home.join(if windows { "lib/x64" } else { "lib64" })
                .display()
        );
        println!("cargo:rustc-link-lib=dylib=cublas");
        println!("cargo:rustc-link-lib=dylib=cudart");
    } else {
        b.std("c++17").file("tests/kernels_cpu.cpp");
        if windows {
            b.flag("/EHsc").flag("/fp:precise");
        }
        b.compile("kora_cuda");
    }
}

fn main() {
    #[cfg(any(feature = "cuda", feature = "cuda-sim"))]
    build();
}
