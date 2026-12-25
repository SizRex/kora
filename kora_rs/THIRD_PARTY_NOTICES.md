# Third-party notices for kora-rs

The [Kora license](../LICENSE) covers the project. Its terms do not replace the licenses of third-party components. Model and dataset attribution are separate and listed in the [model card](../MODEL_CARD.md). These notes accompany the Windows x86-64 CPU and Vulkan executables. The [release provenance](README_VULKAN.md#release-provenance) explains the two source revisions.

## Direct dependencies

The [locked dependency graph](Cargo.lock) contains 139 registry packages across targets and features. The following list is the direct dependency inventory from the [crate manifest](Cargo.toml). Transitive dependencies, platform libraries and the Rust standard library also require a per-build review.

| Package | Locked version | Declared license | Feature scope |
|---|---|---|---|
| [anyhow](https://crates.io/crates/anyhow/1.0.105) | 1.0.105 | MIT or Apache-2.0 | All |
| [memmap2](https://crates.io/crates/memmap2/0.9.12) | 0.9.12 | MIT or Apache-2.0 | All |
| [rayon](https://crates.io/crates/rayon/1.12.0) | 1.12.0 | MIT or Apache-2.0 | All |
| [serde](https://crates.io/crates/serde/1.0.230) | 1.0.230 | MIT or Apache-2.0 | All |
| [serde_json](https://crates.io/crates/serde_json/1.0.157) | 1.0.157 | MIT or Apache-2.0 | All |
| [sha2](https://crates.io/crates/sha2/0.10.9) | 0.10.9 | MIT or Apache-2.0 | All |
| [unicode-general-category](https://crates.io/crates/unicode-general-category/1.1.0) | 1.1.0 | [Apache-2.0](licenses/Apache-2.0.txt) | All |
| [bytemuck](https://crates.io/crates/bytemuck/1.25.2) | 1.25.2 | Zlib or Apache-2.0 or MIT | Native GPU |
| [pollster](https://crates.io/crates/pollster/0.4.0) | 0.4.0 | Apache-2.0 or MIT | Native GPU |
| [wgpu](https://crates.io/crates/wgpu/27.0.1) | 27.0.1 | MIT or Apache-2.0 | Native GPU |

## Binary release checklist

The v0.1.0 asset inventory did not contain a standalone notices archive. The direct list above and [Apache-2.0 text](licenses/Apache-2.0.txt) are a starting point. The historical binaries lack an archived per-artifact dependency and attribution bundle.

For each release build retain the exact tag, compiler, host, target, flags, lockfile, enabled features and binary SHA-256. Capture the normal dependencies separately for CPU and Vulkan on that target.

```powershell
cargo tree --locked --target x86_64-pc-windows-msvc --edges normal
cargo tree --locked --target x86_64-pc-windows-msvc --edges normal --features vulkan
```

Match those records to the link and build logs. Collect the applicable license texts and attribution or NOTICE files from the exact distributed versions, including embedded data, runtime and platform components. Preserve the required notices and modification statements. See [Apache License 2.0 section 4](https://www.apache.org/licenses/LICENSE-2.0). Review the package before shipping a notices archive next to each binary. The actual component inventory and publication of that archive remain release work.
