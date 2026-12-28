pub mod arena;
pub mod config;
pub mod corpus;
pub mod dynlib;
pub mod hip;
pub mod hiprtc;
pub mod kbin;
pub mod kernels_attn;
pub mod kernels_core;
pub mod kernels_moe_ce_optim;
pub mod model;
pub mod optim;
pub mod param_spec;
pub mod rocblas;
pub mod sft;
pub mod train;

impl hip::HipRuntime {
    pub fn backend_label(&self) -> &'static str {
        match self.backend() {
            dynlib::GpuBackend::Hip => "HIP",
            dynlib::GpuBackend::Cuda => "CUDA",
        }
    }
}
