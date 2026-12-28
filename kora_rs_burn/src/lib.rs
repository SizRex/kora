pub mod bench;
pub mod config;
pub mod copy;
pub mod corpus_v2;
pub mod data;
pub mod diagnostics;
pub mod distill_ktdl;
pub mod dynamics;
pub mod eval;
pub mod eval_bench;
pub mod generate;
pub mod kbin;
pub mod kernels;
pub mod kernels_ce;
pub mod kernels_copy;
pub mod kernels_deltanet;
pub mod kernels_e2;
pub mod kernels_flash;
pub mod kernels_kda;
pub mod kernels_moe;
pub mod kernels_moe_dispatch;
pub mod kernels_optim;
pub mod kernels_sem;
pub mod kora2_export;
pub mod kora2_posttrain_export;
pub mod kv_cache;
pub mod layers;
pub mod loop_adaptive;
pub mod memory;
pub mod model;
pub mod moe;
pub mod mtp_pretrain;
pub mod optim_kora;
pub mod optim_v31;
pub mod planner;
pub mod posttrain;
pub mod posttrain_cli;
pub mod remat;
pub mod server;
pub mod speculative;
pub mod swarm;
pub mod telemetry;
pub mod tool_calling;
pub mod tools;
pub mod train;
pub mod v4_blueprint;

/// Architecture options shared by training, inference, evaluation and export.
pub mod arch_flags {
    use crate::config::{ArchMode, KoraConfig};
    use crate::train::{Preset, TrainArgs};

    pub fn parse_preset(s: &str) -> Result<Preset, String> {
        Ok(match s {
            "mini" => Preset::Mini,
            "arena25m" | "25m" => Preset::Arena25M,
            "arena25m-v4" | "25m-v4" => Preset::Arena25MV4,
            "kora150m" | "150m" => Preset::Kora150M,
            "flagship510m" | "510m" => Preset::Flagship510M,
            "flagship510m-v4" | "510m-v4" => Preset::Flagship510MV4,
            other => {
                return Err(format!(
                    "unknown --preset {other} (use mini | arena25m | arena25m-v4 | kora150m | flagship510m | flagship510m-v4)"
                ));
            }
        })
    }

    #[derive(Default)]
    pub struct ArchFlags {
        vstack: bool,
        mhc_ortho: bool,
        bounded_relu2: bool,
        fine_moe_top4: bool,
        hybrid_deltanet: bool,
        loop_passes: usize,
        deltanet_kda: bool,
        shared_global_kv: bool,
        zero_centered_rms: bool,
        no_e2: bool,
        no_sembank: bool,
        lean_isoparam: bool,
        adaptive_loop: bool,
        adaptive_prior_beta: Option<f32>,
        adaptive_prior_tau: Option<f32>,
        adaptive_exit_threshold: Option<f32>,
    }

    impl ArchFlags {
        pub fn try_parse(
            &mut self,
            flag: &str,
            args: &[String],
            idx: &mut usize,
        ) -> Result<bool, String> {
            match flag {
                "--vstack" => self.vstack = true,
                "--mhc-ortho" => self.mhc_ortho = true,
                "--bounded-relu2" => self.bounded_relu2 = true,
                "--fine-moe-top4" => self.fine_moe_top4 = true,
                "--hybrid-deltanet" => self.hybrid_deltanet = true,
                "--loop-core" => {
                    self.loop_passes = self.loop_passes.max(2);
                }
                "--loop-passes" => {
                    *idx += 1;
                    let p: usize = args
                        .get(*idx)
                        .ok_or("missing value for --loop-passes")?
                        .parse()
                        .map_err(|_| "invalid --loop-passes")?;
                    if p == 0 {
                        return Err("--loop-passes must be >= 1".into());
                    }
                    self.loop_passes = p;
                }
                "--deltanet-kda" => {
                    self.deltanet_kda = true;
                    self.hybrid_deltanet = true;
                }
                "--shared-global-kv" => {
                    self.shared_global_kv = true;
                    self.hybrid_deltanet = true;
                }
                "--zero-centered-rms" => self.zero_centered_rms = true,
                "--no-e2" => self.no_e2 = true,
                "--lean-v5-isoparam" => self.lean_isoparam = true,
                "--adaptive-loop" => self.adaptive_loop = true,
                "--adaptive-prior-beta" | "--adaptive-prior-tau" | "--adaptive-exit-threshold" => {
                    *idx += 1;
                    let value = args
                        .get(*idx)
                        .ok_or_else(|| format!("missing {flag}"))?
                        .parse()
                        .map_err(|_| format!("invalid {flag}"))?;
                    match flag {
                        "--adaptive-prior-beta" => self.adaptive_prior_beta = Some(value),
                        "--adaptive-prior-tau" => self.adaptive_prior_tau = Some(value),
                        _ => self.adaptive_exit_threshold = Some(value),
                    }
                }
                "--no-sembank" | "--lean-v5" => {
                    self.no_sembank = true;
                    self.no_e2 = true;
                }
                _ => return Ok(false),
            }
            Ok(true)
        }

        pub fn apply_to_train(&self, args: &mut TrainArgs) {
            args.vstack = self.vstack;
            args.mhc_ortho = self.mhc_ortho;
            args.bounded_relu2 = self.bounded_relu2;
            args.fine_moe_top4 = self.fine_moe_top4;
            args.hybrid_deltanet = self.hybrid_deltanet;
            args.loop_passes = self.loop_passes.max(1);
            args.loop_core = args.loop_passes > 1;
            args.deltanet_kda = self.deltanet_kda;
            args.shared_global_kv = self.shared_global_kv;
            args.zero_centered_rms = self.zero_centered_rms;
            args.no_e2 = self.no_e2;
            args.no_sembank = self.no_sembank;
            args.lean_isoparam = self.lean_isoparam;
            args.adaptive_loop = self.adaptive_loop;
            args.adaptive_prior_beta = self.adaptive_prior_beta.unwrap_or(args.adaptive_prior_beta);
            args.adaptive_prior_tau = self.adaptive_prior_tau.unwrap_or(args.adaptive_prior_tau);
            args.adaptive_exit_threshold = self
                .adaptive_exit_threshold
                .unwrap_or(args.adaptive_exit_threshold);
        }

        pub fn build(&self, preset: Preset, arch: ArchMode, seq_len: usize) -> KoraConfig {
            let mut cfg = match preset {
                Preset::Mini => KoraConfig::mini(arch),
                Preset::Arena25M => KoraConfig::arena_25m(arch, seq_len),
                Preset::Arena25MV4 => KoraConfig::arena_25m_v4(arch, seq_len),
                Preset::Kora150M => KoraConfig::kora_150m(arch, seq_len),
                Preset::Flagship510M => KoraConfig::flagship_510m(arch, seq_len),
                Preset::Flagship510MV4 => KoraConfig::flagship_510m_v4(arch, seq_len),
            };
            if self.vstack {
                cfg = cfg.with_vstack(true);
            }
            if self.mhc_ortho {
                cfg = cfg.with_mhc_ortho(true);
            }
            if self.bounded_relu2 {
                cfg = cfg.with_bounded_relu2(true);
            }
            if self.fine_moe_top4 {
                cfg = cfg.with_fine_moe_top4();
            }
            if self.hybrid_deltanet {
                cfg = cfg.with_hybrid_deltanet(true);
            }
            if self.loop_passes > 1 {
                cfg = cfg.with_loop_passes(self.loop_passes);
            }
            if self.deltanet_kda {
                cfg = cfg.with_deltanet_kda(true);
            }
            if self.shared_global_kv {
                cfg = cfg.with_shared_global_kv(true);
            }
            if self.zero_centered_rms {
                cfg = cfg.with_zero_centered_rms(true);
            }
            if self.no_sembank {
                cfg = cfg.with_no_sembank(true);
            } else if self.no_e2 {
                cfg = cfg.with_no_e2();
            }
            cfg = cfg
                .with_lean_isoparam(self.lean_isoparam)
                .with_adaptive_loop(self.adaptive_loop);
            cfg.adaptive_prior_beta = self.adaptive_prior_beta.unwrap_or(cfg.adaptive_prior_beta);
            cfg.adaptive_prior_tau = self.adaptive_prior_tau.unwrap_or(cfg.adaptive_prior_tau);
            cfg.adaptive_exit_threshold = self
                .adaptive_exit_threshold
                .unwrap_or(cfg.adaptive_exit_threshold);
            cfg.validate();
            cfg
        }
    }

    pub fn default_seq(preset: Preset, legacy: usize) -> usize {
        if preset.is_32k() { 4096 } else { legacy }
    }
}
