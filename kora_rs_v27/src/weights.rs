//! Resolve every dotted checkpoint name exactly once, before creating a session.
use crate::copy::Pointer;
use crate::format::{Image, Loader, Topology};
use crate::math::{Matrix, dot, sigmoid};
use crate::memory::{Bank, Injection, Reader};
use anyhow::Result;

pub(crate) struct Gate<'a> {
    pub w: &'a [f32],
    pub bias: f32,
}
impl<'a> Gate<'a> {
    pub fn load(l: &mut Loader<'a>, name: &str, width: usize) -> Result<Self> {
        Ok(Self {
            w: l.floats(&format!("{name}.weight"), &[1, width])?,
            bias: l.floats(&format!("{name}.bias"), &[1])?[0],
        })
    }
    pub fn gated(&self, x: &[f32], y: &[f32]) -> f32 {
        let (a, b) = self.w.split_at(x.len());
        sigmoid(dot(x, a) + dot(y, b) + self.bias)
    }
}

pub(crate) struct Core<'a> {
    pub pre: &'a [f32],
    pub post: &'a [f32],
    pub qn: &'a [f32],
    pub kn: &'a [f32],
    pub q: Matrix<'a>,
    pub kv: Matrix<'a>,
    pub out: Matrix<'a>,
    pub up: Matrix<'a>,
    pub down: Matrix<'a>,
}
impl<'a> Core<'a> {
    fn load(
        l: &mut Loader<'a>,
        c: &Topology,
        name: &str,
        width: usize,
        post: usize,
    ) -> Result<Self> {
        let d = c.d_model;
        let key = |n: &str| format!("{name}.{n}.weight");
        Ok(Self {
            pre: l.floats(&key("pre"), &[d])?,
            post: l.floats(&key("post"), &[post])?,
            qn: l.floats(&key("qn"), &[c.head()])?,
            kn: l.floats(&key("kn"), &[c.head()])?,
            q: l.matrix(&key("q"), &[d, d])?,
            kv: l.matrix(&key("kv"), &[2 * c.kv(), d])?,
            out: l.matrix(&key("out"), &[d, d])?,
            up: l.matrix(&key("up"), &[width, d])?,
            down: l.matrix(&key("down"), &[d, width])?,
        })
    }
}
pub(crate) struct Experts<'a> {
    pub up: Matrix<'a>,
    pub down: Matrix<'a>,
    pub router: Matrix<'a>,
    pub bias: &'a [f32],
}

pub(crate) struct Depth<'a> {
    pub query: &'a [f32],
    pub identity: f32,
    pub mix: Vec<f32>,
}

pub(crate) struct Branch<'a> {
    pub hc: Matrix<'a>,
    pub taps: &'a [f32],
}

pub(crate) struct Layer<'a> {
    pub core: Core<'a>,
    pub branches: [Branch<'a>; 2],
    pub gate: Matrix<'a>,
    pub experts: Option<Experts<'a>>,
    pub depth: Option<Depth<'a>>,
    pub injection: Option<Injection<'a>>,
    pub reader: Option<Reader<'a>>,
    pub checkpoint: bool,
}

impl<'a> Layer<'a> {
    fn load(l: &mut Loader<'a>, c: &Topology, i: usize) -> Result<Self> {
        let d = c.d_model;
        let p = format!("layers.{i}");
        let mut branch = |j| -> Result<_> {
            Ok(Branch {
                hc: l.matrix(&format!("{p}.hc.{j}.proj.weight"), &[4, 2 * d])?,
                taps: l.floats(&format!("{p}.canon.{j}.weight"), &[4, d])?,
            })
        };
        let branches = [branch(0)?, branch(1)?];
        let experts = if c.moe_layers.contains(&i) {
            let (e, w) = (c.n_experts, c.expert_width);
            Some(Experts {
                up: l.matrix(&format!("{p}.experts.up"), &[e, w, d])?,
                down: l.matrix(&format!("{p}.experts.down"), &[e, d, w])?,
                router: l.matrix(&format!("{p}.experts.router.weight"), &[e, d])?,
                bias: l.floats(&format!("{p}.experts.bias"), &[e])?,
            })
        } else {
            None
        };
        let depth = if i == 0 {
            None
        } else {
            Some(Depth {
                query: l.floats(&format!("depth.{i}.query"), &[d])?,
                identity: l.scalar(&format!("depth.{i}.identity_logit"))?,
                mix: l
                    .floats(&format!("depth.{i}.value_logits"), &[c.n_kv_heads])?
                    .iter()
                    .copied()
                    .map(sigmoid)
                    .collect(),
            })
        };
        let injection = c
            .engram_sites
            .iter()
            .position(|&s| s == i)
            .map(|j| Injection::load(l, c, j))
            .transpose()?;
        let reader = if c.sem_sites.contains(&i) {
            Some(Reader::load(l, c, i)?)
        } else {
            None
        };
        Ok(Self {
            core: Core::load(l, c, &p, c.dense_widths[i], c.post_dims[i])?,
            branches,
            gate: l.matrix(&format!("{p}.output_gate.weight"), &[c.n_heads, d])?,
            experts,
            depth,
            injection,
            reader,
            checkpoint: c.depth_ckpts.contains(&i),
        })
    }
}

pub(crate) struct Draft<'a> {
    pub hn: &'a [f32],
    pub en: &'a [f32],
    pub fuse: Matrix<'a>,
    pub core: Core<'a>,
    pub final_gain: &'a [f32],
}

pub(crate) struct Flash<'a> {
    pub fuse: Matrix<'a>,
    pub core: Core<'a>,
    pub slots: &'a [f32],
    pub mask: &'a [f32],
    pub final_gain: &'a [f32],
}

impl<'a> Flash<'a> {
    fn load(l: &mut Loader<'a>, c: &Topology) -> Result<Self> {
        let d = c.d_model;
        // These frozen controls belong to the sidecar but never affect no-hint inference.
        l.floats("flash.hint_gate.weight", &[1, 10])?;
        l.floats("flash.hint_gate.bias", &[1])?;
        l.floats("flash.survival.weight", &[1, d + 16])?;
        l.floats("flash.survival.bias", &[1])?;
        Ok(Self {
            fuse: l.matrix("flash.fuse.weight", &[d, 5 * d])?,
            core: Core::load(l, c, "flash.block", 2 * d, d)?,
            slots: l.floats("flash.slot", &[9, d])?,
            mask: l.floats("flash.mask", &[d])?,
            final_gain: l.floats("flash.final.weight", &[d])?,
        })
    }
}

/// Immutable tensor views can be shared across independent CPU sessions.
pub struct Model<'a> {
    pub(crate) c: &'a Topology,
    pub(crate) emb: Matrix<'a>,
    pub(crate) head: Matrix<'a>,
    pub(crate) layers: Vec<Layer<'a>>,
    pub(crate) tables: [Matrix<'a>; 2],
    pub(crate) hashes: &'a [[[u64; 3]; 4]; 2],
    pub(crate) bank: Bank<'a>,
    pub(crate) pointer: Pointer<'a>,
    pub(crate) draft: Option<Draft<'a>>,
    pub(crate) flash: Option<Flash<'a>>,
    pub(crate) beta: f32,
    pub(crate) backout: &'a [f32],
    pub(crate) final_gain: &'a [f32],
    pub(crate) rope: Vec<(f32, f32)>,
}
impl<'a> Model<'a> {
    pub fn load(image: &'a Image) -> Result<Self> {
        let c = image.config();
        let d = c.d_model;
        let mut l = image.loader();
        let emb = l.matrix("emb.weight", &[c.embedding_rows, d])?;
        let head = emb.subset(0, c.vocab_size);
        let mut layers = Vec::new();
        for i in 0..c.n_layers {
            layers.push(Layer::load(&mut l, c, i)?);
        }
        let mut table = |i: usize| {
            l.matrix(
                &format!("memory.tables.{i}.weight"),
                &[4 * c.engram_moduli[i], c.engram_slice],
            )
        };
        let tables = [table(0)?, table(1)?];
        let draft = if c.mtp_width > 0 {
            Some(Draft {
                hn: l.floats("mtp.hn.weight", &[d])?,
                en: l.floats("mtp.en.weight", &[d])?,
                fuse: l.matrix("mtp.fuse.weight", &[d, 2 * d])?,
                core: Core::load(&mut l, c, "mtp.block", c.mtp_width, d)?,
                final_gain: l.floats("mtp.final.weight", &[d])?,
            })
        } else {
            None
        };
        let pairs = c.head() / 4;
        let mut rope = vec![(0., 0.); (c.context + 1) * pairs];
        for j in 0..pairs {
            let f = c.theta.powf(-2.0 * j as f32 / c.head() as f32);
            for pos in 0..=c.context {
                let (s, co) = (pos as f32 * f).sin_cos();
                rope[pos * pairs + j] = (co, s);
            }
        }
        let model = Self {
            c,
            emb,
            head,
            layers,
            tables,
            hashes: image.hashes(),
            draft,
            flash: if c.has_flash {
                Some(Flash::load(&mut l, c)?)
            } else {
                None
            },
            rope,
            bank: Bank::load(&mut l, c)?,
            pointer: Pointer::load(&mut l, c)?,
            beta: l.scalar("backout_beta")?,
            backout: l.floats("backout_lam", &[3])?,
            final_gain: l.floats("final.weight", &[d])?,
        };
        l.finish()?;
        Ok(model)
    }
    pub fn config(&self) -> &Topology {
        self.c
    }
}
