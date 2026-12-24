//! Word offsets are shared by the dispatch planner and generated WGSL.
//! Per-row scratch is disjoint from committed lane history. A rejected
//! verifier row can only leave data above the committed cache cursor.
use crate::format::Config;
use anyhow::{Result, ensure};
use std::fmt::Write;

pub const PREFILL: u32 = 1;
pub const SPEC: u32 = 2;
pub const BAYES: u32 = 4;
pub const SAMPLE: u32 = 8;
pub const TRACE: u32 = 16;
pub const ECHO: u32 = 32;
pub const NO_LM: u32 = 64;
pub const LAST_ONLY: u32 = 128;
pub const LANES: usize = 64;
pub const HEADER: usize = 16;
pub const PUSH_SIZE: u32 = 80;
pub const TILE: usize = 64;

pub fn supported(c: &Config) -> Result<()> {
    ensure!(
        c.pointer_heads() <= 1,
        "GPU supports single or disabled CopyDoc"
    );
    ensure!(
        c.context <= 2048 && c.layers <= 64 && c.d <= 4096 && c.ff <= 16384,
        "GPU supports up to 2048 context tokens, 64 layers, width 4096 and FFN 16384"
    );
    ensure!(
        c.head() <= 128
            && c.mem <= 512
            && c.sem_heads <= 32
            && c.sem_side <= 256
            && c.sem_key <= 128
            && c.value() <= 512,
        "unsupported GPU attention or memory dimensions"
    );
    ensure!(
        c.d.is_multiple_of(8)
            && c.ff.is_multiple_of(8)
            && (!c.static_engram || (2 * c.mem).is_multiple_of(8))
            && (c.readers().is_empty() || (c.sem_heads * c.value()).is_multiple_of(8)),
        "GPU projection widths must be multiples of eight"
    );
    Ok(())
}

pub fn lane_words(c: &Config) -> usize {
    HEADER + 3 * c.context + c.vocab.div_ceil(32)
}

// Keep the Rust fields and shader indices in one inventory.
macro_rules! slots {
    ($c:ident; $($name:ident => $size:expr),+ $(,)?) => {
        // Several offsets are used only by WGSL, others by both sides.
        #[allow(non_snake_case, dead_code)]
        pub struct Layout {
            $(pub $name: u32,)+
            pub stride: u32,
            pub full_shape: bool,
            pub shader: String,
        }

        impl Layout {
            #[allow(non_snake_case)]
            pub fn new($c: &Config) -> Self {
                let mut shader = constants($c);
                let mut cursor = 0u32;
                $(
                    let $name = cursor;
                    writeln!(shader, "const {}: u32 = {}u;", stringify!($name), cursor).unwrap();
                    cursor += ($size as u32).next_multiple_of(8);
                )+
                writeln!(shader, "const STRIDE: u32 = {cursor}u;").unwrap();
                let full_shape = $c.d == 768 && $c.ff == 2560 && $c.head() == 64;
                Self { $($name,)+ stride: cursor, full_shape, shader }
            }
        }
    };
}

slots!(c;
    META => 16,
    H => c.d,
    Z => c.d,
    QKV => c.d + 2 * c.width(),
    ATT => c.d,
    UP => 2 * c.ff,
    GATE => c.ff,
    V0 => c.width(),
    ANCHOR => c.d * c.layers.div_ceil(c.depth_stride),
    MEM => c.mem * 2,
    SEM_Q => 2 * c.sem_heads * c.sem_key,
    READ => c.sem_heads * c.value(),
    READ_N => c.sem_heads * c.value(),
    DELTA => c.d,
    HIDDEN => c.d,
    PTR => 192,
    RAW => c.context,
    ALPHA => c.context,
    FUSE => c.d * 2,
    SLOTS => (4 * c.sem_heads * c.readers().len()).max(1),
    LOGITS => c.vocab,
    MIXED => c.vocab,
    DRAFT => c.vocab,
);

fn constants(c: &Config) -> String {
    let mut shader = String::new();
    for (name, value) in [
        ("D", c.d),
        ("T", c.context),
        ("V", c.vocab),
        ("FF", c.ff),
        ("HEAD", c.head()),
        ("HEADS", c.heads),
        ("KV_HEADS", c.kv),
        ("WIDTH", c.width()),
        ("MEMORY", c.mem),
        ("BI", c.bi),
        ("TRI", c.tri),
        ("SIDE", c.sem_side),
        ("KEY", c.sem_key),
        ("VALUE", c.value()),
        ("SH", c.sem_heads),
        ("LANES", LANES),
        ("LANE", lane_words(c)),
        ("HEADER", HEADER),
        ("PREFILL", PREFILL as usize),
        ("SPEC", SPEC as usize),
        ("BAYES", BAYES as usize),
        ("SAMPLE", SAMPLE as usize),
        ("ECHO", ECHO as usize),
        ("TRACE", TRACE as usize),
    ] {
        writeln!(shader, "const {name}: u32 = {value}u;").unwrap();
    }
    for (name, value) in [
        ("POINTER", c.pointer_heads() > 0),
        ("WITNESS", c.witness),
        ("STATIC_MEM", c.static_engram),
        ("ROUTE", c.depth_route),
    ] {
        writeln!(shader, "const {name}: bool = {value};").unwrap();
    }
    shader
}
