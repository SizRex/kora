use crate::block::{Block, Mtp, Rope, Tile};
use crate::cache::{Cache, Row};
use crate::format::{Config, Image};
use crate::math::{Matrix, norm, rms};
use crate::memory::{Addresses, Semantic, Static};
use crate::pointer::{CopyDoc, Pointer};
use anyhow::{Context, Result};

pub struct Model<'a> {
    pub c: &'a Config,
    pub emb: Matrix<'a>,
    pub(crate) stream_cache: Option<Cache>,
    rope: Rope,
    blocks: Vec<Block<'a>>,
    final_norm: Vec<f32>,
    memory: Option<Static<'a>>,
    readers: Vec<Option<Semantic<'a>>>,
    pointer: Option<CopyDoc<'a>>,
    mtp: Option<Mtp<'a>>,
}

pub struct Features {
    pub h: Vec<f32>,
    pub pointers: Vec<Pointer>,
    pub addresses: Addresses,
}
impl Features {
    pub fn pointer(&self, i: usize) -> Option<&Pointer> {
        self.pointers.get(i)
    }
    pub fn hidden(&self, i: usize, d: usize) -> &[f32] {
        &self.h[i * d..(i + 1) * d]
    }
}

impl<'a> Model<'a> {
    pub fn new(image: &'a Image) -> Self {
        let c = image.config();
        Self {
            c,
            emb: image.matrix("emb.weight"),
            stream_cache: None,
            rope: Rope::new(c),
            blocks: (0..c.layers).map(|i| Block::new(image, Some(i))).collect(),
            final_norm: image.vec("final.weight"),
            memory: c.static_engram.then(|| Static::new(image)),
            readers: (0..c.layers)
                .map(|i| c.readers().contains(&i).then(|| Semantic::new(image, i)))
                .collect(),
            pointer: (c.pointer_heads() > 0).then(|| CopyDoc::new(image)),
            mtp: c.mtp.then(|| Mtp::new(image)),
        }
    }
    pub fn features(&self, caches: &mut [Cache], rows: &[Row]) -> Features {
        let c = self.c;
        let mut tile = Tile {
            cfg: c,
            rope: &self.rope,
            rows,
            caches,
        };
        let mut h = vec![0.; rows.len() * c.d];
        for (row, dst) in rows.iter().zip(h.chunks_exact_mut(c.d)) {
            self.emb.read(row.id as usize, dst);
        }
        let memory = self.memory.as_ref().map(|m| m.lookup(&tile));
        let mut anchors = Vec::new();
        let mut v0 = Vec::new();
        let mut addresses = Addresses::default();
        for (i, b) in self.blocks.iter().enumerate() {
            if c.depth_route && i % c.depth_stride == 0 {
                let mut anchor = h.clone();
                for a in anchor.chunks_exact_mut(c.d) {
                    let inv = rms(a).recip();
                    for x in a {
                        *x *= inv;
                    }
                }
                anchors.push(anchor);
            }
            if let Some(depth) = &b.route {
                depth.route(&mut h, &anchors);
            }
            if let (Some(m), Some(mem), Some(j)) = (
                &self.memory,
                &memory,
                c.static_layers.iter().position(|&n| n == i),
            ) {
                m.inject(j, &mut h, mem);
            }
            if let Some(reader) = &self.readers[i] {
                reader.inject(&mut h, &mut addresses);
            }
            b.forward(&mut h, &mut tile, &mut v0, false);
        }
        let h = norm(&h, &self.final_norm);
        let pointers = self
            .pointer
            .as_ref()
            .map_or_else(Vec::new, |p| p.forward(&h, &mut tile));
        Features {
            h,
            pointers,
            addresses,
        }
    }
    pub fn draft(
        &self,
        caches: &mut [Cache],
        rows: &[Row],
        previous: &[f32],
        predict: bool,
    ) -> Result<Vec<f32>> {
        let mut tile = Tile {
            cfg: self.c,
            rope: &self.rope,
            rows,
            caches,
        };
        let draft = self
            .mtp
            .as_ref()
            .context("MTP is disabled in this checkpoint")?;
        Ok(draft.advance(&mut tile, self.emb, previous, predict))
    }
}
