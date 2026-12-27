//! KoraFlash v2 copy proposals, exact chain verification and KoraTree economics.
//!
//! The prefix ends in the pending token. Each verification commits A matching
//! proposals and **one** correction or bonus. Only these A + 1 new IDs advance
//! the stream. The full-prefix reference keeps all speculative state local.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use burn::tensor::Device;

use crate::config::{AmpPrecision, KoraConfig};
use crate::dynamics::KoraLoadStates;
use crate::generate::{GenerateConfig, Sampler, mixture_rows, prompt_window, token_tensor};
use crate::layers::{DocumentLayout, RopeTable};
use crate::model::KoraModel;

const COPY_LIMIT: usize = 8;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DraftProposal {
    pub tokens: Vec<u32>,
    /// Conditional child masses among sources with a successor (proposal 08, 3.1).
    /// The selected path is deterministic. These scores are not its sampling law.
    pub token_probs: Vec<f32>,
    /// Fraction of original evidence supporting the entire returned prefix.
    pub confidence: f32,
    pub match_len: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct WitnessCopyDrafter {
    pub min_match_len: usize,
    pub min_confidence: f32,
}

impl Default for WitnessCopyDrafter {
    fn default() -> Self {
        Self::new(1, 0.25)
    }
}

impl WitnessCopyDrafter {
    pub fn new(min_match_len: usize, min_confidence: f32) -> Self {
        assert!((0.0..=1.0).contains(&min_confidence));
        Self {
            min_match_len: min_match_len.max(1),
            min_confidence,
        }
    }

    /// Witness indices are zero-based in `context`. A position j supplies the
    /// pending ID, so the first copied ID is at j + 1. Weights may be retained
    /// posterior masses (their missing mass counts against confidence).
    /// With no usable hints, use exact counts at the longest matching order.
    pub fn propose(
        &self,
        context: &[u32],
        bos_id: u32,
        max_draft: usize,
        witness_sources: Option<&[(usize, f32)]>,
    ) -> DraftProposal {
        if max_draft == 0 {
            return DraftProposal::default();
        }
        let start = context
            .iter()
            .rposition(|&id| id == bos_id)
            .map_or(0, |i| i + 1);
        let doc = &context[start..];
        let min_n = self.min_match_len.max(1);
        let max_n = COPY_LIMIT.min(doc.len().saturating_sub(2));
        if max_n < min_n {
            return DraftProposal::default();
        }

        // The last ID is pending. No source span may read it, even on runs
        // of a single repeated ID. Earlier overlapping suffixes are legal.
        let history = &doc[..doc.len() - 1];
        let mut sources = Vec::new();
        for &(index, weight) in witness_sources.unwrap_or_default() {
            let Some(j) = index.checked_sub(start) else {
                continue;
            };
            if j < history.len() - 1
                && weight.is_finite()
                && weight > 0.0
                && doc[..=j].ends_with(&doc[doc.len() - min_n..])
            {
                sources.push((j + 1, f64::from(weight)));
            }
        }

        let mut match_len = min_n;
        if sources.is_empty() {
            for n in (min_n..=max_n).rev() {
                let key = &doc[doc.len() - n..];
                for (i, span) in history.windows(n + 1).enumerate() {
                    if span.starts_with(key) {
                        sources.push((i + n, 1.0));
                    }
                }
                if !sources.is_empty() {
                    match_len = n;
                    break;
                }
            }
        }
        if sources.is_empty() {
            return DraftProposal::default();
        }

        // A single path through the continuation trie needs just the surviving
        // positions. Merge all votes for a child before breaking ties by recency.
        let original = sources.iter().map(|&(_, w)| w).sum::<f64>().max(1.0);
        let mut proposal = DraftProposal::default();
        let mut children = HashMap::<u32, (f64, usize)>::new();
        for depth in 0..max_draft.min(COPY_LIMIT) {
            children.clear();
            let mut total = 0.0;
            for &(pos, weight) in &sources {
                if let Some(&id) = history.get(pos + depth) {
                    let (mass, last) = children.entry(id).or_default();
                    *mass += weight;
                    *last = (*last).max(pos);
                    total += weight;
                }
            }
            let Some((&id, &(mass, _))) = children
                .iter()
                .max_by(|(_, a), (_, b)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
            else {
                break;
            };
            let confidence = (mass / original) as f32;
            if confidence < self.min_confidence {
                break;
            }
            proposal.tokens.push(id);
            proposal.token_probs.push((mass / total) as f32);
            proposal.confidence = confidence;
            sources.retain(|&(pos, _)| history.get(pos + depth) == Some(&id));
        }
        if !proposal.tokens.is_empty() {
            // Hints may combine several suffix orders. Report the longest
            // suffix supporting the selected branch.
            proposal.match_len = (match_len..=max_n)
                .rev()
                .find(|&n| {
                    sources
                        .iter()
                        .any(|&(pos, _)| doc[..pos].ends_with(&doc[doc.len() - n..]))
                })
                .unwrap_or(match_len);
        }
        proposal
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyResult {
    pub accepted_draft: usize,
    pub emitted_tokens: Vec<u32>,
    pub all_accepted: bool,
}

/// Lazily visit reached rows only. A rejected suffix consumes no random draws.
fn verify_chain(
    draft: &[u32],
    target: &[Vec<f32>],
    mut decide: impl FnMut(usize, &[f32]) -> u32,
) -> VerifyResult {
    assert_eq!(target.len(), draft.len() + 1, "expected D + 1 target rows");
    let mut emitted_tokens = Vec::with_capacity(target.len());
    for (i, row) in target.iter().enumerate() {
        let token = decide(i, row);
        emitted_tokens.push(token);
        if draft.get(i) != Some(&token) {
            return VerifyResult {
                accepted_draft: i,
                emitted_tokens,
                all_accepted: i == draft.len(),
            };
        }
    }
    unreachable!("the final row always emits a bonus")
}

/// Use the ordinary decoder's smallest-ID tie rule, including on the bonus.
pub fn verify_draft_greedy(draft_tokens: &[u32], target_dists: &[Vec<f32>]) -> VerifyResult {
    let options = GenerateConfig {
        temperature: 0.0,
        ..Default::default()
    };
    let mut sampler = Sampler::new(0);
    verify_chain(draft_tokens, target_dists, |_, row| {
        sampler.sample(row, &options)
    })
}

fn probability_mass(row: &[f32]) -> f64 {
    let mut sum = 0.0;
    for &p in row {
        assert!(p.is_finite() && p >= 0.0, "invalid probability");
        sum += f64::from(p);
    }
    assert!(sum > 0.0, "empty distribution");
    sum
}

fn uniform(sampler: &mut Sampler) -> f64 {
    (sampler.next() >> 11) as f64 / (1u64 << 53) as f64
}

/// Leviathan / Chen sampling for proposals **drawn from** the supplied Q rows.
/// Both laws must already incorporate serving filters. Normalize in f64 before
/// taking differences so FP32 row-sum drift cannot bias the residual.
pub fn verify_draft_stochastic(
    draft_tokens: &[u32],
    draft_dists: &[Vec<f32>],
    target_dists: &[Vec<f32>],
    rng_seed: u64,
) -> VerifyResult {
    assert_eq!(
        draft_dists.len(),
        draft_tokens.len(),
        "expected D draft rows"
    );
    let mut sampler = Sampler::new(rng_seed);
    verify_chain(draft_tokens, target_dists, |i, p| {
        let Some(&token) = draft_tokens.get(i) else {
            return sampler.sample(p, &GenerateConfig::default());
        };
        let q = &draft_dists[i];
        assert_eq!(p.len(), q.len(), "vocabulary mismatch");
        let y = token as usize;
        let p_sum = probability_mass(p);
        let q_sum = probability_mass(q);
        assert!(y < q.len() && q[y] > 0.0, "proposal outside draft support");
        let py = f64::from(p[y]) / p_sum;
        let qy = f64::from(q[y]) / q_sum;
        if py >= qy || uniform(&mut sampler) < py / qy {
            return token;
        }

        // At rejection P(y) < Q(y), so y has zero residual probability.
        let residual = |j: usize| (f64::from(p[j]) / p_sum - f64::from(q[j]) / q_sum).max(0.0);
        let mut sum = 0.0;
        let mut peak = 0;
        let mut peak_mass = 0.0;
        for j in 0..p.len() {
            let mass = residual(j);
            sum += mass;
            if mass > peak_mass {
                peak = j;
                peak_mass = mass;
            }
        }
        if sum > f64::EPSILON {
            let mut draw = uniform(&mut sampler) * sum;
            for j in 0..p.len() {
                draw -= residual(j);
                if draw < 0.0 {
                    return j as u32;
                }
            }
        }
        // If normalization rounded away every positive difference, use the
        // largest target bin outside the rejected ID. Returning y here would
        // incorrectly mark it accepted and advance to an unreachable row.
        if sum == 0.0 {
            return (0..p.len())
                .filter(|&j| j != y)
                .max_by(|&a, &b| p[a].total_cmp(&p[b]))
                .expect("rejection requires another target token") as u32;
        }
        // Tiny residuals or a final rounding gap take the largest positive bin.
        peak as u32
    })
}

/// A score is read-only with respect to the committed prefix. Row i is the
/// next-token law after prefix + draft[..i], including the single row at D=0.
pub trait SpeculativeTarget {
    fn score_positions(&mut self, prefix: &[u32], draft: &[u32]) -> Vec<Vec<f32>>;

    /// The runner shortens proposals before the first window eviction.
    fn context_limit(&self) -> usize {
        usize::MAX
    }

    /// Optional corrected source masses for the pending ID in this exact
    /// prefix window. Targets exposing only vocabulary probabilities omit it.
    fn witness_sources(&self, _prefix: &[u32]) -> Option<&[(usize, f32)]> {
        None
    }
}

/// Causal reference scorer. One trunk pass scores every requested column
/// inside a window, using the same raw Witness predecessors as KoraGenerator.
pub struct FullPrefixTarget<'a> {
    pub model: &'a KoraModel,
    pub loads: &'a KoraLoadStates,
    pub cfg: &'a KoraConfig,
    pub rope: &'a RopeTable,
    pub amp: AmpPrecision,
    pub device: &'a Device,
}

impl<'a> FullPrefixTarget<'a> {
    pub fn new(
        model: &'a KoraModel,
        loads: &'a KoraLoadStates,
        cfg: &'a KoraConfig,
        rope: &'a RopeTable,
        amp: AmpPrecision,
        device: &'a Device,
    ) -> Self {
        Self {
            model,
            loads,
            cfg,
            rope,
            amp,
            device,
        }
    }

    fn score_window(&self, ids: &[u32], first: usize) -> Vec<Vec<f32>> {
        let t = ids.len();
        assert!(ids.iter().all(|&id| (id as usize) < self.cfg.vocab));
        let layout = DocumentLayout::build(
            ids,
            ids,
            1,
            t,
            self.cfg.bos_id,
            self.cfg.vocab as u32,
            self.rope,
            self.device,
        );
        let (h, ..) = self.model.forward_features(
            token_tensor(ids, 1, self.device),
            &layout,
            self.loads,
            None,
            0.0,
            false,
            self.amp,
        );
        let cols: Vec<_> = (first..t).collect();
        let (probs, _) = mixture_rows(self.model, h, &layout, &cols, self.amp);
        let flat = probs.into_data().try_to_vec::<f32>().unwrap();
        if cols.len() == 1 {
            return vec![flat];
        }
        flat.chunks_exact(self.model.output_vocab)
            .map(<[f32]>::to_vec)
            .collect()
    }
}

impl SpeculativeTarget for FullPrefixTarget<'_> {
    fn context_limit(&self) -> usize {
        self.cfg.context
    }

    fn score_positions(&mut self, prefix: &[u32], draft: &[u32]) -> Vec<Vec<f32>> {
        let prefix = prompt_window(self.cfg, prefix);
        if draft.is_empty() {
            return self.score_window(prefix, prefix.len() - 1);
        }
        let mut ids = Vec::with_capacity(prefix.len() + draft.len());
        ids.extend_from_slice(prefix);
        ids.extend_from_slice(draft);
        let end = ids.len().min(self.cfg.context);
        let mut rows = self.score_window(&ids[..end], prefix.len() - 1);
        // Direct callers can supply a draft spanning an eviction. Rebuild the
        // surviving window for each such row, just like KoraKvCache::decode_step.
        // The runner caps D up front so it always uses one forward per call.
        for last in end..ids.len() {
            let window = prompt_window(self.cfg, &ids[..=last]);
            rows.extend(self.score_window(window, window.len() - 1));
        }
        rows
    }
}

#[derive(Clone, Debug)]
pub struct SpeculativeConfig {
    pub max_draft_len: usize,
    pub min_match_len: usize,
    pub min_confidence: f32,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        let options = GenerateConfig::default();
        let drafter = WitnessCopyDrafter::default();
        Self {
            max_draft_len: COPY_LIMIT,
            min_match_len: drafter.min_match_len,
            min_confidence: drafter.min_confidence,
            temperature: options.temperature,
            top_k: options.top_k,
            top_p: options.top_p,
            seed: options.seed,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpeculativeStats {
    pub total_tokens_emitted: usize,
    pub target_forward_calls: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
    pub mean_tokens_per_call: f64,
    pub acceptance_rate: f64,
}

/// Return newly generated IDs only. An empty prompt starts at an implicit BOS.
/// For a deterministic copy proposal, comparing with one ordinary draw is
/// exactly the point-mass acceptance law and also preserves the sampler seed.
pub fn generate_speculative<T: SpeculativeTarget>(
    target: &mut T,
    prompt: &[u32],
    bos_id: u32,
    max_new_tokens: usize,
    cfg: &SpeculativeConfig,
) -> (Vec<u32>, SpeculativeStats) {
    let mut stats = SpeculativeStats::default();
    let options = GenerateConfig {
        max_new_tokens,
        temperature: cfg.temperature,
        top_k: cfg.top_k,
        top_p: cfg.top_p,
        seed: cfg.seed,
        stop_ids: Vec::new(),
    };
    let mut sampler = Sampler::new(cfg.seed);
    let drafter = WitnessCopyDrafter::new(cfg.min_match_len, cfg.min_confidence);
    let mut ids = prompt.to_vec();
    if ids.is_empty() {
        ids.push(bos_id);
    }
    let start = ids.len();
    let context = target.context_limit();
    assert!(context > 0, "empty context");
    while stats.total_tokens_emitted < max_new_tokens {
        let prefix = &ids[ids.len().saturating_sub(context)..];
        let remaining = max_new_tokens - stats.total_tokens_emitted;
        let limit = cfg
            .max_draft_len
            .min(remaining - 1)
            .min(context - prefix.len());
        let draft = if limit == 0 {
            DraftProposal::default()
        } else {
            drafter.propose(prefix, bos_id, limit, target.witness_sources(prefix))
        };
        let rows = target.score_positions(prefix, &draft.tokens);
        let verified = verify_chain(&draft.tokens, &rows, |_, row| sampler.sample(row, &options));
        ids.extend_from_slice(&verified.emitted_tokens);
        stats.target_forward_calls += 1;
        stats.total_drafted += draft.tokens.len();
        stats.total_accepted += verified.accepted_draft;
        stats.total_tokens_emitted += verified.emitted_tokens.len();
    }
    stats.mean_tokens_per_call =
        stats.total_tokens_emitted as f64 / stats.target_forward_calls.max(1) as f64;
    stats.acceptance_rate = stats.total_accepted as f64 / stats.total_drafted.max(1) as f64;
    (ids.split_off(start), stats)
}

/// Analytical timing assumptions for one context/load bucket, in milliseconds.
/// The ordinary step costs t_base_ms. A speculative step adds a fixed draft
/// and overhead charge plus t_per_token_ms per distinct non-root verifier row.
#[derive(Clone, Debug)]
pub struct BackendCostModel {
    /// The named Vulkan preset also charges the tile jumps in proposal 08,
    /// section 5.3. All other names describe an affine cost curve.
    pub name: String,
    pub t_base_ms: f64,
    pub t_per_token_ms: f64,
    pub t_draft_ms: f64,
    pub t_overhead_ms: f64,
}

impl BackendCostModel {
    const VULKAN: &str = "Vulkan F16 510M (analytical, 8-row tiles)";

    /// Section 5.3's illustrative (1.05 + 0.36 m) on the 0.494 ms synthetic
    /// B1 time scale. The split of the fixed charge is illustrative too.
    pub fn cpu_avx512_q4_0_510m() -> Self {
        let step = 0.494;
        Self {
            name: "AVX-512 Q4_0 510M (analytical)".into(),
            t_base_ms: step,
            t_per_token_ms: 0.36 * step,
            t_draft_ms: 0.02 * step,
            t_overhead_ms: 0.03 * step,
        }
    }

    /// Section 5.3's illustrative (1.10 + 0.04 m + 0.32 floor(m/8)).
    /// The one-millisecond reference is a unit choice, not a GPU measurement.
    pub fn gpu_vulkan_f16_510m() -> Self {
        Self {
            name: Self::VULKAN.into(),
            t_base_ms: 1.0,
            t_per_token_ms: 0.04,
            t_draft_ms: 0.05,
            t_overhead_ms: 0.05,
        }
    }

    fn speculative_ms(&self, nodes: usize) -> f64 {
        let jumps = if self.name == Self::VULKAN {
            0.32 * self.t_base_ms * (nodes / 8) as f64
        } else {
            0.0
        };
        self.t_base_ms
            + self.t_draft_ms
            + self.t_overhead_ms
            + self.t_per_token_ms * nodes as f64
            + jumps
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreePolicyChoice {
    pub depth: usize,
    pub width: usize,
    pub expected_tokens_per_step: f64,
    pub expected_tok_per_sec: f64,
    pub speedup_vs_single: f64,
}

/// Optimize over all prefix-closed trees within the depth and fan-out bounds.
/// Under the geometric rank law, the best m nodes are the m largest path
/// masses. The implied width and depth describe a sparse tree, so charging
/// width * depth rows would give the wrong cost (proposal 08, 5.2).
pub fn optimize_kora_tree(
    cost: &BackendCostModel,
    alpha_accept: f64,
    max_depth: usize,
    max_width: usize,
) -> TreePolicyChoice {
    assert!((0.0..=1.0).contains(&alpha_accept));
    assert!(cost.t_base_ms.is_finite() && cost.t_base_ms > 0.0);
    assert!(
        [cost.t_per_token_ms, cost.t_draft_ms, cost.t_overhead_ms]
            .iter()
            .all(|&x| x.is_finite() && x >= 0.0)
    );
    let mut best = TreePolicyChoice {
        depth: 0,
        width: 0,
        expected_tokens_per_step: 1.0,
        expected_tok_per_sec: 1000.0 / cost.t_base_ms,
        speedup_vs_single: 1.0,
    };
    if max_depth == 0 || max_width == 0 || alpha_accept == 0.0 {
        return best;
    }
    let alpha = alpha_accept;
    let mut consider = |depth, width, progress: f64, nodes| {
        let time = cost.speculative_ms(nodes);
        let speedup = progress * cost.t_base_ms / time;
        if speedup > best.speedup_vs_single {
            best = TreePolicyChoice {
                depth,
                width,
                expected_tokens_per_step: progress,
                expected_tok_per_sec: 1000.0 * progress / time,
                speedup_vs_single: speedup,
            };
        }
        best.speedup_vs_single
    };

    if cost.name != BackendCostModel::VULKAN {
        if alpha == 1.0 {
            // A certain chain has a linear reward and affine cost.
            consider(max_depth, 1, 1.0 + max_depth as f64, max_depth);
            return best;
        }
        if cost.t_per_token_ms == 0.0 {
            // Every node is free after startup. Sum the full tree by level.
            let hit = -((max_width as f64) * (-alpha).ln_1p()).exp_m1();
            let progress = if hit == 1.0 {
                1.0 + max_depth as f64
            } else {
                -((1.0 + max_depth as f64) * hit.ln()).exp_m1() / (1.0 - hit)
            };
            consider(max_depth, max_width, progress, 1);
            return best;
        }
    }

    // Generate each path once, via its first child or its next sibling.
    // Nonnegative IEEE bits sort as unsigned integers. Equal masses prefer
    // shallower nodes and then earlier ranks. Keep multiplicities in the heap.
    let mut frontier = BinaryHeap::from([(alpha.to_bits(), Reverse(1usize), Reverse(1usize))]);
    let (mut depth, mut width, mut nodes) = (0, 0, 0);
    let mut progress = 1.0;
    let mut threshold = cost.t_per_token_ms / cost.t_base_ms;
    while let Some((bits, Reverse(d), Reverse(rank))) = frontier.pop() {
        let mass = f64::from_bits(bits);
        // Even ignoring every future tile jump, no later marginal gain can
        // beat the incumbent. A tile jump alone is never a stopping condition.
        if mass <= threshold {
            break;
        }
        nodes += 1;
        progress += mass;
        depth = depth.max(d);
        width = width.max(rank);
        let speed = consider(depth, width, progress, nodes);
        threshold = speed * cost.t_per_token_ms / cost.t_base_ms;
        if d < max_depth {
            frontier.push(((mass * alpha).to_bits(), Reverse(d + 1), Reverse(1)));
        }
        if rank < max_width && alpha < 1.0 {
            frontier.push((
                (mass * (1.0 - alpha)).to_bits(),
                Reverse(d),
                Reverse(rank + 1),
            ));
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ArchMode;
    use crate::generate::KoraGenerator;
    use crate::kbin::{KbinArchive, load_pytorch_weights};
    use std::path::Path;

    #[test]
    fn drafter_respects_multi_bos_isolation() {
        let drafter = WitnessCopyDrafter::default();
        let old = [0, 7, 8, 41, 42, 0, 0, 7, 8];
        for hints in [None, Some(&[(2, 1.0)][..])] {
            assert_eq!(drafter.propose(&old, 0, 8, hints), DraftProposal::default());
        }
        let context = [0, 7, 8, 41, 42, 0, 7, 8, 17, 18, 19, 7, 8];
        let draft = drafter.propose(&context, 0, 8, Some(&[(2, 1.0)]));
        assert_eq!(draft.tokens, [17, 18, 19, 7]);
        assert_eq!(draft.match_len, 2);
        assert_eq!(draft.token_probs, [1.0; 4]);
        for context in [&[][..], &[0], &[1, 2, 1, 0], &[1, 2, 2]] {
            assert!(drafter.propose(context, 0, 8, None).tokens.is_empty());
        }
    }

    #[test]
    fn drafter_merges_witness_aligned_continuations() {
        let context = [0, 7, 1, 2, 7, 1, 2, 7, 3, 4, 7, 3, 4, 7];
        let drafter = WitnessCopyDrafter::default();
        let plain = drafter.propose(&context, 0, 2, None);
        assert_eq!(plain.tokens, [3, 4]); // Two votes each, latest wins.
        let hints = [(1, 0.3), (4, 0.3), (7, 0.4), (8, 1.0), (usize::MAX, 1.0)];
        let draft = drafter.propose(&context, 0, 2, Some(&hints));
        assert_eq!(draft.tokens, [1, 2]);
        assert_eq!(draft.token_probs, [0.6, 1.0]);
        assert_eq!(draft.confidence, 0.6);
        let weak = [(1, 0.02)];
        assert!(
            drafter
                .propose(&context, 0, 2, Some(&weak))
                .tokens
                .is_empty()
        );
    }

    #[test]
    fn suffix_frequency_thresholds_and_longest_order() {
        let ctx = [7, 1, 8, 7, 1, 9, 7, 2, 6, 7];
        let drafter = WitnessCopyDrafter::new(1, 0.5);
        let draft = drafter.propose(&ctx, 0, 4, None);
        assert_eq!(draft.tokens, [1]);
        assert_eq!(draft.confidence, 2.0 / 3.0);
        assert!(
            WitnessCopyDrafter::new(2, 0.0)
                .propose(&ctx, 0, 4, None)
                .tokens
                .is_empty()
        );
        let ctx = [5, 7, 42, 43, 7, 21, 7, 21, 5, 7];
        assert_eq!(drafter.propose(&ctx, 0, 2, None).tokens, [42, 43]);
        let long = drafter.propose(&[7; 32], 0, usize::MAX, None);
        assert_eq!((long.match_len, long.tokens.len()), (8, 8));
    }

    #[test]
    fn verification_stops_at_each_rejection_depth_and_counts_one_bonus() {
        let tokens = [1, 1, 1];
        let q = vec![vec![0.0, 1.0]; tokens.len()];
        for accepted in 0..=tokens.len() {
            let mut rows = vec![vec![0.0, 1.0]; tokens.len() + 1];
            rows[accepted] = vec![1.0, 0.0];
            let greedy = verify_draft_greedy(&tokens, &rows);
            assert_eq!(greedy, verify_draft_stochastic(&tokens, &q, &rows, 7));
            assert_eq!(greedy.accepted_draft, accepted);
            assert_eq!(greedy.all_accepted, accepted == tokens.len());
            assert_eq!(greedy.emitted_tokens.len(), accepted + 1);
            assert_eq!(&greedy.emitted_tokens[..accepted], &tokens[..accepted]);
            assert_eq!(greedy.emitted_tokens[accepted], 0);
        }
        assert_eq!(
            verify_draft_greedy(&[], &[vec![0.5, 0.5]]).emitted_tokens,
            [0]
        );
        assert_eq!(
            verify_draft_stochastic(&[], &[], &[vec![0.0, 1.0]], 42).emitted_tokens,
            [1]
        );
    }

    #[test]
    fn rounded_residual_cannot_reaccept_the_rejected_token() {
        let rows = [vec![0.0, 1.0], vec![1.0, 0.0]];
        let result = verify_draft_stochastic(&[0], &[vec![1e-30, 1.0]], &rows, 7);
        assert_eq!(result.emitted_tokens, [1]);
        assert_eq!(result.accepted_draft, 0);
        assert!(!result.all_accepted);
    }

    #[test]
    fn runner_discards_rejected_suffix_and_resets_at_target_bos() {
        struct Hinted;
        impl SpeculativeTarget for Hinted {
            fn witness_sources(&self, _prefix: &[u32]) -> Option<&[(usize, f32)]> {
                Some(&[(1, 1.0)])
            }

            fn score_positions(&mut self, prefix: &[u32], draft: &[u32]) -> Vec<Vec<f32>> {
                let one_hot = |id: usize| {
                    let mut row = vec![0.0; 8];
                    row[id] = 1.0;
                    row
                };
                if prefix.len() == 8 {
                    // The hint beats the more recent branch [3, 4].
                    assert_eq!(draft, [1, 2, 7, 3]);
                    return [1, 0, 6, 6, 6].map(one_hot).to_vec();
                }
                assert!(draft.is_empty());
                assert_eq!(&prefix[8..10], &[1, 0]);
                vec![one_hot([7, 1, 2][prefix.len() - 10])]
            }
        }
        let prompt = [0, 7, 1, 2, 7, 3, 4, 7];
        let (ids, stats) =
            generate_speculative(&mut Hinted, &prompt, 0, 5, &SpeculativeConfig::default());
        assert_eq!(ids, [1, 0, 7, 1, 2]);
        assert_eq!(stats.total_drafted, 4);
        assert_eq!(stats.total_accepted, 1);
        assert_eq!(stats.acceptance_rate, 0.25);
        assert_eq!(stats.mean_tokens_per_call, 1.25);
    }

    #[test]
    fn stochastic_rejection_sampling_is_statistically_unbiased() {
        const N: usize = 50_000;
        let q = [vec![0.94, 0.01, 0.03, 0.02]];
        let p = [vec![0.025, 0.125, 0.30, 0.55], vec![0.0, 0.0, 0.0, 1.0]];
        let mut proposals = Sampler::new(4829);
        let mut seeds = Sampler::new(713);
        let mut counts = [0usize; 4];
        let mut accepted = 0;
        for _ in 0..N {
            let y = proposals.sample(&q[0], &GenerateConfig::default());
            let result = verify_draft_stochastic(&[y], &q, &p, seeds.next());
            counts[result.emitted_tokens[0] as usize] += 1;
            accepted += result.accepted_draft;
        }
        let tv = 0.5
            * counts
                .iter()
                .zip(&p[0])
                .map(|(&n, &prob)| (n as f64 / N as f64 - f64::from(prob)).abs())
                .sum::<f64>();
        println!("N={N}, histogram={counts:?}, TV={tv:.6}, accepted={accepted}");
        assert!(tv < 0.01);
        // The exact overlap is 0.025 + 0.01 + 0.03 + 0.02.
        assert!((accepted as f64 / N as f64 - 0.085).abs() < 0.01);
    }

    fn mini_model(vstack: bool, device: &Device) -> (KoraConfig, KoraModel, KoraLoadStates) {
        let mut cfg = KoraConfig::mini(ArchMode::Full).with_vstack(vstack);
        let file = if vstack {
            cfg.context = 64;
            cfg.kv = 2;
            cfg.mem = 32;
            cfg.enable_e2_sigreg = false;
            "mini_vstack_ref.kbin"
        } else {
            "mini_510m_ref.kbin"
        };
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("artifacts")
            .join(file);
        let mut model = KoraModel::new(&cfg, device);
        let mut loads = KoraLoadStates::new(&cfg, device);
        if path.is_file() {
            let archive = KbinArchive::load(&path).unwrap();
            load_pytorch_weights(&archive, &mut model, &mut loads, device);
        } else {
            device.seed(4829);
            model = KoraModel::new(&cfg, device);
            loads = KoraLoadStates::new(&cfg, device);
            if let Some(ptr) = model.pointer.as_mut() {
                // Clean checkouts omit ignored reference fixtures. Boost the copy gate
                // deterministically so the repeated prompt exercises live copy drafts.
                let boost = burn::tensor::Tensor::<1>::full([1], 6.0, device);
                ptr.gate.bias = Some(burn::module::Param::from_tensor(boost));
            }
        }
        (cfg, model, loads)
    }

    #[test]
    fn greedy_speculative_matches_autoregressive_bit_for_bit_on_mini_model() {
        let device = Device::flex();
        let prompt = [0, 68, 11, 0, 15, 17, 19, 15, 17, 19, 15, 17, 19, 15, 17];
        for vstack in [false, true] {
            let (cfg, model, loads) = mini_model(vstack, &device);
            let rope = RopeTable::new(&cfg);
            let mut target =
                FullPrefixTarget::new(&model, &loads, &cfg, &rope, AmpPrecision::F32, &device);
            let options = GenerateConfig {
                max_new_tokens: 12,
                temperature: 0.0,
                ..Default::default()
            };
            let baseline = KoraGenerator::generate(
                &model, &loads, &cfg, &rope, &prompt, &options, false, &device,
            );
            let spec = SpeculativeConfig {
                temperature: 0.0,
                ..Default::default()
            };
            let (ids, stats) = generate_speculative(
                &mut target,
                &prompt,
                cfg.bos_id,
                options.max_new_tokens,
                &spec,
            );
            println!("V_Stack={vstack}, ids={ids:?}, {stats:?}");
            assert_eq!(ids, baseline.generated_ids);
            assert!(stats.acceptance_rate > 0.0);
            assert_eq!(
                stats.total_tokens_emitted,
                stats.target_forward_calls + stats.total_accepted
            );
            assert_eq!(stats.total_tokens_emitted, options.max_new_tokens);
        }
    }

    #[test]
    fn seeded_generation_and_eviction_match_ordinary_sampling() {
        let device = Device::flex();
        let (mut cfg, model, loads) = mini_model(true, &device);
        cfg.context = 10;
        let rope = RopeTable::new(&cfg);
        let mut target =
            FullPrefixTarget::new(&model, &loads, &cfg, &rope, AmpPrecision::F32, &device);
        let options = GenerateConfig {
            max_new_tokens: 7,
            temperature: 0.91,
            top_k: 23,
            top_p: 0.87,
            seed: 9059,
            stop_ids: vec![],
        };
        let spec = SpeculativeConfig {
            temperature: options.temperature,
            top_k: options.top_k,
            top_p: options.top_p,
            seed: options.seed,
            ..Default::default()
        };
        let prompt = [0, 15, 17, 19, 15, 17, 19, 15];
        let baseline = KoraGenerator::generate(
            &model, &loads, &cfg, &rope, &prompt, &options, false, &device,
        );
        let (ids, stats) = generate_speculative(
            &mut target,
            &prompt,
            cfg.bos_id,
            options.max_new_tokens,
            &spec,
        );
        assert_eq!(ids, baseline.generated_ids);
        assert!(stats.total_drafted >= 2);
        assert_eq!(
            generate_speculative(&mut target, &[], cfg.bos_id, 0, &spec),
            (vec![], SpeculativeStats::default())
        );

        let draft = [17, 19, 0, 15];
        let rows = target.score_positions(&prompt, &draft);
        assert_eq!(rows.len(), draft.len() + 1);
        let mut prefix = prompt.to_vec();
        for (i, row) in rows.iter().enumerate() {
            let (expected, _) = KoraGenerator::next_token_probs(
                &model, &loads, &cfg, &rope, &prefix, false, &device,
            );
            assert!(row.iter().zip(expected).all(|(&x, y)| (x - y).abs() < 1e-5));
            if let Some(&next) = draft.get(i) {
                prefix.push(next);
            }
        }
    }

    #[test]
    fn kora_tree_selects_depth_zero_when_acceptance_too_low_and_scales_with_alpha() {
        let cpu = BackendCostModel::cpu_avx512_q4_0_510m();
        let gpu = BackendCostModel::gpu_vulkan_f16_510m();
        for backend in [&cpu, &gpu] {
            let low = optimize_kora_tree(backend, 0.01, 8, 8);
            assert_eq!((low.depth, low.width, low.speedup_vs_single), (0, 0, 1.0));
            assert_eq!(optimize_kora_tree(backend, 0.0, 8, 8), low);
            assert_eq!(optimize_kora_tree(backend, 0.9, 8, 0), low);
            let high = optimize_kora_tree(backend, 0.95, 8, 8);
            assert!(high.depth >= 2 && high.speedup_vs_single > 1.0);
        }
        // Proposal 08, section 5.3. GPU node eight crosses the first tile.
        let cpu_choice = optimize_kora_tree(&cpu, 0.70, 8, 8);
        let gpu_choice = optimize_kora_tree(&gpu, 0.70, 8, 8);
        assert_eq!((cpu_choice.depth, cpu_choice.width), (2, 1));
        assert_eq!((gpu_choice.depth, gpu_choice.width), (5, 2));
        assert!((cpu_choice.speedup_vs_single - 2.19 / 1.77).abs() < 1e-12);
        assert!((gpu_choice.speedup_vs_single - 3.29817 / 1.38).abs() < 1e-12);
        let perfect = optimize_kora_tree(&cpu, 1.0, 8, 8);
        assert_eq!(
            (
                perfect.depth,
                perfect.width,
                perfect.expected_tokens_per_step
            ),
            (8, 1, 9.0)
        );
    }

    #[test]
    fn kora_tree_matches_explicit_rank_masses_on_small_grids() {
        let cpu = BackendCostModel::cpu_avx512_q4_0_510m();
        let gpu = BackendCostModel::gpu_vulkan_f16_510m();
        let flat = BackendCostModel {
            t_per_token_ms: 0.0,
            ..cpu.clone()
        };
        for alpha in [0.01_f64, 0.3, 0.5, 0.7, 0.93, 1.0] {
            for width in 1..=4 {
                let mut nodes = Vec::new();
                let mut level = vec![1.0];
                for depth in 1..=5 {
                    let mut next = Vec::new();
                    for &mass in &level {
                        for rank in 0..width {
                            next.push(mass * alpha * (1.0 - alpha).powi(rank as i32));
                        }
                    }
                    level = next;
                    nodes.extend_from_slice(&level);
                    nodes.sort_unstable_by(|a, b| b.total_cmp(a));
                    for cost in [&cpu, &gpu, &flat] {
                        let mut progress = 1.0;
                        let mut best = 1.0_f64;
                        for (i, &mass) in nodes.iter().enumerate() {
                            progress += mass;
                            best = best.max(progress * cost.t_base_ms / cost.speculative_ms(i + 1));
                        }
                        let policy = optimize_kora_tree(cost, alpha, depth, width);
                        assert!((policy.speedup_vs_single - best).abs() < 1e-10);
                    }
                }
            }
        }
    }
}
