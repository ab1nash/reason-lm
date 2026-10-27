use crate::ops::softmax;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

pub struct Sampler {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    rng: StdRng
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0;
    for token_id in 0..logits.len() {
        if logits[token_id] > logits[best_idx] {
            best_idx = token_id;
        }
    }
    best_idx as u32
}

impl Sampler {
    pub fn new(seed: u64) -> Self {
        Sampler {
            temperature: 0.72,
            top_k: 16,
            top_p: 0.8,
            rng: StdRng::seed_from_u64(seed)
        }
    }

    pub fn sample(&mut self, logits: &mut [f32]) -> u32 {
        if self.temperature <= 0.01 {
            return argmax(logits);
        }

        // top-k pruning
        let mut candidates: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        let highest_logit_first =
            |left: &(usize, f32), right: &(usize, f32)| right.1.total_cmp(&left.1);
        let keep_k = self.top_k.clamp(1, candidates.len());

        // this can panic on empty arrays, but logits is guaranteed to be non-empty
        candidates.select_nth_unstable_by(keep_k - 1, highest_logit_first);
        candidates.truncate(keep_k);
        candidates.sort_unstable_by(highest_logit_first);

        // Softmax over the top-k logits, after temperature.
        let mut probs: Vec<f32> = candidates.iter().map(|&(_, logit)| logit / self.temperature).collect();
        softmax(&mut probs);

        // Top-p: keep the best tokens until they cover top_p % of the probability.
        let mut keep_p = 0;
        let mut kept_prob = 0.0;
        for index in 0..probs.len() {
            kept_prob += probs[index];
            keep_p = index + 1;
            if kept_prob >= self.top_p {
                break;
            }
        }

        // pick one proportionate to probs (0.5 0.3, 0.5 gets picked about 60% of the time)
        // this whole proportionate sampling seems somewhat needless to me but oh well
        let target = self.rng.random::<f32>() * kept_prob;
        let mut running_prob = 0.0;
        for index in 0..keep_p {
            running_prob += probs[index];
            if running_prob >= target {
                return candidates[index].0 as u32;
            }
        }
        candidates[keep_p - 1].0 as u32
    }
}
