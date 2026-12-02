
use crate::weights::Matrix;

// rust typically optimizes code regardless of syntax.
// focus on readability.

// y = Wx + B
// we use an out param (y) instead of returning
// to reuse heap memory instead of manual alloc all
// the time.
pub fn linear(y: &mut [f32], w: &Matrix, b: Option<&[f32]>, x: &[f32]) {
    // doesnt run in prod builds. only for compile time tests
    debug_assert_eq!(x.len(), w.cols);
    debug_assert_eq!(y.len(), w.rows);
    // traverse by cols using chunks_exact()
    for (out_row_idx, row) in w.data.chunks_exact(w.cols).enumerate() {
        let dot: f32 = (0..w.cols).map(|col| row[col].to_f32() * x[col]).sum();
        // rustic way to handle optional values: by using a lambda
        y[out_row_idx] = dot + b.map_or(0.0, |b_arr| b_arr[out_row_idx]);
    }
}

// naive RMS of vector v
// optimize later for gpu:
// store running mean and set parallel lanes for outlier idxs
pub fn rmsnorm(y: &mut [f32], v: &[f32], gain: &[f32], eps: f32) {
    debug_assert_eq!(v.len(), y.len());
    debug_assert_eq!(v.len(), gain.len());
    let l2_norm: f32 = (eps + v.iter().map(|x| x*x ).sum::<f32>() / v.len() as f32).sqrt();
    for idx in 0..v.len() {
        y[idx] = v[idx] * gain[idx] / l2_norm;
    }
}

pub fn rmsnorm_in_place(values: &mut [f32], gain: &[f32], eps: f32) {
    debug_assert_eq!(values.len(), gain.len());
    let l2_norm: f32 = (eps + values.iter().map(|x| x*x).sum::<f32>() / values.len() as f32).sqrt();
    for idx in 0..values.len() {
        values[idx] = values[idx] * gain[idx] / l2_norm;
    }
}

// x * sigma(x)
// we need f32 for softmax and attn. aggregation
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

// exponent and normalize
// can be 2 loops instead of 3
// but we dont need much optim here
pub fn softmax(v: &mut [f32]) {
    let maxelem: f32 = v.iter().max_by(|a,b| a.total_cmp(b)).unwrap_or(&0.0).clone();
    let mut sum_elem: f32 = 0.0;
    for elem in v.iter_mut() {
        *elem = (*elem - maxelem).exp();
        sum_elem += *elem;
    }
    for elem in v.iter_mut() {
        *elem /= sum_elem;
    }
}

/// Applies rotary position embedding (RoPE) in place to one attention head.
///
/// RoPE is how the model learns where a token sits in the sequence: it
/// rotates the head's values by an angle that depends on the token's
/// position, so attention scores between q and k depend on how far apart
/// the two tokens are.
///
/// Call it once per head, on `q` and on `k`, after the q/k projections and
/// before attention. Do not apply it to `v`.
///
/// - `head`: one head's slice of q or k, so `Config::head_dim` values long
///   (must be even). Rotated in place.
/// - `pos`: absolute position of the token in the sequence, counting from 0.
///   During decoding this is the index of the new token, not 0.
/// - `theta`: the base frequency, `Config::rope_theta`.
///
/// Values are paired as `(head[j], head[j + head.len() / 2])`, the layout
/// Qwen2 (and Hugging Face's `rotate_half`) uses. Pairing neighbours
/// `(head[2j], head[2j + 1])` instead would give wrong results with Qwen
/// weights.
///
/// # Examples
///
/// Position 0 is a rotation by zero, so nothing changes. Any other position
/// rotates the values but keeps the head's length (L2 norm):
///
/// ```
/// # use loader::ops::rope;
/// let original = [1.0_f32, 2.0, 3.0, 4.0];
///
/// let mut at_start = original;
/// rope(&mut at_start, 0, 1_000_000.0);
/// assert_eq!(at_start, original);
///
/// let mut later = original;
/// rope(&mut later, 5, 1_000_000.0);
/// assert_ne!(later, original);
/// let norm = |values: &[f32]| values.iter().map(|value| value * value).sum::<f32>().sqrt();
/// assert!((norm(&later) - norm(&original)).abs() < 1e-5);
/// ```
// @model qwen2
pub fn rope(head: &mut [f32], pos: usize, theta: f32) {
    let half = head.len() / 2;
    for j in 0..half {
        let freq = theta.powf(-((2*j) as f32) / head.len() as f32);
        let (sine, cosine) = (freq * pos as f32).sin_cos();
        let (x,y) = (head[j], head[j+half]);
        head[j] = x * cosine - y * sine;
        head[j + half] = y * cosine + x * sine;
    }
}