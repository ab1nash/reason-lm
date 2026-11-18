use crate::error::{Error, Result};
use serde::Deserialize;
use std::path::Path;


#[derive(Debug, Deserialize)]
pub struct Config {
    pub model_type: String,
    pub vocab_size: usize,
    pub tie_word_embeddings: bool,
    // functional
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    // scaling
    //     residual stream width
    pub hidden_size: usize,
    //     depth 
    pub num_hidden_layers: usize,
    //     mlp width
    pub intermediate_size: usize,
    /// Number of K and V heads (grouped-query attention). Smaller than
    /// `num_attention_heads`, so several query heads share one KV head.
    /// K and V vectors are `num_key_value_heads * head_dim` long, narrower
    /// than the hidden vector.
    /// Qwen2.5-0.5B: 2 KV heads, 14 query heads.
    pub num_key_value_heads: usize,
    pub num_attention_heads: usize,
    /// Qwen3 states the head width (128); Qwen2 leaves it out, see `head_dim()`.
    #[serde(rename = "head_dim")]
    explicit_head_dim: Option<usize>
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let cfg: Config = serde_json::from_slice(&std::fs::read(path)?)?;
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        if self.model_type != "qwen2" && self.model_type != "qwen3" {
            return Err(Error::Shape(format!("model_type {} is not qwen2 or qwen3", self.model_type)));
        }
        if !self.tie_word_embeddings {
            return Err(Error::Shape("untied lm_head is not supported".into()));
        }
        if (self.explicit_head_dim.is_none() && self.hidden_size % self.num_attention_heads != 0)
            || self.num_attention_heads % self.num_key_value_heads != 0 
            {
                return Err(Error::Shape("attn or KV heads do not divide evenly".into()));
            }
        Ok(())
    }

    /// Returns the number of values each attention head works on.
    ///
    /// Qwen2 splits a token's hidden vector into equal chunks, one per
    /// query head, so this is `hidden_size / num_attention_heads`. Qwen3
    /// states it in config.json instead (128 for Qwen3-1.7B, whose 16 heads
    /// happen to fill the 2048 hidden values exactly). K and V heads use
    /// the same width.
    ///
    /// Use it when:
    ///
    /// - reshaping q/k/v from `[tokens, hidden]` to `[tokens, heads, head_dim]`
    /// - applying RoPE, which rotates each head's values as `head_dim / 2` pairs
    /// - scaling attention scores by `1 / sqrt(head_dim)`
    ///
    /// # Examples
    ///
    /// Qwen2.5-0.5B has a hidden size of 896 and 14 heads, so a token's 896
    /// values become 14 chunks of 64:
    ///
    /// ```
    /// # use reason_lm::config::Config;
    /// # let config: Config = serde_json::from_str(r#"{
    /// #     "model_type": "qwen2", "vocab_size": 151936, "tie_word_embeddings": true,
    /// #     "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "hidden_size": 896,
    /// #     "num_hidden_layers": 24, "intermediate_size": 4864,
    /// #     "num_key_value_heads": 2, "num_attention_heads": 14
    /// # }"#).unwrap();
    /// assert_eq!(config.head_dim(), 64);
    /// ```
    pub fn head_dim(&self) -> usize {
        self.explicit_head_dim.unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Width of the q vector and of the attention output, before `o_proj`:
    /// one `head_dim` chunk per query head.
    pub fn attention_width(&self) -> usize {
        self.num_attention_heads * self.head_dim()
    }

    /// Qwen2 adds a bias to the q, k and v projections; Qwen3 drops them.
    pub fn has_qkv_bias(&self) -> bool {
        self.model_type == "qwen2"
    }

    /// Qwen3 RMS-normalizes every q and k head before RoPE (QK-norm).
    pub fn has_qk_norm(&self) -> bool {
        self.model_type == "qwen3"
    }
    
    /// Returns how many query heads share a single KV head.
    ///
    /// There are more query heads than KV heads, so several query heads
    /// read the same K and V: `num_attention_heads / num_key_value_heads`.
    /// In attention, query head `q` reads KV head `q / group_size`.
    ///
    /// A group size of 1 is classic multi-head attention (every query has
    /// its own KV head). A group size of `num_attention_heads` is
    /// multi-query attention (one KV head for all).
    ///
    /// The division is exact because `Config::load` rejects configs where
    /// it is not.
    ///
    /// # Examples
    ///
    /// Qwen2.5-0.5B has 14 query heads and 2 KV heads, so query heads 0 to 6
    /// share KV head 0 and query heads 7 to 13 share KV head 1:
    ///
    /// ```
    /// # use reason_lm::config::Config;
    /// # let config: Config = serde_json::from_str(r#"{
    /// #     "model_type": "qwen2", "vocab_size": 151936, "tie_word_embeddings": true,
    /// #     "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "hidden_size": 896,
    /// #     "num_hidden_layers": 24, "intermediate_size": 4864,
    /// #     "num_key_value_heads": 2, "num_attention_heads": 14
    /// # }"#).unwrap();
    /// assert_eq!(config.group_size(), 7);
    /// assert_eq!(6 / config.group_size(), 0);
    /// assert_eq!(7 / config.group_size(), 1);
    /// ```
    pub fn group_size(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }
}