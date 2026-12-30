//! Memory that llama.cpp needs besides the weights, estimated from the model's header.
//!
//! Wherever the header leaves room for doubt, the larger answer is used. The formulas follow
//! llama.cpp 1.2.0 with flash attention, which it turns on by itself where it can.

use super::{
    context::{ContextOptions, UBATCH_SIZE},
    gguf::{Architecture, GgufError},
};

/// llama.cpp rounds the size of the cache up to a multiple of this.
const CELL_PADDING: u64 = 256;
const BLOCK_VALUES: u64 = 32;
const FLOAT_BYTES: u64 = 4;

/// The part of the cache that belongs to one layer.
///
/// Attention keeps a key and a value per token of context. Recurrent and convolution layers
/// keep a state of fixed size per slot instead, and are marked by having no key/value heads.
/// Layers with a sliding window are counted as if they kept the whole context.
pub(super) fn cache_bytes(
    model: &Architecture,
    context: &ContextOptions,
    layer: u32,
) -> Result<u64, GgufError> {
    let embedding = model.required("embedding_length")?;
    let heads = model.per_layer("attention.head_count", layer).unwrap_or(0);
    let kv_heads = model
        .per_layer("attention.head_count_kv", layer)
        .unwrap_or(heads);
    let head_length = |key: &str| {
        let sliding = model.integer(&format!("{key}_swa")).unwrap_or(0);
        model
            .integer(key)
            .unwrap_or(embedding / heads.max(1))
            .max(sliding)
    };
    let values_per_head =
        head_length("attention.key_length").saturating_add(head_length("attention.value_length"));

    let state = state_values(model, embedding);
    let kv_heads = match (kv_heads, state) {
        // A kind of layer that is not known here: count it as full attention.
        (0, None) => heads.max(1),
        (kv_heads, _) => kv_heads,
    };
    let cells = u64::from(context.size).next_multiple_of(CELL_PADDING);
    let attention_bytes = cells
        .saturating_mul(kv_heads.saturating_mul(values_per_head))
        .div_ceil(BLOCK_VALUES)
        .saturating_mul(context.cache_type.block_bytes());
    // Some models use both kinds of memory in the same layer.
    let state_bytes = state
        .unwrap_or(0)
        .saturating_mul(FLOAT_BYTES * u64::from(context.slots));
    Ok(attention_bytes.saturating_add(state_bytes))
}

/// Size of the state that a non-attention layer keeps for each slot, for the kinds whose
/// size follows from the header: LFM's short convolutions, and Mamba.
fn state_values(model: &Architecture, embedding: u64) -> Option<u64> {
    if let Some(length) = model.integer("shortconv.l_cache") {
        return Some(embedding.saturating_mul(length.saturating_sub(1)));
    }
    let state = model.integer("ssm.state_size")?;
    let inner = model.integer("ssm.inner_size")?;
    let history = model.integer("ssm.conv_kernel")?.saturating_sub(1);
    let groups = model.integer("ssm.group_count").unwrap_or(0);
    let convolution =
        history.saturating_mul(inner.saturating_add(state.saturating_mul(2 * groups)));
    Some(convolution.saturating_add(state.saturating_mul(inner)))
}

/// Scratch memory for evaluating a batch, needed on every worker.
///
/// This has no exact formula. It is a bound on measured use: attention masks of about 8 bytes
/// for each token of the batch and each token of context, and intermediate results that grow
/// with the width of the layers.
pub(super) fn compute_bytes(
    model: &Architecture,
    context: &ContextOptions,
) -> Result<u64, GgufError> {
    const MASK_BYTES: u64 = 9;
    const INTERMEDIATE_RESULTS: u64 = 8;

    let embedding = model.required("embedding_length")?;
    let experts = model
        .integer("expert_feed_forward_length")
        .unwrap_or(0)
        .saturating_mul(model.integer("expert_used_count").unwrap_or(1));
    let feed_forward = model
        .largest("feed_forward_length")
        .unwrap_or(0)
        .max(experts)
        // Mixture-of-experts models may not state it, and Mamba has none.
        .max(embedding.saturating_mul(4));
    let cells = u64::from(context.size).next_multiple_of(CELL_PADDING);
    let per_token = embedding
        .saturating_add(feed_forward)
        .saturating_mul(INTERMEDIATE_RESULTS * FLOAT_BYTES)
        .saturating_add(cells * MASK_BYTES);
    Ok(per_token.saturating_mul(UBATCH_SIZE.into()))
}

/// Memory for the scores of every word in the vocabulary, for each token of a batch.
/// Newer versions of llama-server need less, as they score only the last token.
pub(super) fn score_bytes(vocabulary: u64) -> u64 {
    vocabulary.saturating_mul(u64::from(UBATCH_SIZE) * FLOAT_BYTES)
}
