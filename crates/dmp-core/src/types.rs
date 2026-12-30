/// The model properties the solver needs to place layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelMetadata {
    pub model_id: String,
    /// For example `Q4_K_M` or `AWQ-4bit`.
    pub quantization_format: String,
    pub layer_count: u32,
    /// Size of one quantized transformer layer. Layers are assumed to be uniform.
    pub bytes_per_layer: u64,
}
