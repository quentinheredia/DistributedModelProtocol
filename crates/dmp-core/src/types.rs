/// The model properties the solver needs to place layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelMetadata {
    pub model_id: String,
    /// For example `Q4_K_M` or `AWQ-4bit`.
    pub quantization_format: String,
    /// Memory each layer needs, in model order: its weights and its share of the cache.
    pub layer_bytes: Vec<u64>,
    /// Further memory on the worker that holds the last layer, which also computes the output.
    pub output_bytes: u64,
    /// Further memory on every worker that holds layers, such as compute buffers.
    pub worker_bytes: u64,
}
