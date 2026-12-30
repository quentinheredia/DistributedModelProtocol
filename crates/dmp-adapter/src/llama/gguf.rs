//! Reads what the solver needs from the header of a GGUF file, without loading weights.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufReader, Read, Seek},
    path::Path,
};

use dmp_core::ModelMetadata;
use thiserror::Error;

use super::{
    context::ContextOptions,
    estimate::{cache_bytes, compute_bytes, score_bytes},
};

const MAGIC: [u8; 4] = *b"GGUF";
/// Version 1 used 32-bit lengths and has not been written since 2023.
const SUPPORTED_VERSIONS: std::ops::RangeInclusive<u32> = 2..=3;
const DEFAULT_ALIGNMENT: u64 = 32;
/// Far above any real key, tensor name or model name, so that a damaged length cannot
/// exhaust memory.
const MAX_TEXT_BYTES: u64 = 64 * 1024;
/// Enough for one number per layer. Longer lists describe the vocabulary.
const MAX_LIST_ITEMS: u64 = 4096;

#[derive(Debug, Error)]
pub enum GgufError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error("not a GGUF file")]
    NotGguf,
    #[error("GGUF version {0} is not supported")]
    UnsupportedVersion(u32),
    #[error("the file is damaged: {0}")]
    Damaged(&'static str),
    #[error("it has no {0:?} entry")]
    MissingKey(String),
    #[error("it is one part of a split model, which cannot be read yet")]
    Split,
}

/// Reads what the solver needs to know about a model file that runs with these options.
pub fn read_metadata(path: &Path, context: &ContextOptions) -> Result<ModelMetadata, GgufError> {
    let file = File::open(path)?;
    let length = file.metadata()?.len();
    let metadata = parse(BufReader::new(file), length, context)?;
    Ok(ModelMetadata {
        model_id: if metadata.model_id.is_empty() {
            path.file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
                .unwrap_or_default()
        } else {
            metadata.model_id
        },
        ..metadata
    })
}

enum Value {
    Integer(u64),
    Integers(Vec<u64>),
    Text(String),
    /// Of a type that is not needed here.
    Other,
}

/// The entries that describe how a model is built, whose keys start with its architecture.
pub(super) struct Architecture<'a> {
    name: String,
    entries: &'a BTreeMap<String, Value>,
}

impl Architecture<'_> {
    fn value(&self, key: &str) -> Option<&Value> {
        self.entries.get(&format!("{}.{key}", self.name))
    }

    pub(super) fn integer(&self, key: &str) -> Option<u64> {
        match self.value(key)? {
            Value::Integer(value) => Some(*value),
            _ => None,
        }
    }

    pub(super) fn required(&self, key: &str) -> Result<u64, GgufError> {
        self.integer(key)
            .ok_or_else(|| GgufError::MissingKey(format!("{}.{key}", self.name)))
    }

    /// Reads an entry that is either one number for all layers or a list with one for each.
    pub(super) fn per_layer(&self, key: &str, layer: u32) -> Option<u64> {
        match self.value(key)? {
            Value::Integer(value) => Some(*value),
            Value::Integers(values) => values.get(layer as usize).copied(),
            _ => None,
        }
    }

    /// Like `per_layer`, for the layer with the largest number.
    pub(super) fn largest(&self, key: &str) -> Option<u64> {
        match self.value(key)? {
            Value::Integer(value) => Some(*value),
            Value::Integers(values) => values.iter().max().copied(),
            _ => None,
        }
    }
}

/// Leaves `model_id` empty if the file does not name the model.
fn parse(
    mut input: impl Read + Seek,
    file_length: u64,
    context: &ContextOptions,
) -> Result<ModelMetadata, GgufError> {
    let mut magic = [0; 4];
    input.read_exact(&mut magic)?;
    if magic != MAGIC {
        return Err(GgufError::NotGguf);
    }
    let version = read_u32(&mut input)?;
    if !SUPPORTED_VERSIONS.contains(&version) {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = read_u64(&mut input)?;
    let entry_count = read_u64(&mut input)?;

    let mut entries = BTreeMap::new();
    for _ in 0..entry_count {
        let key = read_text(&mut input)?;
        let value_type = read_u32(&mut input)?;
        let value = read_value(&mut input, value_type)?;
        entries.insert(key, value);
    }
    let integer = |key: &str| match entries.get(key) {
        Some(Value::Integer(value)) => Some(*value),
        _ => None,
    };
    let text = |key: &str| match entries.get(key) {
        Some(Value::Text(value)) => Some(value.clone()),
        _ => None,
    };
    if integer("split.count").is_some_and(|parts| parts > 1) {
        return Err(GgufError::Split);
    }
    let architecture = Architecture {
        name: text("general.architecture")
            .ok_or_else(|| GgufError::MissingKey("general.architecture".into()))?,
        entries: &entries,
    };
    let layer_count = architecture.required("block_count")?;

    let tensors = read_tensors(&mut input, tensor_count)?;
    let alignment = integer("general.alignment").unwrap_or(DEFAULT_ALIGNMENT);
    if alignment == 0 {
        return Err(GgufError::Damaged("the alignment is zero"));
    }
    let data_start = input
        .stream_position()?
        .checked_next_multiple_of(alignment)
        .ok_or(GgufError::Damaged("the alignment is too large"))?;
    let data_length = file_length
        .checked_sub(data_start)
        .ok_or(GgufError::Damaged("it ends before the weights"))?;

    let weights = add_up(tensors, data_length)?;

    // Every layer has tensors of its own, so this also limits what a damaged count can do.
    if layer_count != weights.layers.len() as u64 {
        return Err(GgufError::Damaged("it does not contain all its layers"));
    }
    let layer_bytes = weights
        .layers
        .iter()
        .map(|(layer, weights)| {
            Ok(weights.saturating_add(cache_bytes(&architecture, context, *layer)?))
        })
        .collect::<Result<_, GgufError>>()?;
    let vocabulary = weights.vocabulary;
    Ok(ModelMetadata {
        model_id: text("general.name").unwrap_or_default(),
        quantization_format: integer("general.file_type")
            .map_or_else(|| "unknown".into(), quantization_name),
        layer_bytes,
        output_bytes: weights.output.saturating_add(score_bytes(vocabulary)),
        worker_bytes: compute_bytes(&architecture, context)?,
    })
}

struct Tensor {
    name: String,
    /// Position within the weights.
    offset: u64,
    /// The size of its last dimension, which is the vocabulary for embeddings.
    rows: u64,
}

fn read_tensors(input: &mut impl Read, count: u64) -> Result<Vec<Tensor>, GgufError> {
    let mut tensors = Vec::new();
    for _ in 0..count {
        let name = read_text(input)?;
        let dimensions = read_u32(input)?;
        let mut rows = 0;
        for _ in 0..dimensions {
            rows = read_u64(input)?;
        }
        let _element_type = read_u32(input)?;
        let offset = read_u64(input)?;
        tensors.push(Tensor { name, offset, rows });
    }
    Ok(tensors)
}

/// Layer tensors are named like `blk.12.attn_q.weight`.
fn layer_of(tensor_name: &str) -> Option<u32> {
    let (layer, _) = tensor_name.strip_prefix("blk.")?.split_once('.')?;
    layer.parse().ok()
}

#[derive(Default)]
struct Weights {
    layers: BTreeMap<u32, u64>,
    /// Everything that is loaded along with the output layer.
    output: u64,
    vocabulary: u64,
}

/// Adds up tensor sizes. Each tensor runs to the start of the next one, which includes a few
/// bytes of padding but needs no knowledge of the element types.
fn add_up(mut tensors: Vec<Tensor>, data_length: u64) -> Result<Weights, GgufError> {
    const EMBEDDING: &str = "token_embd.weight";

    // Models without an output matrix use the embeddings for both. The input embeddings stay
    // on the Host, but the output layer then gets its own copy.
    let has_output_matrix = tensors.iter().any(|tensor| tensor.name == "output.weight");
    tensors.sort_unstable_by_key(|tensor| tensor.offset);
    let ends = tensors
        .iter()
        .skip(1)
        .map(|tensor| tensor.offset)
        .chain([data_length]);
    let mut weights = Weights::default();
    for (tensor, end) in tensors.iter().zip(ends) {
        let size = end
            .checked_sub(tensor.offset)
            .ok_or(GgufError::Damaged("weights are missing from the end"))?;
        if let Some(layer) = layer_of(&tensor.name) {
            *weights.layers.entry(layer).or_default() += size;
            continue;
        }
        if tensor.name == EMBEDDING {
            weights.vocabulary = tensor.rows;
            if has_output_matrix {
                continue;
            }
        }
        weights.output += size;
    }
    if weights.layers.is_empty() || weights.layers.values().any(|bytes| *bytes == 0) {
        return Err(GgufError::Damaged("a layer has no weights"));
    }
    Ok(weights)
}

fn read_value(input: &mut impl Read, value_type: u32) -> Result<Value, GgufError> {
    const TEXT: u32 = 8;
    const ARRAY: u32 = 9;
    Ok(match value_type {
        TEXT => {
            let length = read_u64(input)?;
            // Chat templates can be long, and are not needed.
            if length > MAX_TEXT_BYTES {
                skip(input, length)?;
                Value::Other
            } else {
                Value::Text(read_exact_text(input, length)?)
            }
        }
        ARRAY => {
            let element_type = read_u32(input)?;
            let count = read_u64(input)?;
            match element_type {
                TEXT => {
                    for _ in 0..count {
                        let length = read_u64(input)?;
                        skip(input, length)?;
                    }
                }
                0..=5 | 7 | 10 | 11 if count <= MAX_LIST_ITEMS => {
                    let values = (0..count).map(|_| read_integer(input, element_type));
                    return Ok(Value::Integers(values.collect::<Result<_, _>>()?));
                }
                _ => {
                    let bytes = scalar_size(element_type)?
                        .checked_mul(count)
                        .ok_or(GgufError::Damaged("an array is too long"))?;
                    skip(input, bytes)?;
                }
            }
            Value::Other
        }
        // Unsigned integers, and signed ones, which are never negative where they matter.
        0..=5 | 10 | 11 => Value::Integer(read_integer(input, value_type)?),
        _ => {
            skip(input, scalar_size(value_type)?)?;
            Value::Other
        }
    })
}

fn read_integer(input: &mut impl Read, value_type: u32) -> Result<u64, GgufError> {
    let size = scalar_size(value_type)? as usize;
    let mut bytes = [0; 8];
    input.read_exact(&mut bytes[..size])?;
    Ok(u64::from_le_bytes(bytes))
}

fn scalar_size(value_type: u32) -> Result<u64, GgufError> {
    match value_type {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        10..=12 => Ok(8),
        _ => Err(GgufError::Damaged("it uses an unknown value type")),
    }
}

fn read_text(input: &mut impl Read) -> Result<String, GgufError> {
    let length = read_u64(input)?;
    if length > MAX_TEXT_BYTES {
        return Err(GgufError::Damaged("a name is too long"));
    }
    read_exact_text(input, length)
}

fn read_exact_text(input: &mut impl Read, length: u64) -> Result<String, GgufError> {
    let mut bytes = vec![0; length as usize];
    input.read_exact(&mut bytes)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn read_u32(input: &mut impl Read) -> Result<u32, GgufError> {
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(input: &mut impl Read) -> Result<u64, GgufError> {
    let mut bytes = [0; 8];
    input.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn skip(input: &mut impl Read, length: u64) -> Result<(), GgufError> {
    let skipped = io::copy(&mut input.take(length), &mut io::sink())?;
    if skipped < length {
        return Err(GgufError::Damaged("the header is cut short"));
    }
    Ok(())
}

/// Names for llama.cpp's `llama_ftype` values that are in common use.
fn quantization_name(file_type: u64) -> String {
    match file_type {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        30 => "IQ4_XS",
        32 => "BF16",
        other => return format!("ftype-{other}"),
    }
    .into()
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::llama::CacheType;

    fn text(value: &str) -> Vec<u8> {
        [&(value.len() as u64).to_le_bytes(), value.as_bytes()].concat()
    }

    fn text_entry(key: &str, value: &str) -> Vec<u8> {
        [text(key), 8u32.to_le_bytes().to_vec(), text(value)].concat()
    }

    fn integer_entry(key: &str, value: u32) -> Vec<u8> {
        [
            text(key),
            4u32.to_le_bytes().to_vec(),
            value.to_le_bytes().to_vec(),
        ]
        .concat()
    }

    fn text_array_entry(key: &str, values: &[&str]) -> Vec<u8> {
        let mut bytes = text(key);
        bytes.extend(9u32.to_le_bytes());
        bytes.extend(8u32.to_le_bytes());
        bytes.extend((values.len() as u64).to_le_bytes());
        bytes.extend(values.iter().flat_map(|value| text(value)));
        bytes
    }

    fn integer_array_entry(key: &str, values: &[u32]) -> Vec<u8> {
        let mut bytes = text(key);
        bytes.extend(9u32.to_le_bytes());
        bytes.extend(4u32.to_le_bytes());
        bytes.extend((values.len() as u64).to_le_bytes());
        bytes.extend(values.iter().flat_map(|value| value.to_le_bytes()));
        bytes
    }

    /// Builds a file from entries and `(tensor name, size)` pairs.
    fn gguf(entries: &[Vec<u8>], tensors: &[(&str, u64)]) -> Vec<u8> {
        let mut file = MAGIC.to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend((tensors.len() as u64).to_le_bytes());
        file.extend((entries.len() as u64).to_le_bytes());
        file.extend(entries.concat());
        let mut offset = 0u64;
        for (name, size) in tensors {
            file.extend(text(name));
            file.extend(1u32.to_le_bytes());
            file.extend(size.to_le_bytes());
            file.extend(0u32.to_le_bytes());
            file.extend(offset.to_le_bytes());
            offset += size;
        }
        file.resize(file.len().next_multiple_of(32) + offset as usize, 0);
        file
    }

    fn typical_entries() -> Vec<Vec<u8>> {
        vec![
            text_entry("general.architecture", "llama"),
            text_entry("general.name", "Tiny"),
            text_array_entry("tokenizer.ggml.tokens", &["a", "bc"]),
            integer_entry("general.file_type", 15),
            integer_entry("llama.block_count", 2),
            integer_entry("llama.embedding_length", 64),
            integer_entry("llama.feed_forward_length", 256),
            integer_entry("llama.attention.head_count", 4),
            integer_entry("llama.attention.head_count_kv", 2),
        ]
    }

    /// Key and value for 2 heads of 16 numbers with 2 bytes each, for 1024 tokens.
    const TYPICAL_CACHE: u64 = 2 * (2 * 16) * 2 * 1024;

    const TENSORS: [(&str, u64); 5] = [
        ("token_embd.weight", 960),
        ("blk.0.attn_q.weight", 64),
        ("blk.0.ffn_up.weight", 32),
        ("blk.1.attn_q.weight", 128),
        ("output.weight", 640),
    ];

    const CONTEXT: ContextOptions = ContextOptions {
        size: 1024,
        cache_type: CacheType::F16,
        slots: 4,
    };

    fn parse_bytes(file: &[u8]) -> Result<ModelMetadata, GgufError> {
        parse(Cursor::new(file), file.len() as u64, &CONTEXT)
    }

    /// The estimated cache of each layer, for a model with these entries.
    fn caches(architecture: &str, entries: &[Vec<u8>]) -> Vec<u64> {
        let mut all = vec![
            text_entry("general.architecture", architecture),
            integer_entry(&format!("{architecture}.block_count"), 2),
        ];
        all.extend_from_slice(entries);
        let layers = parse_bytes(&gguf(&all, &TENSORS)).unwrap().layer_bytes;
        vec![layers[0] - 96, layers[1] - 128]
    }

    #[test]
    fn a_typical_file_is_described() {
        let model = parse_bytes(&gguf(&typical_entries(), &TENSORS)).unwrap();
        assert_eq!(model.model_id, "Tiny");
        assert_eq!(model.quantization_format, "Q4_K_M");
    }

    #[test]
    fn layers_need_their_weights_and_cache() {
        let model = parse_bytes(&gguf(&typical_entries(), &TENSORS)).unwrap();
        assert_eq!(model.layer_bytes, [96 + TYPICAL_CACHE, 128 + TYPICAL_CACHE]);
    }

    #[test]
    fn the_cache_follows_the_context_options() {
        let file = gguf(&typical_entries(), &TENSORS);
        let cache = |context: ContextOptions| {
            parse(Cursor::new(&file), file.len() as u64, &context)
                .unwrap()
                .layer_bytes[0]
                - 96
        };
        let larger = ContextOptions {
            size: 2000,
            ..CONTEXT
        };
        assert_eq!(cache(larger), 2 * TYPICAL_CACHE, "rounded up to 2048");
        let quantized = ContextOptions {
            cache_type: CacheType::Q8_0,
            ..CONTEXT
        };
        assert_eq!(cache(quantized), TYPICAL_CACHE * 34 / 64);
    }

    #[test]
    fn stated_head_lengths_replace_the_usual_ones() {
        let caches = caches(
            "gemma",
            &[
                integer_entry("gemma.embedding_length", 64),
                integer_entry("gemma.attention.head_count", 4),
                integer_entry("gemma.attention.key_length", 100),
                integer_entry("gemma.attention.value_length", 50),
                integer_entry("gemma.attention.value_length_swa", 60),
            ],
        );
        assert_eq!(caches, [4 * (100 + 60) * 2 * 1024; 2]);
    }

    #[test]
    fn hybrid_layers_are_counted_one_by_one() {
        let caches = caches(
            "lfm3",
            &[
                integer_entry("lfm3.embedding_length", 64),
                integer_entry("lfm3.attention.head_count", 4),
                integer_array_entry("lfm3.attention.head_count_kv", &[0, 2]),
                integer_entry("lfm3.shortconv.l_cache", 7),
            ],
        );
        // 6 columns of 64 floats for each of the 4 slots.
        let state = 6 * 64 * 4 * 4;
        assert_eq!(caches, [state, TYPICAL_CACHE + state]);
    }

    #[test]
    fn mamba_layers_have_a_state_that_ignores_the_context_size() {
        let caches = caches(
            "mamba",
            &[
                integer_entry("mamba.embedding_length", 64),
                integer_entry("mamba.attention.head_count", 0),
                integer_entry("mamba.ssm.inner_size", 128),
                integer_entry("mamba.ssm.state_size", 16),
                integer_entry("mamba.ssm.conv_kernel", 4),
            ],
        );
        assert_eq!(caches, [(3 * 128 + 16 * 128) * 4 * 4; 2]);
    }

    #[test]
    fn unknown_kinds_of_layers_count_as_full_attention() {
        let caches = caches(
            "novel",
            &[
                integer_entry("novel.embedding_length", 64),
                integer_entry("novel.attention.head_count", 4),
                integer_array_entry("novel.attention.head_count_kv", &[0, 2]),
            ],
        );
        assert_eq!(caches, [2 * TYPICAL_CACHE, TYPICAL_CACHE]);
    }

    #[test]
    fn the_output_matrix_and_scores_are_extra() {
        let model = parse_bytes(&gguf(&typical_entries(), &TENSORS)).unwrap();
        let vocabulary = 960;
        assert_eq!(model.output_bytes, 640 + vocabulary * 512 * 4);
    }

    #[test]
    fn shared_embeddings_are_copied_for_the_output() {
        let model = parse_bytes(&gguf(&typical_entries(), &TENSORS[..4])).unwrap();
        assert_eq!(model.output_bytes, 960 + 960 * 512 * 4);
    }

    #[test]
    fn a_layer_without_weights_is_refused() {
        assert!(matches!(
            parse_bytes(&gguf(&typical_entries(), &TENSORS[..3])),
            Err(GgufError::Damaged(_))
        ));
    }

    #[test]
    fn a_missing_width_is_an_error() {
        let mut entries = typical_entries();
        entries.retain(|entry| !entry.starts_with(&text("llama.embedding_length")));
        assert!(matches!(
            parse_bytes(&gguf(&entries, &TENSORS)),
            Err(GgufError::MissingKey(key)) if key == "llama.embedding_length"
        ));
    }

    #[test]
    fn absurd_numbers_do_not_overflow() {
        let mut entries = typical_entries();
        for key in [
            "embedding_length",
            "feed_forward_length",
            "attention.head_count_kv",
        ] {
            entries.push(integer_entry(&format!("llama.{key}"), u32::MAX));
        }
        let model = parse_bytes(&gguf(&entries, &TENSORS)).unwrap();
        assert!(model.layer_bytes[0] > u64::from(u32::MAX));
    }

    #[test]
    fn a_file_cut_short_anywhere_is_an_error() {
        let file = gguf(&typical_entries(), &TENSORS);
        let weights_of_last_tensor = 640;
        for length in 0..file.len() - weights_of_last_tensor {
            assert!(parse_bytes(&file[..length]).is_err(), "{length} bytes");
        }
    }

    #[test]
    fn absurd_lengths_are_refused_without_allocating() {
        let mut file = gguf(&typical_entries(), &TENSORS);
        let first_key_length = 4 + 4 + 8 + 8;
        file[first_key_length..first_key_length + 8].fill(0xff);
        assert!(matches!(parse_bytes(&file), Err(GgufError::Damaged(_))));
    }

    #[test]
    fn split_models_are_refused() {
        let mut entries = typical_entries();
        entries.push(integer_entry("split.count", 3));
        assert!(matches!(
            parse_bytes(&gguf(&entries, &TENSORS)),
            Err(GgufError::Split)
        ));
    }

    #[test]
    fn other_files_are_refused() {
        assert!(matches!(
            parse_bytes(b"PK\x03\x04 something else"),
            Err(GgufError::NotGguf)
        ));
    }
}
