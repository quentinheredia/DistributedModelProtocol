//! Reads what the solver needs from the header of a GGUF file, without loading weights.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufReader, Read, Seek},
    path::Path,
};

use dmp_core::ModelMetadata;
use thiserror::Error;

const MAGIC: [u8; 4] = *b"GGUF";
/// Version 1 used 32-bit lengths and has not been written since 2023.
const SUPPORTED_VERSIONS: std::ops::RangeInclusive<u32> = 2..=3;
const DEFAULT_ALIGNMENT: u64 = 32;
/// Far above any real key, tensor name or model name, so that a damaged length cannot
/// exhaust memory.
const MAX_TEXT_BYTES: u64 = 64 * 1024;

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

/// Reads the layer count and size from a model file.
///
/// `bytes_per_layer` is the size of the largest layer, since the solver treats all layers
/// as equal and must not overfill a worker.
pub fn read_metadata(path: &Path) -> Result<ModelMetadata, GgufError> {
    let file = File::open(path)?;
    let length = file.metadata()?.len();
    let metadata = parse(BufReader::new(file), length)?;
    Ok(ModelMetadata {
        model_id: metadata.model_id.unwrap_or_else(|| {
            path.file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
                .unwrap_or_default()
        }),
        quantization_format: metadata.quantization_format,
        layer_count: metadata.layer_count,
        bytes_per_layer: metadata.bytes_per_layer,
    })
}

struct Header {
    model_id: Option<String>,
    quantization_format: String,
    layer_count: u32,
    bytes_per_layer: u64,
}

enum Value {
    Integer(u64),
    Text(String),
    /// Of a type that is not needed here.
    Other,
}

fn parse(mut input: impl Read + Seek, file_length: u64) -> Result<Header, GgufError> {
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
    let missing = |key: &str| GgufError::MissingKey(key.to_owned());
    let architecture =
        text("general.architecture").ok_or_else(|| missing("general.architecture"))?;
    let count_key = format!("{architecture}.block_count");
    let layer_count = integer(&count_key)
        .ok_or_else(|| missing(&count_key))?
        .try_into()
        .map_err(|_| GgufError::Damaged("the layer count is too large"))?;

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

    Ok(Header {
        model_id: text("general.name").filter(|name| !name.is_empty()),
        quantization_format: integer("general.file_type")
            .map_or_else(|| "unknown".into(), quantization_name),
        layer_count,
        bytes_per_layer: largest_layer(tensors, data_length)?,
    })
}

/// Returns the offset of each tensor within the weights, and the layer it belongs to.
fn read_tensors(input: &mut impl Read, count: u64) -> Result<Vec<(u64, Option<u32>)>, GgufError> {
    let mut tensors = Vec::new();
    for _ in 0..count {
        let name = read_text(input)?;
        let dimensions = read_u32(input)?;
        skip(input, u64::from(dimensions) * 8)?;
        let _element_type = read_u32(input)?;
        tensors.push((read_u64(input)?, layer_of(&name)));
    }
    Ok(tensors)
}

/// Layer tensors are named like `blk.12.attn_q.weight`.
fn layer_of(tensor_name: &str) -> Option<u32> {
    let (layer, _) = tensor_name.strip_prefix("blk.")?.split_once('.')?;
    layer.parse().ok()
}

/// Adds up tensor sizes per layer. Each tensor runs to the start of the next one, which
/// includes a few bytes of padding but needs no knowledge of the element types.
fn largest_layer(mut tensors: Vec<(u64, Option<u32>)>, data_length: u64) -> Result<u64, GgufError> {
    tensors.sort_unstable();
    let ends = tensors
        .iter()
        .skip(1)
        .map(|(offset, _)| *offset)
        .chain([data_length]);
    let mut layer_bytes: BTreeMap<u32, u64> = BTreeMap::new();
    for ((start, layer), end) in tensors.iter().zip(ends) {
        let size = end
            .checked_sub(*start)
            .ok_or(GgufError::Damaged("weights are missing from the end"))?;
        if let Some(layer) = layer {
            *layer_bytes.entry(*layer).or_default() += size;
        }
    }
    layer_bytes
        .into_values()
        .max()
        .filter(|bytes| *bytes > 0)
        .ok_or(GgufError::Damaged("it contains no layers"))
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
        0..=5 | 10 | 11 => {
            let size = scalar_size(value_type)? as usize;
            let mut bytes = [0; 8];
            input.read_exact(&mut bytes[..size])?;
            Value::Integer(u64::from_le_bytes(bytes))
        }
        _ => {
            skip(input, scalar_size(value_type)?)?;
            Value::Other
        }
    })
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
        ]
    }

    const TENSORS: [(&str, u64); 5] = [
        ("token_embd.weight", 960),
        ("blk.0.attn_q.weight", 64),
        ("blk.0.ffn_up.weight", 32),
        ("blk.1.attn_q.weight", 128),
        ("output.weight", 640),
    ];

    fn parse_bytes(file: &[u8]) -> Result<Header, GgufError> {
        parse(Cursor::new(file), file.len() as u64)
    }

    #[test]
    fn a_typical_file_is_described() {
        let header = parse_bytes(&gguf(&typical_entries(), &TENSORS)).unwrap();
        assert_eq!(header.model_id.as_deref(), Some("Tiny"));
        assert_eq!(header.quantization_format, "Q4_K_M");
        assert_eq!(header.layer_count, 2);
    }

    #[test]
    fn the_largest_layer_sets_the_size() {
        let header = parse_bytes(&gguf(&typical_entries(), &TENSORS)).unwrap();
        assert_eq!(header.bytes_per_layer, 128);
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
