use std::{fmt, str::FromStr};

/// Tokens that llama.cpp evaluates at once. Compute buffers grow with it.
pub(super) const UBATCH_SIZE: u32 = 512;

/// The llama-server settings that decide how much memory a model needs besides its weights.
///
/// The same values are used to plan the layers and to start llama-server, so that the two
/// cannot disagree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextOptions {
    /// Tokens kept in the cache, shared by all slots.
    pub size: u32,
    pub cache_type: CacheType,
    /// Requests that can be answered at the same time.
    pub slots: u32,
}

impl Default for ContextOptions {
    fn default() -> Self {
        Self {
            size: 4096,
            cache_type: CacheType::F16,
            slots: 4,
        }
    }
}

impl ContextOptions {
    pub fn flags(&self) -> Vec<String> {
        let cache_type = self.cache_type.to_string();
        [
            "--ctx-size",
            &self.size.to_string(),
            "--parallel",
            &self.slots.to_string(),
            // Without this, naming the number of slots would give each its own cache.
            "--kv-unified",
            "--ubatch-size",
            &UBATCH_SIZE.to_string(),
            "--cache-type-k",
            &cache_type,
            "--cache-type-v",
            &cache_type,
        ]
        .map(str::to_owned)
        .into()
    }
}

/// Number format of the cached keys and values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheType {
    F16,
    Q8_0,
    Q4_0,
}

impl CacheType {
    const ALL: [Self; 3] = [Self::F16, Self::Q8_0, Self::Q4_0];

    /// Bytes for 32 values, which is the size of a block in the quantized formats.
    pub(super) fn block_bytes(self) -> u64 {
        match self {
            Self::F16 => 64,
            Self::Q8_0 => 34,
            Self::Q4_0 => 18,
        }
    }
}

impl fmt::Display for CacheType {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        })
    }
}

impl FromStr for CacheType {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|cache_type| cache_type.to_string() == name)
            .ok_or_else(|| "expected f16, q8_0 or q4_0".into())
    }
}

/// llama-server options that would change memory use after the layers were planned.
const PLANNED_OPTIONS: [&str; 18] = [
    "-c",
    "--ctx-size",
    "-np",
    "--parallel",
    "-ctk",
    "--cache-type-k",
    "-ctv",
    "--cache-type-v",
    "-ub",
    "--ubatch-size",
    "-kvu",
    "--kv-unified",
    "-no-kvu",
    "--no-kv-unified",
    "--kv-unified-per-slot",
    "--swa-full",
    "-fa",
    "--flash-attn",
];

/// Returns the first option that must not be passed to llama-server directly, because DMP
/// plans memory for it.
pub fn planned_option(llama_args: &[String]) -> Option<&str> {
    llama_args.iter().map(String::as_str).find(|arg| {
        // llama.cpp accepts underscores in long options too.
        let name = if arg.starts_with("--") {
            arg.replace('_', "-")
        } else {
            (*arg).to_owned()
        };
        PLANNED_OPTIONS.contains(&name.as_str())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(args: &[&str]) -> Vec<String> {
        args.iter().map(|arg| (*arg).to_owned()).collect()
    }

    #[test]
    fn flags_carry_the_planned_values() {
        let options = ContextOptions {
            size: 8192,
            cache_type: CacheType::Q8_0,
            slots: 2,
        };
        assert_eq!(
            options.flags().join(" "),
            "--ctx-size 8192 --parallel 2 --kv-unified --ubatch-size 512 \
             --cache-type-k q8_0 --cache-type-v q8_0"
        );
    }

    #[test]
    fn options_that_change_memory_use_are_found() {
        for option in ["-c", "--ctx-size", "--ctx_size", "-fa", "--swa-full"] {
            let args = args(&["--port", "8080", option, "1"]);
            assert_eq!(planned_option(&args), Some(option));
        }
    }

    #[test]
    fn other_options_are_left_alone() {
        let args = args(&["--port", "8080", "--device", "RPC1,RPC0", "-lv", "5"]);
        assert_eq!(planned_option(&args), None);
    }

    #[test]
    fn cache_types_are_read_by_their_llama_cpp_names() {
        for cache_type in CacheType::ALL {
            assert_eq!(cache_type.to_string().parse(), Ok(cache_type));
        }
        assert!("f64".parse::<CacheType>().is_err());
    }
}
