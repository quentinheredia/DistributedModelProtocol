/// A device that `rpc-server` offers, as it describes it when starting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RpcDevice {
    /// llama.cpp's name for it, such as `CUDA0`, `Vulkan1` or `CPU`.
    pub name: String,
    pub description: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
}

impl RpcDevice {
    pub fn is_cpu(&self) -> bool {
        self.name == "CPU"
    }

    /// Reads a line such as `  CUDA0: NVIDIA GeForce RTX 4070 (12281 MiB, 11037 MiB free)`.
    pub(super) fn parse(line: &str) -> Option<Self> {
        const BYTES_PER_MIB: u64 = 1024 * 1024;

        let (name, rest) = line.trim().split_once(": ")?;
        let (description, memory) = rest.strip_suffix(" MiB free)")?.rsplit_once(" (")?;
        let (total, free) = memory.split_once(" MiB, ")?;
        Some(Self {
            name: name.to_owned(),
            description: description.trim().to_owned(),
            total_bytes: total.parse::<u64>().ok()?.checked_mul(BYTES_PER_MIB)?,
            free_bytes: free.parse::<u64>().ok()?.checked_mul(BYTES_PER_MIB)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_lines_are_read() {
        let line = "  Vulkan0: AMD Radeon(TM) Graphics (RADV) (12281 MiB, 11037 MiB free)";
        let device = RpcDevice::parse(line).unwrap();
        assert_eq!(device.name, "Vulkan0");
        assert_eq!(device.description, "AMD Radeon(TM) Graphics (RADV)");
        assert_eq!(device.total_bytes, 12281 << 20);
        assert_eq!(device.free_bytes, 11037 << 20);
        assert!(!device.is_cpu());
    }

    #[test]
    fn other_output_is_not_a_device() {
        for line in [
            "Devices:",
            "  transport      : TCP",
            "  endpoint       : [::1]:50052",
        ] {
            assert_eq!(RpcDevice::parse(line), None, "{line}");
        }
    }
}
