use dmp_core::proto::LayerLocationTable;

/// More layers than any model has, which tells llama.cpp to offload all of them.
const ALL_LAYERS: &str = "999";

/// Translates a table into the llama.cpp options that place layers the same way.
///
/// Each Worker must offer exactly one device, which `rpc-server` does on a machine with
/// a single GPU or none. `--device` keeps the Host's own GPU out of the split.
pub fn split_flags(table: &LayerLocationTable) -> Vec<String> {
    let mut endpoints: Vec<&str> = Vec::new();
    let mut layers: Vec<u32> = Vec::new();
    for block in &table.pipeline {
        let count = block.end_layer - block.start_layer + 1;
        // A Worker's memory tiers are one device to llama.cpp, and always adjacent.
        if endpoints.last() == Some(&block.tensor_endpoint.as_str()) {
            *layers.last_mut().expect("one count per endpoint") += count;
        } else {
            endpoints.push(&block.tensor_endpoint);
            layers.push(count);
        }
    }
    // llama.cpp counts the output layer as one more, after all the others.
    if let Some(last) = layers.last_mut() {
        *last += 1;
    }
    let devices: Vec<String> = (0..endpoints.len()).map(|i| format!("RPC{i}")).collect();
    let split: Vec<String> = layers.iter().map(u32::to_string).collect();

    [
        ("--rpc", endpoints.join(",")),
        ("--device", devices.join(",")),
        ("--split-mode", "layer".into()),
        ("--tensor-split", split.join(",")),
        ("--n-gpu-layers", ALL_LAYERS.into()),
        // Otherwise llama.cpp may adjust the placement to its own memory estimate.
        ("--fit", "off".into()),
    ]
    .into_iter()
    .flat_map(|(flag, value)| [flag.to_owned(), value])
    .collect()
}

#[cfg(test)]
mod tests {
    use dmp_core::proto::LayerAssignment;

    use super::*;

    fn block(endpoint: &str, start_layer: u32, end_layer: u32) -> LayerAssignment {
        LayerAssignment {
            tensor_endpoint: endpoint.into(),
            start_layer,
            end_layer,
            ..Default::default()
        }
    }

    fn value_of(flag: &str, pipeline: Vec<LayerAssignment>) -> String {
        let flags = split_flags(&LayerLocationTable {
            pipeline,
            ..Default::default()
        });
        let position = flags.iter().position(|f| f == flag).unwrap();
        flags[position + 1].clone()
    }

    #[test]
    fn workers_are_listed_in_pipeline_order() {
        let pipeline = vec![block("b:1", 1, 20), block("a:1", 21, 24)];
        assert_eq!(value_of("--rpc", pipeline.clone()), "b:1,a:1");
        assert_eq!(value_of("--device", pipeline), "RPC0,RPC1");
    }

    #[test]
    fn the_output_layer_goes_to_the_last_worker() {
        let pipeline = vec![block("b:1", 1, 20), block("a:1", 21, 24)];
        assert_eq!(value_of("--tensor-split", pipeline), "20,5");
    }

    #[test]
    fn two_tiers_on_one_worker_are_one_device() {
        let pipeline = vec![block("a:1", 1, 5), block("a:1", 6, 8), block("b:1", 9, 9)];
        assert_eq!(value_of("--rpc", pipeline.clone()), "a:1,b:1");
        assert_eq!(value_of("--tensor-split", pipeline), "8,2");
    }
}
