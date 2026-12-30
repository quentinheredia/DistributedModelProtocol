use std::{env, error::Error, fs, path::PathBuf};

use prost::Message;

fn main() -> Result<(), Box<dyn Error>> {
    let proto_root = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?).join("../../proto");
    let schemas =
        ["telemetry", "control"].map(|name| proto_root.join(format!("dmp/v1/{name}.proto")));
    println!("cargo:rerun-if-changed={}", proto_root.display());

    // protox compiles the schema in pure Rust, so contributors do not need protoc.
    let descriptors = protox::compile(&schemas, [&proto_root])?;
    let descriptor_path = PathBuf::from(env::var("OUT_DIR")?).join("dmp_descriptor.bin");
    fs::write(&descriptor_path, descriptors.encode_to_vec())?;

    prost_build::Config::new()
        .file_descriptor_set_path(&descriptor_path)
        .skip_protoc_run()
        .compile_protos(&schemas, &[&proto_root])?;

    pbjson_build::Builder::new()
        .register_descriptors(&fs::read(&descriptor_path)?)?
        .preserve_proto_field_names()
        .build(&[".dmp.v1"])?;
    Ok(())
}
