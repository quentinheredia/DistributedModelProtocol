//! Stands in for llama.cpp's rpc-server: describes one device and accepts connections.

use std::{env, net::TcpListener};

fn main() {
    let args: Vec<String> = env::args().collect();
    let value = |flag: &str| {
        let position = args.iter().position(|arg| arg == flag).expect(flag);
        &args[position + 1]
    };
    eprintln!("Devices:");
    eprintln!("  CUDA0: NVIDIA GeForce RTX 4070 (12281 MiB, 11037 MiB free)");
    eprintln!("  transport      : TCP");
    let address = format!("{}:{}", value("--host"), value("--port"));
    for connection in TcpListener::bind(address).unwrap().incoming() {
        drop(connection);
    }
}
