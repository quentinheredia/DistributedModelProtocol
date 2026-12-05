//! Goal: Integrate llama.cpp rpc-server and Host CLI processes.
//! Required functions: spawn rpc-server on a loopback port, bind tensor endpoints,
//! generate --rpc/--tensor-split flags, supervise processes, and drain streams.
