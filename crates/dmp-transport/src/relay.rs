//! Goal: Forward pipeline activation tensors between Host and Workers.
//! Required functions: establish QUIC/TCP links, route W1 -> W2 -> Host pipeline traffic,
//! enforce network timeouts, and use bytes::Bytes/zero-copy framing.
