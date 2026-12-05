//! Goal: Implement lightweight control-plane liveness and LLT update messages.
//! Required functions: start UDP heartbeat/gossip listener on a 5 second interval,
//! detect dropped or sleeping nodes, and trigger LLT recalculation.
