use dmp_core::proto::{ControlMessage, control_message::Body};
use prost::Message;

use crate::TransportError;

/// Stays under the 9216-byte limit that macOS puts on outgoing datagrams.
pub(crate) const MAX_DATAGRAM: usize = 8 * 1024;

pub(crate) fn encode(body: Body) -> Result<Vec<u8>, TransportError> {
    let bytes = ControlMessage { body: Some(body) }.encode_to_vec();
    if bytes.len() > MAX_DATAGRAM {
        return Err(TransportError::MessageTooLarge(bytes.len()));
    }
    Ok(bytes)
}

/// Returns `None` for anything that is not a control message, such as stray traffic.
pub(crate) fn decode(datagram: &[u8]) -> Option<Body> {
    ControlMessage::decode(datagram).ok()?.body
}
