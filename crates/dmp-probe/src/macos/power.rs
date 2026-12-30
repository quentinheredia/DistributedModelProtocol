use super::command;
use crate::{Battery, ProbeError};

pub(crate) async fn battery() -> Result<Battery, ProbeError> {
    let output = command::run("/usr/bin/pmset", &["-g", "batt"]).await?;
    Ok(Battery {
        in_use: output.contains("'Battery Power'"),
        level_pct: battery_level(&output).unwrap_or(0),
    })
}

/// Reads the charge from `pmset -g batt`; desktops have no battery line.
fn battery_level(pmset: &str) -> Option<u32> {
    let (before, _) = pmset.split_once('%')?;
    before.split_whitespace().last()?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn battery_level_is_read_from_pmset() {
        let output = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t80%; AC attached;";
        assert_eq!(battery_level(output), Some(80));
    }

    #[test]
    fn a_desktop_has_no_battery_level() {
        assert_eq!(battery_level("Now drawing from 'AC Power'\n"), None);
    }
}
