//! Calls into Windows. This is the only module here allowed to use `unsafe`.
#![allow(unsafe_code)]

use std::{
    ffi::c_void,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    ptr,
    time::Instant,
};

use dmp_core::proto::WifiGeneration;
use windows::{
    Win32::{
        Foundation::HANDLE,
        Graphics::Dxgi::{
            CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
            DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3, IDXGIFactory1,
        },
        NetworkManagement::{
            IpHelper::{
                GetBestInterfaceEx, GetIfEntry2, ICMP_ECHO_REPLY, IF_TYPE_ETHERNET_CSMACD,
                IF_TYPE_IEEE80211, IF_TYPE_SOFTWARE_LOOPBACK, IcmpCloseHandle, IcmpCreateFile,
                IcmpSendEcho, MIB_IF_ROW2,
            },
            WiFi::{
                DOT11_PHY_TYPE, WLAN_CONNECTION_ATTRIBUTES, WlanCloseHandle, WlanFreeMemory,
                WlanOpenHandle, WlanQueryInterface, dot11_phy_type_eht, dot11_phy_type_he,
                dot11_phy_type_vht, wlan_intf_opcode_current_connection,
            },
        },
        Networking::WinSock::SOCKADDR_INET,
        System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS},
    },
    core::{GUID, HRESULT, Interface as _, Result},
};

use crate::Battery;

pub(super) struct GraphicsAdapter {
    pub(super) name: String,
    pub(super) dedicated_bytes: u64,
    pub(super) available_bytes: u64,
}

pub(super) fn graphics_adapters() -> Result<Vec<GraphicsAdapter>> {
    let mut found = Vec::new();
    // SAFETY: the interfaces are reference counted by the bindings, and every out
    // parameter points to a live local of the right type.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1()?;
        for index in 0.. {
            // Fails once `index` is past the last adapter.
            let Ok(adapter) = factory.EnumAdapters1(index) else {
                break;
            };
            let description = adapter.GetDesc1()?;
            if description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                continue;
            }
            let dedicated_bytes = description.DedicatedVideoMemory as u64;
            let mut usage = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            let queried = adapter.cast::<IDXGIAdapter3>().and_then(|adapter| {
                adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut usage)
            });
            found.push(GraphicsAdapter {
                name: text(&description.Description),
                dedicated_bytes,
                // The budget is what Windows lets one program use at the moment.
                available_bytes: match queried {
                    Ok(()) => usage.Budget.saturating_sub(usage.CurrentUsage),
                    Err(_) => dedicated_bytes,
                }
                .min(dedicated_bytes),
            });
        }
    }
    Ok(found)
}

fn text(utf16: &[u16]) -> String {
    let end = utf16.iter().position(|unit| *unit == 0);
    String::from_utf16_lossy(&utf16[..end.unwrap_or(utf16.len())])
        .trim()
        .to_owned()
}

pub(super) fn battery() -> Result<Battery> {
    const ON_BATTERY: u8 = 0;
    const UNKNOWN_LEVEL: u8 = 255;

    let mut status = SYSTEM_POWER_STATUS::default();
    // SAFETY: the pointer is to a live local of the right type.
    unsafe { GetSystemPowerStatus(&mut status)? };
    Ok(Battery {
        in_use: status.ACLineStatus == ON_BATTERY,
        level_pct: match status.BatteryLifePercent {
            UNKNOWN_LEVEL => 0,
            level => level.into(),
        },
    })
}

pub(super) enum InterfaceKind {
    Loopback,
    Ethernet,
    Wifi,
    Other,
}

pub(super) struct Interface {
    pub(super) kind: InterfaceKind,
    pub(super) transmit_bits_per_second: u64,
    pub(super) id: GUID,
}

/// Finds the interface that Windows would use to reach `remote`. Sends nothing.
pub(super) fn outgoing_interface(remote: IpAddr) -> Result<Interface> {
    let address = SOCKADDR_INET::from(SocketAddr::new(remote, 0));
    let mut row = MIB_IF_ROW2::default();
    // SAFETY: a SOCKADDR_INET may be passed as any kind of SOCKADDR, and all pointers are
    // to live locals.
    unsafe {
        let result = GetBestInterfaceEx(ptr::from_ref(&address).cast(), &mut row.InterfaceIndex);
        HRESULT::from_win32(result).ok()?;
        GetIfEntry2(&mut row).ok()?;
    }
    Ok(Interface {
        kind: match row.Type {
            IF_TYPE_SOFTWARE_LOOPBACK => InterfaceKind::Loopback,
            IF_TYPE_ETHERNET_CSMACD => InterfaceKind::Ethernet,
            IF_TYPE_IEEE80211 => InterfaceKind::Wifi,
            _ => InterfaceKind::Other,
        },
        // All ones means unknown.
        transmit_bits_per_second: match row.TransmitLinkSpeed {
            u64::MAX => 0,
            speed => speed,
        },
        id: row.InterfaceGuid,
    })
}

pub(super) struct WifiDetails {
    pub(super) generation: WifiGeneration,
    pub(super) bssid: String,
}

/// Returns `None` when there is no connection or Windows does not let us see it.
pub(super) fn wifi_details(interface: &Interface) -> Option<WifiDetails> {
    const CLIENT_VERSION: u32 = 2;

    let mut version = 0;
    let mut client = HANDLE::default();
    let mut size = 0;
    let mut data: *mut c_void = ptr::null_mut();
    // SAFETY: all pointers are to live locals. `data` is only read after a successful
    // call that filled in at least the size of the type, and is freed exactly once.
    unsafe {
        if WlanOpenHandle(CLIENT_VERSION, None, &mut version, &mut client) != 0 {
            return None;
        }
        let result = WlanQueryInterface(
            client,
            &interface.id,
            wlan_intf_opcode_current_connection,
            None,
            &mut size,
            &mut data,
            None,
        );
        let mut details = None;
        if result == 0 && !data.is_null() {
            if size as usize >= size_of::<WLAN_CONNECTION_ATTRIBUTES>() {
                let connection = data.cast::<WLAN_CONNECTION_ATTRIBUTES>().read_unaligned();
                let association = connection.wlanAssociationAttributes;
                details = Some(WifiDetails {
                    generation: generation(association.dot11PhyType),
                    bssid: association
                        .dot11Bssid
                        .map(|byte| format!("{byte:02x}"))
                        .join(":"),
                });
            }
            WlanFreeMemory(data);
        }
        WlanCloseHandle(client, None);
        details
    }
}

/// Wi-Fi 4 and older have no value in the DMP schema, so they are unspecified.
#[allow(non_upper_case_globals)]
fn generation(phy: DOT11_PHY_TYPE) -> WifiGeneration {
    match phy {
        dot11_phy_type_vht => WifiGeneration::Wifi5,
        dot11_phy_type_he => WifiGeneration::Wifi6,
        dot11_phy_type_eht => WifiGeneration::Wifi7,
        _ => WifiGeneration::Unspecified,
    }
}

/// Returns the average round trip in microseconds, or `None` if nothing answered.
///
/// Windows itself only counts whole milliseconds, so the calls are timed instead.
pub(super) fn ping(address: Ipv4Addr) -> Option<u32> {
    const ATTEMPTS: u32 = 3;
    const TIMEOUT_MS: u32 = 1_000;
    const REQUEST: [u8; 32] = [0; 32];
    /// Room that Windows asks for besides the reply and its data.
    const EXTRA_BYTES: usize = 8;
    // Whole u64 values, so that the reply is aligned.
    const REPLY_WORDS: usize =
        (size_of::<ICMP_ECHO_REPLY>() + REQUEST.len() + EXTRA_BYTES).div_ceil(8);

    let mut reply = [0u64; REPLY_WORDS];
    let mut answers = 0;
    let mut total_microseconds = 0;
    // SAFETY: the buffers outlive the calls, which wait until they are done, and their
    // sizes are passed correctly. The handle is closed exactly once.
    unsafe {
        let handle = IcmpCreateFile().ok()?;
        for _ in 0..ATTEMPTS {
            let sent = Instant::now();
            let replies = IcmpSendEcho(
                handle,
                u32::from_ne_bytes(address.octets()),
                REQUEST.as_ptr().cast(),
                REQUEST.len() as u16,
                None,
                reply.as_mut_ptr().cast(),
                size_of_val(&reply) as u32,
                TIMEOUT_MS,
            );
            let elapsed = sent.elapsed();
            // A router's "unreachable" message also counts as a reply.
            if replies > 0 && (*reply.as_ptr().cast::<ICMP_ECHO_REPLY>()).Status == 0 {
                answers += 1;
                total_microseconds += elapsed.as_micros();
            }
        }
        let _ = IcmpCloseHandle(handle);
    }
    let average = total_microseconds.checked_div(answers)?;
    Some(average.try_into().unwrap_or(u32::MAX))
}
