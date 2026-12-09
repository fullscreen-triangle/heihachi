//! The Precision Touchpad on Windows, through Raw Input.
//!
//! A thread owns a message-only window registered for the touchpad's
//! top-level collection (digitizer page, usage Touch Pad) with
//! `RIDEV_INPUTSINK`, so reports arrive while the browser has the focus.
//! Each report is read with the HID parser against the device's preparsed
//! data; [`Assembler`] turns reports into frames. A one-second timer stops
//! the thread, and removes the registration, once nobody is subscribed.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use tokio::sync::broadcast;
use windows_sys::Win32::Devices::HumanInterfaceDevice::{
    HidP_GetButtonCaps, HidP_GetCaps, HidP_GetUsageValue, HidP_GetUsages, HidP_GetValueCaps, HidP_Input, HIDP_BUTTON_CAPS, HIDP_CAPS,
    HIDP_STATUS_SUCCESS, HIDP_VALUE_CAPS,
};
use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::Input::{
    GetRawInputData, GetRawInputDeviceInfoW, GetRawInputDeviceList, RegisterRawInputDevices, HRAWINPUT, RAWINPUT, RAWINPUTDEVICE,
    RAWINPUTDEVICELIST, RAWINPUTHEADER, RIDEV_INPUTSINK, RIDEV_REMOVE, RIDI_DEVICEINFO, RIDI_DEVICENAME, RIDI_PREPARSEDDATA,
    RID_DEVICE_INFO, RID_INPUT, RIM_TYPEHID,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DestroyWindow, DispatchMessageW, GetMessageW, KillTimer, PostQuitMessage, SetTimer, MSG, HWND_MESSAGE, WM_INPUT,
    WM_TIMER,
};

use super::{usage, Assembler, ButtonCap, Frame, Info, Layout, Report, Subscription, ValueCap};

/// A touchpad's parser data and layout.
struct Device {
    /// The parser's opaque data, kept 8-byte aligned.
    preparsed: Vec<u64>,
    layout: Layout,
    name: String,
}

impl Device {
    fn pp(&self) -> isize {
        self.preparsed.as_ptr() as isize
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Who made it, from the USB vendor id, for the pad to name it.
fn vendor(id: u32) -> &'static str {
    match id {
        0x06CB => "Synaptics",
        0x04F3 => "Elan",
        0x044E => "Alps",
        0x05AC => "Apple",
        0x2808 => "FocalTech",
        0x093A => "PixArt",
        0x045E => "Microsoft",
        0x17EF => "Lenovo",
        0x04CA => "Lite-On",
        0x1FD2 => "Melfas",
        _ => "",
    }
}

/// Whether a raw input device is a precision touchpad, and its vendor.
unsafe fn is_touchpad(h: HANDLE) -> Option<u32> {
    let mut info: RID_DEVICE_INFO = std::mem::zeroed();
    info.cbSize = std::mem::size_of::<RID_DEVICE_INFO>() as u32;
    let mut size = info.cbSize;
    if GetRawInputDeviceInfoW(h, RIDI_DEVICEINFO, &mut info as *mut _ as *mut _, &mut size) == u32::MAX {
        return None;
    }
    if info.dwType != RIM_TYPEHID {
        return None;
    }
    let hid = info.Anonymous.hid;
    (hid.usUsagePage == usage::DIGITIZER && hid.usUsage == usage::TOUCH_PAD).then_some(hid.dwVendorId)
}

/// The parser data and layout of one device.
unsafe fn load(h: HANDLE) -> Result<Device, String> {
    let vendor_id = is_touchpad(h).ok_or("not a precision touchpad")?;
    // its path, for logs
    let mut chars = 0u32;
    GetRawInputDeviceInfoW(h, RIDI_DEVICENAME, std::ptr::null_mut(), &mut chars);
    let mut path = vec![0u16; chars as usize + 1];
    GetRawInputDeviceInfoW(h, RIDI_DEVICENAME, path.as_mut_ptr() as *mut _, &mut chars);
    let path = String::from_utf16_lossy(&path).trim_end_matches('\0').to_string();

    let mut bytes = 0u32;
    GetRawInputDeviceInfoW(h, RIDI_PREPARSEDDATA, std::ptr::null_mut(), &mut bytes);
    if bytes == 0 {
        return Err(format!("{path}: no parser data"));
    }
    let mut preparsed = vec![0u64; (bytes as usize).div_ceil(8)];
    if GetRawInputDeviceInfoW(h, RIDI_PREPARSEDDATA, preparsed.as_mut_ptr() as *mut _, &mut bytes) == u32::MAX {
        return Err(format!("{path}: could not read its parser data"));
    }
    let pp = preparsed.as_ptr() as isize;
    let mut caps: HIDP_CAPS = std::mem::zeroed();
    if HidP_GetCaps(pp, &mut caps) != HIDP_STATUS_SUCCESS {
        return Err(format!("{path}: the HID parser refused it"));
    }

    let mut n = caps.NumberInputValueCaps;
    let mut vc: Vec<HIDP_VALUE_CAPS> = vec![std::mem::zeroed(); n as usize];
    if n > 0 && HidP_GetValueCaps(HidP_Input, vc.as_mut_ptr(), &mut n, pp) != HIDP_STATUS_SUCCESS {
        return Err(format!("{path}: no value fields"));
    }
    vc.truncate(n as usize);
    let mut values = Vec::new();
    for c in &vc {
        let (lo, hi) = if c.IsRange != 0 { (c.Anonymous.Range.UsageMin, c.Anonymous.Range.UsageMax) } else { (c.Anonymous.NotRange.Usage, c.Anonymous.NotRange.Usage) };
        for u in lo..=hi {
            values.push(ValueCap {
                page: c.UsagePage,
                usage: u,
                link: c.LinkCollection,
                logical: (c.LogicalMin, c.LogicalMax),
                physical: (c.PhysicalMin, c.PhysicalMax),
                units: c.Units,
                units_exp: c.UnitsExp,
            });
        }
    }

    let mut n = caps.NumberInputButtonCaps;
    let mut bc: Vec<HIDP_BUTTON_CAPS> = vec![std::mem::zeroed(); n as usize];
    if n > 0 && HidP_GetButtonCaps(HidP_Input, bc.as_mut_ptr(), &mut n, pp) != HIDP_STATUS_SUCCESS {
        return Err(format!("{path}: no button fields"));
    }
    bc.truncate(n as usize);
    let buttons: Vec<ButtonCap> = bc
        .iter()
        .map(|c| {
            let usages = if c.IsRange != 0 { (c.Anonymous.Range.UsageMin, c.Anonymous.Range.UsageMax) } else { (c.Anonymous.NotRange.Usage, c.Anonymous.NotRange.Usage) };
            ButtonCap { page: c.UsagePage, usages, link: c.LinkCollection }
        })
        .collect();

    let layout = Layout::from_caps(&values, &buttons).map_err(|e| format!("{path}: {e}"))?;
    let maker = vendor(vendor_id);
    let name = if maker.is_empty() { format!("touchpad {vendor_id:04X}") } else { format!("{maker} touchpad") };
    Ok(Device { preparsed, layout, name })
}

/// Every precision touchpad attached now.
fn touchpads() -> Vec<(isize, Result<Device, String>)> {
    unsafe {
        let mut n = 0u32;
        let size = std::mem::size_of::<RAWINPUTDEVICELIST>() as u32;
        GetRawInputDeviceList(std::ptr::null_mut(), &mut n, size);
        let mut list: Vec<RAWINPUTDEVICELIST> = vec![std::mem::zeroed(); n as usize];
        let got = GetRawInputDeviceList(list.as_mut_ptr(), &mut n, size);
        if got == u32::MAX {
            return Vec::new();
        }
        list.truncate(got as usize);
        list.iter().filter(|d| d.dwType == RIM_TYPEHID && is_touchpad(d.hDevice).is_some()).map(|d| (d.hDevice as isize, load(d.hDevice))).collect()
    }
}

pub fn info() -> Info {
    let all = touchpads();
    if let Some((_, Ok(d))) = all.iter().find(|(_, d)| d.is_ok()) {
        return Info { available: true, device: Some(d.name.clone()), contacts: d.layout.slots.len(), aspect: d.layout.aspect, size_mm: d.layout.size_mm, reason: None };
    }
    let reason = match all.first() {
        Some((_, Err(e))) => format!("a touchpad is attached but could not be read: {e}"),
        _ => "no precision touchpad: the pad follows the pointer instead".to_string(),
    };
    Info { reason: Some(reason), ..Info::default() }
}

/// A report, read through the HID parser.
struct HidReport<'a> {
    pp: isize,
    data: &'a mut [u8],
}

impl Report for HidReport<'_> {
    fn value(&self, page: u16, link: u16, u: u16) -> Option<i32> {
        let mut v = 0u32;
        let s = unsafe { HidP_GetUsageValue(HidP_Input, page, link, u, &mut v, self.pp, self.data.as_ptr(), self.data.len() as u32) };
        (s == HIDP_STATUS_SUCCESS).then_some(v as i32)
    }
    fn button(&self, page: u16, link: u16, u: u16) -> bool {
        let mut list = [0u16; 32];
        let mut len = list.len() as u32;
        let p = self.data.as_ptr() as *mut u8;
        let s = unsafe { HidP_GetUsages(HidP_Input, page, link, list.as_mut_ptr(), &mut len, self.pp, p, self.data.len() as u32) };
        s == HIDP_STATUS_SUCCESS && list[..len as usize].contains(&u)
    }
}

/// The reader running now, if any.
struct Running {
    tx: broadcast::Sender<Frame>,
    info: Info,
}

fn slot() -> &'static Mutex<Option<Running>> {
    static S: OnceLock<Mutex<Option<Running>>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(None))
}

pub fn subscribe() -> Result<Subscription, String> {
    let mut run = slot().lock().map_err(|e| e.to_string())?;
    if let Some(r) = run.as_ref() {
        return Ok(Subscription { info: r.info.clone(), frames: r.tx.subscribe() });
    }
    let info = info();
    if !info.available {
        return Err(info.reason.unwrap_or_default());
    }
    let (tx, rx) = broadcast::channel(256);
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let tx2 = tx.clone();
    std::thread::Builder::new()
        .name("touchpad".into())
        .spawn(move || read(tx2, ready_tx))
        .map_err(|e| e.to_string())?;
    match ready_rx.recv_timeout(std::time::Duration::from_secs(5)) {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return Err(e),
        Err(_) => return Err("the touchpad reader did not start".into()),
    }
    *run = Some(Running { tx, info: info.clone() });
    Ok(Subscription { info, frames: rx })
}

const TIMER: usize = 1;

/// The reader thread: register, pump messages, stop when nobody listens.
fn read(tx: broadcast::Sender<Frame>, ready: std::sync::mpsc::Sender<Result<(), String>>) {
    unsafe {
        let class = wide("STATIC");
        let title = wide("heihachi touchpad");
        let hwnd = CreateWindowExW(0, class.as_ptr(), title.as_ptr(), 0, 0, 0, 0, 0, HWND_MESSAGE, std::ptr::null_mut(), GetModuleHandleW(std::ptr::null()), std::ptr::null());
        if hwnd.is_null() {
            let _ = ready.send(Err("could not create the touchpad's message window".into()));
            return;
        }
        let rid = RAWINPUTDEVICE { usUsagePage: usage::DIGITIZER, usUsage: usage::TOUCH_PAD, dwFlags: RIDEV_INPUTSINK, hwndTarget: hwnd };
        if RegisterRawInputDevices(&rid, 1, std::mem::size_of::<RAWINPUTDEVICE>() as u32) == 0 {
            DestroyWindow(hwnd);
            let _ = ready.send(Err("Windows refused to hand over the touchpad's input".into()));
            return;
        }
        SetTimer(hwnd, TIMER, 1000, None);
        let _ = ready.send(Ok(()));

        let mut devices: HashMap<isize, Option<(Device, Assembler)>> = HashMap::new();
        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
            match msg.message {
                WM_INPUT => input(msg.lParam, &mut devices, &tx),
                WM_TIMER if msg.wParam == TIMER => {
                    // stop once nobody listens; decided under the lock, so a
                    // subscriber arriving now either joins or starts afresh
                    let mut run = match slot().lock() {
                        Ok(r) => r,
                        Err(_) => break,
                    };
                    if tx.receiver_count() == 0 {
                        *run = None;
                        drop(run);
                        KillTimer(hwnd, TIMER);
                        let remove = RAWINPUTDEVICE { usUsagePage: usage::DIGITIZER, usUsage: usage::TOUCH_PAD, dwFlags: RIDEV_REMOVE, hwndTarget: std::ptr::null_mut() };
                        RegisterRawInputDevices(&remove, 1, std::mem::size_of::<RAWINPUTDEVICE>() as u32);
                        DestroyWindow(hwnd);
                        PostQuitMessage(0);
                    }
                }
                _ => {
                    DispatchMessageW(&msg);
                }
            }
        }
    }
}

/// One WM_INPUT: every report it holds, through the device's assembler.
unsafe fn input(lparam: isize, devices: &mut HashMap<isize, Option<(Device, Assembler)>>, tx: &broadcast::Sender<Frame>) {
    let header = std::mem::size_of::<RAWINPUTHEADER>() as u32;
    let mut size = 0u32;
    GetRawInputData(lparam as HRAWINPUT, RID_INPUT, std::ptr::null_mut(), &mut size, header);
    if size == 0 {
        return;
    }
    let mut buf = vec![0u64; (size as usize).div_ceil(8)];
    if GetRawInputData(lparam as HRAWINPUT, RID_INPUT, buf.as_mut_ptr() as *mut _, &mut size, header) == u32::MAX {
        return;
    }
    let raw = &*(buf.as_ptr() as *const RAWINPUT);
    if raw.header.dwType != RIM_TYPEHID {
        return;
    }
    let h = raw.header.hDevice;
    let entry = devices.entry(h as isize).or_insert_with(|| load(h).ok().map(|d| (d, Assembler::default())));
    let Some((dev, asm)) = entry.as_mut() else { return };
    let hid = &raw.data.hid;
    let (n, count) = (hid.dwSizeHid as usize, hid.dwCount as usize);
    let base = std::ptr::addr_of!(hid.bRawData) as *const u8;
    let end = buf.len() * 8 - (base as usize - buf.as_ptr() as usize);
    for i in 0..count {
        if (i + 1) * n > end {
            break;
        }
        let mut report = std::slice::from_raw_parts(base.add(i * n), n).to_vec();
        let r = HidReport { pp: dev.pp(), data: &mut report };
        if let Some(frame) = asm.feed(&dev.layout, &r) {
            let _ = tx.send(frame);
        }
    }
}

/// What the reader sees of this machine's touchpads, for `heihachi touchpad`.
pub fn describe() -> String {
    let mut out = String::new();
    let all = touchpads();
    if all.is_empty() {
        return "no precision touchpad attached".into();
    }
    for (h, d) in all {
        match d {
            Ok(d) => {
                let l = &d.layout;
                out += &format!(
                    "{} (handle {h:#x}): {} contacts, X {}..{}, Y {}..{}, contact count {}, aspect {:.3}{}\n",
                    d.name,
                    l.slots.len(),
                    l.slots[0].x.min,
                    l.slots[0].x.max,
                    l.slots[0].y.min,
                    l.slots[0].y.max,
                    if l.count_link.is_some() { "reported" } else { "absent" },
                    l.aspect,
                    l.size_mm.map(|[w, h]| format!(", {w:.1} x {h:.1} mm")).unwrap_or_default()
                );
            }
            Err(e) => out += &format!("handle {h:#x}: {e}\n"),
        }
    }
    out
}
