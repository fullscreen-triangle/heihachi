//! The touchpad as an absolute surface: where each finger is, not how far
//! the cursor moved.
//!
//! A browser only sees relative motion, so it cannot tell where on the
//! touchpad a finger is. The kernel reads the touchpad itself (on Windows,
//! Raw Input from the Precision Touchpad: HID digitizer reports, one link
//! collection per contact with tip switch, contact id, X and Y) and streams
//! the contacts to the page, which plays the pad with them.
//!
//! The reader runs only while a page listens: the first subscriber starts it
//! and it stops itself once nobody is subscribed. It reads nothing but finger
//! positions on the touchpad, and only from that device.
//!
//! The parts that do not touch the operating system (the report layout,
//! assembling one frame from several reports) are here and tested; the
//! Windows reader is in [`windows`].

use serde::Serialize;

#[cfg(windows)]
mod windows;

/// Usage pages and usages of a Precision Touchpad report.
pub mod usage {
    pub const DESKTOP: u16 = 0x01;
    pub const X: u16 = 0x30;
    pub const Y: u16 = 0x31;
    pub const DIGITIZER: u16 = 0x0D;
    pub const TOUCH_PAD: u16 = 0x05;
    pub const TIP_SWITCH: u16 = 0x42;
    pub const CONFIDENCE: u16 = 0x47;
    pub const CONTACT_ID: u16 = 0x51;
    pub const CONTACT_COUNT: u16 = 0x54;
}

/// One finger on the touchpad. `x` runs 0 (left) to 1 (right), `y` 0 (top,
/// away from you) to 1 (bottom), as the touchpad reports them.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Contact {
    pub id: u32,
    pub x: f64,
    pub y: f64,
}

/// Every finger touching the touchpad at one moment. An empty frame means
/// every finger has lifted.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Frame {
    pub contacts: Vec<Contact>,
}

/// What the kernel can read, for the page to say which mode the pad is in.
#[derive(Debug, Clone, Serialize, Default)]
pub struct Info {
    pub available: bool,
    /// The device, when there is one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    /// How many fingers it reports at once.
    pub contacts: usize,
    /// Width over height of the touch surface (physical, when it says).
    pub aspect: f64,
    /// Physical size in millimetres, when the device states it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_mm: Option<[f64; 2]>,
    /// Why not, when not available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// A value field of a report, as the HID parser describes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValueCap {
    pub page: u16,
    pub usage: u16,
    pub link: u16,
    pub logical: (i32, i32),
    pub physical: (i32, i32),
    /// HID unit code (0x11 cm, 0x13 inch, in the length nibble) and its
    /// exponent nibble.
    pub units: u32,
    pub units_exp: u32,
}

/// A button field (tip switch, confidence) of a report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ButtonCap {
    pub page: u16,
    /// Inclusive range; a single usage has min = max.
    pub usages: (u16, u16),
    pub link: u16,
}

/// One coordinate of a contact.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Axis {
    pub min: i32,
    pub max: i32,
}

impl Axis {
    pub fn unit(&self, v: i32) -> f64 {
        if self.max <= self.min {
            return 0.0;
        }
        ((v - self.min) as f64 / (self.max - self.min) as f64).clamp(0.0, 1.0)
    }
}

/// Where in a report one contact's fields are: its link collection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Slot {
    pub link: u16,
    pub x: Axis,
    pub y: Axis,
    pub confidence: bool,
}

/// How a touchpad lays out its reports.
#[derive(Debug, Clone, PartialEq)]
pub struct Layout {
    pub slots: Vec<Slot>,
    /// The link collection carrying the contact count, if any.
    pub count_link: Option<u16>,
    pub aspect: f64,
    pub size_mm: Option<[f64; 2]>,
}

/// A HID length unit and its exponent, in millimetres per physical step.
fn mm_per_unit(units: u32, exp: u32) -> Option<f64> {
    let system = units & 0xF;
    let length = (units >> 4) & 0xF;
    if length != 1 {
        return None;
    }
    let base = match system {
        1 => 10.0, // SI linear: centimetres
        3 => 25.4, // English linear: inches
        _ => return None,
    };
    // the exponent is a signed nibble
    let e = (exp & 0xF) as i32;
    let e = if e >= 8 { e - 16 } else { e };
    Some(base * 10f64.powi(e))
}

impl Layout {
    /// The layout from the parser's description of the input report. A
    /// contact is a link collection with X, Y and a tip switch; one without
    /// all three is not a finger.
    pub fn from_caps(values: &[ValueCap], buttons: &[ButtonCap]) -> Result<Self, String> {
        let has_button = |link: u16, u: u16| {
            buttons.iter().any(|b| b.page == usage::DIGITIZER && b.link == link && b.usages.0 <= u && u <= b.usages.1)
        };
        let value = |link: u16, page: u16, u: u16| values.iter().find(|v| v.link == link && v.page == page && v.usage == u);
        let mut links: Vec<u16> = values.iter().map(|v| v.link).collect();
        links.sort_unstable();
        links.dedup();
        let mut slots = Vec::new();
        let mut first: Option<(&ValueCap, &ValueCap)> = None;
        for link in links {
            let (Some(x), Some(y)) = (value(link, usage::DESKTOP, usage::X), value(link, usage::DESKTOP, usage::Y)) else { continue };
            if !has_button(link, usage::TIP_SWITCH) {
                continue;
            }
            first.get_or_insert((x, y));
            slots.push(Slot {
                link,
                x: Axis { min: x.logical.0, max: x.logical.1 },
                y: Axis { min: y.logical.0, max: y.logical.1 },
                confidence: has_button(link, usage::CONFIDENCE),
            });
        }
        let Some((x, y)) = first else {
            return Err("no contact in the report: not a precision touchpad".into());
        };
        let count_link = values.iter().find(|v| v.page == usage::DIGITIZER && v.usage == usage::CONTACT_COUNT).map(|v| v.link);
        let size = |c: &ValueCap| mm_per_unit(c.units, c.units_exp).map(|k| (c.physical.1 - c.physical.0) as f64 * k).filter(|s| *s > 0.0);
        let size_mm = size(x).zip(size(y)).map(|(w, h)| [w, h]);
        let logical = |c: &ValueCap| (c.logical.1 - c.logical.0).max(1) as f64;
        let aspect = match size_mm {
            Some([w, h]) => w / h,
            None => logical(x) / logical(y),
        };
        Ok(Layout { slots, count_link, aspect, size_mm })
    }
}

/// What one report says about one slot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlotReading {
    pub id: u32,
    pub x: i32,
    pub y: i32,
    pub tip: bool,
    /// False when the touchpad thinks it is a palm, not a finger.
    pub confident: bool,
}

/// Reads one report's fields; the platform reader implements it with the
/// HID parser, the tests with a table.
pub trait Report {
    fn value(&self, page: u16, link: u16, usage: u16) -> Option<i32>;
    fn button(&self, page: u16, link: u16, usage: u16) -> bool;
}

/// Gathers reports into frames. A touchpad in hybrid mode sends several
/// reports per frame: the first carries the contact count, the rest a count
/// of zero. A frame is complete once as many contacts as counted have come.
#[derive(Debug, Default)]
pub struct Assembler {
    expected: usize,
    pending: Vec<(SlotReading, Slot)>,
}

impl Assembler {
    /// Feed one report; returns a frame when this report completes one.
    pub fn feed(&mut self, layout: &Layout, report: &dyn Report) -> Option<Frame> {
        let count = layout.count_link.and_then(|l| report.value(usage::DIGITIZER, l, usage::CONTACT_COUNT));
        if let Some(n) = count {
            if n > 0 {
                // a new frame starts
                self.expected = n as usize;
                self.pending.clear();
            }
        } else {
            // no count field: each report is a whole frame
            self.expected = layout.slots.len();
            self.pending.clear();
        }
        for s in &layout.slots {
            if self.pending.len() >= self.expected {
                break;
            }
            let (Some(x), Some(y)) = (report.value(usage::DESKTOP, s.link, usage::X), report.value(usage::DESKTOP, s.link, usage::Y)) else { continue };
            let id = report.value(usage::DIGITIZER, s.link, usage::CONTACT_ID).unwrap_or(s.link as i32) as u32;
            let tip = report.button(usage::DIGITIZER, s.link, usage::TIP_SWITCH);
            let confident = !s.confidence || report.button(usage::DIGITIZER, s.link, usage::CONFIDENCE);
            self.pending.push((SlotReading { id, x, y, tip, confident }, *s));
        }
        if self.expected == 0 || self.pending.len() < self.expected {
            return None;
        }
        let contacts = self
            .pending
            .iter()
            .filter(|(r, _)| r.tip && r.confident)
            .map(|(r, s)| Contact { id: r.id, x: s.x.unit(r.x), y: s.y.unit(r.y) })
            .collect();
        self.pending.clear();
        self.expected = 0;
        Some(Frame { contacts })
    }
}

/// A running reader: frames arrive on the receiver until it is dropped.
pub struct Subscription {
    pub info: Info,
    pub frames: tokio::sync::broadcast::Receiver<Frame>,
}

/// What the kernel can read here, without starting to read.
pub fn info() -> Info {
    #[cfg(windows)]
    {
        windows::info()
    }
    #[cfg(not(windows))]
    {
        Info { reason: Some("the touchpad reader is built for Windows so far".into()), ..Info::default() }
    }
}

/// This machine's touchpads as the reader sees them, for `heihachi touchpad`.
pub fn describe() -> String {
    #[cfg(windows)]
    {
        windows::describe()
    }
    #[cfg(not(windows))]
    {
        info().reason.unwrap_or_default()
    }
}

/// Start reading (or join the reader already running).
pub fn subscribe() -> Result<Subscription, String> {
    #[cfg(windows)]
    {
        windows::subscribe()
    }
    #[cfg(not(windows))]
    {
        Err(info().reason.unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// A precision touchpad as Synaptics and Elan describe theirs: five
    /// contact collections (links 1..5), X 0..1228 and Y 0..928 logical over
    /// 102.4 x 77.4 mm (cm, exponent -2), the contact count on link 0.
    fn ptp() -> (Vec<ValueCap>, Vec<ButtonCap>) {
        let mut v = Vec::new();
        let mut b = Vec::new();
        for link in 1..=5 {
            v.push(ValueCap { page: usage::DESKTOP, usage: usage::X, link, logical: (0, 1228), physical: (0, 1024), units: 0x11, units_exp: 0x0E });
            v.push(ValueCap { page: usage::DESKTOP, usage: usage::Y, link, logical: (0, 928), physical: (0, 774), units: 0x11, units_exp: 0x0E });
            v.push(ValueCap { page: usage::DIGITIZER, usage: usage::CONTACT_ID, link, logical: (0, 15), physical: (0, 0), units: 0, units_exp: 0 });
            b.push(ButtonCap { page: usage::DIGITIZER, usages: (usage::TIP_SWITCH, usage::TIP_SWITCH), link });
            b.push(ButtonCap { page: usage::DIGITIZER, usages: (usage::CONFIDENCE, usage::CONFIDENCE), link });
        }
        v.push(ValueCap { page: usage::DIGITIZER, usage: usage::CONTACT_COUNT, link: 0, logical: (0, 5), physical: (0, 0), units: 0, units_exp: 0 });
        // a scan time, which is not a contact
        v.push(ValueCap { page: usage::DIGITIZER, usage: 0x56, link: 0, logical: (0, 65535), physical: (0, 0), units: 0, units_exp: 0 });
        (v, b)
    }

    #[derive(Default)]
    struct Table {
        values: HashMap<(u16, u16, u16), i32>,
        buttons: Vec<(u16, u16, u16)>,
    }

    impl Table {
        fn count(mut self, n: i32) -> Self {
            self.values.insert((usage::DIGITIZER, 0, usage::CONTACT_COUNT), n);
            self
        }
        fn finger(mut self, link: u16, id: i32, x: i32, y: i32, tip: bool, confident: bool) -> Self {
            self.values.insert((usage::DESKTOP, link, usage::X), x);
            self.values.insert((usage::DESKTOP, link, usage::Y), y);
            self.values.insert((usage::DIGITIZER, link, usage::CONTACT_ID), id);
            if tip {
                self.buttons.push((usage::DIGITIZER, link, usage::TIP_SWITCH));
            }
            if confident {
                self.buttons.push((usage::DIGITIZER, link, usage::CONFIDENCE));
            }
            self
        }
    }

    impl Report for Table {
        fn value(&self, page: u16, link: u16, usage: u16) -> Option<i32> {
            self.values.get(&(page, link, usage)).copied()
        }
        fn button(&self, page: u16, link: u16, usage: u16) -> bool {
            self.buttons.contains(&(page, link, usage))
        }
    }

    #[test]
    fn a_precision_touchpad_has_its_contacts_and_its_size() {
        let (v, b) = ptp();
        let l = Layout::from_caps(&v, &b).unwrap();
        assert_eq!(l.slots.len(), 5);
        assert_eq!(l.count_link, Some(0));
        assert_eq!(l.slots[0].x, Axis { min: 0, max: 1228 });
        assert!(l.slots.iter().all(|s| s.confidence));
        let [w, h] = l.size_mm.unwrap();
        assert!((w - 102.4).abs() < 1e-9 && (h - 77.4).abs() < 1e-9, "{w} x {h}");
        assert!((l.aspect - 102.4 / 77.4).abs() < 1e-9);
    }

    #[test]
    fn a_mouse_is_not_a_touchpad() {
        let v = vec![ValueCap { page: usage::DESKTOP, usage: usage::X, link: 0, logical: (-127, 127), physical: (0, 0), units: 0, units_exp: 0 }];
        assert!(Layout::from_caps(&v, &[]).is_err());
    }

    #[test]
    fn one_report_with_two_fingers_is_one_frame() {
        let (v, b) = ptp();
        let l = Layout::from_caps(&v, &b).unwrap();
        let mut a = Assembler::default();
        let r = Table::default().count(2).finger(1, 7, 0, 928, true, true).finger(2, 8, 614, 464, true, true);
        let f = a.feed(&l, &r).unwrap();
        assert_eq!(f.contacts, vec![Contact { id: 7, x: 0.0, y: 1.0 }, Contact { id: 8, x: 0.5, y: 0.5 }]);
    }

    #[test]
    fn hybrid_mode_frames_span_reports() {
        // three fingers over two reports: the first counts 3 and carries
        // two, the second counts 0 and carries the third
        let (v, b) = ptp();
        let l = Layout::from_caps(&v, &b).unwrap();
        let mut a = Assembler::default();
        let r1 = Table::default().count(3).finger(1, 1, 100, 100, true, true).finger(2, 2, 200, 200, true, true);
        assert_eq!(a.feed(&l, &r1), None);
        let r2 = Table::default().count(0).finger(1, 3, 300, 300, true, true);
        let f = a.feed(&l, &r2).unwrap();
        assert_eq!(f.contacts.iter().map(|c| c.id).collect::<Vec<_>>(), [1, 2, 3]);
    }

    #[test]
    fn lifted_fingers_and_palms_are_not_contacts() {
        let (v, b) = ptp();
        let l = Layout::from_caps(&v, &b).unwrap();
        let mut a = Assembler::default();
        // finger 4 lifts (tip off), a palm lands (not confident)
        let r = Table::default().count(2).finger(1, 4, 10, 10, false, true).finger(2, 5, 600, 400, true, false);
        let f = a.feed(&l, &r).unwrap();
        assert!(f.contacts.is_empty(), "{:?}", f.contacts);
    }

    #[test]
    fn coordinates_stay_on_the_surface() {
        let ax = Axis { min: 0, max: 1000 };
        assert_eq!(ax.unit(-50), 0.0);
        assert_eq!(ax.unit(1200), 1.0);
        assert_eq!(Axis { min: 5, max: 5 }.unit(5), 0.0);
        assert_eq!(mm_per_unit(0x13, 0x0E), Some(0.254));
        assert_eq!(mm_per_unit(0x12, 0), None);
    }
}
