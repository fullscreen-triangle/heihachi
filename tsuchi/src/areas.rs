//! Nominal grid frequency by area (stated). Japan is split: the east (Tokyo, Tōhoku,
//! Hokkaidō) runs at 50 Hz, the west (Osaka, Nagoya, Kyūshū) at 60 Hz. An area absent
//! from the table yields no claim check, never a guess.

pub const SIXTY: &[&str] = &[
    "United States",
    "Canada",
    "Mexico",
    "Brazil",
    "Colombia",
    "Venezuela",
    "Ecuador",
    "Peru",
    "Costa Rica",
    "Guatemala",
    "Honduras",
    "Nicaragua",
    "Panama",
    "El Salvador",
    "Cuba",
    "Dominican Republic",
    "Puerto Rico",
    "Philippines",
    "South Korea",
    "Taiwan",
    "Saudi Arabia",
    "Japan (west)",
];

pub const FIFTY: &[&str] = &[
    "United Kingdom",
    "Ireland",
    "Germany",
    "France",
    "Italy",
    "Spain",
    "Portugal",
    "Netherlands",
    "Belgium",
    "Switzerland",
    "Austria",
    "Poland",
    "Czechia",
    "Sweden",
    "Norway",
    "Finland",
    "Denmark",
    "Greece",
    "Turkey",
    "Russia",
    "Ukraine",
    "China",
    "Hong Kong",
    "India",
    "Pakistan",
    "Bangladesh",
    "Indonesia",
    "Malaysia",
    "Singapore",
    "Thailand",
    "Vietnam",
    "Australia",
    "New Zealand",
    "South Africa",
    "Nigeria",
    "Kenya",
    "Egypt",
    "Morocco",
    "Argentina",
    "Chile",
    "Uruguay",
    "Paraguay",
    "Bolivia",
    "Iran",
    "Israel",
    "United Arab Emirates",
    "Jamaica",
    "Japan (east)",
];

/// The nominal frequencies an area name can mean; empty when the name is not in the table.
/// "Japan" alone means both halves.
pub fn nominal_of(name: &str) -> Vec<f64> {
    let n = name.trim().to_lowercase();
    let mut out = Vec::new();
    let hit = |list: &[&str]| {
        list.iter()
            .any(|a| a.to_lowercase() == n || (n == "japan" && a.starts_with("Japan")))
    };
    if hit(FIFTY) {
        out.push(50.0);
    }
    if hit(SIXTY) {
        out.push(60.0);
    }
    out
}

pub fn areas_at(nominal: f64) -> &'static [&'static str] {
    if (nominal - 50.0).abs() < 1.0 {
        FIFTY
    } else if (nominal - 60.0).abs() < 1.0 {
        SIXTY
    } else {
        &[]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookups() {
        assert_eq!(nominal_of("germany"), vec![50.0]);
        assert_eq!(nominal_of("United States"), vec![60.0]);
        assert_eq!(nominal_of("Japan"), vec![50.0, 60.0]);
        assert!(nominal_of("Atlantis").is_empty());
        for a in FIFTY {
            assert!(!SIXTY.contains(a), "{a} listed twice");
        }
    }
}
