//! Pure selection logic, shared by build.rs and the offline tests.

fn parse_sm(s: &str) -> Option<u16> {
    let n: u16 = s.parse().ok()?;
    (10..=999).contains(&n).then_some(n)
}

pub fn select(requested: &str, capabilities: &str, codes: &str) -> Result<u16, String> {
    let target = if requested == "auto" {
        capabilities
            .lines()
            .filter_map(|line| {
                let (major, minor) = line.trim().split_once('.')?;
                if minor.len() != 1 || major.is_empty() {
                    return None;
                }
                parse_sm(&format!("{major}{minor}"))
            })
            .min()
    } else {
        Some(parse_sm(requested).ok_or("expected KORA_CUDA_ARCH=auto or an SM number")?)
    };
    // Omit architecture-specific 'a' and family 'f' targets. Their PTX
    // cannot be used as a portable fallback on a newer GPU.
    let supported: Vec<_> = codes
        .split_whitespace()
        .filter_map(|s| parse_sm(s.strip_prefix("sm_")?))
        .collect();
    if supported.is_empty() {
        return Ok(target.unwrap_or(80));
    }
    supported
        .into_iter()
        .filter(|&n| target.is_none_or(|t| n <= t))
        .max()
        .ok_or_else(|| format!("nvcc supports no target compatible with SM {target:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn auto_arch_and_portable_ptx() {
        let codes = "sm_80 sm_86 sm_89 sm_90 sm_90a sm_100f sm_120 sm_120a";
        for (cap, sm) in [
            ("8.0", 80),
            ("8.9", 89),
            ("9.0", 90),
            ("12.0", 120),
            ("12.0\n8.0", 80),
            ("N/A", 120),
            ("", 120),
        ] {
            assert_eq!(select("auto", cap, codes), Ok(sm));
        }
        assert_eq!(select("auto", "12.0", "sm_80 sm_90 sm_90a"), Ok(90));
        assert_eq!(select("80", "12.0", codes), Ok(80));
        assert_eq!(select("auto", "", ""), Ok(80));
        assert!(select("80", "", "sm_90 sm_120").is_err());
        assert!(select("8.0", "", codes).is_err());
    }
}
