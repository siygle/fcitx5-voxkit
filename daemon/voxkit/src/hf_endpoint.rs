//! Hugging Face host override via `HF_ENDPOINT` (Hex PR #3353).
//!
//! `HF_ENDPOINT` names an HTTPS mirror such as `https://hf-mirror.com`; unset,
//! empty, or invalid keeps `https://huggingface.co`. Every download is still
//! checked against its pinned SHA-256, so a mirror can only serve identical
//! bytes.

use std::sync::OnceLock;

pub const DEFAULT: &str = "https://huggingface.co";

fn current() -> &'static str {
    static ENDPOINT: OnceLock<String> = OnceLock::new();
    ENDPOINT.get_or_init(|| {
        let value = std::env::var("HF_ENDPOINT").ok();
        match parse(value.as_deref()) {
            Ok(Some(url)) => {
                eprintln!("voxkit: model downloads use HF_ENDPOINT={url}");
                url
            }
            Ok(None) => DEFAULT.to_owned(),
            Err(reason) => {
                eprintln!(
                    "voxkit: ignoring HF_ENDPOINT ({reason}); model downloads use {DEFAULT}"
                );
                DEFAULT.to_owned()
            }
        }
    })
}

/// The endpoint without a trailing slash, read once per process.
pub fn endpoint() -> &'static str {
    current()
}

/// Rewrites a `https://huggingface.co/...` URL to use [`endpoint()`].
pub fn resolve(url: &str) -> String {
    rewrite(url, endpoint())
}

/// Pure URL rewriter for testing.
pub fn rewrite(url: &str, base: &str) -> String {
    if base == DEFAULT {
        return url.to_owned();
    }
    if let Some(rest) = url.strip_prefix(DEFAULT) {
        if rest.is_empty() || rest.starts_with('/') {
            return format!("{base}{rest}");
        }
    }
    url.to_owned()
}

/// `Ok(None)` for unset or blank; `Err` names why a value is refused.
/// Accepts only plain `https://host[:port][/path]` URLs with no userinfo,
/// query, or fragment.
pub fn parse(value: Option<&str>) -> Result<Option<String>, &'static str> {
    let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    let Some(rest) = value.strip_prefix("https://") else {
        return Err("not an https URL");
    };
    if rest.is_empty() {
        return Err("no host");
    }
    if rest.contains('?') || rest.contains('#') {
        return Err("contains a query or fragment");
    }
    if rest.chars().any(char::is_whitespace) {
        return Err("contains whitespace");
    }
    let authority = rest.split('/').next().unwrap_or("");
    if authority.is_empty() {
        return Err("no host");
    }
    if authority.contains('@') {
        return Err("contains a user name or password");
    }
    // Validate host[:port]
    let (host, port) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let Some((ipv6, tail)) = after_bracket.split_once(']') else {
            return Err("invalid IPv6 host");
        };
        let port = match tail {
            "" => None,
            t => Some(t.strip_prefix(':').ok_or("invalid port")?),
        };
        (ipv6, port)
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        (h, Some(p))
    } else {
        (authority, None)
    };
    if host.is_empty() {
        return Err("no host");
    }
    if let Some(p) = port {
        if p.is_empty() || p.parse::<u16>().is_err() {
            return Err("invalid port");
        }
    }
    Ok(Some(value.trim_end_matches('/').to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_or_blank_keeps_default() {
        assert_eq!(parse(None), Ok(None));
        assert_eq!(parse(Some("   ")), Ok(None));
    }

    #[test]
    fn accepts_https_mirrors_and_strips_trailing_slash() {
        assert_eq!(
            parse(Some("https://hf-mirror.com/")),
            Ok(Some("https://hf-mirror.com".into()))
        );
        assert_eq!(
            parse(Some(" https://mirror.example:8443/hf ")),
            Ok(Some("https://mirror.example:8443/hf".into()))
        );
        assert_eq!(
            rewrite(
                "https://huggingface.co/org/repo/resolve/main/file.gguf",
                "https://hf-mirror.com"
            ),
            "https://hf-mirror.com/org/repo/resolve/main/file.gguf"
        );
        assert_eq!(
            rewrite("https://example.com/model.bin", "https://hf-mirror.com"),
            "https://example.com/model.bin"
        );
    }

    #[test]
    fn refuses_non_plain_https_urls() {
        for value in [
            "http://hf-mirror.com",
            "hf-mirror.com",
            "file:///tmp/models",
            "https://user:secret@hf-mirror.com",
            "https://hf-mirror.com/?x=1",
            "https://hf-mirror.com/#x",
            "https://",
            "https://hf-mirror.com:99999",
        ] {
            assert!(parse(Some(value)).is_err(), "{value}");
        }
    }
}
