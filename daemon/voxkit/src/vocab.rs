//! Vocabulary prompt built from McBopomofo user files.
//!
//! Hex feeds Whisper and Qwen3-ASR a context prompt (terms joined by `", "`),
//! not a post-hoc string replace. Limits follow that design: 64 characters per
//! term, 500 characters for Whisper, 1000 for Qwen3-ASR. Bopomofo readings are
//! not `sounds_like` hints and are not included.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

pub const MAX_TERM_CHARS: usize = 64;
pub const MAX_TERMS: usize = 200;
pub const WHISPER_PROMPT_CHARS: usize = 500;
pub const QWEN_PROMPT_CHARS: usize = 1000;
/// Default prompt budget actually used. On CPU, a long prompt adds noticeable
/// prefill latency (~90 ms at 39 chars on Intel Core Ultra 5 135U); on macOS
/// Metal GPU, 120 chars costs < 10 ms and fits ~20–24 user custom terms.
/// Override with VOXKIT_PROMPT_CHARS (0 disables the prompt).
#[cfg(target_os = "macos")]
pub const DEFAULT_PROMPT_CHARS: usize = 120;
#[cfg(not(target_os = "macos"))]
pub const DEFAULT_PROMPT_CHARS: usize = 40;

pub fn prompt_budget(model_limit: usize) -> usize {
    let wanted = std::env::var("VOXKIT_PROMPT_CHARS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_PROMPT_CHARS);
    wanted.min(model_limit)
}

pub fn prompt_for(terms: &[String], max_chars: usize) -> String {
    let mut out = String::new();
    let mut seen = HashSet::new();
    for term in terms {
        let clipped = clip_term(term);
        if clipped.is_empty() || !seen.insert(clipped.to_lowercase()) {
            continue;
        }
        let extra = clipped.chars().count() + if out.is_empty() { 0 } else { 2 };
        if out.chars().count() + extra > max_chars {
            break;
        }
        if !out.is_empty() {
            out.push_str(", ");
        }
        out.push_str(&clipped);
    }
    out
}

pub fn clip_term(term: &str) -> String {
    term.trim().chars().take(MAX_TERM_CHARS).collect()
}

/// Longest Chinese or Japanese term, in characters, sent to a model. Names
/// and jargon are short; anything longer is a sentence someone typed.
pub const MAX_CJK_TERM_CHARS: usize = 8;

/// Whether `term` reads as one vocabulary term and not a clause. Chinese
/// and Japanese use no spaces, so a whole sentence can arrive as one
/// "word" (Hex #3134: `上面很多说法，说已经看到了AGY，在开发新功能` was
/// learned whole). A term with CJK or sentence punctuation inside, or a CJK
/// run longer than `MAX_CJK_TERM_CHARS`, is not a term.
pub fn is_term(term: &str) -> bool {
    let term = term.trim();
    if term.is_empty() {
        return false;
    }
    let mut cjk = 0usize;
    for c in term.chars() {
        if crate::cjk::is_wide_punctuation(c)
            || matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}' | '!' | '?' | ';')
        {
            return false;
        }
        if crate::cjk::is_han(c) || crate::cjk::is_kana(c) {
            cjk += 1;
        }
    }
    cjk <= MAX_CJK_TERM_CHARS
}

/// `terms` clipped, de-duplicated (case-insensitive) and without clauses,
/// in order.
pub fn sanitize_terms(terms: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    terms
        .iter()
        .map(|t| clip_term(t))
        .filter(|t| is_term(t) && seen.insert(t.to_lowercase()))
        .collect()
}

/// The first terms, in order, that fit `max_terms` and `max_chars` (one
/// space between terms, as transcribe.cpp joins Qwen3-ASR's vocabulary).
pub fn terms_for(terms: &[String], max_terms: usize, max_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = 0usize;
    for term in terms.iter().take(max_terms) {
        let extra = term.chars().count() + usize::from(!out.is_empty());
        if chars + extra > max_chars {
            break;
        }
        chars += extra;
        out.push(term.clone());
    }
    out
}

/// `data.txt` word column, then `plus-quick-phrases.txt`, then `plus-english.txt`.
/// Comment lines (`#`) are skipped. The built-in 70k-word English lexicon is
/// not read; only the user directory is.
pub fn load_user_dir(dir: &Path) -> Vec<String> {
    let mut terms = Vec::new();
    let mut seen = HashSet::new();
    if let Some(text) = read_lossy(&dir.join("data.txt")) {
        for line in text.lines() {
            if terms.len() >= MAX_TERMS {
                break;
            }
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(word) = line.split_whitespace().next() {
                push_term(&mut terms, &mut seen, word);
            }
        }
    }
    for name in ["plus-quick-phrases.txt", "plus-english.txt"] {
        let Some(text) = read_lossy(&dir.join(name)) else {
            continue;
        };
        for line in text.lines() {
            if terms.len() >= MAX_TERMS {
                break;
            }
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            push_term(&mut terms, &mut seen, line);
        }
    }
    terms
}

fn push_term(terms: &mut Vec<String>, seen: &mut HashSet<String>, raw: &str) {
    if terms.len() >= MAX_TERMS {
        return;
    }
    let clipped = clip_term(raw);
    if !is_term(&clipped) || !seen.insert(clipped.to_lowercase()) {
        return;
    }
    terms.push(clipped);
}

fn read_lossy(path: &Path) -> Option<String> {
    fs::read(path)
        .ok()
        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn prompt_stops_at_the_character_budget() {
        let terms = vec!["小麥注音".into(), "OpenCode".into(), "x".repeat(40)];
        let prompt = prompt_for(&terms, 20);
        assert_eq!(prompt, "小麥注音, OpenCode");
        assert!(prompt.chars().count() <= 20);
    }

    #[test]
    fn prompt_dedups_case_insensitively_and_clips() {
        let long = format!("{}TAIL", "詞".repeat(70));
        let terms = vec!["OpenCode".into(), "opencode".into(), long];
        let prompt = prompt_for(&terms, 10_000);
        assert!(prompt.starts_with("OpenCode, "));
        assert_eq!(
            prompt.matches("OpenCode").count() + prompt.matches("opencode").count(),
            1
        );
        let second = prompt.split(", ").nth(1).unwrap();
        assert_eq!(second.chars().count(), MAX_TERM_CHARS);
        assert!(!second.contains("TAIL"));
    }

    #[test]
    fn clauses_are_not_terms() {
        // Hex #3134: a whole Chinese clause must not become a term.
        assert!(!is_term("上面很多说法，说已经看到了AGY，在开发新功能"));
        assert!(!is_term("今天天氣很好我們出去走走"));
        assert!(!is_term("好的。"));
        assert!(is_term("AGY"));
        assert!(is_term("新酷音"));
        assert!(is_term("中華電信"));
        assert!(is_term("Visual Studio Code"));
        let got = sanitize_terms(&[
            "OpenCode".into(),
            "opencode".into(),
            "我說，這不是詞".into(),
            " ".into(),
            "新酷音".into(),
        ]);
        assert_eq!(got, vec!["OpenCode", "新酷音"]);
    }

    #[test]
    fn terms_for_caps_count_and_space_joined_length() {
        let terms: Vec<String> = (0..30).map(|i| format!("t{i}")).collect();
        assert_eq!(terms_for(&terms, 24, 10_000).len(), 24);
        // "t0 t1 t2" is 8 chars; t3 would make 11.
        assert_eq!(terms_for(&terms, 24, 10), vec!["t0", "t1", "t2"]);
        assert!(terms_for(&terms, 24, 0).is_empty());
    }

    #[test]
    fn user_dir_reads_the_word_column_and_skips_comments() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("voxkit-vocab-{stamp}"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("data.txt"),
            "# comment\n小麥注音 ㄒㄧㄠˇ-ㄇㄞˋ\n\nOpenCode ㄛ\n",
        )
        .unwrap();
        fs::write(dir.join("plus-quick-phrases.txt"), "早安\n# no\n").unwrap();
        fs::write(dir.join("plus-english.txt"), "fcitx\nOpenCode\n").unwrap();
        let terms = load_user_dir(&dir);
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(terms, vec!["小麥注音", "OpenCode", "早安", "fcitx"]);
    }
}
