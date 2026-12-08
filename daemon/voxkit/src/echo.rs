//! Drops vocabulary echoes: Qwen3-ASR and Whisper sometimes read their term
//! list or prompt back on silence, noise or at clip edges ("OpenCode Hex
//! 小麥注音", "詞彙：…", "OpenCode OpenCode"). Genuine speech, including a
//! dictation of a single listed term, is kept.
//!
//! Ported from Hex (anomalyco/hex, MIT), `src/transcription/prompt_echo.rs`
//! at 5a9d956 (PR #3137), on the transcript text only: voxkit does not keep
//! segments or word timings.

use crate::cjk::{is_han, join_pieces};

const WRAPPER_PREFIXES: &[&str] = &[
    "vocabulary",
    "glossary",
    "hotwords",
    "hotword list",
    "terms",
    "keywords",
    "context",
    "prompt",
    "词汇",
    "詞彙",
    "词表",
    "詞表",
    "热词列表",
    "熱詞列表",
    "热词",
    "熱詞",
];

/// `text` without a whole-transcript echo, or without echoed clauses at its
/// start or end. `terms` is what the model was given: the vocabulary list,
/// or a prompt split on its separators (see [`prompt_terms`]).
pub fn drop_echo(text: &str, terms: &[String]) -> String {
    let terms: Vec<String> = terms
        .iter()
        .map(|t| normalize_chunk(t))
        .filter(|t| !t.is_empty())
        .collect();
    if terms.is_empty() {
        return text.to_string();
    }
    if is_echo(text, &terms) {
        return String::new();
    }
    strip_edge_echo_clauses(text, &terms).unwrap_or_else(|| text.to_string())
}

/// Stock phrases Whisper/ASR invents for a near-silent clip with no speech in
/// it (Hex #3575): a breath or room noise left after the last pause decodes as
/// "Thank you." or "Okay.". Real speech says these too, so they are only
/// dropped as the whole text of a piece the speech detector heard nothing in.
const SILENCE_PHRASES: &[&str] = &[
    "Thank you",
    "Thank you very much",
    "Thank you so much",
    "Thank you for watching",
    "Thanks for watching",
    "Thanks",
    "Okay",
    "OK",
    "Bye",
    "Bye bye",
    "You",
];

/// Whether `text` is nothing but one of [`SILENCE_PHRASES`], matched on its
/// letters and digits alone, case-insensitively.
pub fn is_silence_phrase(text: &str) -> bool {
    let candidate = normalize_chunk(text);
    if candidate.is_empty() {
        return false;
    }
    SILENCE_PHRASES
        .iter()
        .any(|phrase| normalize_chunk(phrase) == candidate)
}

/// Drops the decode of a piece the speech detector heard nothing in when it is
/// only a stock silence hallucination phrase (Hex #3575).
pub fn drop_silence_phrase(unheard: bool, text: String) -> String {
    if unheard && is_silence_phrase(&text) {
        String::new()
    } else {
        text
    }
}

/// A comma-separated context prompt split into its terms.
pub fn prompt_terms(prompt: &str) -> Vec<String> {
    prompt
        .split(is_separator)
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect()
}

fn normalize_spoken(text: &str) -> String {
    text.split_whitespace()
        .filter_map(|word| {
            let word = word.trim_matches(|c: char| {
                c.is_ascii_punctuation()
                    || matches!(
                        c,
                        '，' | '。' | '？' | '！' | '；' | '：' | '、' | '[' | ']' | '【' | '】'
                    )
            });
            if word.is_empty() {
                return None;
            }
            let word = word.to_ascii_lowercase();
            Some(match word.as_str() {
                "zero" => "0".into(),
                "one" => "1".into(),
                "two" => "2".into(),
                "three" => "3".into(),
                "four" => "4".into(),
                "five" => "5".into(),
                "six" => "6".into(),
                "seven" => "7".into(),
                "eight" => "8".into(),
                "nine" => "9".into(),
                _ => word,
            })
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn is_separator(c: char) -> bool {
    matches!(c, ',' | ';' | '\n' | '，' | '；' | '、')
}

fn normalize_chunk(text: &str) -> String {
    normalize_spoken(&text.replace(is_separator, " "))
}

fn strip_wrapper_prefix(text: &str) -> Option<&str> {
    let trimmed = text.trim_start();
    for prefix in WRAPPER_PREFIXES {
        let Some(head) = trimmed.get(..prefix.len()) else {
            continue;
        };
        if !head.eq_ignore_ascii_case(prefix) {
            continue;
        }
        let Some(rest) = trimmed.get(prefix.len()..) else {
            continue;
        };
        if let Some(after) = rest.trim_start().strip_prefix([':', '：']) {
            return Some(after.trim_start());
        }
    }
    None
}

fn matches_slice(candidate: &str, spaceless_han: bool, slice: &[String]) -> bool {
    candidate == slice.join(" ") || (spaceless_han && candidate == slice.concat())
}

fn is_echo(text: &str, terms: &[String]) -> bool {
    if terms.is_empty() {
        return false;
    }
    let wrapped = strip_wrapper_prefix(text);
    let candidate = normalize_chunk(wrapped.unwrap_or(text));
    if candidate.is_empty() {
        return false;
    }
    if terms.len() == 1 {
        let single = &terms[0];
        return (wrapped.is_some() && candidate == *single) || is_repeated_term(&candidate, single);
    }
    let spaceless_han = !candidate.contains(' ') && candidate.chars().any(is_han);
    if matches_slice(&candidate, spaceless_han, terms) {
        return true;
    }
    if terms.len() >= 3 {
        for len in 2..terms.len() {
            if matches_slice(&candidate, spaceless_han, &terms[..len])
                || matches_slice(&candidate, spaceless_han, &terms[terms.len() - len..])
            {
                return true;
            }
        }
        for len in 3..terms.len() {
            for start in 1..=terms.len() - len {
                if matches_slice(&candidate, spaceless_han, &terms[start..start + len]) {
                    return true;
                }
            }
        }
    }
    false
}

fn is_repeated_term(candidate: &str, single: &str) -> bool {
    if single.is_empty() || candidate.len() <= single.len() {
        return false;
    }
    let (mut rest, mut count) = (candidate, 0usize);
    while let Some(after) = rest.strip_prefix(single) {
        count += 1;
        if after.is_empty() {
            return count >= 2;
        }
        match after.strip_prefix(' ') {
            Some(next) => rest = next,
            None if single.chars().all(is_han) => rest = after,
            None => return false,
        }
    }
    false
}

fn strip_edge_echo_clauses(text: &str, terms: &[String]) -> Option<String> {
    let clauses = split_sentence_clauses(text);
    if clauses.len() < 2 {
        return None;
    }
    let (mut lead, mut tail) = (0, clauses.len());
    while lead < clauses.len() && is_echo(clauses[lead], terms) {
        lead += 1;
    }
    while tail > lead && is_echo(clauses[tail - 1], terms) {
        tail -= 1;
    }
    (lead > 0 || tail < clauses.len()).then(|| join_pieces(clauses[lead..tail].iter().copied()))
}

fn split_sentence_clauses(text: &str) -> Vec<&str> {
    let (mut out, mut start) = (Vec::new(), 0);
    for (index, ch) in text.char_indices() {
        if matches!(ch, '.' | '!' | '?' | '。' | '！' | '？' | '\n') {
            let end = index + ch.len_utf8();
            let next = text[end..].chars().next();
            if next.map_or(true, |n| {
                n.is_whitespace() || matches!(ch, '。' | '！' | '？' | '\n')
            }) {
                let slice = text[start..end].trim();
                if !slice.is_empty() {
                    out.push(slice);
                }
                start = end;
            }
        }
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn terms(list: &[&str]) -> Vec<String> {
        list.iter().map(|t| t.to_string()).collect()
    }

    #[test]
    fn whole_list_echo_is_dropped() {
        let t = terms(&["OpenCode", "Hex", "小麥注音"]);
        assert_eq!(drop_echo("OpenCode Hex 小麥注音", &t), "");
        assert_eq!(drop_echo("OpenCode, Hex, 小麥注音.", &t), "");
        assert_eq!(drop_echo("詞彙：OpenCode Hex 小麥注音", &t), "");
        // A prefix or suffix run of two or more terms.
        assert_eq!(drop_echo("OpenCode Hex", &t), "");
        assert_eq!(drop_echo("Hex 小麥注音", &t), "");
    }

    #[test]
    fn repeated_single_term_is_dropped_but_one_dictated_term_is_kept() {
        let t = terms(&["OpenCode"]);
        assert_eq!(drop_echo("OpenCode OpenCode OpenCode", &t), "");
        assert_eq!(drop_echo("OpenCode", &t), "OpenCode");
        let han = terms(&["新酷音"]);
        assert_eq!(drop_echo("新酷音新酷音", &han), "");
        assert_eq!(drop_echo("新酷音", &han), "新酷音");
    }

    #[test]
    fn echoed_edge_clauses_are_stripped_from_real_speech() {
        let t = terms(&["OpenCode", "Hex", "小麥注音"]);
        assert_eq!(
            drop_echo("我今天要寫程式。OpenCode Hex 小麥注音。", &t),
            "我今天要寫程式。"
        );
        assert_eq!(
            drop_echo("用 OpenCode 寫程式", &t),
            "用 OpenCode 寫程式",
            "a term inside speech is speech"
        );
    }

    #[test]
    fn no_terms_no_change() {
        assert_eq!(drop_echo("你好", &[]), "你好");
        assert_eq!(prompt_terms("a, b，c、 "), vec!["a", "b", "c"]);
    }

    #[test]
    fn silence_phrases_match_only_as_whole_text() {
        assert!(is_silence_phrase(" Thank you."));
        assert!(is_silence_phrase("Okay."));
        assert!(is_silence_phrase("thanks for watching!"));
        assert!(!is_silence_phrase(""));
        assert!(!is_silence_phrase("Okay, let's go."));
        assert!(!is_silence_phrase("明天見。Thank you."));
        assert_eq!(drop_silence_phrase(true, " Thank you.".into()), "");
        assert_eq!(drop_silence_phrase(false, "Thank you.".into()), "Thank you.");
    }
}
