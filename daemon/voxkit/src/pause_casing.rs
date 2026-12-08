//! The seam between two pause-separated chunks of one dictation.
//!
//! Ported from Hex (anomalyco/hex, MIT), `src/transcription/engine/pause_casing.rs`
//! (PRs #3187, #3582).
//!
//! Each sealed chunk is decoded as its own clip, so the offline decoder both
//! capitalizes its first word and sometimes ends it with a sentence period the
//! speaker never said. Gluing the pieces back together then reads wrong:
//! "along the lines that they No longer" gains a mid-sentence capital, and
//! "we should probably do. Onboarding audits" gains a period that splits one
//! clause in two. [`join`] repairs both at the seam only, never inside a chunk,
//! and leaves names, acronyms, camelCase, "I", and active terms alone.

/// Repairs the junction between `previous` and `next`, returning `next`
/// recased. A trailing period after a word that cannot end a sentence is
/// dropped from `previous`, and an ordinary word starting `next` loses the
/// capital it only had because it opened a fresh clip.
pub fn join(previous: &mut String, next: &str, terms: &[String]) -> String {
    strip_dangling_period(previous, next);
    lower_start(previous, next, terms)
}

/// Joins non-empty chunk transcripts and an optional tail transcript, repairing
/// English seam punctuation/casing and respecting CJK spacing rules.
pub fn join_transcripts(prefix: Vec<String>, tail: &str, terms: &[String]) -> String {
    let mut pieces: Vec<String> = Vec::with_capacity(prefix.len() + 1);
    for piece in prefix.into_iter().chain(std::iter::once(tail.to_string())) {
        let piece = piece.trim();
        if piece.is_empty() {
            continue;
        }
        let piece = match pieces.last_mut() {
            Some(previous) => join(previous, piece, terms),
            None => piece.to_string(),
        };
        pieces.push(piece);
    }
    crate::cjk::join_pieces(pieces.iter().map(String::as_str))
}

/// Whether any piece other than the dictation's last ends in a question mark
/// (Hex #3582). Each chunk is punctuated without the words after it, so a
/// clause cut at a pause often gains a `?` / `？` that splits one sentence;
/// only a decode of the whole clip punctuates such a seam properly.
pub fn asks_before_a_seam(prefix: &[String], tail_follows: bool) -> bool {
    let seams = if tail_follows {
        prefix.len()
    } else {
        prefix.len().saturating_sub(1)
    };
    prefix[..seams].iter().any(|piece| asks_at_seam(piece))
}

/// Whether a chunk ends with a question mark (after any closing quote or
/// bracket).
pub fn asks_at_seam(piece: &str) -> bool {
    piece
        .trim_end()
        .trim_end_matches(CLOSERS)
        .ends_with(['?', '\u{ff1f}'])
}

fn lower_start(previous: &str, next: &str, terms: &[String]) -> String {
    if ends_sentence(previous) {
        return next.to_string();
    }
    let Some((index, first)) = next.char_indices().find(|(_, c)| c.is_alphabetic()) else {
        return next.to_string();
    };
    if !first.is_ascii_uppercase() {
        return next.to_string();
    }
    let word = leading_word(&next[index..]);
    if keeps_capital(word, terms) {
        return next.to_string();
    }
    let mut out = String::with_capacity(next.len() + 1);
    out.push_str(&next[..index]);
    out.push(first.to_ascii_lowercase());
    out.push_str(&next[index + first.len_utf8()..]);
    out
}

fn strip_dangling_period(previous: &mut String, next: &str) {
    let trimmed = previous.trim_end();
    if !trimmed.ends_with('.') || trimmed.ends_with("..") {
        return;
    }
    let word = trailing_word(&trimmed[..trimmed.len() - 1]).to_lowercase();
    if !dangles(&word) || opens_sentence(next) {
        return;
    }
    let keep = trimmed.len() - 1;
    previous.truncate(keep);
    let keep = previous.trim_end().len();
    previous.truncate(keep);
}

const CLOSERS: &[char] = &[
    '\'', '"', '\u{201d}', '\u{2019}', ')', ']', '}', '\u{ff09}', '\u{3011}', '\u{300d}',
    '\u{300f}', '\u{300b}', '\u{2014}',
];

fn trailing_word(text: &str) -> &str {
    let end = text.len();
    let start = text[..end]
        .rfind(|c: char| !c.is_alphabetic())
        .map_or(0, |index| {
            index + text[index..].chars().next().map_or(1, char::len_utf8)
        });
    &text[start..end]
}

fn dangles(word: &str) -> bool {
    DANGLING_WORDS.binary_search(&word).is_ok()
}

fn opens_sentence(next: &str) -> bool {
    let word = first_word(next).to_lowercase().replace('\u{2019}', "'");
    SENTENCE_OPENERS.binary_search(&word.as_str()).is_ok()
}

fn first_word(text: &str) -> &str {
    match text.char_indices().find(|(_, c)| c.is_alphabetic()) {
        Some((index, _)) => leading_word(&text[index..]),
        None => "",
    }
}

fn ends_sentence(prefix: &str) -> bool {
    if prefix.trim_end().ends_with(['\n', '\r']) {
        return true;
    }
    prefix
        .trim_end()
        .trim_end_matches(CLOSERS)
        .ends_with([
            '.', '?', '!', '\u{3002}', '\u{ff1f}', '\u{ff01}', '\u{2026}', ':', ';', '\u{ff1a}',
            '\u{ff1b}',
        ])
}

fn leading_word(text: &str) -> &str {
    let end = text
        .find(|c: char| !(c.is_alphabetic() || c == '\'' || c == '\u{2019}'))
        .unwrap_or(text.len());
    &text[..end]
}

fn keeps_capital(word: &str, terms: &[String]) -> bool {
    if word == "I" || word.starts_with("I'") || word.starts_with("I\u{2019}") {
        return true;
    }
    if word.chars().filter(|c| c.is_uppercase()).count() >= 2 {
        return true;
    }
    let word = word.to_lowercase().replace('\u{2019}', "'");
    names_term(&word, terms) || is_proper_noun(&word)
}

fn names_term(word: &str, terms: &[String]) -> bool {
    terms.iter().any(|term| {
        term.split(|c: char| !c.is_alphanumeric())
            .find(|part| !part.is_empty())
            .is_some_and(|part| part.to_lowercase().replace('\u{2019}', "'") == word)
    })
}

fn is_proper_noun(word: &str) -> bool {
    PROPER_NOUNS.binary_search(&word).is_ok()
}

const PROPER_NOUNS: &[&str] = &[
    "amazon",
    "android",
    "anthropic",
    "apple",
    "april",
    "arabic",
    "august",
    "british",
    "chinese",
    "cloudflare",
    "css",
    "december",
    "dutch",
    "elixir",
    "english",
    "february",
    "figma",
    "french",
    "friday",
    "german",
    "github",
    "gitlab",
    "greek",
    "haskell",
    "hebrew",
    "hex",
    "hindi",
    "html",
    "india",
    "iphone",
    "italian",
    "italy",
    "january",
    "japanese",
    "java",
    "javascript",
    "july",
    "june",
    "korean",
    "kotlin",
    "latin",
    "linux",
    "london",
    "macos",
    "march",
    "may",
    "microsoft",
    "monday",
    "november",
    "october",
    "openai",
    "paris",
    "php",
    "polish",
    "portuguese",
    "python",
    "ruby",
    "russian",
    "rust",
    "saturday",
    "scala",
    "september",
    "slack",
    "spanish",
    "sql",
    "sunday",
    "swedish",
    "swift",
    "thai",
    "thursday",
    "tokyo",
    "tuesday",
    "turkish",
    "typescript",
    "vercel",
    "vietnamese",
    "vue",
    "wednesday",
];

const DANGLING_WORDS: &[&str] = &[
    "a",
    "about",
    "actually",
    "against",
    "almost",
    "although",
    "among",
    "an",
    "and",
    "any",
    "anyway",
    "are",
    "at",
    "automatically",
    "basically",
    "be",
    "because",
    "been",
    "being",
    "between",
    "but",
    "by",
    "can",
    "certainly",
    "cleanly",
    "clearly",
    "completely",
    "could",
    "definitely",
    "did",
    "directly",
    "do",
    "does",
    "during",
    "easily",
    "especially",
    "every",
    "exactly",
    "for",
    "from",
    "fully",
    "generally",
    "get",
    "got",
    "had",
    "has",
    "have",
    "her",
    "his",
    "however",
    "if",
    "in",
    "into",
    "is",
    "its",
    "keep",
    "let",
    "literally",
    "make",
    "may",
    "might",
    "mostly",
    "must",
    "my",
    "nearly",
    "need",
    "nor",
    "obviously",
    "of",
    "on",
    "onto",
    "or",
    "our",
    "particularly",
    "partly",
    "probably",
    "properly",
    "put",
    "quickly",
    "rarely",
    "really",
    "shall",
    "should",
    "simply",
    "since",
    "some",
    "store",
    "surely",
    "than",
    "the",
    "their",
    "though",
    "through",
    "to",
    "toward",
    "towards",
    "truly",
    "try",
    "unless",
    "until",
    "use",
    "usually",
    "want",
    "was",
    "were",
    "whether",
    "which",
    "while",
    "will",
    "with",
    "without",
    "would",
];

const SENTENCE_OPENERS: &[&str] = &[
    "actually",
    "again",
    "alright",
    "also",
    "and",
    "anyway",
    "but",
    "finally",
    "first",
    "he",
    "here",
    "hey",
    "hi",
    "how",
    "however",
    "i",
    "if",
    "in",
    "it",
    "just",
    "lastly",
    "let's",
    "maybe",
    "meanwhile",
    "next",
    "no",
    "now",
    "oh",
    "ok",
    "okay",
    "or",
    "otherwise",
    "so",
    "somehow",
    "still",
    "suddenly",
    "then",
    "there",
    "therefore",
    "these",
    "they",
    "this",
    "those",
    "thus",
    "today",
    "tomorrow",
    "wait",
    "we",
    "well",
    "what",
    "when",
    "where",
    "whether",
    "which",
    "why",
    "yeah",
    "yes",
    "yesterday",
    "yet",
    "you",
];

#[cfg(test)]
mod tests {
    use super::*;

    fn join_at(previous: &str, next: &str) -> String {
        let mut previous = previous.to_string();
        let next = join(&mut previous, next, &[]);
        crate::cjk::join_pieces([previous.as_str(), next.as_str()])
    }

    #[test]
    fn lookup_tables_are_sorted_and_unique() {
        for table in [PROPER_NOUNS, DANGLING_WORDS, SENTENCE_OPENERS] {
            assert!(table.windows(2).all(|pair| pair[0] < pair[1]));
            assert!(table.iter().all(|word| word.to_lowercase() == *word));
        }
    }

    #[test]
    fn ordinary_word_started_mid_sentence_loses_capital() {
        assert_eq!(
            join_at("along the lines that they", "No longer allow it."),
            "along the lines that they no longer allow it."
        );
        assert_eq!(
            join_at("let someone know", "In the right place."),
            "let someone know in the right place."
        );
        assert_eq!(join_at("he told me", "It's fine."), "he told me it's fine.");
    }

    #[test]
    fn bogus_period_after_dangling_word_is_dropped() {
        assert_eq!(
            join_at("we should probably do.", "Onboarding audits every so often."),
            "we should probably do onboarding audits every so often."
        );
        assert_eq!(
            join_at("so it can easily.", "Audit that once in a while."),
            "so it can easily audit that once in a while."
        );
        assert_eq!(
            join_at("I think we should.", "So let's start tomorrow."),
            "I think we should. So let's start tomorrow."
        );
    }

    #[test]
    fn question_mark_at_seam_is_flagged() {
        assert!(asks_at_seam("whether the backup finished?"));
        assert!(asks_at_seam("好嗎？"));
        assert!(asks_at_seam("he asked \"why?\""));
        assert!(!asks_at_seam("I tried it last night."));
        assert!(asks_before_a_seam(&["finished?".into()], true));
        assert!(!asks_before_a_seam(&["finished?".into()], false));
        assert!(asks_before_a_seam(&["好嗎？".into(), "對。".into()], false));
    }

    #[test]
    fn names_and_active_terms_keep_capital() {
        for word in ["I", "I'm", "API", "GitHub", "Monday", "Rust"] {
            assert!(keeps_capital(word, &[]), "{word}");
        }
        assert!(keeps_capital("Alice", &["Alice".into()]));
        assert!(!keeps_capital("Alice", &[]));
    }
}
