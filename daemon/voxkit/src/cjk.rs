//! Chinese-English output formatting for dictation, ported from Hex
//! (anomalyco/hex, MIT): `src/dictation/style/cjk.rs` and
//! `src/transcription/cjk_spacing.rs` at 5a9d956 (PR #3137).
//!
//! [`format`] runs after OpenCC on every transcript. It is deterministic and
//! model-free (tens of microseconds) and strictly gated: text without Han
//! characters, or with Japanese kana, comes back byte for byte.
//!
//! - Spaces between two Han characters, and around full-width punctuation,
//!   are dropped (Qwen3-ASR and chunk joins sometimes write them).
//! - Half-width `, ; :` next to Chinese, and `. ? !` ending a Chinese clause,
//!   become full-width.
//! - With `cjk_spacing`, one space separates Chinese from a Latin word or
//!   number ("用 GitHub 開"). Technical spans stay atomic: URLs, paths, CLI
//!   flags, `C++`, `.NET`, `$VAR`, emails, semver, `15%`, `12:30`. Counter
//!   numbers stay attached (`第10行`, `3個`).

use std::ops::Range;

/// A CJK Han ideograph.
pub fn is_han(c: char) -> bool {
    matches!(c,
        '\u{3400}'..='\u{4dbf}'
        | '\u{4e00}'..='\u{9fff}'
        | '\u{f900}'..='\u{faff}'
        | '\u{20000}'..='\u{2fa1f}')
}

/// Hiragana or katakana.
pub fn is_kana(c: char) -> bool {
    matches!(c, '\u{3040}'..='\u{30ff}' | '\u{31f0}'..='\u{31ff}')
}

/// CJK and full-width punctuation such as 。，、？！：；「」（）.
pub fn is_wide_punctuation(c: char) -> bool {
    matches!(c,
        '\u{3000}'..='\u{303f}'
        | '\u{ff01}'..='\u{ff0f}'
        | '\u{ff1a}'..='\u{ff20}'
        | '\u{ff3b}'..='\u{ff40}'
        | '\u{ff5b}'..='\u{ff65}')
}

/// A character Chinese or Japanese sets without spaces around it.
pub fn is_spaceless(c: char) -> bool {
    is_han(c) || is_kana(c) || is_wide_punctuation(c)
}

/// The full-width form Chinese writes for a half-width mark.
pub fn full_width(c: char) -> Option<char> {
    Some(match c {
        ',' => '，',
        '?' => '？',
        '!' => '！',
        ';' => '；',
        ':' => '：',
        '.' => '。',
        _ => return None,
    })
}

/// Joins trimmed transcript pieces: one space between spaced scripts, none
/// between two spaceless CJK characters or around full-width punctuation.
pub fn join_pieces<'a>(pieces: impl IntoIterator<Item = &'a str>) -> String {
    let mut out = String::new();
    for piece in pieces {
        let piece = piece.trim();
        if piece.is_empty() {
            continue;
        }
        if let (Some(before), Some(after)) = (out.chars().next_back(), piece.chars().next()) {
            if !((is_spaceless(before) && is_spaceless(after))
                || is_wide_punctuation(before)
                || is_wide_punctuation(after))
            {
                out.push(' ');
            }
        }
        out.push_str(piece);
    }
    out
}

/// Formats a Chinese or mixed Chinese-English transcript. See the module
/// docs. Unchanged when it has no Han character or has kana.
pub fn format(text: &str, cjk_spacing: bool) -> String {
    if !text.chars().any(is_han) || text.chars().any(is_kana) {
        return text.to_owned();
    }
    let spans = scan_spans(text);
    render_spans(text, &spans, cjk_spacing)
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum Span {
    Han(Range<usize>),
    WidePunct(Range<usize>),
    WideChar(char),
    Protected(Range<usize>),
    Space(Range<usize>),
    Newline(Range<usize>),
    AsciiPunct(char),
    Other(Range<usize>),
}

fn scan_spans(text: &str) -> Vec<Span> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut index = 0;
    while index < bytes.len() {
        let ch = text[index..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        if ch == '\n' {
            spans.push(Span::Newline(index..index + 1));
            index += 1;
            continue;
        }
        if ch == '\r' {
            let end = if bytes.get(index + 1) == Some(&b'\n') {
                index + 2
            } else {
                index + 1
            };
            spans.push(Span::Newline(index..end));
            index = end;
            continue;
        }
        if ch == ' ' || ch == '\t' {
            let mut end = index + ch_len;
            while end < bytes.len() && matches!(bytes[end], b' ' | b'\t') {
                end += 1;
            }
            spans.push(Span::Space(index..end));
            index = end;
            continue;
        }
        if is_han(ch) {
            let mut end = index + ch_len;
            while let Some(next) = text[end..].chars().next().filter(|&c| is_han(c)) {
                end += next.len_utf8();
            }
            spans.push(Span::Han(index..end));
            index = end;
            continue;
        }
        if is_wide_punctuation(ch) {
            let mut end = index + ch_len;
            while let Some(next) = text[end..]
                .chars()
                .next()
                .filter(|&c| is_wide_punctuation(c))
            {
                end += next.len_utf8();
            }
            spans.push(Span::WidePunct(index..end));
            index = end;
            continue;
        }
        if let Some(end) = scan_protected(text, index) {
            spans.push(Span::Protected(index..end));
            index = end;
            continue;
        }
        if ch.is_ascii_punctuation() {
            spans.push(Span::AsciiPunct(ch));
            index += 1;
            continue;
        }
        let mut end = index + ch_len;
        while let Some(next) = text[end..].chars().next() {
            if next.is_ascii() || next.is_whitespace() || is_han(next) || is_wide_punctuation(next)
            {
                break;
            }
            if next.is_alphabetic() && ch.is_alphabetic() {
                end += next.len_utf8();
            } else {
                break;
            }
        }
        if ch.is_alphabetic() {
            spans.push(Span::Protected(index..end));
        } else {
            spans.push(Span::Other(index..end));
        }
        index = end;
    }
    spans
}

fn prev_char_is(text: &str, start: usize, f: impl Fn(char) -> bool) -> bool {
    text[..start].chars().next_back().is_some_and(f)
}

/// An atomic technical or Latin/digit span starting at byte `start`.
fn scan_protected(text: &str, start: usize) -> Option<usize> {
    let rest = &text[start..];
    let bytes = rest.as_bytes();
    let first = *bytes.first()?;

    // Inline `code` on one line.
    if first == b'`' {
        if let Some(close) = rest[1..].find('`') {
            if !rest[1..1 + close].contains('\n') {
                return Some(start + 1 + close + 1);
            }
        }
    }

    // URL with a scheme.
    for scheme in [
        "https://", "http://", "wss://", "ws://", "ssh://", "ftp://", "file://",
    ] {
        if rest
            .get(..scheme.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(scheme))
        {
            let mut len = scheme.len();
            while let Some(&b) = bytes.get(len) {
                if b.is_ascii_graphic() && !matches!(b, b'`' | b'"' | b'<' | b'>') {
                    len += 1;
                } else {
                    break;
                }
            }
            while len > scheme.len() {
                let last = bytes[len - 1];
                let unbalanced_paren = last == b')'
                    && rest[..len].bytes().filter(|&b| b == b')').count()
                        > rest[..len].bytes().filter(|&b| b == b'(').count();
                if matches!(last, b',' | b'.' | b';' | b':' | b'!' | b'?') || unbalanced_paren {
                    len -= 1;
                } else {
                    break;
                }
            }
            if len > scheme.len() {
                return Some(start + len);
            }
        }
    }

    // ~/foo, ./foo, ../foo, /usr/local/bin.
    let path_start = rest.starts_with("~/")
        || rest.starts_with("./")
        || rest.starts_with("../")
        || (first == b'/'
            && bytes.get(1).is_some_and(u8::is_ascii_alphanumeric)
            && (start == 0 || !prev_char_is(text, start, |c| c.is_ascii_alphanumeric())));
    if path_start {
        let len = scan_path_len(rest);
        if len > 2 {
            return Some(start + len);
        }
    }

    // --long-flag, -v.
    if rest.starts_with("--") && bytes.get(2).is_some_and(u8::is_ascii_alphanumeric) {
        let mut len = 3;
        while bytes
            .get(len)
            .is_some_and(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'=' | b'.'))
        {
            len += 1;
        }
        while matches!(bytes.get(len - 1), Some(b'.')) {
            len -= 1;
        }
        return Some(start + len);
    }
    if first == b'-'
        && bytes.get(1).is_some_and(u8::is_ascii_alphabetic)
        && (start == 0 || !prev_char_is(text, start, |c| c.is_ascii_alphanumeric()))
    {
        let mut len = 2;
        while bytes.get(len).is_some_and(u8::is_ascii_alphanumeric) {
            len += 1;
        }
        return Some(start + len);
    }

    // .NET, .env.
    if first == b'.'
        && bytes.get(1).is_some_and(u8::is_ascii_alphabetic)
        && (start == 0
            || prev_char_is(text, start, |c| {
                c.is_whitespace() || is_han(c) || is_wide_punctuation(c)
            }))
    {
        let mut len = 2;
        while bytes
            .get(len)
            .is_some_and(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            len += 1;
        }
        return Some(start + len);
    }

    // $ENV_VAR, @handle.
    if matches!(first, b'$' | b'@')
        && bytes
            .get(1)
            .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
    {
        let mut len = 2;
        while bytes
            .get(len)
            .is_some_and(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        {
            len += 1;
        }
        while matches!(bytes.get(len - 1), Some(b'.' | b'-')) {
            len -= 1;
        }
        return Some(start + len);
    }

    // Word, number, identifier, semver, email, relative path, time.
    if !first.is_ascii_alphanumeric() {
        return None;
    }
    let mut len = 1;
    while len < bytes.len() {
        let b = bytes[len];
        if b.is_ascii_alphanumeric() {
            len += 1;
            continue;
        }
        if matches!(b, b'.' | b'-' | b'_' | b'/' | b'@')
            && bytes.get(len + 1).is_some_and(u8::is_ascii_alphanumeric)
        {
            len += 1;
            continue;
        }
        if b == b':' && bytes.get(len + 1).is_some_and(u8::is_ascii_digit) {
            len += 1;
            continue;
        }
        if b == b'\'' && bytes.get(len + 1).is_some_and(u8::is_ascii_alphabetic) {
            len += 1;
            continue;
        }
        break;
    }
    // C++, C#, F#, 15%, 99.5%.
    if len == 1 && matches!(first, b'C' | b'c') && rest[1..].starts_with("++") {
        len += 2;
    } else if (len == 1
        && matches!(first, b'C' | b'c' | b'F' | b'f')
        && bytes.get(1) == Some(&b'#'))
        || (bytes[..len].iter().any(u8::is_ascii_digit) && bytes.get(len) == Some(&b'%'))
    {
        len += 1;
    }
    Some(start + len)
}

fn scan_path_len(rest: &str) -> usize {
    let bytes = rest.as_bytes();
    let mut len = 0;
    while let Some(&b) = bytes.get(len) {
        if b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'-' | b'_' | b'~') {
            len += 1;
        } else {
            break;
        }
    }
    while len > 1 && matches!(bytes[len - 1], b'.' | b',') {
        len -= 1;
    }
    len
}

fn render_spans(text: &str, raw: &[Span], cjk_spacing: bool) -> String {
    // Pass 1: widen ASCII punctuation that belongs to a Chinese clause.
    let mut spans = Vec::with_capacity(raw.len());
    let mut saw_han_on_line = false;
    let mut ascii_words_since_cjk = 0usize;
    for (index, span) in raw.iter().enumerate() {
        match span {
            Span::Newline(_) => {
                saw_han_on_line = false;
                ascii_words_since_cjk = 0;
                spans.push(span.clone());
            }
            Span::Han(_) => {
                saw_han_on_line = true;
                ascii_words_since_cjk = 0;
                spans.push(span.clone());
            }
            Span::WidePunct(_) | Span::WideChar(_) => {
                ascii_words_since_cjk = 0;
                spans.push(span.clone());
            }
            Span::Protected(_) => {
                ascii_words_since_cjk += 1;
                spans.push(span.clone());
            }
            Span::AsciiPunct(ch) => {
                let prev = prev_non_space(raw, index);
                let next = next_non_space(raw, index);
                let prev_is_han = matches!(prev, Some(Span::Han(_)));
                let next_is_han = matches!(next, Some(Span::Han(_)));
                let widen = match ch {
                    ',' | ';' | ':' => prev_is_han || next_is_han,
                    '.' | '?' | '!' => {
                        prev_is_han
                            || next_is_han
                            || (saw_han_on_line
                                && matches!(prev, Some(Span::Protected(_)))
                                && ascii_words_since_cjk <= 1)
                    }
                    _ => false,
                };
                match (widen, full_width(*ch)) {
                    (true, Some(wide)) => {
                        ascii_words_since_cjk = 0;
                        spans.push(Span::WideChar(wide));
                    }
                    _ => spans.push(span.clone()),
                }
            }
            _ => spans.push(span.clone()),
        }
    }

    // Pass 2: drop spaces Chinese does not write.
    let mut cleaned: Vec<Span> = Vec::with_capacity(spans.len());
    for (index, span) in spans.iter().enumerate() {
        if matches!(span, Span::Space(_)) {
            let prev = cleaned.last();
            let next = spans[index + 1..]
                .iter()
                .find(|c| !matches!(c, Span::Space(_)));
            let drop = matches!(
                (prev, next),
                (None, _)
                    | (_, None)
                    | (Some(Span::Newline(_)), _)
                    | (_, Some(Span::Newline(_)))
                    | (Some(Span::WidePunct(_) | Span::WideChar(_)), _)
                    | (_, Some(Span::WidePunct(_) | Span::WideChar(_)))
                    | (Some(Span::Han(_)), Some(Span::Han(_) | Span::Protected(_)))
                    | (Some(Span::Protected(_)), Some(Span::Han(_)))
            );
            if !drop {
                cleaned.push(span.clone());
            }
            continue;
        }
        cleaned.push(span.clone());
    }

    // Pass 3: write, adding one space at Chinese/Latin boundaries.
    let mut out = String::with_capacity(text.len() + 8);
    for (index, span) in cleaned.iter().enumerate() {
        if cjk_spacing && index > 0 {
            let insert = match (&cleaned[index - 1], span) {
                (Span::Han(_), Span::Protected(range)) => {
                    !is_counter_bound_digits(text, &cleaned, index, range)
                }
                (Span::Protected(range), Span::Han(_)) => {
                    !is_counter_bound_digits(text, &cleaned, index - 1, range)
                }
                _ => false,
            };
            if insert {
                out.push(' ');
            }
        }
        match span {
            Span::Han(r)
            | Span::WidePunct(r)
            | Span::Protected(r)
            | Span::Newline(r)
            | Span::Other(r) => out.push_str(&text[r.clone()]),
            Span::WideChar(ch) | Span::AsciiPunct(ch) => out.push(*ch),
            Span::Space(_) => out.push(' '),
        }
    }
    out
}

fn prev_non_space(spans: &[Span], index: usize) -> Option<&Span> {
    spans[..index]
        .iter()
        .rev()
        .find(|s| !matches!(s, Span::Space(_)))
}

fn next_non_space(spans: &[Span], index: usize) -> Option<&Span> {
    spans[index + 1..]
        .iter()
        .find(|s| !matches!(s, Span::Space(_)))
}

/// Digits that read with a Chinese ordinal or counter: `第10`, `3個`.
fn is_counter_bound_digits(text: &str, spans: &[Span], at: usize, range: &Range<usize>) -> bool {
    let slice = &text[range.clone()];
    if slice.is_empty() || !slice.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let after_ordinal = at > 0
        && matches!(&spans[at - 1], Span::Han(prev)
            if text[prev.clone()].chars().next_back().is_some_and(|c| matches!(c, '第' | '初')));
    let before_counter = matches!(spans.get(at + 1), Some(Span::Han(next))
        if text[next.clone()].chars().next().is_some_and(is_counter_suffix));
    after_ordinal || before_counter
}

#[rustfmt::skip]
fn is_counter_suffix(c: char) -> bool {
    matches!(c,
        '年' | '月' | '日' | '号' | '號' | '时' | '時' | '点' | '點' | '分' | '秒'
        | '天' | '周' | '週' | '岁' | '歲' | '个' | '個' | '次' | '章' | '节'
        | '節' | '行' | '列' | '页' | '頁' | '条' | '條' | '项' | '項' | '种'
        | '種' | '位' | '名' | '台' | '臺' | '部' | '件' | '份' | '套' | '批'
        | '组' | '組' | '层' | '層' | '楼' | '樓' | '栋' | '棟' | '期' | '届'
        | '屆' | '级' | '級' | '班' | '倍' | '成' | '折' | '元' | '块' | '塊'
        | '毛' | '角' | '万' | '萬' | '亿' | '億' | '千' | '百' | '十' | '度')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn english_and_japanese_pass_through() {
        for text in [
            "Ship it on Thursday, OK?",
            "  spaced  ",
            "これはテスト。漢字",
        ] {
            assert_eq!(format(text, true), text);
        }
    }

    #[test]
    fn spaces_chinese_and_latin() {
        assert_eq!(format("用GitHub開issue", true), "用 GitHub 開 issue");
        assert_eq!(format("用GitHub開issue", false), "用GitHub開issue");
        assert_eq!(format("我在 用 Linux", true), "我在用 Linux");
    }

    #[test]
    fn drops_spaces_between_han_and_around_wide_punct() {
        assert_eq!(format("甚 至 出 现 ， 然后", true), "甚至出现，然后");
    }

    #[test]
    fn widens_clause_punctuation() {
        assert_eq!(format("好的, 我知道了.", true), "好的，我知道了。");
        assert_eq!(format("你用 Rust?", true), "你用 Rust？");
        // A dot inside a version or decimal stays.
        assert_eq!(format("升級到v1.2.3版", true), "升級到 v1.2.3 版");
    }

    #[test]
    fn keeps_technical_spans_atomic() {
        assert_eq!(
            format("打開https://example.com/a.b看", true),
            "打開 https://example.com/a.b 看"
        );
        assert_eq!(format("執行--locked參數", true), "執行 --locked 參數");
        assert_eq!(format("寫C++跟.NET", true), "寫 C++ 跟 .NET");
        assert_eq!(
            format("寄到a.b@example.com吧", true),
            "寄到 a.b@example.com 吧"
        );
        assert_eq!(format("看~/src/main.rs檔", true), "看 ~/src/main.rs 檔");
        assert_eq!(format("成長15%了", true), "成長 15% 了");
    }

    #[test]
    fn counters_stay_attached() {
        assert_eq!(format("第10行有3個錯", true), "第10行有3個錯");
        assert_eq!(format("大約 5 GB", true), "大約 5 GB");
    }

    #[test]
    fn join_pieces_respects_scripts() {
        assert_eq!(join_pieces(["你好", "世界"]), "你好世界");
        assert_eq!(join_pieces(["hello", "world"]), "hello world");
        assert_eq!(join_pieces(["你好。", "OK"]), "你好。OK");
        assert_eq!(join_pieces(["用", "Rust"]), "用 Rust");
        assert_eq!(join_pieces([" ", "a"]), "a");
    }
}
