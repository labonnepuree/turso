//! FTS5's `unicode61` tokenizer: `WITH (tokenizer = 'unicode61')`.
//!
//! A port of `fts5UnicodeTokenize` (SQLite's `ext/fts5/fts5_tokenize.c`) and the functions of
//! `ext/fts5/fts5_unicode2.c` it calls, with their tables generated from SQLite 3.50.2
//! (`unicode61_tables.rs`). An index made with it holds the tokens FTS5 makes of the same text:
//!
//! - A token is a run of token characters: ASCII letters and digits, and outside ASCII the
//!   categories `L*`, `N*` and `Co`, plus every code point SQLite's tables do not list. A
//!   diacritic (U+0300 to U+0331, as SQLite lists them) continues a token but does not start one.
//! - Each character is folded to lower case by SQLite's table, and with `remove_diacritics` 1 or 2
//!   its diacritics are removed as SQLite removes them; a diacritic folds to nothing.
//! - A token keeps at most `FTS5_MAX_TOKEN_SIZE` bytes, 32,768, as FTS5 indexes and queries it.
//!
//! The options are FTS5's own: `remove_diacritics` 0, 1 (FTS5's default) or 2. `categories`,
//! `tokenchars` and `separators` keep their defaults.

use super::unicode61_tables::{
    BLOCK, DATA, DIA, DIACRITIC_MASKS, DIA_CHAR, FOLD, FOLD_OFFSETS, MAP,
};
use tantivy::tokenizer::{Token, TokenStream, Tokenizer};

/// `FTS5_MAX_TOKEN_SIZE`: FTS5 truncates a longer token to this many bytes.
const MAX_TOKEN_BYTES: usize = 32_768;

/// The default categories, `"L* N* Co"`, as `sqlite3Fts5UnicodeCatParse` sets them: entry 0, the
/// category of a code point the tables do not list, is always set.
const fn default_categories() -> [bool; 32] {
    let mut categories = [false; 32];
    let set = [0, 5, 6, 7, 8, 9, 30, 13, 14, 15, 31];
    let mut i = 0;
    while i < set.len() {
        categories[set[i]] = true;
        i += 1;
    }
    categories
}

const CATEGORIES: [bool; 32] = default_categories();

/// `sqlite3Fts5UnicodeAscii`: which ASCII characters are token characters.
const fn ascii_token_chars() -> [bool; 128] {
    let mut ascii = [false; 128];
    let mut i = 0usize;
    let mut entry = 0usize;
    while i < 128 {
        let token = CATEGORIES[(DATA[entry] & 0x1F) as usize];
        let end = (DATA[entry] >> 5) as usize + i;
        while i < 128 && i < end {
            ascii[i] = token;
            i += 1;
        }
        entry += 1;
    }
    ascii[0] = false;
    ascii
}

const ASCII_TOKEN_CHARS: [bool; 128] = ascii_token_chars();

/// `sqlite3Fts5UnicodeCategory`.
fn category(code: u32) -> usize {
    if code >= 1 << 20 {
        return 0;
    }
    let mut lo = BLOCK[(code >> 16) as usize] as usize;
    let mut hi = BLOCK[1 + (code >> 16) as usize] as usize;
    let key = code & 0xFFFF;
    let mut found = None;
    while hi > lo {
        let test = (hi + lo) / 2;
        if key >= u32::from(MAP[test]) {
            found = Some(test);
            lo = test + 1;
        } else {
            hi = test;
        }
    }
    let Some(i) = found else {
        return 0;
    };
    if key >= u32::from(MAP[i]) + u32::from(DATA[i] >> 5) {
        return 0;
    }
    let category = (DATA[i] & 0x1F) as usize;
    if category != 30 {
        return category;
    }
    if (key - u32::from(MAP[i])) & 0x01 != 0 {
        5
    } else {
        9
    }
}

/// `sqlite3Fts5UnicodeIsdiacritic`.
fn is_diacritic(code: u32) -> bool {
    let (mask0, mask1) = DIACRITIC_MASKS;
    if !(768..=817).contains(&code) {
        return false;
    }
    if code < 768 + 32 {
        mask0 & (1 << (code - 768)) != 0
    } else {
        mask1 & (1 << (code - 768 - 32)) != 0
    }
}

/// `fts5_remove_diacritic`.
fn remove_diacritic(code: u32, complex: bool) -> u32 {
    let key = (code << 3) | 0x07;
    let mut found = 0usize;
    let (mut lo, mut hi) = (0isize, DIA.len() as isize - 1);
    while hi >= lo {
        let test = ((hi + lo) / 2) as usize;
        if key >= u32::from(DIA[test]) {
            found = test;
            lo = test as isize + 1;
        } else {
            hi = test as isize - 1;
        }
    }
    if !complex && DIA_CHAR[found] & 0x80 != 0 {
        return code;
    }
    let range_end = u32::from(DIA[found] >> 3) + u32::from(DIA[found] & 0x07);
    if code > range_end {
        code
    } else {
        u32::from(DIA_CHAR[found] & 0x7F)
    }
}

/// `sqlite3Fts5UnicodeFold`: the lower case of `code`, its diacritics removed when asked. 0 for a
/// diacritic that is removed.
fn fold(code: u32, remove_diacritics: u8) -> u32 {
    if code < 128 {
        return if (u32::from(b'A')..=u32::from(b'Z')).contains(&code) {
            code + 32
        } else {
            code
        };
    }
    if code < 65536 {
        let (mut lo, mut hi) = (0isize, FOLD.len() as isize - 1);
        let mut found = 0usize;
        while hi >= lo {
            let test = ((hi + lo) / 2) as usize;
            if code >= u32::from(FOLD[test].0) {
                found = test;
                lo = test as isize + 1;
            } else {
                hi = test as isize - 1;
            }
        }
        let (first, flags, range) = FOLD[found];
        let (first, flags) = (u32::from(first), u32::from(flags));
        let mut folded = code;
        if code < first + u32::from(range) && 0 == (0x01 & flags & (first ^ code)) {
            folded = (code + u32::from(FOLD_OFFSETS[(flags >> 1) as usize])) & 0xFFFF;
        }
        if remove_diacritics != 0 {
            folded = remove_diacritic(folded, remove_diacritics == 2);
        }
        return folded;
    }
    if (66560..66600).contains(&code) {
        return code + 40;
    }
    code
}

/// Whether a code point outside ASCII is a token character (`fts5UnicodeIsAlnum`, no exceptions).
fn is_token_char(code: u32) -> bool {
    CATEGORIES[category(code)]
}

/// FTS5's `unicode61` tokenizer, with its `remove_diacritics` option.
#[derive(Clone)]
pub struct Unicode61Tokenizer {
    remove_diacritics: u8,
    token: Token,
}

impl Unicode61Tokenizer {
    /// `remove_diacritics` is FTS5's option: 0, 1 or 2.
    pub fn new(remove_diacritics: u8) -> Self {
        Self {
            remove_diacritics,
            token: Token::default(),
        }
    }
}

impl Tokenizer for Unicode61Tokenizer {
    type TokenStream<'a> = Unicode61TokenStream<'a>;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Unicode61TokenStream<'a> {
        self.token.reset();
        Unicode61TokenStream {
            text,
            pos: 0,
            remove_diacritics: self.remove_diacritics,
            token: &mut self.token,
        }
    }
}

pub struct Unicode61TokenStream<'a> {
    text: &'a str,
    pos: usize,
    remove_diacritics: u8,
    token: &'a mut Token,
}

impl Unicode61TokenStream<'_> {
    /// The code point at `pos` and its length in bytes. SQLite's `READ_UTF8` reads U+FFFE and
    /// U+FFFF as U+FFFD.
    fn read(&self, pos: usize) -> (u32, usize) {
        let c = self.text[pos..]
            .chars()
            .next()
            .expect("pos is inside the text");
        let code = match c as u32 {
            0xFFFE | 0xFFFF => 0xFFFD,
            code => code,
        };
        (code, c.len_utf8())
    }
}

impl TokenStream for Unicode61TokenStream<'_> {
    fn advance(&mut self) -> bool {
        let bytes = self.text.as_bytes();
        // Skip the separators.
        let start = loop {
            let Some(&byte) = bytes.get(self.pos) else {
                return false;
            };
            if byte < 0x80 {
                if ASCII_TOKEN_CHARS[byte as usize] {
                    break self.pos;
                }
                self.pos += 1;
            } else {
                let (code, len) = self.read(self.pos);
                if is_token_char(code) {
                    break self.pos;
                }
                self.pos += len;
            }
        };
        // Fold the token characters into the token.
        self.token.text.clear();
        while let Some(&byte) = bytes.get(self.pos) {
            if byte < 0x80 {
                if !ASCII_TOKEN_CHARS[byte as usize] {
                    break;
                }
                self.token.text.push(byte.to_ascii_lowercase() as char);
                self.pos += 1;
            } else {
                let (code, len) = self.read(self.pos);
                if !(is_token_char(code) || is_diacritic(code)) {
                    break;
                }
                let folded = fold(code, self.remove_diacritics);
                if folded != 0 {
                    self.token
                        .text
                        .push(char::from_u32(folded).unwrap_or(char::REPLACEMENT_CHARACTER));
                }
                self.pos += len;
            }
        }
        if self.token.text.len() > MAX_TOKEN_BYTES {
            let mut end = MAX_TOKEN_BYTES;
            while !self.token.text.is_char_boundary(end) {
                end -= 1;
            }
            self.token.text.truncate(end);
        }
        self.token.offset_from = start;
        self.token.offset_to = self.pos;
        self.token.position = self.token.position.wrapping_add(1);
        self.token.position_length = 1;
        true
    }

    fn token(&self) -> &Token {
        self.token
    }

    fn token_mut(&mut self) -> &mut Token {
        self.token
    }
}

/// The tokens `unicode61` makes of `text`, for tests that compare them with FTS5's.
#[cfg(feature = "test_helper")]
pub fn unicode61_tokens_for_test(text: &str, remove_diacritics: u8) -> Vec<String> {
    let mut tokenizer = Unicode61Tokenizer::new(remove_diacritics);
    let mut stream = tokenizer.token_stream(text);
    let mut tokens = Vec::new();
    while stream.advance() {
        tokens.push(stream.token().text.clone());
    }
    tokens
}
