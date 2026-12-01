//! FTS5's ranking over this index: `WITH (scoring = 'fts5')`.
//!
//! An index made with it ranks as SQLite's FTS5 `bm25()` ranks the same
//! rows, to the last bit, so an application can move from FTS5 without a
//! change of order. The query is FTS5's own subset: words and `word*`
//! prefixes, all required, and `(a OR b*)` groups, over every column. A
//! word is one token of the index's tokenizer.
//!
//! The score is `fts5Bm25Function` of SQLite's `fts5_aux.c`, computed in
//! the same `f64` operations and order:
//!
//! - `idf = ln((N - n + 0.5) / (n + 0.5))`, or `1e-6` when that is not
//!   positive. `N` counts the live rows and `n` the live rows that hold the
//!   phrase in any column.
//! - A phrase's frequency adds its column's weight once per instance, the
//!   columns in their order.
//! - A row's length is its tokens over every column, plus `extra_tokens`:
//!   the tokens of FTS5 columns this index does not hold, such as a column
//!   of weight 0. The average is over the live rows.
//! - `score = Σ idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * len / avg))`
//!   over the query's phrases in their order, with `k1 = 1.2`, `b = 0.75`.
//!   FTS5 returns it negated; this index returns it positive.

use crate::{LimboError, Result};
use parking_lot::Mutex;
use rustc_hash::FxHashMap as HashMap;
use std::collections::BTreeSet;
use tantivy::{
    fastfield::Column,
    index::SegmentId,
    postings::{Postings, SegmentPostings},
    schema::{Field, IndexRecordOption},
    tokenizer::{TextAnalyzer, TokenStream},
    DocAddress, DocId, DocSet, Searcher, SegmentReader, Term, TERMINATED,
};

const K1: f64 = 1.2;
const B: f64 = 0.75;

/// The fast field holding each row's token count over the index's columns.
pub(super) const LENGTH_FIELD: &str = "fts5_length";

/// How an index made with `scoring = 'fts5'` ranks.
#[derive(Debug, Clone)]
pub(super) struct Fts5Scoring {
    /// Each indexed column's field and weight, in column order.
    pub fields: Vec<(Field, f64)>,
    pub length_field: Field,
    pub extra_tokens: u64,
}

/// One phrase of the query: a token, or every token that starts with it.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Phrase {
    pub token: String,
    pub prefix: bool,
}

/// One required part of the query: a row matches it when it holds any of
/// its phrases.
pub(super) type Clause = Vec<Phrase>;

enum Item {
    Word {
        text: String,
        prefix: bool,
        quoted: bool,
    },
    Open,
    Close,
}

fn lex(query: &str) -> Result<Vec<Item>> {
    let mut items = Vec::new();
    let mut chars = query.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
        } else if c == '(' {
            chars.next();
            items.push(Item::Open);
        } else if c == ')' {
            chars.next();
            items.push(Item::Close);
        } else if c == '"' {
            chars.next();
            let mut text = String::new();
            loop {
                match chars.next() {
                    Some('"') if chars.peek() == Some(&'"') => {
                        chars.next();
                        text.push('"');
                    }
                    Some('"') => break,
                    Some(ch) => text.push(ch),
                    None => return Err(parse_error("an unterminated quote")),
                }
            }
            let prefix = chars.peek() == Some(&'*');
            if prefix {
                chars.next();
            }
            items.push(Item::Word {
                text,
                prefix,
                quoted: true,
            });
        } else {
            let mut text = String::new();
            while let Some(&ch) = chars.peek() {
                if ch.is_whitespace() || ch == '(' || ch == ')' || ch == '"' {
                    break;
                }
                text.push(ch);
                chars.next();
            }
            let prefix = text.ends_with('*');
            if prefix {
                text.pop();
            }
            items.push(Item::Word {
                text,
                prefix,
                quoted: false,
            });
        }
    }
    Ok(items)
}

fn parse_error(what: &str) -> LimboError {
    LimboError::InternalError(format!("FTS parse error: {what} (scoring = 'fts5')"))
}

fn phrase(text: &str, prefix: bool, analyzer: &mut TextAnalyzer) -> Result<Phrase> {
    let mut tokens = Vec::new();
    let mut stream = analyzer.token_stream(text);
    while stream.advance() {
        tokens.push(stream.token().text.clone());
    }
    match tokens.len() {
        1 => Ok(Phrase {
            token: tokens.pop().expect("one token"),
            prefix,
        }),
        0 => Err(parse_error(&format!("'{text}' holds no token"))),
        n => Err(parse_error(&format!(
            "'{text}' is {n} tokens; ask one token a word"
        ))),
    }
}

/// Parses FTS5's subset: words and `word*` prefixes, all required, an
/// optional `AND` between them, and `(a OR b*)` groups.
pub(super) fn parse_query(query: &str, analyzer: &mut TextAnalyzer) -> Result<Vec<Clause>> {
    let mut clauses = Vec::new();
    let mut group: Option<(Clause, bool)> = None;
    for item in lex(query)? {
        match item {
            Item::Open => {
                if group.is_some() {
                    return Err(parse_error("a group inside a group"));
                }
                group = Some((Vec::new(), true));
            }
            Item::Close => match group.take() {
                Some((phrases, false)) if !phrases.is_empty() => clauses.push(phrases),
                _ => return Err(parse_error("an empty group or a group that ends in OR")),
            },
            Item::Word {
                text,
                prefix,
                quoted,
            } => {
                let keyword = (!quoted && !prefix).then_some(text.as_str());
                match (&mut group, keyword) {
                    (None, Some("AND")) => {}
                    (Some((_, expects)), Some("OR")) if !*expects => *expects = true,
                    (_, Some("OR" | "AND" | "NOT" | "NEAR")) => {
                        return Err(parse_error(&format!("'{text}' here")));
                    }
                    (Some((phrases, expects)), _) => {
                        if !*expects {
                            return Err(parse_error("two phrases in a group without OR"));
                        }
                        phrases.push(phrase(&text, prefix, analyzer)?);
                        *expects = false;
                    }
                    (None, _) => clauses.push(vec![phrase(&text, prefix, analyzer)?]),
                }
            }
        }
    }
    if group.is_some() {
        return Err(parse_error("an unclosed group"));
    }
    if clauses.is_empty() {
        return Err(parse_error("no phrase"));
    }
    Ok(clauses)
}

/// The smallest byte string above every string that starts with `prefix`.
fn prefix_end(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut end = prefix.to_vec();
    while let Some(last) = end.pop() {
        if last < u8::MAX {
            end.push(last + 1);
            return Some(end);
        }
    }
    None
}

/// A phrase's postings in one segment, each with its column's position.
fn phrase_postings(
    segment: &SegmentReader,
    scoring: &Fts5Scoring,
    phrase: &Phrase,
) -> Result<Vec<(usize, SegmentPostings)>> {
    let io = |e: std::io::Error| LimboError::InternalError(format!("FTS postings: {e}"));
    let mut out = Vec::new();
    for (column, &(field, _)) in scoring.fields.iter().enumerate() {
        let inverted = segment
            .inverted_index(field)
            .map_err(|e| LimboError::InternalError(format!("FTS inverted index: {e}")))?;
        if phrase.prefix {
            let start = phrase.token.as_bytes();
            let range = inverted.terms().range().ge(start);
            let range = match prefix_end(start) {
                Some(end) => range.lt(end),
                None => range,
            };
            let mut stream = range.into_stream().map_err(io)?;
            while stream.advance() {
                let info = stream.value().clone();
                out.push((
                    column,
                    inverted
                        .read_postings_from_terminfo(&info, IndexRecordOption::WithFreqs)
                        .map_err(io)?,
                ));
            }
        } else {
            let term = Term::from_field_text(field, &phrase.token);
            if let Some(postings) = inverted
                .read_postings(&term, IndexRecordOption::WithFreqs)
                .map_err(io)?
            {
                out.push((column, postings));
            }
        }
    }
    Ok(out)
}

struct List {
    phrase: usize,
    column: usize,
    postings: SegmentPostings,
}

/// A clause's postings in one segment, positioned on the lowest document
/// any of them holds.
struct ClauseCursor {
    lists: Vec<List>,
    doc: DocId,
    cost: u64,
}

impl ClauseCursor {
    fn new(lists: Vec<List>) -> Self {
        let cost = lists
            .iter()
            .map(|l| u64::from(l.postings.size_hint()))
            .sum();
        let mut cursor = Self {
            lists,
            doc: TERMINATED,
            cost,
        };
        cursor.settle();
        cursor
    }

    fn settle(&mut self) {
        self.doc = self
            .lists
            .iter()
            .map(|l| l.postings.doc())
            .min()
            .unwrap_or(TERMINATED);
    }

    fn seek(&mut self, target: DocId) -> DocId {
        if self.doc >= target {
            return self.doc;
        }
        for list in &mut self.lists {
            if list.postings.doc() < target {
                list.postings.seek(target);
            }
        }
        self.settle();
        self.doc
    }

    fn advance(&mut self) -> DocId {
        let current = self.doc;
        for list in &mut self.lists {
            if list.postings.doc() == current {
                list.postings.advance();
            }
        }
        self.settle();
        self.doc
    }
}

/// The live rows of a segment and their tokens, `extra_tokens` excluded.
/// A segment's sum over every document never changes, so it is kept by
/// segment id; the deleted documents are taken off each time.
fn segment_totals(
    segment: &SegmentReader,
    deleted: Option<&BTreeSet<u32>>,
    sums: &Mutex<HashMap<SegmentId, u64>>,
) -> Result<(u64, u64)> {
    let lengths = segment
        .fast_fields()
        .u64(LENGTH_FIELD)
        .map_err(|e| LimboError::InternalError(format!("FTS length field: {e}")))?;
    let id = segment.segment_id();
    let cached = sums.lock().get(&id).copied();
    let all = match cached {
        Some(all) => all,
        None => {
            let all = (0..segment.max_doc())
                .map(|doc| lengths.first(doc).unwrap_or(0))
                .sum();
            sums.lock().insert(id, all);
            all
        }
    };
    let mut gone = 0u64;
    let mut gone_tokens = 0u64;
    if let Some(alive) = segment.alive_bitset() {
        for &doc in deleted.into_iter().flatten() {
            if doc < segment.max_doc() && alive.is_deleted(doc) {
                gone += 1;
                gone_tokens += lengths.first(doc).unwrap_or(0);
            }
        }
        if gone != u64::from(segment.num_deleted_docs()) {
            // The tombstones did not come with the snapshot: count them
            // from the bitset itself.
            gone = 0;
            gone_tokens = 0;
            for doc in 0..segment.max_doc() {
                if alive.is_deleted(doc) {
                    gone += 1;
                    gone_tokens += lengths.first(doc).unwrap_or(0);
                }
            }
        }
    }
    Ok((u64::from(segment.max_doc()) - gone, all - gone_tokens))
}

/// Every live row that matches, with FTS5's bm25 score, positive.
pub(super) fn search(
    searcher: &Searcher,
    scoring: &Fts5Scoring,
    clauses: &[Clause],
    rowids: &[Column<i64>],
    deleted: &HashMap<SegmentId, &BTreeSet<u32>>,
    sums: &Mutex<HashMap<SegmentId, u64>>,
) -> Result<Vec<(f64, DocAddress, i64)>> {
    let (mut rows, mut tokens) = (0u64, 0u64);
    for segment in searcher.segment_readers() {
        let (r, t) = segment_totals(segment, deleted.get(&segment.segment_id()).copied(), sums)?;
        rows += r;
        tokens += t + r * scoring.extra_tokens;
    }
    if rows == 0 {
        return Ok(Vec::new());
    }
    let avgdl = tokens as f64 / rows as f64;
    let phrases: Vec<&Phrase> = clauses.iter().flatten().collect();

    // n for each phrase: the live rows that hold it in any column.
    let mut idf = Vec::with_capacity(phrases.len());
    for phrase in &phrases {
        let mut hits = 0u64;
        for segment in searcher.segment_readers() {
            let mut bits = vec![0u64; (segment.max_doc() as usize).div_ceil(64)];
            for (_, mut postings) in phrase_postings(segment, scoring, phrase)? {
                while postings.doc() != TERMINATED {
                    let doc = postings.doc() as usize;
                    bits[doc / 64] |= 1 << (doc % 64);
                    postings.advance();
                }
            }
            let alive = segment.alive_bitset();
            for (i, &word) in bits.iter().enumerate() {
                let mut word = word;
                while word != 0 {
                    let doc = (i * 64) as u32 + word.trailing_zeros();
                    if !alive.is_some_and(|a| a.is_deleted(doc)) {
                        hits += 1;
                    }
                    word &= word - 1;
                }
            }
        }
        let ratio = ((rows - hits) as f64 + 0.5) / (hits as f64 + 0.5);
        let value = ratio.ln();
        idf.push(if value <= 0.0 { 1e-6 } else { value });
    }

    let columns = scoring.fields.len();
    let mut counts = vec![0u32; phrases.len() * columns];
    let mut out = Vec::new();
    for (ord, segment) in searcher.segment_readers().iter().enumerate() {
        let lengths = segment
            .fast_fields()
            .u64(LENGTH_FIELD)
            .map_err(|e| LimboError::InternalError(format!("FTS length field: {e}")))?;
        let alive = segment.alive_bitset();
        let mut cursors = Vec::with_capacity(clauses.len());
        let mut first = 0usize;
        for clause in clauses {
            let mut lists = Vec::new();
            for (i, phrase) in clause.iter().enumerate() {
                for (column, postings) in phrase_postings(segment, scoring, phrase)? {
                    lists.push(List {
                        phrase: first + i,
                        column,
                        postings,
                    });
                }
            }
            first += clause.len();
            cursors.push(ClauseCursor::new(lists));
        }
        // Lead with the clause of fewest postings.
        let lead = (0..cursors.len())
            .min_by_key(|&i| cursors[i].cost)
            .expect("a query has a clause");
        let mut doc = cursors[lead].doc;
        'docs: while doc != TERMINATED {
            for i in 0..cursors.len() {
                let found = cursors[i].seek(doc);
                if found != doc {
                    doc = cursors[lead].seek(found);
                    continue 'docs;
                }
            }
            if !alive.is_some_and(|a| a.is_deleted(doc)) {
                counts.fill(0);
                for cursor in &cursors {
                    for list in &cursor.lists {
                        if list.postings.doc() == doc {
                            counts[list.phrase * columns + list.column] +=
                                list.postings.term_freq();
                        }
                    }
                }
                let length = (lengths.first(doc).unwrap_or(0) + scoring.extra_tokens) as f64;
                let mut score = 0.0f64;
                for (p, idf) in idf.iter().enumerate() {
                    // FTS5 adds a column's weight once for each instance.
                    let mut freq = 0.0f64;
                    for (column, &(_, weight)) in scoring.fields.iter().enumerate() {
                        for _ in 0..counts[p * columns + column] {
                            freq += weight;
                        }
                    }
                    score +=
                        idf * ((freq * (K1 + 1.0)) / (freq + K1 * (1.0 - B + B * length / avgdl)));
                }
                let rowid = rowids[ord].first(doc).ok_or_else(|| {
                    LimboError::InternalError("FTS: rowid fast field missing value".into())
                })?;
                out.push((score, DocAddress::new(ord as u32, doc), rowid));
            }
            doc = cursors[lead].advance();
        }
    }
    Ok(out)
}

/// The number of tokens the index's tokenizer makes of a row's columns.
pub(super) fn token_count<'a>(
    analyzer: &mut TextAnalyzer,
    texts: impl Iterator<Item = &'a str>,
) -> u64 {
    let mut count = 0u64;
    for text in texts {
        let mut stream = analyzer.token_stream(text);
        while stream.advance() {
            count += 1;
        }
    }
    count
}
