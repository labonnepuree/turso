//! FTS5's ranking over this index: `WITH (scoring = 'fts5')`.
//!
//! An index made with it ranks as SQLite's FTS5 `bm25()` ranks the same
//! rows, to the last bit, so an application can move from FTS5 without a
//! change of order. Its query is the FTS5 query restricted to the index's
//! columns, `{columns} : (query)`, in the subset of FTS5's syntax below;
//! every other form is an error, never a different answer.
//!
//! - A phrase is a quoted string, `"..."` with `""` for a quote, or a
//!   bareword of FTS5's bareword characters. The index's tokenizer splits
//!   it into tokens, which must follow each other in a column. A `*` after
//!   it makes its last token a prefix. A phrase with no token is left out
//!   where FTS5 leaves it out: among phrases that follow each other, and
//!   in a group. Anywhere else it matches nothing.
//! - Phrases that follow each other are all required, as FTS5's implicit
//!   `AND`. A group is `(phrase OR phrase ...)`: any of its phrases. Groups
//!   and runs of phrases join with `AND`.
//! - Not supported, and an error: `OR` outside a group, `NOT`, `NEAR(...)`,
//!   `^`, `+`, column filters, nested or other groups.
//!
//! The score is `fts5Bm25Function` of SQLite's `fts5_aux.c`, computed in
//! the same `f64` operations and order:
//!
//! - `idf = ln((N - n + 0.5) / (n + 0.5))`, or `1e-6` when that is not
//!   positive. `N` counts the live rows and `n` the live rows that hold the
//!   phrase in any of the index's columns.
//! - A phrase's frequency adds its column's weight once per instance, the
//!   columns in their order. A weight may be 0.
//! - A row's length is its tokens over every column, plus the row's value
//!   of the `extra_tokens` column, if the index has one: the tokens of the
//!   FTS5 columns this index does not hold. The average is over the live
//!   rows.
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

/// The fast field holding each row's length as FTS5 counts it.
pub(super) const LENGTH_FIELD: &str = "fts5_length";

/// How an index made with `scoring = 'fts5'` ranks.
#[derive(Debug, Clone)]
pub(super) struct Fts5Scoring {
    /// Each indexed text column's field and weight, in column order.
    pub fields: Vec<(Field, f64)>,
    pub length_field: Field,
    /// Whether the index's last column holds each row's `extra_tokens`.
    pub extra_tokens_column: bool,
}

/// One phrase of the query: tokens that follow each other, the last one a
/// prefix when `prefix` is set. Never empty.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Phrase {
    pub tokens: Vec<String>,
    pub prefix: bool,
}

/// One required part of the query: a row matches it when it holds any of
/// its phrases. An empty clause matches nothing.
pub(super) type Clause = Vec<Phrase>;

#[derive(Debug)]
enum Item {
    Phrase { text: String },
    Star,
    And,
    Or,
    Open,
    Close,
}

/// FTS5's bareword characters (`sqlite3Fts5IsBareword`).
fn bareword(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '\u{1a}' || !c.is_ascii()
}

fn parse_error(what: &str) -> LimboError {
    LimboError::InternalError(format!("FTS parse error: {what} (scoring = 'fts5')"))
}

fn lex(query: &str) -> Result<Vec<Item>> {
    let mut items = Vec::new();
    let mut chars = query.chars().peekable();
    while let Some(&c) = chars.peek() {
        match c {
            ' ' | '\t' | '\n' | '\r' => {
                chars.next();
            }
            '(' => {
                chars.next();
                items.push(Item::Open);
            }
            ')' => {
                chars.next();
                items.push(Item::Close);
            }
            '*' => {
                chars.next();
                items.push(Item::Star);
            }
            '"' => {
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
                        None => return Err(parse_error("an unterminated string")),
                    }
                }
                items.push(Item::Phrase { text });
            }
            c if bareword(c) => {
                let mut text = String::new();
                while let Some(&ch) = chars.peek() {
                    if !bareword(ch) {
                        break;
                    }
                    text.push(ch);
                    chars.next();
                }
                items.push(match text.as_str() {
                    "AND" => Item::And,
                    "OR" => Item::Or,
                    "NOT" => return Err(parse_error("NOT is not supported")),
                    _ => Item::Phrase { text },
                });
            }
            other => {
                return Err(parse_error(&format!(
                    "'{other}' is not supported outside a string"
                )))
            }
        }
    }
    Ok(items)
}

/// The tokens the index's tokenizer makes of a phrase's text.
fn tokens(text: &str, analyzer: &mut TextAnalyzer) -> Vec<String> {
    let mut out = Vec::new();
    let mut stream = analyzer.token_stream(text);
    while stream.advance() {
        out.push(stream.token().text.clone());
    }
    out
}

/// Parses the subset of FTS5's syntax in this module's comment. Each
/// returned clause is required; a phrase with no token is already left out.
pub(super) fn parse_query(query: &str, analyzer: &mut TextAnalyzer) -> Result<Vec<Clause>> {
    let mut items = lex(query)?.into_iter().peekable();
    // A phrase, then an optional `*`, as FTS5's `STRING star_opt`; `None`
    // for a phrase with no token.
    let mut read = |text: String, items: &mut std::iter::Peekable<std::vec::IntoIter<Item>>| {
        let prefix = matches!(items.peek(), Some(Item::Star));
        if prefix {
            items.next();
        }
        let tokens = tokens(&text, analyzer);
        (!tokens.is_empty()).then_some(Phrase { tokens, prefix })
    };
    let mut clauses = Vec::new();
    loop {
        // One term: a run of phrases, or a group.
        match items.next() {
            Some(Item::Open) => {
                let mut group = Vec::new();
                loop {
                    match items.next() {
                        Some(Item::Phrase { text }) => group.extend(read(text, &mut items)),
                        _ => return Err(parse_error("a group holds phrases joined by OR")),
                    }
                    match items.next() {
                        Some(Item::Or) => {}
                        Some(Item::Close) => break,
                        _ => return Err(parse_error("a group holds phrases joined by OR")),
                    }
                }
                clauses.push(group);
            }
            Some(Item::Phrase { text }) => {
                // Phrases that follow each other: FTS5 leaves out one with no
                // token, and a run of nothing but those matches nothing.
                let mut run = Vec::new();
                let mut next = Some(text);
                while let Some(text) = next.take() {
                    run.extend(read(text, &mut items).map(|phrase| vec![phrase]));
                    if let Some(Item::Phrase { .. }) = items.peek() {
                        let Some(Item::Phrase { text }) = items.next() else {
                            unreachable!("peeked a phrase");
                        };
                        next = Some(text);
                    }
                }
                if run.is_empty() {
                    clauses.push(Vec::new());
                } else {
                    clauses.extend(run);
                }
            }
            Some(item) => return Err(parse_error(&format!("{item:?} where a phrase belongs"))),
            None => return Err(parse_error("no phrase")),
        }
        match items.next() {
            None => break,
            Some(Item::And) => {}
            Some(Item::Open) => return Err(parse_error("a group needs AND before it")),
            Some(Item::Or) => return Err(parse_error("OR outside a group is not supported")),
            Some(Item::Star) => return Err(parse_error("'*' here")),
            Some(item) => return Err(parse_error(&format!("{item:?} after a term"))),
        }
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

fn io_error(e: std::io::Error) -> LimboError {
    LimboError::InternalError(format!("FTS postings: {e}"))
}

/// The postings of one token in a field, or of every token that starts
/// with it.
fn token_postings(
    segment: &SegmentReader,
    field: Field,
    token: &str,
    prefix: bool,
    option: IndexRecordOption,
) -> Result<Vec<SegmentPostings>> {
    let inverted = segment
        .inverted_index(field)
        .map_err(|e| LimboError::InternalError(format!("FTS inverted index: {e}")))?;
    let mut out = Vec::new();
    if prefix {
        let start = token.as_bytes();
        let range = inverted.terms().range().ge(start);
        let range = match prefix_end(start) {
            Some(end) => range.lt(end),
            None => range,
        };
        let mut stream = range.into_stream().map_err(io_error)?;
        while stream.advance() {
            let info = stream.value().clone();
            out.push(
                inverted
                    .read_postings_from_terminfo(&info, option)
                    .map_err(io_error)?,
            );
        }
    } else {
        let term = Term::from_field_text(field, token);
        if let Some(postings) = inverted.read_postings(&term, option).map_err(io_error)? {
            out.push(postings);
        }
    }
    Ok(out)
}

/// A phrase's documents in one column, with the instances of each.
enum Docs {
    /// One token's postings, its frequency the instances.
    Postings(Box<SegmentPostings>),
    /// A phrase of several tokens, found by position.
    Listed { docs: Vec<(DocId, u32)>, at: usize },
}

impl Docs {
    fn doc(&self) -> DocId {
        match self {
            Docs::Postings(postings) => postings.doc(),
            Docs::Listed { docs, at } => docs.get(*at).map_or(TERMINATED, |&(doc, _)| doc),
        }
    }

    fn advance(&mut self) -> DocId {
        match self {
            Docs::Postings(postings) => postings.advance(),
            Docs::Listed { at, .. } => {
                *at += 1;
                self.doc()
            }
        }
    }

    fn seek(&mut self, target: DocId) -> DocId {
        match self {
            Docs::Postings(postings) => postings.seek(target),
            Docs::Listed { docs, at } => {
                *at += docs[*at..].partition_point(|&(doc, _)| doc < target);
                self.doc()
            }
        }
    }

    fn instances(&self) -> u32 {
        match self {
            Docs::Postings(postings) => postings.term_freq(),
            Docs::Listed { docs, at } => docs.get(*at).map_or(0, |&(_, n)| n),
        }
    }

    fn cost(&self) -> u64 {
        match self {
            Docs::Postings(postings) => u64::from(postings.size_hint()),
            Docs::Listed { docs, .. } => docs.len() as u64,
        }
    }
}

/// The documents of a phrase of several tokens in one field, with the
/// number of positions where all its tokens follow each other.
fn listed_phrase(segment: &SegmentReader, field: Field, phrase: &Phrase) -> Result<Docs> {
    let none = Docs::Listed {
        docs: Vec::new(),
        at: 0,
    };
    let with_positions = IndexRecordOption::WithFreqsAndPositions;
    let exact = if phrase.prefix {
        phrase.tokens.len() - 1
    } else {
        phrase.tokens.len()
    };
    let mut fixed = Vec::with_capacity(exact);
    for token in &phrase.tokens[..exact] {
        match token_postings(segment, field, token, false, with_positions)?.pop() {
            Some(postings) => fixed.push(postings),
            None => return Ok(none),
        }
    }
    let mut last = Vec::new();
    if phrase.prefix {
        last = token_postings(
            segment,
            field,
            phrase.tokens.last().expect("a phrase has a token"),
            true,
            with_positions,
        )?;
        if last.is_empty() {
            return Ok(none);
        }
    }
    // Several tokens: at least one is fixed. A posting list only moves
    // forward, so each is sought only when it is behind.
    let mut docs = Vec::new();
    let mut positions: Vec<Vec<u32>> = vec![Vec::new(); exact];
    let mut tail: Vec<u32> = Vec::new();
    let mut scratch: Vec<u32> = Vec::new();
    let mut doc = fixed[0].doc();
    'docs: while doc != TERMINATED {
        for postings in fixed.iter_mut() {
            if postings.doc() < doc {
                postings.seek(doc);
            }
            if postings.doc() != doc {
                let found = postings.doc();
                doc = if fixed[0].doc() < found {
                    fixed[0].seek(found)
                } else {
                    fixed[0].doc()
                };
                continue 'docs;
            }
        }
        if phrase.prefix {
            tail.clear();
            for postings in last.iter_mut() {
                if postings.doc() < doc {
                    postings.seek(doc);
                }
                if postings.doc() == doc {
                    postings.positions(&mut scratch);
                    tail.extend_from_slice(&scratch);
                }
            }
            if tail.is_empty() {
                doc = fixed[0].advance();
                continue;
            }
            tail.sort_unstable();
        }
        for (postings, out) in fixed.iter_mut().zip(positions.iter_mut()) {
            postings.positions(out);
        }
        let mut instances = 0u32;
        'starts: for &start in &positions[0] {
            for (offset, at) in positions.iter().enumerate().skip(1) {
                if at.binary_search(&(start + offset as u32)).is_err() {
                    continue 'starts;
                }
            }
            if phrase.prefix && tail.binary_search(&(start + exact as u32)).is_err() {
                continue;
            }
            instances += 1;
        }
        if instances > 0 {
            docs.push((doc, instances));
        }
        doc = fixed[0].advance();
    }
    Ok(Docs::Listed { docs, at: 0 })
}

/// The documents of every token a prefix expands to, in one column, with the
/// instances of all of them in each: one list, as FTS5 reads a prefix as one
/// doclist. A search then follows one list per column, not one per expanded
/// token, which it stepped through for every document.
fn merged_postings(postings: Vec<SegmentPostings>, max_doc: u32) -> Docs {
    let total: usize = postings.iter().map(|p| p.size_hint() as usize).sum();
    let docs = if total >= max_doc as usize / 16 {
        let mut counts = vec![0u32; max_doc as usize];
        for mut list in postings {
            while list.doc() != TERMINATED {
                counts[list.doc() as usize] += list.term_freq();
                list.advance();
            }
        }
        counts
            .into_iter()
            .enumerate()
            .filter(|&(_, n)| n > 0)
            .map(|(doc, n)| (doc as DocId, n))
            .collect()
    } else {
        let mut pairs = Vec::with_capacity(total);
        for mut list in postings {
            while list.doc() != TERMINATED {
                pairs.push((list.doc(), list.term_freq()));
                list.advance();
            }
        }
        pairs.sort_unstable_by_key(|&(doc, _)| doc);
        let mut docs: Vec<(DocId, u32)> = Vec::with_capacity(pairs.len());
        for (doc, n) in pairs {
            match docs.last_mut() {
                Some(last) if last.0 == doc => last.1 += n,
                _ => docs.push((doc, n)),
            }
        }
        docs
    };
    Docs::Listed { docs, at: 0 }
}

/// A phrase's documents in one segment, each list with its column.
fn phrase_docs(
    segment: &SegmentReader,
    scoring: &Fts5Scoring,
    phrase: &Phrase,
) -> Result<Vec<(usize, Docs)>> {
    let mut out = Vec::new();
    for (column, &(field, _)) in scoring.fields.iter().enumerate() {
        if phrase.tokens.len() == 1 {
            let mut postings = token_postings(
                segment,
                field,
                &phrase.tokens[0],
                phrase.prefix,
                IndexRecordOption::WithFreqs,
            )?;
            if postings.len() > 1 {
                out.push((column, merged_postings(postings, segment.max_doc())));
            } else if let Some(postings) = postings.pop() {
                out.push((column, Docs::Postings(Box::new(postings))));
            }
        } else {
            out.push((column, listed_phrase(segment, field, phrase)?));
        }
    }
    Ok(out)
}

struct List {
    phrase: usize,
    column: usize,
    docs: Docs,
}

/// A clause's lists in one segment, positioned on the lowest document any
/// of them holds.
struct ClauseCursor {
    lists: Vec<List>,
    doc: DocId,
    cost: u64,
}

impl ClauseCursor {
    fn new(lists: Vec<List>) -> Self {
        let cost = lists.iter().map(|l| l.docs.cost()).sum();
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
            .map(|l| l.docs.doc())
            .min()
            .unwrap_or(TERMINATED);
    }

    fn seek(&mut self, target: DocId) -> DocId {
        if self.doc >= target {
            return self.doc;
        }
        for list in &mut self.lists {
            if list.docs.doc() < target {
                list.docs.seek(target);
            }
        }
        self.settle();
        self.doc
    }

    fn advance(&mut self) -> DocId {
        let current = self.doc;
        for list in &mut self.lists {
            if list.docs.doc() == current {
                list.docs.advance();
            }
        }
        self.settle();
        self.doc
    }
}

/// The live rows of a segment and their tokens. A segment's sum over every
/// document never changes, so it is kept by segment id; the deleted
/// documents are taken off each time.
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
    if clauses.is_empty() || clauses.iter().any(Vec::is_empty) {
        return Ok(Vec::new());
    }
    let (mut rows, mut tokens) = (0u64, 0u64);
    for segment in searcher.segment_readers() {
        let (r, t) = segment_totals(segment, deleted.get(&segment.segment_id()).copied(), sums)?;
        rows += r;
        tokens += t;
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
            for (_, mut docs) in phrase_docs(segment, scoring, phrase)? {
                while docs.doc() != TERMINATED {
                    let doc = docs.doc() as usize;
                    bits[doc / 64] |= 1 << (doc % 64);
                    docs.advance();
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
                for (column, docs) in phrase_docs(segment, scoring, phrase)? {
                    lists.push(List {
                        phrase: first + i,
                        column,
                        docs,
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
                        if list.docs.doc() == doc {
                            counts[list.phrase * columns + list.column] += list.docs.instances();
                        }
                    }
                }
                let length = lengths.first(doc).unwrap_or(0) as f64;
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

#[cfg(test)]
mod tests {
    use super::*;
    use tantivy::schema::{Schema, TextFieldIndexing, TextOptions, FAST, INDEXED};
    use tantivy::{doc, Index};

    /// A prefix that expands to many tokens is one list per column, holding every row with any of
    /// them and the instances of all of them. A search used to follow one list per expanded token
    /// and step through all of them at every document: the third review's `"w1"*`, 1,111 tokens
    /// over 50,000 rows, took 1.2 s where FTS5 took 0.3 s.
    #[test]
    fn prefix_expansions_are_one_list_per_column() {
        let mut builder = Schema::builder();
        let text = TextOptions::default().set_indexing_options(
            TextFieldIndexing::default()
                .set_tokenizer("default")
                .set_index_option(IndexRecordOption::WithFreqsAndPositions),
        );
        let prose = builder.add_text_field("prose", text.clone());
        let run = builder.add_text_field("run", text);
        let length = builder.add_u64_field(LENGTH_FIELD, FAST | INDEXED);
        let index = Index::create_in_ram(builder.build());
        let mut writer = index.writer_with_num_threads(1, 15_000_000).unwrap();
        // Prose holds one of 10 tokens twice, run one of 40 tokens once, all starting with w1.
        for i in 0..40u64 {
            writer
                .add_document(doc!(
                    prose => format!("w1{0} w1{0} other", i % 10),
                    run => format!("w1{i} x"),
                    length => 5u64,
                ))
                .unwrap();
        }
        writer
            .add_document(doc!(prose => "nothing", run => "here", length => 2u64))
            .unwrap();
        writer.commit().unwrap();
        let searcher = index.reader().unwrap().searcher();
        let scoring = Fts5Scoring {
            fields: vec![(prose, 1.0), (run, 2.0)],
            length_field: length,
            extra_tokens_column: false,
        };
        let phrase = Phrase {
            tokens: vec!["w1".to_string()],
            prefix: true,
        };
        let lists = phrase_docs(&searcher.segment_readers()[0], &scoring, &phrase).unwrap();
        assert_eq!(
            lists.iter().map(|(column, _)| *column).collect::<Vec<_>>(),
            [0, 1]
        );
        for (column, mut docs) in lists {
            let mut seen = Vec::new();
            while docs.doc() != TERMINATED {
                seen.push((docs.doc(), docs.instances()));
                docs.advance();
            }
            let instances = if column == 0 { 2 } else { 1 };
            let expected: Vec<(DocId, u32)> = (0..40).map(|doc| (doc, instances)).collect();
            assert_eq!(seen, expected, "column {column}");
        }
    }
}
