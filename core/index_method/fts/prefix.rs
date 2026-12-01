//! A one-token prefix under the default scoring: `"w"*`, or `w*` bare.
//!
//! Tantivy's parser rejects `"w"*` (its phrase prefix needs two tokens), and reads `w*` as the
//! term `w`. Here each one stands for the union of the index's terms that start with `w`, as the
//! fts5 path reads a prefix, but at most `max_expansions` of them (an index option, 10 when not
//! set): the most frequent first, by the documents holding them over every segment and asked
//! field, ties in byte order. Each term is asked in each field as a clause of its own, so the
//! union is one level of term queries: it scores with the default scoring, and `FtsView::top_k`
//! prunes it as any union of terms.
//!
//! - A prefix asked in a field (`title:"w"*`) expands in that field; one asked in none, in the
//!   default fields.
//! - A prefix of two tokens or more (`"a b"*`) stays Tantivy's phrase prefix.
//! - A term the field's tokenizer would not read back as itself (an n-gram, say) is left out:
//!   the parser would split it.
//! - A prefix no term starts with matches nothing.

use super::fts5_bm25::prefix_end;
use crate::{LimboError, Result};
use rustc_hash::FxHashMap as HashMap;
use tantivy::query::Occur;
use tantivy::query_grammar::{Delimiter, UserInputAst, UserInputLeaf, UserInputLiteral};
use tantivy::schema::{Field, Schema};
use tantivy::tokenizer::{TextAnalyzer, TokenStream};
use tantivy::SegmentReader;

/// The terms a one-token prefix expands to when the index sets no `max_expansions`.
pub(super) const DEFAULT_MAX_EXPANSIONS: usize = 10;

/// Whether the query holds a literal that may be a one-token prefix, before any tokenizing.
pub(super) fn has_candidate(ast: &UserInputAst) -> bool {
    match ast {
        UserInputAst::Clause(clauses) => clauses.iter().any(|(_, clause)| has_candidate(clause)),
        UserInputAst::Boost(inner, _) => has_candidate(inner),
        UserInputAst::Leaf(leaf) => match leaf.as_ref() {
            UserInputLeaf::Literal(literal) => stem(literal).is_some(),
            _ => false,
        },
    }
}

/// The text before the `*` of a prefix literal: `"w"*`, or a bare `w*` with no other `*`.
fn stem(literal: &UserInputLiteral) -> Option<&str> {
    if literal.slop != 0 {
        return None;
    }
    if literal.prefix {
        return Some(literal.phrase.as_str());
    }
    if literal.delimiter != Delimiter::None {
        return None;
    }
    literal
        .phrase
        .strip_suffix('*')
        .filter(|stem| !stem.is_empty() && !stem.contains('*'))
}

fn tokens(analyzer: &mut TextAnalyzer, text: &str) -> Vec<String> {
    let mut out = Vec::new();
    analyzer
        .token_stream(text)
        .process(&mut |token| out.push(token.text.clone()));
    out
}

fn dictionary_error(e: impl std::fmt::Display) -> LimboError {
    LimboError::InternalError(format!("FTS term dictionary: {e}"))
}

/// What a prefix expands against: the view's segments and the index's text fields.
pub(super) struct Expander<'a> {
    pub schema: &'a Schema,
    pub default_fields: &'a [Field],
    /// Each text field with the analyzer it is indexed with.
    pub analyzers: Vec<(Field, TextAnalyzer)>,
    pub readers: &'a [SegmentReader],
    pub max_expansions: usize,
}

impl Expander<'_> {
    /// The query with each one-token prefix replaced by its union, or None when it holds none.
    pub(super) fn expand(&mut self, ast: &UserInputAst) -> Result<Option<UserInputAst>> {
        let mut changed = false;
        let expanded = self.walk(ast, &mut changed)?;
        Ok(changed.then_some(expanded))
    }

    fn walk(&mut self, ast: &UserInputAst, changed: &mut bool) -> Result<UserInputAst> {
        Ok(match ast {
            UserInputAst::Clause(clauses) => {
                let mut walked = Vec::with_capacity(clauses.len());
                for (occur, clause) in clauses {
                    walked.push((*occur, self.walk(clause, changed)?));
                }
                UserInputAst::Clause(walked)
            }
            UserInputAst::Boost(inner, boost) => {
                UserInputAst::Boost(Box::new(self.walk(inner, changed)?), *boost)
            }
            UserInputAst::Leaf(leaf) => match leaf.as_ref() {
                UserInputLeaf::Literal(literal) => match self.union(literal)? {
                    Some(union) => {
                        *changed = true;
                        union
                    }
                    None => ast.clone(),
                },
                _ => ast.clone(),
            },
        })
    }

    /// The union a literal stands for, when it is a prefix of one token in each asked field.
    fn union(&mut self, literal: &UserInputLiteral) -> Result<Option<UserInputAst>> {
        let Some(stem) = stem(literal) else {
            return Ok(None);
        };
        let fields: Vec<Field> = match &literal.field_name {
            Some(name) => match self.schema.get_field(name) {
                Ok(field) => vec![field],
                Err(_) => return Ok(None),
            },
            None => self.default_fields.to_vec(),
        };
        // The stem's token in each asked field: a field of two tokens or more leaves the
        // literal to Tantivy's phrase prefix; a field with none asks nothing.
        let mut asked: Vec<(usize, String)> = Vec::new();
        for field in fields {
            let Some(at) = self.analyzers.iter().position(|(f, _)| *f == field) else {
                return Ok(None);
            };
            match tokens(&mut self.analyzers[at].1, stem).as_slice() {
                [] => {}
                [token] => asked.push((at, token.clone())),
                _ => return Ok(None),
            }
        }

        let mut counts: HashMap<Vec<u8>, u64> = HashMap::default();
        for (at, token) in &asked {
            let field = self.analyzers[*at].0;
            for reader in self.readers {
                let inverted = reader.inverted_index(field).map_err(dictionary_error)?;
                let range = inverted.terms().range().ge(token.as_bytes());
                let range = match prefix_end(token.as_bytes()) {
                    Some(end) => range.lt(end),
                    None => range,
                };
                let mut stream = range.into_stream().map_err(dictionary_error)?;
                while stream.advance() {
                    let held = u64::from(stream.value().doc_freq);
                    match counts.get_mut(stream.key()) {
                        Some(count) => *count += held,
                        None => {
                            counts.insert(stream.key().to_vec(), held);
                        }
                    }
                }
            }
        }
        let mut ranked: Vec<(Vec<u8>, u64)> = counts.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut clauses = Vec::new();
        let mut taken = 0;
        for (term, _) in ranked {
            if taken == self.max_expansions {
                break;
            }
            let Ok(term) = String::from_utf8(term) else {
                continue;
            };
            let mut asked_any = false;
            for (at, _) in &asked {
                let (field, analyzer) = &mut self.analyzers[*at];
                if tokens(analyzer, &term) != [term.as_str()] {
                    continue;
                }
                asked_any = true;
                clauses.push((
                    Some(Occur::Should),
                    UserInputAst::Leaf(Box::new(UserInputLeaf::Literal(UserInputLiteral {
                        field_name: Some(self.schema.get_field_name(*field).to_string()),
                        phrase: term.clone(),
                        delimiter: Delimiter::None,
                        slop: 0,
                        prefix: false,
                    }))),
                ));
            }
            taken += usize::from(asked_any);
        }
        Ok(Some(UserInputAst::Clause(clauses)))
    }
}
