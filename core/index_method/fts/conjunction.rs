//! The top k of an intersection, skipping the documents that can't beat the k-th score, as
//! Lucene's `BlockMaxConjunctionScorer` does (Ding and Suel, "Faster top-k document retrieval
//! using block-max indexes", SIGIR 2011).
//!
//! Tantivy prunes one term or a union of terms with block-max WAND, and scores every match of an
//! intersection. Brain's `"a" AND "b"` is an intersection of unions, each word asked in two
//! fields. Here:
//!
//! - Each term's postings come in blocks of 128 documents, and Tantivy keeps the best score of
//!   each block. From a document to the end of the block holding the term's next one, the term
//!   adds at most that block's best.
//! - A required clause scores at most the sum of its terms' bounds, and the intersection at most
//!   the sum over its clauses, up to the first end among the terms.
//! - When that sum can't beat the current threshold, the search moves past those documents.
//! - A term without which that sum can't beat the threshold drives the region: only its
//!   documents are candidates, the rarest such term's. Past the region it may not be needed, so
//!   the search stops at the region's end.
//! - A required clause of one term drives too, whatever its bound, when it is the rarest: every
//!   match has it. Brain's filters are such terms, in a field that weighs almost nothing, so no
//!   bound ever needs them, and a common word drove instead, through all its documents. Past such
//!   a driver's region the search goes on at its next document, since none before can match.
//! - A region no term drives goes to Tantivy's scorer, which scores every match there. After
//!   several such regions in a row it goes further each time, since computing a region costs a
//!   step of every term: a union of many common words, such as a prefix's, rarely has one.
//! - A candidate gets its terms' own scores from the decoded blocks: the weight, length and
//!   frequency Tantivy's term scorer reads. The driver's comes first, then the others' by bound,
//!   and the candidate is dropped once its scores so far and the rest's bounds can't beat the
//!   threshold, as Lucene's scorer checks after each clause. Only a match that still can goes to
//!   Tantivy's scorer, so the scores and the top k are exactly the unpruned ones.
//!
//! The threshold is the one `FtsView::top_k` carries across segments.
//!
//! Tantivy keeps, for a full block, the (length, frequency) pair that scores best under the
//! segment's average length. The search scores under the average over every segment, and there
//! another document of the block may score up to max(r, 1/r) times that pair, r being the ratio
//! of the two averages: `tf / (tf + k1 (1 - b + b len / avg))` moves by at most that factor. The
//! bound takes the factor, and a margin for rounding. A term whose field keeps no lengths or no
//! frequencies is bounded by its best possible score.
//!
//! A query qualifies when it is an AND of required clauses, exclusions allowed, each clause a
//! term or a union of terms with no boost written in the query: the parse without the index's
//! field boosts shows each term as a `TermQuery`, and its boost is its field's.

use std::cell::RefCell;

use rustc_hash::FxHashMap as HashMap;
use tantivy::fieldnorm::FieldNormReader;
use tantivy::postings::BlockSegmentPostings;
use tantivy::query::{
    Bm25StatisticsProvider, Bm25Weight, BooleanQuery, BoostQuery, Occur, Query, TermQuery, Weight,
};
use tantivy::schema::{Field, IndexRecordOption, Schema};
use tantivy::{DocId, DocSet, Score, SegmentReader, Term, TERMINATED};

use super::sum_union::SumUnion2Query;

/// The documents of a full block of postings (`COMPRESSION_BLOCK_SIZE` in Tantivy).
const BLOCK: usize = 128;

/// Covers rounding: Tantivy adds the scores of an intersection in its own order.
const MARGIN: Score = 1e-4;

/// A term whose next document is further than this adds nothing until then: a rare term's block
/// spans many documents, but holds few of them. Nearer, its block's best is the bound, so that a
/// region is not cut at each document of a common term.
const GAP: DocId = 32;

/// Whether `query` is an AND that `Conjunction::of` may take, so that it is worth parsing again.
pub(super) fn has_candidate(query: &dyn Query) -> bool {
    query.downcast_ref::<BooleanQuery>().is_some_and(|top| {
        top.clauses().iter().any(|(occur, _)| *occur == Occur::Must)
            && top
                .clauses()
                .iter()
                .all(|(occur, _)| *occur != Occur::Should)
    })
}

/// The terms of each required clause of an AND, with their boosts.
pub(super) struct Conjunction {
    clauses: Vec<Vec<(Term, Score)>>,
}

impl Conjunction {
    /// `query` with the index's field boosts, `plain` the same query string parsed without them.
    pub fn of(query: &dyn Query, plain: &dyn Query, boosts: &[(Field, Score)]) -> Option<Self> {
        let top = query.downcast_ref::<BooleanQuery>()?;
        let plain_top = plain.downcast_ref::<BooleanQuery>()?;
        if top.clauses().len() != plain_top.clauses().len() {
            return None;
        }
        let mut clauses = Vec::new();
        for ((occur, clause), (plain_occur, plain_clause)) in
            top.clauses().iter().zip(plain_top.clauses())
        {
            if occur != plain_occur {
                return None;
            }
            match occur {
                Occur::Must => {
                    let mut terms = Vec::new();
                    terms_of(clause.as_ref(), plain_clause.as_ref(), boosts, &mut terms)?;
                    clauses.push(terms);
                }
                Occur::MustNot => {}
                Occur::Should => return None,
            }
        }
        (!clauses.is_empty()).then_some(Self { clauses })
    }

    /// Each term's weight as Tantivy's `TermQuery` computes it, and its field's average length.
    pub fn prepare(
        &self,
        statistics: &dyn Bm25StatisticsProvider,
        schema: &Schema,
    ) -> tantivy::Result<PreparedConjunction> {
        let docs = statistics.total_num_docs()?;
        let mut clauses = Vec::with_capacity(self.clauses.len());
        for clause in &self.clauses {
            let mut terms = Vec::with_capacity(clause.len());
            for (term, boost) in clause {
                let field = term.field();
                terms.push(PreparedTerm {
                    term: term.clone(),
                    weight: Bm25Weight::for_terms(statistics, std::slice::from_ref(term))?
                        .boost_by(*boost),
                    average: statistics.total_num_tokens(field)? as Score / docs as Score,
                    freqs: schema
                        .get_field_entry(field)
                        .field_type()
                        .get_index_record_option()
                        .is_some_and(|option| option.has_freq()),
                });
            }
            clauses.push(terms);
        }
        Ok(PreparedConjunction { clauses })
    }
}

/// The terms of `clause`, a term or a union of terms. `plain` is the clause without field boosts.
fn terms_of(
    clause: &dyn Query,
    plain: &dyn Query,
    boosts: &[(Field, Score)],
    out: &mut Vec<(Term, Score)>,
) -> Option<()> {
    if let Some(term) = plain.downcast_ref::<TermQuery>() {
        let term = term.term();
        let boost = if clause.is::<TermQuery>() {
            1.0
        } else if clause.is::<BoostQuery>() {
            boosts
                .iter()
                .find(|(field, _)| *field == term.field())
                .map(|(_, boost)| *boost)?
        } else {
            return None;
        };
        out.push((term.clone(), boost));
        return Some(());
    }
    let plain_union = plain.downcast_ref::<BooleanQuery>()?;
    if plain_union
        .clauses()
        .iter()
        .any(|(occur, _)| *occur != Occur::Should)
    {
        return None;
    }
    if let Some(union) = clause.downcast_ref::<SumUnion2Query>() {
        let [(_, a), (_, b)] = plain_union.clauses() else {
            return None;
        };
        let [clause_a, clause_b] = union.parts();
        terms_of(clause_a, a.as_ref(), boosts, out)?;
        return terms_of(clause_b, b.as_ref(), boosts, out);
    }
    let union = clause.downcast_ref::<BooleanQuery>()?;
    if union.clauses().len() != plain_union.clauses().len() {
        return None;
    }
    for ((occur, part), (_, plain_part)) in union.clauses().iter().zip(plain_union.clauses()) {
        if *occur != Occur::Should {
            return None;
        }
        terms_of(part.as_ref(), plain_part.as_ref(), boosts, out)?;
    }
    Some(())
}

struct PreparedTerm {
    term: Term,
    weight: Bm25Weight,
    /// The field's average length over every segment, as the weight has it.
    average: Score,
    /// Whether the field keeps frequencies, so that its blocks keep their best pair.
    freqs: bool,
}

/// A `Conjunction` with its terms' weights for one search.
pub(super) struct PreparedConjunction {
    clauses: Vec<Vec<PreparedTerm>>,
}

impl PreparedConjunction {
    /// `Weight::for_each_pruning` for the intersection `weight` is: calls back each match scoring
    /// above the threshold, which the callback returns, in document order.
    pub fn for_each_pruning(
        &self,
        weight: &dyn Weight,
        reader: &SegmentReader,
        mut threshold: Score,
        callback: &mut dyn FnMut(DocId, Score) -> Score,
    ) -> tantivy::Result<()> {
        let mut leaves = Vec::new();
        // Each clause's leaves, which follow one another.
        let mut clauses = Vec::with_capacity(self.clauses.len());
        for clause in &self.clauses {
            let start = leaves.len();
            for term in clause {
                leaves.extend(Leaf::open(term, reader)?);
            }
            // A required clause none of whose terms this segment holds: nothing matches.
            if leaves.len() == start {
                return Ok(());
            }
            clauses.push(start..leaves.len());
        }
        // The leaves that are their clause's only term: every match has them.
        let mut sole = vec![false; leaves.len()];
        for clause in &clauses {
            if clause.len() == 1 {
                sole[clause.start] = true;
            }
        }
        let mut scorer = weight.scorer(reader, 1.0)?;
        let mut target: DocId = 0;
        // The documents from `target` to `end` score at most `bound`; none, to be computed.
        let mut region: Option<(DocId, Score)> = None;
        // The leaf every document of the region that can beat the threshold has.
        let mut driver: Option<usize> = None;
        // The other leaves with a document in the region, best bound first.
        let mut order: Vec<usize> = Vec::with_capacity(leaves.len());
        // How far past its region Tantivy's scorer goes on: more after each region with no driver
        // in a row, since computing a region costs a step of every leaf.
        let mut reach: DocId = 0;
        loop {
            let (end, bound) = match region {
                Some((end, bound)) if target <= end => (end, bound),
                _ => {
                    let mut bound: Score = 0.0;
                    let mut end = TERMINATED;
                    for leaf in &mut leaves {
                        let (most, last) = leaf.block_at(target);
                        bound += most;
                        end = end.min(last);
                    }
                    if bound * (1.0 + MARGIN) <= threshold {
                        if end == TERMINATED {
                            return Ok(());
                        }
                        target = end + 1;
                        region = None;
                        reach = 0;
                        continue;
                    }
                    driver = leaves
                        .iter()
                        .enumerate()
                        .filter(|(index, leaf)| {
                            sole[*index] || (bound - leaf.most) * (1.0 + MARGIN) <= threshold
                        })
                        .min_by_key(|(_, leaf)| leaf.postings.doc_freq())
                        .map(|(index, _)| index);
                    order.clear();
                    if let Some(driver) = driver {
                        order.extend(
                            (0..leaves.len()).filter(|&i| i != driver && leaves[i].most > 0.0),
                        );
                        order.sort_unstable_by(|&a, &b| leaves[b].most.total_cmp(&leaves[a].most));
                    }
                    region = Some((end, bound));
                    (end, bound)
                }
            };
            let Some(driver) = driver else {
                // No term is needed: Tantivy's scorer scores the region's matches, and more.
                let mut doc = scorer.doc();
                if doc < target {
                    doc = scorer.seek(target);
                }
                let mut last = end.max(target.saturating_add(reach));
                reach = (reach * 2).clamp(BLOCK as DocId, 1 << 16);
                region = None;
                while doc != TERMINATED && doc <= last {
                    let score = scorer.score();
                    if score > threshold {
                        threshold = callback(doc, score);
                        // A higher threshold may skip the rest, or name a driver.
                        last = doc;
                        break;
                    }
                    doc = scorer.advance();
                }
                if doc == TERMINATED {
                    return Ok(());
                }
                target = last + 1;
                continue;
            };
            reach = 0;
            let leaf = &mut leaves[driver];
            let next = leaf.advance_to(target);
            // Past the region, the term may no longer be needed. A sole term is: no document before
            // its next one matches.
            if next > end || next == TERMINATED {
                if end == TERMINATED || (sole[driver] && next == TERMINATED) {
                    return Ok(());
                }
                target = if sole[driver] { next } else { end + 1 };
                continue;
            }
            target = next;
            // Its own score, then each other term's, best first, while the rest can still make
            // the difference: what Tantivy's term scorers give this document.
            let mut sum = leaf.score();
            let mut rest = bound - leaf.most;
            let mut open = (sum + rest) * (1.0 + MARGIN) > threshold;
            for &other in &order {
                if !open {
                    break;
                }
                let leaf = &mut leaves[other];
                rest -= leaf.most;
                if leaf.advance_to(target) == target {
                    sum += leaf.score();
                }
                open = (sum + rest) * (1.0 + MARGIN) > threshold;
            }
            let matched = open
                && clauses
                    .iter()
                    .all(|clause| leaves[clause.clone()].iter().any(|leaf| leaf.doc == target));
            if matched {
                let mut doc = scorer.doc();
                if doc < target {
                    doc = scorer.seek(target);
                }
                if doc == target {
                    let score = scorer.score();
                    if score > threshold {
                        threshold = callback(doc, score);
                        // A higher threshold may skip the rest, or name a rarer driver.
                        region = None;
                    }
                }
            }
            target += 1;
        }
    }
}

/// One term's postings in one segment: its documents, their scores, and each block's best.
struct Leaf<'a> {
    weight: &'a Bm25Weight,
    postings: BlockSegmentPostings,
    /// The lengths Tantivy's term scorer reads.
    fieldnorms: FieldNormReader,
    /// What multiplies a block's best pair; none bounds the term by its best possible score.
    factor: Option<Score>,
    /// The term's current document, at `index` in the loaded block.
    doc: DocId,
    index: usize,
    /// The most the current block adds to a document, as `block_at` last gave it.
    most: Score,
}

impl<'a> Leaf<'a> {
    fn open(term: &'a PreparedTerm, reader: &SegmentReader) -> tantivy::Result<Option<Self>> {
        let field = term.term.field();
        let inverted = reader.inverted_index(field)?;
        let Some(info) = inverted.get_term_info(&term.term)? else {
            return Ok(None);
        };
        let postings =
            inverted.read_block_postings_from_terminfo(&info, IndexRecordOption::WithFreqs)?;
        // As `TermWeight::fieldnorm_reader` reads them.
        let lengths = reader.fieldnorms_readers().get_field(field)?;
        // The average Tantivy used when it chose each block's best pair.
        let segment_average = inverted.total_num_tokens() as Score / reader.max_doc() as Score;
        let ratio = segment_average / term.average;
        let factor = (term.freqs && lengths.is_some() && ratio.is_finite() && ratio > 0.0)
            .then(|| ratio.max(ratio.recip()) * (1.0 + MARGIN));
        let fieldnorms = lengths.unwrap_or_else(|| FieldNormReader::constant(reader.max_doc(), 1));
        let mut leaf = Self {
            weight: &term.weight,
            postings,
            fieldnorms,
            factor,
            doc: 0,
            index: 0,
            most: 0.0,
        };
        leaf.doc = leaf.current();
        Ok(Some(leaf))
    }

    /// The document at `index` in the loaded block, or `TERMINATED` past the last.
    fn current(&self) -> DocId {
        if self.index < self.postings.block_len() {
            self.postings.doc(self.index)
        } else {
            TERMINATED
        }
    }

    /// The term's first document from `target`. Targets only grow.
    fn advance_to(&mut self, target: DocId) -> DocId {
        if self.doc >= target {
            return self.doc;
        }
        let len = self.postings.block_len();
        if len > 0 && self.postings.doc(len - 1) >= target {
            // In this block: most often the next few documents.
            let docs = self.postings.docs();
            let mut index = self.index + 1;
            while index < len && index <= self.index + 4 && docs[index] < target {
                index += 1;
            }
            if docs[index] < target {
                index += docs[index..].partition_point(|&doc| doc < target);
            }
            self.index = index;
        } else {
            self.index = self.postings.seek(target);
        }
        self.doc = self.current();
        self.doc
    }

    /// The most this term adds to a document from `target` to the returned document, both
    /// included. Targets only grow.
    fn block_at(&mut self, target: DocId) -> (Score, DocId) {
        let doc = self.advance_to(target);
        let (most, end) = if doc == TERMINATED {
            (0.0, TERMINATED)
        } else if doc - target > GAP {
            (0.0, doc - 1)
        } else {
            let len = self.postings.block_len();
            // Only the last block is not full: past it, the term has no document.
            let end = if len == BLOCK {
                self.postings.doc(BLOCK - 1)
            } else {
                TERMINATED
            };
            let most = match self.factor {
                Some(factor) => {
                    self.postings.block_max_score(&self.fieldnorms, self.weight) * factor
                }
                None => self.weight.max_score(),
            };
            (most, end)
        };
        self.most = most;
        (most, end)
    }

    /// What Tantivy's term scorer gives the current document.
    fn score(&self) -> Score {
        self.weight.score(
            self.fieldnorms.fieldnorm_id(self.doc),
            self.postings.freq(self.index),
        )
    }
}

/// The view's statistics, each asked once: the query's weight and the bounds ask for the same
/// terms, and each answer reads every segment.
pub(super) struct Statistics<'a> {
    view: &'a dyn Bm25StatisticsProvider,
    docs: RefCell<Option<u64>>,
    tokens: RefCell<HashMap<Field, u64>>,
    doc_freqs: RefCell<HashMap<Term, u64>>,
}

impl<'a> Statistics<'a> {
    pub fn new(view: &'a dyn Bm25StatisticsProvider) -> Self {
        Self {
            view,
            docs: RefCell::new(None),
            tokens: RefCell::default(),
            doc_freqs: RefCell::default(),
        }
    }
}

impl Bm25StatisticsProvider for Statistics<'_> {
    fn total_num_tokens(&self, field: Field) -> tantivy::Result<u64> {
        if let Some(tokens) = self.tokens.borrow().get(&field) {
            return Ok(*tokens);
        }
        let tokens = self.view.total_num_tokens(field)?;
        self.tokens.borrow_mut().insert(field, tokens);
        Ok(tokens)
    }

    fn total_num_docs(&self) -> tantivy::Result<u64> {
        if let Some(docs) = *self.docs.borrow() {
            return Ok(docs);
        }
        let docs = self.view.total_num_docs()?;
        *self.docs.borrow_mut() = Some(docs);
        Ok(docs)
    }

    fn doc_freq(&self, term: &Term) -> tantivy::Result<u64> {
        if let Some(freq) = self.doc_freqs.borrow().get(term) {
            return Ok(*freq);
        }
        let freq = self.view.doc_freq(term)?;
        self.doc_freqs.borrow_mut().insert(term.clone(), freq);
        Ok(freq)
    }
}
