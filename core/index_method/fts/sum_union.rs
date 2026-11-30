//! One word asked in two fields, `+(prose:w run:w)`, as a union that seeks each field's postings.
//!
//! Tantivy scores a SHOULD union with `BufferedUnionScorer`, built for walking a disjunction from
//! start to end: each seek beyond its 4,096-document window refills that window from every clause,
//! scoring every document in it. Inside an AND driven by a rarer word, that refill dominated a
//! search (55% of its samples). A union of two single-term clauses scored here gives the same
//! documents and the same scores bit for bit:
//!
//! - Each clause is scored by its own scorer, and two `f32` additions commute exactly.
//! - Where Tantivy drops a clause that matches nothing in a segment and keeps the other bare, so
//!   does this union.
//! - Its cost is the one Tantivy's union reports once built, so an intersection orders its parts,
//!   and adds their scores, in the same order. That union fills its first window when it is built
//!   and drops each clause it consumed, with that clause's cost.

use tantivy::query::{
    BooleanQuery, EmptyScorer, EnableScoring, Explanation, Occur, Query, Scorer, Weight,
};
use tantivy::{DocId, DocSet, Score, SegmentReader, TantivyError, Term, TERMINATED};

/// `HORIZON` in Tantivy 0.26's `query/union/buffered_union.rs`.
const WINDOW: DocId = 4096;

#[derive(Debug)]
pub(super) struct SumUnion2Query {
    a: Box<dyn Query>,
    b: Box<dyn Query>,
}

impl Clone for SumUnion2Query {
    fn clone(&self) -> Self {
        Self {
            a: self.a.box_clone(),
            b: self.b.box_clone(),
        }
    }
}

impl Query for SumUnion2Query {
    fn weight(&self, enable_scoring: EnableScoring<'_>) -> tantivy::Result<Box<dyn Weight>> {
        Ok(Box::new(SumUnion2Weight {
            a: self.a.weight(enable_scoring)?,
            b: self.b.weight(enable_scoring)?,
        }))
    }

    fn query_terms<'a>(&'a self, visitor: &mut dyn FnMut(&'a Term, bool)) {
        self.a.query_terms(visitor);
        self.b.query_terms(visitor);
    }
}

struct SumUnion2Weight {
    a: Box<dyn Weight>,
    b: Box<dyn Weight>,
}

impl SumUnion2Weight {
    /// A clause's cost as Tantivy's union counts it once built: none if the first window,
    /// `[first, first + WINDOW)`, holds every one of its documents. A single-term clause's cost
    /// is its number of documents, so a clause with more than `WINDOW` always stays.
    fn cost_after_window(
        weight: &dyn Weight,
        scorer: &dyn Scorer,
        reader: &SegmentReader,
        boost: Score,
        window_end: DocId,
    ) -> tantivy::Result<u64> {
        if scorer.doc() == TERMINATED {
            return Ok(0);
        }
        if scorer.doc() >= window_end || scorer.cost() > u64::from(WINDOW) {
            return Ok(scorer.cost());
        }
        let mut probe = weight.scorer(reader, boost)?;
        Ok(if probe.seek(window_end) == TERMINATED {
            0
        } else {
            scorer.cost()
        })
    }
}

impl Weight for SumUnion2Weight {
    fn scorer(&self, reader: &SegmentReader, boost: Score) -> tantivy::Result<Box<dyn Scorer>> {
        let a = self.a.scorer(reader, boost)?;
        let b = self.b.scorer(reader, boost)?;
        if a.is::<EmptyScorer>() {
            return Ok(b);
        }
        if b.is::<EmptyScorer>() {
            return Ok(a);
        }
        let doc = a.doc().min(b.doc());
        let window_end = doc.saturating_add(WINDOW);
        let cost = Self::cost_after_window(self.a.as_ref(), a.as_ref(), reader, boost, window_end)?
            + Self::cost_after_window(self.b.as_ref(), b.as_ref(), reader, boost, window_end)?;
        Ok(Box::new(SumUnion2Scorer { a, b, doc, cost }))
    }

    fn explain(&self, reader: &SegmentReader, doc: DocId) -> tantivy::Result<Explanation> {
        let mut scorer = self.scorer(reader, 1.0)?;
        if scorer.seek(doc) != doc {
            return Err(TantivyError::InvalidArgument(format!(
                "document #{doc} does not match"
            )));
        }
        Ok(Explanation::new("SumUnion2", scorer.score()))
    }
}

struct SumUnion2Scorer {
    a: Box<dyn Scorer>,
    b: Box<dyn Scorer>,
    doc: DocId,
    cost: u64,
}

impl DocSet for SumUnion2Scorer {
    fn advance(&mut self) -> DocId {
        if self.a.doc() == self.doc {
            self.a.advance();
        }
        if self.b.doc() == self.doc {
            self.b.advance();
        }
        self.doc = self.a.doc().min(self.b.doc());
        self.doc
    }

    fn seek(&mut self, target: DocId) -> DocId {
        if self.doc >= target {
            return self.doc;
        }
        if self.a.doc() < target {
            self.a.seek(target);
        }
        if self.b.doc() < target {
            self.b.seek(target);
        }
        self.doc = self.a.doc().min(self.b.doc());
        self.doc
    }

    fn doc(&self) -> DocId {
        self.doc
    }

    fn size_hint(&self) -> u32 {
        self.a.size_hint().saturating_add(self.b.size_hint())
    }

    fn cost(&self) -> u64 {
        self.cost
    }
}

impl Scorer for SumUnion2Scorer {
    fn score(&mut self) -> Score {
        // As Tantivy's SumCombiner: from zero, each clause that holds the document.
        let mut score: Score = 0.0;
        if self.a.doc() == self.doc {
            score += self.a.score();
        }
        if self.b.doc() == self.doc {
            score += self.b.score();
        }
        score
    }
}

/// Whether a clause asks one term without positions: a `TermQuery`, boosted or not. Its scorer
/// in a segment is then a term scorer or an `EmptyScorer`; with scoring off, it can be an
/// `AllScorer`, where the order of an intersection's parts changes nothing.
fn is_single_term(query: &dyn Query) -> bool {
    let mut terms = 0;
    let mut positions = false;
    query.query_terms(&mut |_, need_positions| {
        terms += 1;
        positions |= need_positions;
    });
    terms == 1 && !positions
}

/// Replaces each required two-clause SHOULD union of single terms in a top-level AND by the
/// seeking union.
pub(super) fn rewrite(query: Box<dyn Query>) -> Box<dyn Query> {
    let Some(top) = query.downcast_ref::<BooleanQuery>() else {
        return query;
    };
    if top
        .clauses()
        .iter()
        .any(|(occur, _)| *occur == Occur::Should)
    {
        return query;
    }
    let mut changed = false;
    let clauses: Vec<(Occur, Box<dyn Query>)> = top
        .clauses()
        .iter()
        .map(|(occur, clause)| {
            if *occur == Occur::Must {
                if let Some(inner) = clause.downcast_ref::<BooleanQuery>() {
                    let c = inner.clauses();
                    if c.len() == 2
                        && c.iter()
                            .all(|(o, q)| *o == Occur::Should && is_single_term(q.as_ref()))
                        && inner.get_minimum_number_should_match() <= 1
                    {
                        changed = true;
                        let union: Box<dyn Query> = Box::new(SumUnion2Query {
                            a: c[0].1.box_clone(),
                            b: c[1].1.box_clone(),
                        });
                        return (Occur::Must, union);
                    }
                }
            }
            (*occur, clause.box_clone())
        })
        .collect();
    if !changed {
        return query;
    }
    Box::new(BooleanQuery::with_minimum_required_clauses(
        clauses,
        top.get_minimum_number_should_match(),
    ))
}
