use crate::common::{limbo_exec_rows, TempDatabase};
use rusqlite::types::Value;

const WORDS: &[&str] = &[
    "alpha", "alphabet", "alpine", "beta", "betamax", "gamma", "gammas", "delta", "deltas",
    "epsilon", "zeta", "eta", "theta", "iota", "kappa",
];

/// A corpus where words share prefixes and repeat, so phrases, prefixes and ties all occur.
fn corpus() -> Vec<(i64, String, String)> {
    let mut seed = 0x2545_f491_u64;
    let mut next = |n: u64| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) % n
    };
    (1..=600)
        .map(|id| {
            let prose_len = 1 + next(14);
            let prose: Vec<&str> = (0..prose_len)
                .map(|_| WORDS[next(WORDS.len() as u64) as usize])
                .collect();
            let run_len = next(5);
            let run: Vec<&str> = (0..run_len).map(|_| WORDS[next(6) as usize]).collect();
            (id, prose.join(" "), run.join(" "))
        })
        .collect()
}

/// Every match of `query` with its score, the highest first and the higher id first among ties.
fn ranked(mut rows: Vec<(f64, i64)>) -> Vec<(i64, u64)> {
    rows.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(b.1.cmp(&a.1)));
    rows.into_iter()
        .map(|(score, id)| (id, score.to_bits()))
        .collect()
}

/// An index made with `scoring = 'fts5'` ranks as SQLite's FTS5 `bm25()` ranks the same rows,
/// to the bit: words, prefixes, OR groups, several segments and deleted rows. FTS5's third
/// column, weight 0 and three tokens a row, stands for the tokens `extra_tokens` counts.
#[turso_macros::test]
fn test_fts5_scoring_ranks_as_sqlite_fts5(tmp_db: TempDatabase) {
    let conn = tmp_db.connect_limbo();
    conn.execute("CREATE TABLE w(id INTEGER PRIMARY KEY, prose TEXT, run TEXT)")
        .unwrap();
    conn.execute(
        "CREATE INDEX w_fts ON w USING fts (prose, run) \
         WITH (weights = 'prose=1.0,run=2.0', scoring = 'fts5', extra_tokens = 3)",
    )
    .unwrap();
    let sqlite = rusqlite::Connection::open_in_memory().unwrap();
    sqlite
        .execute_batch(
            "CREATE VIRTUAL TABLE w USING fts5(prose, run, filters, \
             tokenize = 'unicode61 remove_diacritics 2')",
        )
        .unwrap();
    let rows = corpus();
    for chunk in rows.chunks(75) {
        let values: Vec<String> = chunk
            .iter()
            .map(|(id, prose, run)| format!("({id}, '{prose}', '{run}')"))
            .collect();
        conn.execute(format!("INSERT INTO w VALUES {}", values.join(", ")))
            .unwrap();
        for (id, prose, run) in chunk {
            sqlite
                .execute(
                    "INSERT INTO w(rowid, prose, run, filters) VALUES (?1, ?2, ?3, 'f1 f2 f3')",
                    rusqlite::params![id, prose, run],
                )
                .unwrap();
        }
    }
    conn.execute("DELETE FROM w WHERE id % 7 = 3").unwrap();
    sqlite
        .execute("DELETE FROM w WHERE rowid % 7 = 3", [])
        .unwrap();

    for query in [
        "alpha",
        "zeta",
        "alp*",
        "beta gamma",
        "gam* eps*",
        "delta AND iota",
        "(alpha OR zeta) AND del*",
        "(kappa OR theta*) AND beta",
        "\"alphabet\"*",
        "nosuchword",
    ] {
        let mut statement = sqlite
            .prepare("SELECT rowid, bm25(w, 1.0, 2.0, 0.0) FROM w WHERE w MATCH ?1")
            .unwrap();
        let expected = ranked(
            statement
                .query_map([format!("{{prose run}} : ({query})")], |row| {
                    Ok((-row.get::<_, f64>(1)?, row.get::<_, i64>(0)?))
                })
                .unwrap()
                .map(Result::unwrap)
                .collect(),
        );
        let escaped = query.replace('\'', "''");
        let got: Vec<(f64, i64)> = limbo_exec_rows(
            &conn,
            &format!(
                "SELECT id, fts_score(prose, run, '{escaped}') AS score FROM w \
                 WHERE fts_match(prose, run, '{escaped}')"
            ),
        )
        .into_iter()
        .map(|row| match row.as_slice() {
            [Value::Integer(id), Value::Real(score)] => (*score, *id),
            other => panic!("unexpected row {other:?}"),
        })
        .collect();
        assert_eq!(ranked(got), expected, "{query}");

        // The pushed-down top 5 keeps FTS5's order, the higher id first among ties.
        let top: Vec<(i64, u64)> = limbo_exec_rows(
            &conn,
            &format!(
                "SELECT id, fts_score(prose, run, '{escaped}') AS score FROM w \
                 WHERE fts_match(prose, run, '{escaped}') ORDER BY score DESC LIMIT 5"
            ),
        )
        .into_iter()
        .map(|row| match row.as_slice() {
            [Value::Integer(id), Value::Real(score)] => (*id, score.to_bits()),
            other => panic!("unexpected row {other:?}"),
        })
        .collect();
        assert_eq!(top, expected[..expected.len().min(5)], "{query}, top 5");
    }
}
