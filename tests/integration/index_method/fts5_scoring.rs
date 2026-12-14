use crate::common::{limbo_exec_rows, limbo_exec_rows_fallible, TempDatabase};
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

/// A Turso statement's rows: an id, then a score as its bits.
fn turso_rows(
    tmp_db: &TempDatabase,
    conn: &std::sync::Arc<turso_core::Connection>,
    sql: &str,
) -> Result<Vec<(i64, u64)>, turso_core::LimboError> {
    Ok(limbo_exec_rows_fallible(tmp_db, conn, sql)?
        .into_iter()
        .map(|row| match row.as_slice() {
            [Value::Integer(id), Value::Real(score)] => (*id, score.to_bits()),
            other => panic!("unexpected row {other:?}"),
        })
        .collect())
}

/// An SQLite statement's rows: a rowid, then `bm25()`, negated as Turso returns it.
fn sqlite_rows(sqlite: &rusqlite::Connection, sql: &str, query: &str) -> Vec<(i64, u64)> {
    let mut statement = sqlite.prepare(sql).unwrap();
    statement
        .query_map([query], |row| {
            Ok((row.get::<_, i64>(0)?, (-row.get::<_, f64>(1)?).to_bits()))
        })
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

/// A table of rows for one ordering case: its name, the word it searches, its rows.
type OrderCase = (&'static str, &'static str, &'static [(i64, &'static str)]);

fn by_id(mut rows: Vec<(i64, u64)>) -> Vec<(i64, u64)> {
    rows.sort();
    rows
}

/// An index made with `scoring = 'fts5'` ranks as SQLite's FTS5 `bm25()` ranks the same rows,
/// to the bit, for FTS5's query restricted to the index's columns: words, prefixes, phrases of
/// several tokens, empty phrases, OR groups, several segments and deleted rows. FTS5's third
/// column, weight 0, holds as many tokens as the row's `extra_tokens` column says, a number that
/// differs from row to row. The pushed-down top 5 is SQLite's own top 5, ties in its order.
#[turso_macros::test]
fn test_fts5_scoring_ranks_as_sqlite_fts5(tmp_db: TempDatabase) {
    let conn = tmp_db.connect_limbo();
    conn.execute("CREATE TABLE w(id INTEGER PRIMARY KEY, prose TEXT, run TEXT, n INTEGER)")
        .unwrap();
    conn.execute(
        "CREATE INDEX w_fts ON w USING fts (prose, run, n) \
         WITH (weights = 'prose=1.0,run=2.0', scoring = 'fts5', extra_tokens = 'n')",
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
            .map(|(id, prose, run)| format!("({id}, '{prose}', '{run}', {})", id % 4))
            .collect();
        conn.execute(format!("INSERT INTO w VALUES {}", values.join(", ")))
            .unwrap();
        for (id, prose, run) in chunk {
            sqlite
                .execute(
                    "INSERT INTO w(rowid, prose, run, filters) VALUES (?1, ?2, ?3, ?4)",
                    rusqlite::params![id, prose, run, "f ".repeat((id % 4) as usize)],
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
        "alpha *",
        "beta gamma",
        "gam* eps*",
        "delta AND iota",
        "(alpha OR zeta) AND del*",
        "(kappa OR theta*) AND beta",
        "\"alphabet\"*",
        "\"alpha beta\"",
        "\"alpha beta\"*",
        "\"beta gam\"*",
        "\"alpha::beta\"",
        "\"alpha\"\"beta\"",
        "\"gamma delta epsilon\"",
        "\"zeta zeta\"",
        "eta AND (\"theta iota\" OR kappa*)",
        "\"->\" alpha",
        "alpha \"->\"",
        "\"->\"",
        "alpha AND \"->\"",
        "(\"->\" OR zeta)",
        "(alpha) AND beta",
        "NEAR alpha",
        "nosuchword",
    ] {
        let restricted = format!("{{prose run}} : ({query})");
        let escaped = query.replace('\'', "''");
        let expected = by_id(sqlite_rows(
            &sqlite,
            "SELECT rowid, bm25(w, 1.0, 2.0, 0.0) FROM w WHERE w MATCH ?1",
            &restricted,
        ));
        let got = by_id(
            turso_rows(
                &tmp_db,
                &conn,
                &format!(
                    "SELECT id, fts_score(prose, run, '{escaped}') AS score FROM w \
                     WHERE fts_match(prose, run, '{escaped}')"
                ),
            )
            .unwrap(),
        );
        assert_eq!(got, expected, "{query}");

        let expected = sqlite_rows(
            &sqlite,
            "SELECT rowid, bm25(w, 1.0, 2.0, 0.0) FROM w WHERE w MATCH ?1 \
             ORDER BY bm25(w, 1.0, 2.0, 0.0) LIMIT 5",
            &restricted,
        );
        let top = turso_rows(
            &tmp_db,
            &conn,
            &format!(
                "SELECT id, fts_score(prose, run, '{escaped}') AS score FROM w \
                 WHERE fts_match(prose, run, '{escaped}') ORDER BY score DESC LIMIT 5"
            ),
        )
        .unwrap();
        assert_eq!(top, expected, "{query}, top 5");
    }
}

/// The order and the filters a query asks are the ones it gets: ties in SQLite's order when the
/// score alone orders, an explicit rowid order among ties, a sort by score then id even without a
/// limit, and a filter on the score. A score bound to a query value of its own is an error, never
/// a score of 0.
#[turso_macros::test]
fn test_fts5_scoring_orders_and_filters_as_the_query_asks(tmp_db: TempDatabase) {
    let conn = tmp_db.connect_limbo();
    let sqlite = rusqlite::Connection::open_in_memory().unwrap();
    let cases: [OrderCase; 2] = [
        (
            "ties",
            "same",
            &[
                (31, "same"),
                (2, "same"),
                (7, "same"),
                (-5, "same"),
                (78, "same"),
                (4, "other"),
            ],
        ),
        (
            "unequal",
            "memo",
            &[
                (1, "memo x x x x"),
                (2, "memo memo"),
                (3, "other"),
                (4, "other"),
                (5, "other"),
                (6, "other"),
            ],
        ),
    ];
    for (table, word, rows) in cases {
        conn.execute(format!(
            "CREATE TABLE {table}(id INTEGER PRIMARY KEY, body TEXT)"
        ))
        .unwrap();
        conn.execute(format!(
            "CREATE INDEX {table}_fts ON {table} USING fts (body) WITH (scoring = 'fts5')"
        ))
        .unwrap();
        sqlite
            .execute_batch(&format!("CREATE VIRTUAL TABLE {table} USING fts5(body)"))
            .unwrap();
        for (id, body) in rows {
            conn.execute(format!("INSERT INTO {table} VALUES ({id}, '{body}')"))
                .unwrap();
            sqlite
                .execute(
                    &format!("INSERT INTO {table}(rowid, body) VALUES (?1, ?2)"),
                    rusqlite::params![id, body],
                )
                .unwrap();
        }
        let select = format!(
            "SELECT id, fts_score(body, '{word}') AS score FROM {table} WHERE fts_match(body, '{word}')"
        );
        let reference = format!("SELECT rowid, bm25({table}) FROM {table} WHERE {table} MATCH ?1");
        for (turso_order, sqlite_order) in [
            ("score DESC", format!("bm25({table})")),
            ("score DESC, id ASC", format!("bm25({table}), rowid ASC")),
            ("score DESC, id DESC", format!("bm25({table}), rowid DESC")),
        ] {
            for limit in ["", " LIMIT 1", " LIMIT 3"] {
                let got = turso_rows(
                    &tmp_db,
                    &conn,
                    &format!("{select} ORDER BY {turso_order}{limit}"),
                )
                .unwrap();
                let expected = sqlite_rows(
                    &sqlite,
                    &format!("{reference} ORDER BY {sqlite_order}{limit}"),
                    word,
                );
                assert_eq!(got, expected, "{table}: ORDER BY {turso_order}{limit}");
            }
        }

        // A filter on the score, between the lowest and the highest.
        let scores: Vec<f64> = sqlite_rows(&sqlite, &reference, word)
            .into_iter()
            .map(|(_, bits)| f64::from_bits(bits))
            .collect();
        let middle = (scores.iter().cloned().fold(f64::MAX, f64::min)
            + scores.iter().cloned().fold(f64::MIN, f64::max))
            / 2.0;
        let got = turso_rows(
            &tmp_db,
            &conn,
            &format!("{select} AND fts_score(body, '{word}') > {middle:?} ORDER BY id"),
        )
        .unwrap();
        let expected = sqlite_rows(
            &sqlite,
            &format!("{reference} AND -bm25({table}) > {middle:?} ORDER BY rowid"),
            word,
        );
        assert_eq!(got, expected, "{table}: score > {middle}");

        // Two anonymous placeholders are two query values: no index computes that score.
        let outcome = conn
            .prepare(format!(
                "SELECT id, fts_score(body, ?) AS score FROM {table} WHERE fts_match(body, ?)"
            ))
            .and_then(|mut statement| {
                statement.bind_at(1.try_into().unwrap(), turso_core::Value::build_text(word))?;
                statement.bind_at(2.try_into().unwrap(), turso_core::Value::build_text(word))?;
                statement.run_with_row_callback(|_| Ok(()))
            });
        assert!(outcome.is_err(), "{table}: a score of its own query value");
    }

    // Tantivy's own scoring sorts by score then id too, not by a score of 0.
    conn.execute("CREATE TABLE plain(id INTEGER PRIMARY KEY, body TEXT)")
        .unwrap();
    conn.execute("CREATE INDEX plain_fts ON plain USING fts (body)")
        .unwrap();
    conn.execute(
        "INSERT INTO plain VALUES (1, 'memo x x x x'), (2, 'memo memo'), (3, 'other'), (4, 'other')",
    )
    .unwrap();
    let select =
        "SELECT id, fts_score(body, 'memo') AS score FROM plain WHERE fts_match(body, 'memo')";
    let by_score = turso_rows(&tmp_db, &conn, &format!("{select} ORDER BY score DESC")).unwrap();
    let then_id = turso_rows(
        &tmp_db,
        &conn,
        &format!("{select} ORDER BY score DESC, id ASC"),
    )
    .unwrap();
    assert_eq!(by_score.iter().map(|r| r.0).collect::<Vec<_>>(), [2, 1]);
    assert_eq!(then_id, by_score);
}

/// Forms of FTS5's syntax this index does not rank as FTS5 are errors, never another answer, and
/// so are options it cannot honour. A column of weight 0 is indexed and counted as FTS5 counts
/// it: it matches, and adds nothing to the score.
#[turso_macros::test]
fn test_fts5_scoring_refuses_what_it_does_not_rank_as_fts5(tmp_db: TempDatabase) {
    let conn = tmp_db.connect_limbo();
    conn.execute("CREATE TABLE w(id INTEGER PRIMARY KEY, prose TEXT, run TEXT, n INTEGER)")
        .unwrap();
    conn.execute("CREATE INDEX w_fts ON w USING fts (prose, run) WITH (scoring = 'fts5')")
        .unwrap();
    conn.execute("INSERT INTO w VALUES (1, 'alpha beta', 'gamma', 0), (2, 'beta', 'alpha', 0)")
        .unwrap();
    for query in [
        "^alpha",
        "AND alpha",
        "alpha AND",
        "alpha NOT beta",
        "NEAR(alpha beta, 2)",
        "alpha OR beta",
        "(alpha OR beta) gamma",
        "gamma (alpha OR beta)",
        "{prose} : alpha",
        "prose : alpha",
        "alpha + beta",
        "alpha-beta",
        "alpha.beta",
        "((alpha OR beta))",
        "(alpha beta)",
        "()",
        "\"alpha",
        "* alpha",
        "",
    ] {
        let escaped = query.replace('\'', "''");
        assert!(
            limbo_exec_rows_fallible(
                &tmp_db,
                &conn,
                &format!("SELECT id FROM w WHERE fts_match(prose, run, '{escaped}')"),
            )
            .is_err(),
            "{query}"
        );
    }
    for with in [
        "scoring = 'fts5', extra_tokens = 3",
        "scoring = 'fts5', extra_tokens = 'prose'",
        "scoring = 'fts5', extra_tokens = 'missing'",
        "extra_tokens = 'n'",
        "weights = 'prose=0'",
    ] {
        assert!(
            conn.execute(format!(
                "CREATE INDEX w_bad ON w USING fts (prose, run, n) WITH ({with})"
            ))
            .is_err(),
            "{with}"
        );
    }

    conn.execute("CREATE TABLE docs(id INTEGER PRIMARY KEY, a TEXT, b TEXT, meta TEXT)")
        .unwrap();
    conn.execute(
        "CREATE INDEX docs_fts ON docs USING fts (a, b, meta) \
         WITH (scoring = 'fts5', weights = 'a=1,b=1,meta=0')",
    )
    .unwrap();
    conn.execute("INSERT INTO docs VALUES (1, 'hay', '', 'cat'), (2, 'cat', '', 'tag'), (3, 'pony', '', 'tag')")
        .unwrap();
    let sqlite = rusqlite::Connection::open_in_memory().unwrap();
    sqlite
        .execute_batch(
            "CREATE VIRTUAL TABLE docs USING fts5(a, b, meta); \
             INSERT INTO docs(rowid, a, b, meta) VALUES (1, 'hay', '', 'cat'), (2, 'cat', '', 'tag'), (3, 'pony', '', 'tag');",
        )
        .unwrap();
    let expected = sqlite_rows(
        &sqlite,
        "SELECT rowid, bm25(docs, 1, 1, 0) FROM docs WHERE docs MATCH ?1 ORDER BY rowid",
        "cat",
    );
    let got = turso_rows(
        &tmp_db,
        &conn,
        "SELECT id, fts_score(a, b, meta, 'cat') AS score FROM docs \
         WHERE fts_match(a, b, meta, 'cat') ORDER BY id",
    )
    .unwrap();
    assert_eq!(got, expected);
}

/// A Turso statement's rows with its parameters bound, as an application sends it: an id, then
/// a score as its bits, 0 when the statement returns no score.
fn bound_rows(
    conn: &std::sync::Arc<turso_core::Connection>,
    sql: &str,
    parameters: &[turso_core::Value],
) -> Vec<(i64, u64)> {
    try_bound_rows(conn, sql, parameters).unwrap()
}

fn try_bound_rows(
    conn: &std::sync::Arc<turso_core::Connection>,
    sql: &str,
    parameters: &[turso_core::Value],
) -> Result<Vec<(i64, u64)>, turso_core::LimboError> {
    let mut statement = conn.prepare(sql)?;
    for (at, value) in parameters.iter().enumerate() {
        statement.bind_at((at + 1).try_into().unwrap(), value.clone())?;
    }
    let mut rows = Vec::new();
    statement.run_with_row_callback(|row| {
            let values: Vec<&turso_core::Value> = row.get_values().collect();
            rows.push(match values.as_slice() {
                [turso_core::Value::Numeric(turso_core::Numeric::Integer(id))] => (*id, 0),
                [turso_core::Value::Numeric(turso_core::Numeric::Integer(id)), turso_core::Value::Numeric(turso_core::Numeric::Float(score))] => {
                    (*id, f64::from(*score).to_bits())
                }
                other => panic!("unexpected row {other:?}"),
            });
            Ok(())
        })?;
    Ok(rows)
}

/// The statements Brain asks (ADR 0337), bound as Brain binds them, its query once as `?1`,
/// against SQLite's FTS5 on the same rows: a search, which asks every match by score; a search
/// with filters, which checks each match's row with `EXISTS`; and whether a query matches
/// anything. The filter columns are indexed and analyzed, as in Brain's store. A join would then
/// read the filtered table first, where no FTS index computes the score: that form is an error,
/// never another answer. `w.id IN (SELECT …)` lists every filtered row before the first match,
/// 0.5 s at the median over 50,000 rows: the plan shows Brain's form reads one row a match.
#[turso_macros::test]
fn test_fts5_scoring_answers_the_statements_brain_asks(tmp_db: TempDatabase) {
    let conn = tmp_db.connect_limbo();
    conn.execute("CREATE TABLE words(id INTEGER PRIMARY KEY, prose TEXT, run TEXT, n INTEGER)")
        .unwrap();
    conn.execute(
        "CREATE INDEX words_fts ON words USING fts (prose, run, n) \
         WITH (weights = 'prose=1.0,run=2.0', scoring = 'fts5', extra_tokens = 'n')",
    )
    .unwrap();
    const ENTRIES: &str =
        "CREATE TABLE entries(id INTEGER PRIMARY KEY, project TEXT, kind TEXT, at INTEGER); \
         CREATE INDEX entries_project_at ON entries(project, at); \
         CREATE INDEX entries_kind_at ON entries(kind, at);";
    for sql in ENTRIES.split("; ") {
        conn.execute(sql.trim_end_matches(';')).unwrap();
    }
    let sqlite = rusqlite::Connection::open_in_memory().unwrap();
    sqlite
        .execute_batch(&format!(
            "CREATE VIRTUAL TABLE words USING fts5(prose, run, filters, \
             tokenize = 'unicode61 remove_diacritics 2'); {ENTRIES}"
        ))
        .unwrap();
    for (id, prose, run) in corpus().into_iter().take(300) {
        let project = ["atlas", "kestrel", "wren"][(id % 3) as usize];
        let kind = if id % 2 == 0 { "note" } else { "turn" };
        conn.execute(format!(
            "INSERT INTO words VALUES ({id}, '{prose}', '{run}', 7)"
        ))
        .unwrap();
        conn.execute(format!(
            "INSERT INTO entries VALUES ({id}, '{project}', '{kind}', {id})"
        ))
        .unwrap();
        sqlite
            .execute(
                "INSERT INTO words(rowid, prose, run, filters) VALUES (?1, ?2, ?3, 'k t p a u s c')",
                rusqlite::params![id, prose, run],
            )
            .unwrap();
        sqlite
            .execute(
                "INSERT INTO entries VALUES (?1, ?2, ?3, ?1)",
                rusqlite::params![id, project, kind],
            )
            .unwrap();
    }
    conn.execute("ANALYZE").unwrap();
    sqlite.execute_batch("ANALYZE").unwrap();
    let filtered = |filters: &str| {
        format!(
            "select w.id, fts_score(w.prose, w.run, ?1) as score from words as w \
             where fts_match(w.prose, w.run, ?1) \
             and exists (select 1 from entries as e where e.id = w.id and {filters})"
        )
    };
    // The index answers the match and the score; each match's row is read by its id.
    let plan: Vec<String> = limbo_exec_rows(
        &conn,
        &format!("EXPLAIN QUERY PLAN {}", filtered("e.project = ?2")),
    )
    .into_iter()
    .map(|row| match row.last() {
        Some(Value::Text(detail)) => detail.clone(),
        other => panic!("unexpected plan row {other:?}"),
    })
    .collect();
    assert!(
        plan.iter()
            .any(|detail| detail.starts_with("QUERY INDEX METHOD"))
            && plan
                .iter()
                .any(|detail| detail.starts_with("SEARCH e USING INTEGER PRIMARY KEY"))
            && !plan.iter().any(|detail| detail.contains("LIST SUBQUERY")),
        "{plan:?}"
    );
    let text = |value: &str| turso_core::Value::build_text(value.to_string());
    let integer = |value: i64| turso_core::Value::Numeric(turso_core::Numeric::Integer(value));
    for query in [
        "alpha",
        "\"beta\"* \"gam\"*",
        "(zeta OR eta) AND \"alpha beta\"",
        "nosuchword",
    ] {
        let restricted = format!("{{prose run}} : ({query})");
        for limit in [1_000_000, 3] {
            let expected = sqlite_rows(
                &sqlite,
                &format!(
                    "SELECT rowid, bm25(words, 1.0, 2.0, 0.0) FROM words WHERE words MATCH ?1 \
                     ORDER BY bm25(words, 1.0, 2.0, 0.0), rowid LIMIT {limit}"
                ),
                &restricted,
            );
            let got = bound_rows(
                &conn,
                "select id, fts_score(prose, run, ?1) as score from words \
                 where fts_match(prose, run, ?1) order by score desc limit ?2",
                &[text(query), integer(limit)],
            );
            assert_eq!(got, expected, "{query}, a search, limit {limit}");
        }

        for (filters, values) in [
            ("e.project = ?2", vec![text("atlas")]),
            (
                "e.project = ?2 and e.kind = ?3",
                vec![text("kestrel"), text("note")],
            ),
            (
                "e.kind in (?2, ?3) and e.at between ?4 and ?5",
                vec![text("note"), text("turn"), integer(20), integer(240)],
            ),
        ] {
            let mut parameters = vec![text(query)];
            parameters.extend(values);
            let mut reference = sqlite
                .prepare(&format!(
                    "SELECT w.rowid, bm25(words, 1.0, 2.0, 0.0) FROM words AS w \
                     JOIN entries AS e ON e.id = w.rowid WHERE words MATCH ?1 AND {filters}"
                ))
                .unwrap();
            let sqlite_parameters: Vec<rusqlite::types::Value> =
                std::iter::once(rusqlite::types::Value::Text(restricted.clone()))
                    .chain(parameters[1..].iter().map(|value| match value {
                        turso_core::Value::Text(text) => {
                            rusqlite::types::Value::Text(text.as_str().to_string())
                        }
                        turso_core::Value::Numeric(turso_core::Numeric::Integer(n)) => {
                            rusqlite::types::Value::Integer(*n)
                        }
                        other => panic!("unexpected parameter {other:?}"),
                    }))
                    .collect();
            let expected = by_id(
                reference
                    .query_map(rusqlite::params_from_iter(sqlite_parameters), |row| {
                        Ok((row.get::<_, i64>(0)?, (-row.get::<_, f64>(1)?).to_bits()))
                    })
                    .unwrap()
                    .map(Result::unwrap)
                    .collect(),
            );
            let got = by_id(bound_rows(&conn, &filtered(filters), &parameters));
            assert_eq!(got, expected, "{query}, a search with filters {filters}");

            // The join form Brain does not send: an error or SQLite's answer, never another.
            let joined = try_bound_rows(
                &conn,
                &format!(
                    "select w.id, fts_score(w.prose, w.run, ?1) as score from words as w \
                     join entries as e on e.id = w.id \
                     where fts_match(w.prose, w.run, ?1) and {filters}"
                ),
                &parameters,
            );
            assert!(
                joined
                    .as_ref()
                    .map_or(true, |rows| by_id(rows.clone()) == expected),
                "{query}, the join form with filters {filters}: {joined:?}"
            );
        }

        let any = !bound_rows(
            &conn,
            "select id from words where fts_match(prose, run, ?1) limit 1",
            &[text(query)],
        )
        .is_empty();
        let sqlite_any: bool = sqlite
            .query_row(
                "SELECT EXISTS (SELECT 1 FROM words WHERE words MATCH ?1)",
                [&restricted],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(any, sqlite_any, "{query}, any match");
    }
}

/// Brain's whole index (ADR 0337 rule 7): FTS5's `unicode61` tokens with `remove_diacritics` 2,
/// FTS5's scoring, a per-row `extra_tokens` column and mapped segment files. Every match and score
/// bit equals SQLite's FTS5 on the same rows, across accents, case, scripts, words that split into
/// phrases, and a 60-character word that Turso's `default` tokenizer would drop from the row's
/// length.
#[turso_macros::test]
fn test_fts5_scoring_with_unicode61_ranks_as_sqlite_fts5(tmp_db: TempDatabase) {
    let conn = tmp_db.connect_limbo();
    conn.execute(
        "CREATE TABLE words(id INTEGER PRIMARY KEY, prose TEXT, run TEXT, filter_words INTEGER)",
    )
    .unwrap();
    conn.execute(
        "CREATE INDEX words_fts ON words USING fts (prose, run, filter_words) \
         WITH (tokenizer = 'unicode61', remove_diacritics = 2, weights = 'prose=1.0,run=2.0', \
         scoring = 'fts5', extra_tokens = 'filter_words', segment_files = 'mapped')",
    )
    .unwrap();
    let sqlite = rusqlite::Connection::open_in_memory().unwrap();
    sqlite
        .execute_batch(
            "CREATE VIRTUAL TABLE words USING fts5(prose, run, filters, \
             tokenize = 'unicode61 remove_diacritics 2')",
        )
        .unwrap();
    let long = "q".repeat(60);
    let mut rows: Vec<(String, String)> = vec![
        ("Café crème".into(), "cafe".into()),
        ("CAFÉ noir et café".into(), String::new()),
        (format!("{long} needle"), "needle".into()),
        ("needle".into(), String::new()),
        ("naïve Ärger Straße".into(), "STRASSE".into()),
        ("İstanbul ıi".into(), String::new()),
        ("Ωμέγα αβγ".into(), "ωμεγα".into()),
        ("code::path/to/file.rs foo_bar".into(), "foo-bar".into()),
        ("élan vital élève".into(), "eleve".into()),
    ];
    for i in 0..40 {
        rows.push((format!("{} filler", WORDS[i % WORDS.len()]), String::new()));
    }
    let values = |range: std::ops::Range<usize>| {
        range
            .map(|i| {
                let (prose, run) = &rows[i];
                format!("({}, '{prose}', '{run}', {})", i + 1, (i + 1) % 5)
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    conn.execute(format!("INSERT INTO words VALUES {}", values(0..20)))
        .unwrap();
    conn.execute(format!(
        "INSERT INTO words VALUES {}",
        values(20..rows.len())
    ))
    .unwrap();
    for (i, (prose, run)) in rows.iter().enumerate() {
        sqlite
            .execute(
                "INSERT INTO words(rowid, prose, run, filters) VALUES (?1, ?2, ?3, ?4)",
                rusqlite::params![i as i64 + 1, prose, run, "f ".repeat((i + 1) % 5)],
            )
            .unwrap();
    }
    conn.execute("DELETE FROM words WHERE id = 2").unwrap();
    sqlite
        .execute("DELETE FROM words WHERE rowid = 2", [])
        .unwrap();

    let text = |value: &str| turso_core::Value::build_text(value.to_string());
    let integer = |value: i64| turso_core::Value::Numeric(turso_core::Numeric::Integer(value));
    let mut matched = 0;
    for query in [
        "cafe",
        "café",
        "CAFE",
        "\"cafe\"*",
        long.as_str(),
        "needle",
        "strasse",
        "straße",
        "arger",
        "ωμεγα",
        "istanbul",
        "\"code path\"",
        "foo_bar",
        "\"foo bar\"",
        "eleve*",
        "(istanbul OR naive) AND \"arger\"",
        "\"élan\"* \"vital\"",
        "filler alpha",
    ] {
        let expected = sqlite_rows(
            &sqlite,
            "SELECT rowid, bm25(words, 1.0, 2.0, 0.0) FROM words WHERE words MATCH ?1 \
             ORDER BY bm25(words, 1.0, 2.0, 0.0), rowid",
            &format!("{{prose run}} : ({query})"),
        );
        let got = bound_rows(
            &conn,
            "select id, fts_score(prose, run, ?1) as score from words \
             where fts_match(prose, run, ?1) order by score desc limit ?2",
            &[text(query), integer(1_000_000)],
        );
        assert_eq!(got, expected, "{query}");
        matched += usize::from(!got.is_empty());
    }
    assert!(matched >= 15, "only {matched} queries matched a row");
}

fn index_opts() -> turso_core::DatabaseOpts {
    turso_core::DatabaseOpts::new().with_index_method(true)
}

/// A store with an FTS index on `memories.a` and a table beside it.
fn memories(with: &str) -> (TempDatabase, std::sync::Arc<turso_core::Connection>) {
    let db = TempDatabase::builder().with_opts(index_opts()).build();
    let conn = db.connect_limbo();
    for sql in [
        "CREATE TABLE memories(id INTEGER PRIMARY KEY, a TEXT)".to_string(),
        format!("CREATE INDEX dx ON memories USING fts (a){with}"),
        "INSERT INTO memories VALUES (1, 'old memory'), (2, 'second memory')".to_string(),
        "CREATE TABLE settings(v TEXT)".to_string(),
        "INSERT INTO settings VALUES ('untouched')".to_string(),
    ] {
        conn.execute(sql).unwrap();
    }
    (db, conn)
}

fn ids(conn: &std::sync::Arc<turso_core::Connection>, sql: &str) -> Vec<i64> {
    limbo_exec_rows(conn, sql)
        .into_iter()
        .map(|row| match row.as_slice() {
            [Value::Integer(id)] => *id,
            other => panic!("unexpected row {other:?}"),
        })
        .collect()
}

/// A column the FTS index names is never renamed: a rename to a field the index keeps for itself
/// left a store no later process could open, and a rename of a column `weights` names left an
/// index that cannot attach. Both are refused before the schema changes, and so is an index on a
/// column named like a field the index keeps.
#[test]
fn test_fts_refuses_a_column_name_its_index_keeps() {
    for (with, name, reserved) in [
        ("", "doc_identity_hi", true),
        (" WITH (scoring = 'fts5')", "fts5_length", true),
        (" WITH (scoring = 'fts5')", "doc_identity_lo", true),
        (" WITH (scoring = 'fts5', weights = 'a=2.0')", "body", false),
        ("", "body", false),
    ] {
        let (db, conn) = memories(with);
        assert!(
            conn.execute(format!("ALTER TABLE memories RENAME COLUMN a TO {name}"))
                .is_err(),
            "rename to {name}{with}"
        );
        conn.execute(format!(
            "CREATE TABLE other(id INTEGER PRIMARY KEY, {name} TEXT)"
        ))
        .unwrap();
        if reserved {
            assert!(
                conn.execute(format!("CREATE INDEX ox ON other USING fts ({name}){with}"))
                    .is_err(),
                "index on {name}{with}"
            );
        }
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").unwrap();
        let path = db.path.clone();
        drop(conn);
        drop(db);

        let db = TempDatabase::new_with_existent_with_opts(&path, index_opts());
        let conn = db.connect_limbo();
        assert_eq!(
            limbo_exec_rows(&conn, "SELECT v FROM settings"),
            vec![vec![Value::Text("untouched".into())]]
        );
        assert_eq!(
            ids(
                &conn,
                "SELECT id FROM memories WHERE fts_match(a, 'memory') ORDER BY id"
            ),
            [1, 2]
        );
        conn.execute("INSERT INTO memories VALUES (3, 'new memory')")
            .unwrap();
        assert_eq!(
            ids(
                &conn,
                "SELECT id FROM memories WHERE fts_match(a, 'memory') ORDER BY id"
            ),
            [1, 2, 3]
        );
    }
}

/// An index its method cannot attach, as an older build's rename could leave one, keeps the
/// database open: every table reads, and what needs the index fails, a search's scores and the
/// writes to its table. Once the column is renamed back, the next open attaches the index.
#[test]
fn test_fts_index_it_cannot_attach_leaves_the_database_open() {
    let (db, conn) = memories(" WITH (scoring = 'fts5')");
    for sql in [
        "UPDATE sqlite_schema SET sql = replace(sql, 'a TEXT', 'fts5_length TEXT') WHERE name = 'memories'",
        "UPDATE sqlite_schema SET sql = replace(sql, '(a)', '(fts5_length)') WHERE name = 'dx'",
    ] {
        conn.start_nested();
        let statement = conn.prepare(sql);
        conn.end_nested();
        statement.unwrap().run_ignore_rows().unwrap();
    }
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").unwrap();
    let path = db.path.clone();
    drop(conn);
    drop(db);

    let db = TempDatabase::new_with_existent_with_opts(&path, index_opts());
    let conn = db.connect_limbo();
    assert_eq!(
        limbo_exec_rows(&conn, "SELECT v FROM settings"),
        vec![vec![Value::Text("untouched".into())]]
    );
    assert_eq!(ids(&conn, "SELECT id FROM memories ORDER BY id"), [1, 2]);
    // A search as Brain asks it needs the index's scores.
    assert!(limbo_exec_rows_fallible(
        &db,
        &conn,
        "SELECT id, fts_score(fts5_length, 'memory') AS score FROM memories \
         WHERE fts_match(fts5_length, 'memory') ORDER BY score DESC LIMIT 10"
    )
    .is_err());
    // Whether a query matches anything needs the index too: Turso's row-by-row match would
    // answer another query language, and found no row for a prefix two rows hold.
    for sql in [
        "SELECT id FROM memories WHERE fts_match(fts5_length, '\"mem\"*') LIMIT 1",
        "SELECT id FROM memories WHERE fts_match(fts5_length, 'memory')",
        "SELECT id FROM memories WHERE fts5_length MATCH 'memory'",
    ] {
        assert!(limbo_exec_rows_fallible(&db, &conn, sql).is_err(), "{sql}");
    }
    assert!(conn
        .execute("INSERT INTO memories VALUES (3, 'new memory')")
        .is_err());
    assert_eq!(ids(&conn, "SELECT id FROM memories ORDER BY id"), [1, 2]);

    conn.execute("ALTER TABLE memories RENAME COLUMN fts5_length TO a")
        .unwrap();
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").unwrap();
    drop(conn);
    drop(db);

    let db = TempDatabase::new_with_existent_with_opts(&path, index_opts());
    let conn = db.connect_limbo();
    conn.execute("INSERT INTO memories VALUES (3, 'new memory')")
        .unwrap();
    assert_eq!(
        ids(
            &conn,
            "SELECT id FROM memories WHERE fts_match(a, 'memory') ORDER BY id"
        ),
        [1, 2, 3]
    );
}
