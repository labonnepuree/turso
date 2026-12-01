use super::{fts_attachment_test_stats, limbo_exec_rows, TempDatabase};
use rusqlite::types::Value;
use std::sync::Arc;
use turso_core::Connection;

fn scores(conn: &Arc<Connection>, query: &str, order: &str) -> Vec<(i64, u32)> {
    let sql = format!(
        "SELECT id, fts_score(a,b,'{query}') AS score FROM docs \
         WHERE fts_match(a,b,'{query}') {order}"
    );
    limbo_exec_rows(conn, &sql)
        .into_iter()
        .map(|row| match row.as_slice() {
            [Value::Integer(id), Value::Real(score)] => (*id, (*score as f32).to_bits()),
            _ => panic!("unexpected row {row:?}"),
        })
        .collect()
}

fn compare(conn: &Arc<Connection>, two: &str, three: &str, order: &str) -> Vec<(i64, u32)> {
    let seeking = scores(conn, two, order);
    let native = scores(conn, three, order);
    assert_eq!(seeking.len(), native.len(), "{two}");
    for (got, reference) in seeking.iter().zip(native.iter()) {
        assert_eq!(
            got,
            reference,
            "query={two}, seeking={:?}, native={:?}",
            (got.0, f32::from_bits(got.1)),
            (reference.0, f32::from_bits(reference.1))
        );
    }
    native
}

fn setup(tmp_db: &TempDatabase) -> Arc<Connection> {
    let conn = tmp_db.connect_limbo();
    for sql in [
        "PRAGMA fts_merge_threshold = 0",
        "CREATE TABLE docs(id INTEGER PRIMARY KEY, a TEXT, b TEXT)",
        "CREATE INDEX docs_fts ON docs USING fts(a,b)",
    ] {
        conn.execute(sql).unwrap();
    }
    conn
}

#[turso_macros::test]
fn review_fts_nested_wildcard(tmp_db: TempDatabase) {
    let conn = setup(&tmp_db);
    conn.execute("INSERT INTO docs VALUES (1,'hit','')")
        .unwrap();
    let rows = compare(
        &conn,
        "+((* a:missing) (* b:missing)) +a:hit",
        "+((* a:missing) (* b:missing) a:nosuchword) +a:hit",
        "ORDER BY id",
    );
    assert_eq!(rows.len(), 1);
}

#[turso_macros::test]
fn review_fts_filtered_clause_cost(tmp_db: TempDatabase) {
    let conn = setup(&tmp_db);
    conn.execute(
        "INSERT INTO docs SELECT value,
        'core' || CASE WHEN value%13=1 THEN ' mid' ELSE '' END
               || CASE WHEN value%17=1 THEN ' sm' ELSE '' END,
        CASE WHEN value=1 THEN 'other' ELSE 'zzz' END FROM generate_series(1,5100)",
    )
    .unwrap();
    conn.execute("OPTIMIZE INDEX docs_fts").unwrap();
    assert_eq!(
        fts_attachment_test_stats(&tmp_db, &conn, "docs", "docs_fts").segment_count,
        Some(1)
    );
    for power in 5..=15 {
        for multiplier in [1.0, 1.3, 1.7, 2.3] {
            let boost = 10.0_f64.powi(power) * multiplier;
            let filtered = format!("(+a:core^{boost} -b:[zzz TO zzz]) b:other");
            let two = format!("+({filtered}) +a:mid +a:sm");
            let three = format!("+({filtered} a:nosuchword) +a:mid +a:sm");
            let rows = compare(&conn, &two, &three, "ORDER BY id");
            assert_eq!(rows.len(), 1);
        }
    }
}

#[turso_macros::test]
fn review_fts_segments_and_deletes(tmp_db: TempDatabase) {
    let conn = setup(&tmp_db);
    let mut lo = 1;
    for len in [8350, 24, 36, 22, 32, 28, 40, 25, 31, 37, 43, 51, 59] {
        let hi = lo + len - 1;
        conn.execute(format!(
            "INSERT INTO docs SELECT value,
            CASE WHEN value%11=0 THEN '' ELSE
                'common text ' || CASE WHEN value%3=0 THEN 'alpha ' ELSE '' END
                || CASE WHEN value%5=0 THEN 'beta ' ELSE '' END
                || CASE WHEN value%7=0 THEN 'gamma ' ELSE '' END
                || CASE WHEN value BETWEEN 1 AND 4095 THEN 'before ' ELSE '' END
                || CASE WHEN value BETWEEN 1 AND 4096 THEN 'exact ' ELSE '' END
                || CASE WHEN value BETWEEN 1 AND 4097 THEN 'after ' ELSE '' END
                || CASE WHEN value IN (1,4096,4097,8200) THEN 'edge' ELSE '' END END,
            CASE WHEN value%2=0 THEN '' ELSE
                'common ' || CASE WHEN value%5=1 THEN 'alpha ' ELSE '' END
                || CASE WHEN value%13=2 THEN 'gamma ' ELSE '' END END
            FROM generate_series({lo},{hi})"
        ))
        .unwrap();
        if lo == 1 {
            conn.execute("OPTIMIZE INDEX docs_fts").unwrap();
            assert_eq!(
                fts_attachment_test_stats(&tmp_db, &conn, "docs", "docs_fts").segment_count,
                Some(1)
            );
        }
        lo = hi + 1;
    }
    conn.execute("DELETE FROM docs WHERE id%97=1").unwrap();
    let segments = fts_attachment_test_stats(&tmp_db, &conn, "docs", "docs_fts")
        .segment_count
        .unwrap();
    assert!(segments >= 10, "{segments}");
    for terms in [
        vec!["alpha", "beta", "gamma"],
        vec!["common", "beta", "gamma"],
        vec!["before", "exact", "after"],
        vec!["exact", "after", "edge"],
        vec!["text", "common", "after", "before"],
        vec!["gamma", "beta", "alpha"],
    ] {
        let build = |suffix: &str| {
            terms
                .iter()
                .map(|t| format!("+(a:{t} b:{t}{suffix})"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        for order in [
            "ORDER BY id",
            "ORDER BY score DESC, id LIMIT 100",
            "ORDER BY score DESC LIMIT 17",
        ] {
            let rows = compare(&conn, &build(""), &build(" a:nosuchword"), order);
            assert!(!rows.is_empty(), "{terms:?}");
            assert!(rows.iter().all(|(id, _)| id % 97 != 1));
        }
    }
}

#[turso_macros::test]
fn review_fts_top_one_nested_wildcard(tmp_db: TempDatabase) {
    let conn = setup(&tmp_db);
    conn.execute("INSERT INTO docs VALUES (1,'hit hit hit','')")
        .unwrap();
    conn.execute("INSERT INTO docs VALUES (2,'hit filler filler filler filler filler filler filler filler filler','missing')").unwrap();
    for boost in [1, 2, 4, 6, 8, 10, 12, 16, 24, 32] {
        let q = format!("+((* a:missing) (* b:missing)) +a:hit^{boost}");
        let three = format!("+((* a:missing) (* b:missing) a:nosuchword) +a:hit^{boost}");
        let seeking = scores(&conn, &q, "ORDER BY score DESC LIMIT 1");
        let native = scores(&conn, &three, "ORDER BY score DESC LIMIT 1");
        assert_eq!(
            seeking[0].0, native[0].0,
            "{q}: seeking={:?}, native={:?}",
            seeking[0], native[0]
        );
    }
}

#[turso_macros::test]
fn review_fts_identical_query(tmp_db: TempDatabase) {
    let conn = setup(&tmp_db);
    conn.execute("INSERT INTO docs VALUES (1,'hit hit hit','')")
        .unwrap();
    let one = "+((* a:missing) (* b:missing)) +a:hit";
    let first = scores(&conn, one, "ORDER BY id");
    println!("single row {one}, id and score bits = {first:?}");
    conn.execute("INSERT INTO docs VALUES (2,'hit filler filler filler filler filler filler filler filler filler','missing')").unwrap();
    let two = "+((* a:missing) (* b:missing)) +a:hit^4";
    let all = scores(&conn, two, "ORDER BY id");
    let top = scores(&conn, two, "ORDER BY score DESC LIMIT 1");
    println!("two rows {two}, id and score bits = {all:?}, top-1 = {top:?}");
    assert_eq!(top[0].0, 2, "{two}: {top:?}");
}

#[turso_macros::test]
fn review_fts_identical_cost_query(tmp_db: TempDatabase) {
    let conn = setup(&tmp_db);
    conn.execute(
        "INSERT INTO docs SELECT value,
        'all' || CASE WHEN value<4095 THEN ' before' ELSE '' END
              || CASE WHEN value<4096 THEN ' exact' ELSE '' END
              || CASE WHEN value<4097 THEN ' cross' ELSE '' END
              || CASE WHEN value IN (0,4096) THEN ' sparse' ELSE '' END
              || CASE WHEN value IN (197,4293) THEN ' offset' ELSE '' END
              || CASE WHEN value IN (0,5000) THEN ' two only' ELSE '' END
              || CASE WHEN value%13=0 THEN ' mid' ELSE '' END
              || CASE WHEN value%17=0 THEN ' sm' ELSE '' END,
        CASE WHEN value=0 THEN 'before exact cross sparse other' ELSE 'blocked' END
              || CASE WHEN value=198 THEN ' offset' ELSE '' END
              || CASE WHEN value IN (117,7000) THEN ' two' ELSE '' END
        FROM generate_series(0,9999)",
    )
    .unwrap();
    conn.execute("OPTIMIZE INDEX docs_fts").unwrap();
    conn.execute("DELETE FROM docs WHERE id=4096").unwrap();
    assert_eq!(
        fts_attachment_test_stats(&tmp_db, &conn, "docs", "docs_fts").segment_count,
        Some(1)
    );
    let query = "+((+a:all^1.9 -b:[blocked TO blocked]) b:other) +a:mid +a:sm";
    let rows = scores(&conn, query, "ORDER BY id");
    println!("{query}, id and raw f32 score bits = {rows:?}");
    assert_eq!(rows.len(), 1);
    let unchanged = "+((+a:all^1.9 -b:[blocked TO blocked]) b:other a:nosuchword) +a:mid +a:sm";
    assert_eq!(rows, scores(&conn, unchanged, "ORDER BY id"));
}
