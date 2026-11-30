use crate::common::{limbo_exec_rows, TempDatabase};
use rusqlite::types::Value;

/// An index seek through keys whose last column overflows its page. The leading columns, stored
/// in the cell, decide most comparisons without reading the overflow pages; a tie on them still
/// compares the whole key.
#[turso_macros::test]
fn test_index_seek_with_overflowing_last_column(tmp_db: TempDatabase) {
    let conn = tmp_db.connect_limbo();
    conn.execute("CREATE TABLE t(a TEXT, b INTEGER, c BLOB)")
        .unwrap();
    conn.execute("CREATE INDEX t_abc ON t(a, b, c)").unwrap();
    for i in 0..120i64 {
        conn.execute(&format!(
            "INSERT INTO t VALUES ('k{:02}', {i}, zeroblob({}))",
            i % 12,
            20_000 + i
        ))
        .unwrap();
    }
    for i in 0..120i64 {
        let rows = limbo_exec_rows(
            &conn,
            &format!(
                "SELECT b, length(c) FROM t WHERE a = 'k{:02}' AND b = {i}",
                i % 12
            ),
        );
        assert_eq!(
            rows,
            vec![vec![Value::Integer(i), Value::Integer(20_000 + i)]],
            "row {i}"
        );
    }
    let rows = limbo_exec_rows(
        &conn,
        "SELECT b FROM t WHERE a = 'k05' AND b > 40 ORDER BY b",
    );
    let expected: Vec<Vec<Value>> = (41..120)
        .filter(|i| i % 12 == 5)
        .map(|i| vec![Value::Integer(i)])
        .collect();
    assert_eq!(rows, expected);
    let rows = limbo_exec_rows(
        &conn,
        "SELECT b FROM t WHERE a < 'k02' ORDER BY a DESC, b DESC LIMIT 3",
    );
    assert_eq!(
        rows,
        vec![
            vec![Value::Integer(109)],
            vec![Value::Integer(97)],
            vec![Value::Integer(85)]
        ]
    );
    let rows = limbo_exec_rows(
        &conn,
        "SELECT b FROM t WHERE a = 'k03' AND b = 15 AND c = zeroblob(20015)",
    );
    assert_eq!(rows, vec![vec![Value::Integer(15)]]);
    let rows = limbo_exec_rows(
        &conn,
        "SELECT b FROM t WHERE a = 'k03' AND b = 15 AND c = zeroblob(20014)",
    );
    assert!(rows.is_empty());
}
