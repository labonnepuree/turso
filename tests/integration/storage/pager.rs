use turso_core::io::MemoryIO;
use turso_core::io::IO;
use turso_core::security::roles::SessionRole;
use turso_core::storage::sqlite3_ondisk::PageSize;
use turso_core::sync::Arc;
use turso_sqlite::SqliteDialect;

#[test]
#[should_panic(expected = "rollback must discard pages while holding the WAL write lock")]
fn rollback_without_the_write_lock_panics() {
    let (_db, conn) = open_memory_database("rollback-without-write-lock.db");
    conn.execute("CREATE TABLE t(x)").unwrap();

    conn.get_pager().rollback(false, &conn, true);
}

#[test]
fn rollback_keeps_pages_the_transaction_did_not_change() {
    let (db, conn) = open_memory_database("rollback-keeps-unchanged-pages.db");
    conn.execute("CREATE TABLE changed(x)").unwrap();
    conn.execute("CREATE TABLE unchanged(x)").unwrap();
    conn.execute("INSERT INTO changed VALUES (1)").unwrap();
    conn.execute("INSERT INTO unchanged VALUES (1)").unwrap();
    let changed_root = root_page(&conn, "changed");
    let unchanged_root = root_page(&conn, "unchanged");
    assert_eq!(query_i64(&conn, "SELECT count(*) FROM unchanged"), 1);
    let pager = conn.get_pager();
    let cached_unchanged_root = pager.cache_get(unchanged_root).unwrap().unwrap();

    conn.execute("BEGIN").unwrap();
    conn.execute("INSERT INTO changed VALUES (2)").unwrap();
    conn.execute("ROLLBACK").unwrap();

    assert!(!pager.cache_contains(changed_root));
    let unchanged_root_after_rollback = pager.cache_get(unchanged_root).unwrap().unwrap();
    assert!(Arc::ptr_eq(
        &cached_unchanged_root,
        &unchanged_root_after_rollback
    ));
    assert_eq!(query_i64(&conn, "SELECT count(*) FROM changed"), 1);
    assert_eq!(query_i64(&conn, "SELECT count(*) FROM unchanged"), 1);
    drop(db);
}

#[test]
fn rollback_drops_pages_spilled_to_the_wal() {
    let (db, conn) = open_memory_database("rollback-drops-spilled-pages.db");
    conn.execute("PRAGMA cache_size = 200").unwrap();
    conn.execute("CREATE TABLE t(x)").unwrap();
    conn.execute("INSERT INTO t SELECT randomblob(1000) FROM generate_series(1, 500)")
        .unwrap();
    assert_eq!(query_i64(&conn, "SELECT count(*) FROM t"), 500);
    let pager = conn.get_pager();
    let wal = pager.wal().unwrap();
    let committed_max_frame = wal.get_max_frame();

    conn.execute("BEGIN").unwrap();
    conn.execute("UPDATE t SET x = randomblob(1000)").unwrap();
    conn.execute("INSERT INTO t SELECT randomblob(1000) FROM generate_series(1, 1000)")
        .unwrap();
    assert!(
        wal.get_max_frame() > committed_max_frame,
        "the transaction must spill pages to the WAL"
    );
    assert_eq!(query_i64(&conn, "SELECT count(*) FROM t"), 1500);
    let page_count = query_i64(&conn, "PRAGMA page_count") as usize;
    conn.execute("ROLLBACK").unwrap();

    assert_eq!(wal.get_max_frame(), committed_max_frame);
    for page_idx in 1..=page_count {
        let Some(page) = pager.cache_get(page_idx).unwrap() else {
            continue;
        };
        assert!(!page.is_dirty());
        assert!(!page.has_wal_tag() || page.wal_tag_pair().0 <= committed_max_frame);
    }
    assert_eq!(query_i64(&conn, "SELECT count(*) FROM t"), 500);
    let mut integrity_check = conn.prepare("PRAGMA integrity_check").unwrap();
    assert_eq!(
        integrity_check.run_collect_rows().unwrap(),
        vec![vec![turso_core::Value::build_text("ok")]]
    );
    drop(db);
}

#[test]
fn rollback_drops_pinned_pages_that_are_not_loaded() {
    let (db, conn) = open_memory_database("rollback-drops-pinned-unloaded-pages.db");
    conn.execute("CREATE TABLE changed(x)").unwrap();
    conn.execute("CREATE TABLE unloaded(x)").unwrap();
    conn.execute("INSERT INTO unloaded VALUES (1)").unwrap();
    let unloaded_root = root_page(&conn, "unloaded");
    assert_eq!(query_i64(&conn, "SELECT count(*) FROM unloaded"), 1);
    let pager = conn.get_pager();

    conn.execute("BEGIN").unwrap();
    conn.execute("INSERT INTO changed VALUES (1)").unwrap();
    let page = pager.cache_get(unloaded_root).unwrap().unwrap();
    page.pin();
    page.clear_loaded();
    conn.execute("ROLLBACK").unwrap();

    assert!(!pager.cache_contains(unloaded_root));
    assert_eq!(query_i64(&conn, "SELECT count(*) FROM unloaded"), 1);
    drop(db);
}

#[test]
fn record_pool_frees_buffers_of_rows_larger_than_a_page() {
    let (_db, conn) = open_memory_database("record-pool-large-rows.db");
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, body TEXT NOT NULL, tag TEXT)")
        .unwrap();
    conn.execute("INSERT INTO t VALUES (1, CAST(zeroblob(6 * 1024 * 1024) AS TEXT), 'big')")
        .unwrap();
    conn.execute("INSERT INTO t VALUES (2, CAST(zeroblob(5000) AS TEXT), 'small')")
        .unwrap();
    conn.execute("SELECT body FROM t WHERE id = 1").unwrap();
    conn.execute("UPDATE t SET tag = 'updated' WHERE id = 1")
        .unwrap();
    conn.execute("UPDATE t SET tag = 'updated' WHERE id = 2")
        .unwrap();

    let capacities = conn.get_pager().record_pool_capacities();
    assert!(!capacities.is_empty());
    for capacity in capacities {
        assert!(capacity <= PageSize::MAX as usize);
    }
}

fn open_memory_database(path: &str) -> (Arc<turso_core::Database>, Arc<turso_core::Connection>) {
    let io: Arc<dyn IO> = Arc::new(MemoryIO::new());
    let db = turso_core::Database::open_file(io, path, Arc::new(SqliteDialect)).unwrap();
    let conn = db
        .connect(turso_core::ConnectOpts::new(SessionRole::Superuser))
        .unwrap();
    (db, conn)
}

fn root_page(conn: &Arc<turso_core::Connection>, table: &str) -> usize {
    query_i64(
        conn,
        &format!("SELECT rootpage FROM sqlite_schema WHERE name = '{table}'"),
    ) as usize
}

fn query_i64(conn: &Arc<turso_core::Connection>, sql: &str) -> i64 {
    let mut stmt = conn.prepare(sql).unwrap();
    let rows = stmt.run_collect_rows().unwrap();
    match rows.as_slice() {
        [row] => match row.as_slice() {
            [turso_core::Value::Numeric(turso_core::Numeric::Integer(value))] => *value,
            other => panic!("expected one integer, got {other:?}"),
        },
        other => panic!("expected one row, got {other:?}"),
    }
}

/// A reader's page cache keeps the pages no commit wrote since its last snapshot, and never
/// serves a page one did: a writer changes one table between the reader's statements and
/// inside its transaction, with passive checkpoints between, over several snapshots. A WAL
/// restart starts a new generation of frames, after which the reader drops everything.
#[test]
fn test_read_snapshot_drops_only_the_pages_commits_wrote() {
    let (db, writer) = open_memory_database("read-snapshot-page-cache.db");
    let reader = db
        .connect(turso_core::ConnectOpts::new(SessionRole::Superuser))
        .unwrap();
    let checkpointer = db
        .connect(turso_core::ConnectOpts::new(SessionRole::Superuser))
        .unwrap();
    writer
        .execute("create table kept(id integer primary key, v text)")
        .unwrap();
    writer
        .execute("create table moved(id integer primary key, v integer)")
        .unwrap();
    writer.execute("begin").unwrap();
    for id in 0..400 {
        writer
            .execute(format!(
                "insert into kept values ({id}, '{}')",
                "k".repeat(200)
            ))
            .unwrap();
        writer
            .execute(format!("insert into moved values ({id}, 0)"))
            .unwrap();
    }
    writer.execute("commit").unwrap();
    let rows = |conn: &Arc<turso_core::Connection>, sql: &str| {
        let mut stmt = conn.prepare(sql).unwrap();
        let mut out: Vec<(i64, i64)> = Vec::new();
        stmt.run_with_row_callback(|row| {
            out.push((row.get(0).unwrap(), row.get(1).unwrap()));
            Ok(())
        })
        .unwrap();
        out
    };
    let kept = "select count(*), sum(length(v)) from kept";
    let moved = "select id, v from moved order by id";
    let page_count = query_i64(&writer, "PRAGMA page_count") as usize;
    let cached = |conn: &Arc<turso_core::Connection>| -> std::collections::HashSet<usize> {
        let pager = conn.get_pager();
        (1..=page_count)
            .filter(|&id| pager.cache_contains(id))
            .collect()
    };
    // The pages of `kept`: those reading it alone caches, but the schema's page 1.
    assert_eq!(rows(&reader, kept), vec![(400, 80_000)]);
    let kept_pages: std::collections::HashSet<usize> = cached(&reader)
        .into_iter()
        .filter(|&page| page != 1)
        .collect();
    assert!(kept_pages.len() > 10, "{kept_pages:?}");
    let mut expected = vec![0i64; 400];
    for round in 1..=12i64 {
        writer
            .execute(format!(
                "update moved set v = {round} where id % 5 = {}",
                round % 5
            ))
            .unwrap();
        for (id, value) in expected.iter_mut().enumerate() {
            if id as i64 % 5 == round % 5 {
                *value = round;
            }
        }
        if round % 3 == 0 {
            checkpointer
                .execute("pragma wal_checkpoint(passive)")
                .unwrap();
        }
        let seen = rows(&reader, moved);
        assert_eq!(
            seen.iter().map(|(_, v)| *v).collect::<Vec<_>>(),
            expected,
            "round {round}"
        );
        assert!(
            kept_pages.is_subset(&cached(&reader)),
            "round {round}: the pages of `kept` were dropped"
        );
        // Inside a transaction the reader keeps its snapshot while the writer commits.
        reader.execute("begin").unwrap();
        assert_eq!(rows(&reader, moved).len(), 400);
        writer
            .execute(format!("update moved set v = -{round} where id = 7"))
            .unwrap();
        assert_eq!(rows(&reader, moved)[7].1, expected[7], "round {round}");
        reader.execute("commit").unwrap();
        expected[7] = -round;
        assert_eq!(rows(&reader, moved)[7].1, -round, "round {round}");
    }
    assert_eq!(rows(&reader, kept), vec![(400, 80_000)]);
    // A restart: the frames start over, and the reader can no longer tell which pages
    // changed.
    checkpointer
        .execute("pragma wal_checkpoint(truncate)")
        .unwrap();
    writer
        .execute("update moved set v = 100 where id = 3")
        .unwrap();
    expected[3] = 100;
    let seen = rows(&reader, moved);
    assert_eq!(seen.iter().map(|(_, v)| *v).collect::<Vec<_>>(), expected);
    assert!(cached(&reader).is_disjoint(&kept_pages));
    assert_eq!(rows(&reader, kept), vec![(400, 80_000)]);
}
