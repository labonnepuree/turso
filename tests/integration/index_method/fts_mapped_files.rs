use super::fts_attachment_test_stats;
use crate::common::{limbo_exec_rows, TempDatabase};
use rusqlite::types::Value;
use std::path::{Path, PathBuf};

fn opts() -> turso_core::DatabaseOpts {
    turso_core::DatabaseOpts::new().with_index_method(true)
}

/// The index's folder beside the database file.
fn folder(path: &Path) -> PathBuf {
    let canonical = std::fs::canonicalize(path).unwrap();
    PathBuf::from(format!("{}-fts", canonical.display())).join("docs_fts")
}

fn names(folder: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(folder)
        .map(|entries| {
            entries
                .flatten()
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

fn markers(folder: &Path) -> Vec<String> {
    names(folder)
        .into_iter()
        .filter(|name| name.ends_with(".ready"))
        .collect()
}

/// Every segment with a marker keeps its identities beside its files.
fn assert_identities_kept(folder: &Path) {
    let names = names(folder);
    for marker in markers(folder) {
        let identities = marker.replace(".ready", ".ids");
        assert!(names.contains(&identities), "{names:?}");
    }
}

fn ids(conn: &std::sync::Arc<turso_core::Connection>, word: &str) -> Vec<i64> {
    limbo_exec_rows(
        conn,
        &format!("SELECT id FROM docs WHERE fts_match(body, '{word}') ORDER BY id"),
    )
    .into_iter()
    .map(|row| match row.as_slice() {
        [Value::Integer(id)] => *id,
        other => panic!("unexpected row {other:?}"),
    })
    .collect()
}

/// An index with three segments, its files not yet written.
fn three_segments() -> PathBuf {
    let db = TempDatabase::builder().with_opts(opts()).build();
    let conn = db.connect_limbo();
    conn.execute("CREATE TABLE docs(id INTEGER PRIMARY KEY, body TEXT)")
        .unwrap();
    conn.execute("CREATE INDEX docs_fts ON docs USING fts (body) WITH (segment_files = 'mapped')")
        .unwrap();
    for batch in 0..3i64 {
        let values: Vec<String> = (0..40i64)
            .map(|i| {
                let id = batch * 40 + i;
                let word = if id % 3 == 0 { "hello" } else { "world" };
                format!("({id}, '{word} turso row{id}')")
            })
            .collect();
        conn.execute(format!("INSERT INTO docs VALUES {}", values.join(", ")))
            .unwrap();
    }
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").unwrap();
    let path = db.path.clone();
    drop(conn);
    drop(db);
    path
}

fn expected_hello() -> Vec<i64> {
    (0..120).filter(|id| id % 3 == 0).collect()
}

/// A segment's files are written once, from its chunks, and mapped after
/// that: a search on a reopened database reads no chunk. A merge writes the
/// merged segment's files and, once it commits, deletes the files of the
/// segments it replaced, leaving a tombstone for each; `DROP INDEX` deletes
/// the folder.
#[test]
fn test_fts_mapped_segment_files_are_written_mapped_and_removed() {
    let path = three_segments();
    let folder = folder(&path);

    // The first search after a reopen reads the chunks and writes the files.
    let db = TempDatabase::new_with_existent_with_opts(&path, opts());
    let conn = db.connect_limbo();
    assert_eq!(ids(&conn, "hello"), expected_hello());
    assert_eq!(markers(&folder).len(), 3, "{:?}", names(&folder));
    assert_identities_kept(&folder);
    drop(conn);
    drop(db);

    // The next maps them: no segment is loaded from its chunks, and none
    // holds heap bytes, its identities mapped too.
    let db = TempDatabase::new_with_existent_with_opts(&path, opts());
    let conn = db.connect_limbo();
    assert_eq!(ids(&conn, "hello"), expected_hello());
    let stats = fts_attachment_test_stats(&db, &conn, "docs", "docs_fts");
    assert_eq!(stats.full_snapshot_loads, Some(0));
    assert_eq!(stats.segment_count, Some(3));
    assert_eq!(stats.cached_bytes, Some(0));

    // A merge leaves the merged segment's files and the replaced ones' tombstones.
    conn.execute("OPTIMIZE INDEX docs_fts").unwrap();
    let left = markers(&folder);
    assert_eq!(left.len(), 1, "{:?}", names(&folder));
    let merged = left[0].trim_end_matches(".ready").to_string();
    let (tombstones, files): (Vec<String>, Vec<String>) = names(&folder)
        .into_iter()
        .partition(|name| name.ends_with(".gone"));
    assert_eq!(tombstones.len(), 3, "{:?}", names(&folder));
    assert!(
        files.iter().all(|name| name.starts_with(&merged)),
        "{:?}",
        names(&folder)
    );
    assert_eq!(ids(&conn, "hello"), expected_hello());
    drop(conn);
    drop(db);

    let db = TempDatabase::new_with_existent_with_opts(&path, opts());
    let conn = db.connect_limbo();
    assert_eq!(ids(&conn, "world").len(), 80);
    let stats = fts_attachment_test_stats(&db, &conn, "docs", "docs_fts");
    assert_eq!(stats.full_snapshot_loads, Some(0));
    conn.execute("DROP INDEX docs_fts").unwrap();
    assert!(!folder.exists());
}

/// A segment mapped before segments kept their identities gets them at its
/// first load, which decodes them once; every later load maps them, and the
/// tombstones they apply hide the same rows.
#[test]
fn test_fts_mapped_segments_keep_their_identities() {
    let path = three_segments();
    let folder = folder(&path);
    let db = TempDatabase::new_with_existent_with_opts(&path, opts());
    let conn = db.connect_limbo();
    conn.execute("DELETE FROM docs WHERE id % 9 = 0").unwrap();
    let expected: Vec<i64> = expected_hello()
        .into_iter()
        .filter(|id| id % 9 != 0)
        .collect();
    assert_eq!(ids(&conn, "hello"), expected);
    drop(conn);
    drop(db);
    // As a build before this one left the folder.
    for name in names(&folder) {
        if name.ends_with(".ids") {
            std::fs::remove_file(folder.join(name)).unwrap();
        }
    }
    for _ in 0..2 {
        let db = TempDatabase::new_with_existent_with_opts(&path, opts());
        let conn = db.connect_limbo();
        assert_eq!(ids(&conn, "hello"), expected);
        assert_identities_kept(&folder);
        let stats = fts_attachment_test_stats(&db, &conn, "docs", "docs_fts");
        assert_eq!(stats.full_snapshot_loads, Some(0));
        assert_eq!(stats.cached_bytes, Some(0));
    }
}

/// A crash leaves the registry's segments, old or new, and at worst files
/// that no complete segment owns. Opening deletes those and writes again
/// from the chunks any segment whose copy is incomplete; the results stay
/// the database's.
#[test]
fn test_fts_mapped_segment_files_recover_from_a_crash() {
    let path = three_segments();
    let folder = folder(&path);
    let db = TempDatabase::new_with_existent_with_opts(&path, opts());
    let conn = db.connect_limbo();
    assert_eq!(ids(&conn, "hello"), expected_hello());
    drop(conn);
    drop(db);
    let written = markers(&folder);
    assert_eq!(written.len(), 3);
    let segment = |i: usize| written[i].trim_end_matches(".ready").to_string();

    // What a crash can leave:
    // - a file half written under its temporary name;
    std::fs::write(
        folder.join(format!("{}.idx.tmp-999-1", segment(0))),
        b"half",
    )
    .unwrap();
    // - a merged segment that never committed, files and marker;
    let orphan = "0123456789abcdef0123456789abcdef";
    std::fs::write(folder.join(format!("{orphan}.idx")), b"never committed").unwrap();
    std::fs::write(folder.join(format!("{orphan}.ready")), b"marker").unwrap();
    // - a committed segment whose files a merge deleted before its commit failed;
    for name in names(&folder) {
        if name.starts_with(&segment(1)) {
            std::fs::remove_file(folder.join(name)).unwrap();
        }
    }
    // - a segment written without its marker;
    std::fs::remove_file(folder.join(&written[2])).unwrap();
    // - and a file cut short.
    let cut = names(&folder)
        .into_iter()
        .find(|name| name.starts_with(&segment(0)) && name.ends_with(".idx"))
        .unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(folder.join(&cut))
        .unwrap()
        .set_len(1)
        .unwrap();

    let db = TempDatabase::new_with_existent_with_opts(&path, opts());
    let conn = db.connect_limbo();
    assert_eq!(ids(&conn, "hello"), expected_hello());
    assert_eq!(ids(&conn, "world").len(), 80);
    let after = names(&folder);
    assert!(
        after.iter().all(|name| !name.contains(".tmp-")),
        "{after:?}"
    );
    assert!(
        after.iter().all(|name| !name.starts_with(orphan)),
        "{after:?}"
    );
    assert_eq!(markers(&folder), written);
    drop(conn);
    drop(db);

    // Every segment is complete again: the next open maps all three.
    let db = TempDatabase::new_with_existent_with_opts(&path, opts());
    let conn = db.connect_limbo();
    assert_eq!(ids(&conn, "hello"), expected_hello());
    let stats = fts_attachment_test_stats(&db, &conn, "docs", "docs_fts");
    assert_eq!(stats.full_snapshot_loads, Some(0));
}

/// The ids of the segments whose files the folder holds, tombstones aside.
fn segment_ids(folder: &Path) -> std::collections::BTreeSet<String> {
    names(folder)
        .into_iter()
        .filter(|name| !name.ends_with(".gone"))
        .filter_map(|name| name.split('.').next().map(str::to_string))
        .collect()
}

/// A forget, then its purge: a merge that drops the forgotten row. A search on another connection
/// runs while the merge is open, so its snapshot still holds the replaced segments. Once the
/// merge commits and the connections close, no file of a replaced segment is left: the merged
/// segment, which no longer holds the forgotten row, is the only one on disk.
#[turso_macros::test(mvcc)]
fn test_fts_mapped_forget_leaves_no_file_of_the_forgotten_row(tmp_db: TempDatabase) {
    let (path, db_opts, mvcc) = (tmp_db.path.clone(), tmp_db.db_opts, tmp_db.enable_mvcc);
    let conn = tmp_db.connect_limbo();
    conn.execute("CREATE TABLE words(id INTEGER PRIMARY KEY, prose TEXT)")
        .unwrap();
    conn.execute(
        "CREATE INDEX words_fts ON words USING fts (prose) WITH (segment_files = 'mapped')",
    )
    .unwrap();
    for i in 1..=3 {
        conn.execute(format!(
            "INSERT INTO words VALUES ({i}, 'common filler {i}')"
        ))
        .unwrap();
    }
    conn.execute("INSERT INTO words VALUES (9, 'leakedsecret99 common')")
        .unwrap();
    drop(conn);
    drop(tmp_db);

    // Reopened, a warm search writes and maps every segment's files.
    let db = TempDatabase::builder()
        .with_db_path(&path)
        .with_opts(db_opts)
        .with_mvcc(mvcc)
        .build();
    let writer = db.connect_limbo();
    let searcher = db.connect_limbo();
    let search = |conn: &std::sync::Arc<turso_core::Connection>| -> Vec<i64> {
        limbo_exec_rows(
            conn,
            "SELECT id FROM words WHERE fts_match(prose, 'common') ORDER BY id",
        )
        .into_iter()
        .map(|row| match row.as_slice() {
            [Value::Integer(id)] => *id,
            other => panic!("unexpected row {other:?}"),
        })
        .collect()
    };
    assert_eq!(search(&searcher), [1, 2, 3, 9]);
    let canonical = std::fs::canonicalize(&path).unwrap();
    let folder = PathBuf::from(format!("{}-fts", canonical.display())).join("words_fts");
    let replaced = segment_ids(&folder);
    assert!(!replaced.is_empty(), "{:?}", names(&folder));

    writer.execute("DELETE FROM words WHERE id = 9").unwrap();
    writer.execute("BEGIN").unwrap();
    writer.execute("OPTIMIZE INDEX words_fts").unwrap();
    assert_eq!(
        search(&searcher),
        [1, 2, 3],
        "a search while the merge is open"
    );
    writer.execute("COMMIT").unwrap();
    assert_eq!(search(&searcher), [1, 2, 3]);
    drop(searcher);
    drop(writer);
    drop(db);

    let left: Vec<String> = segment_ids(&folder)
        .intersection(&replaced)
        .cloned()
        .collect();
    assert!(
        left.is_empty(),
        "files of replaced segments left: {:?}",
        names(&folder)
    );
}
