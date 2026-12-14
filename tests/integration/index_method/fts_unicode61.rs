use crate::common::{limbo_exec_rows, TempDatabase};
use rusqlite::types::Value;
use std::collections::HashMap;
use turso_core::index_method::fts::unicode61_tokens_for_test;

/// FTS5's tokens of each text, in order, as `unicode61 remove_diacritics 2` makes them: read
/// back from an `fts5vocab` instance table, by offset.
fn fts5_tokens(texts: &[String]) -> Vec<Vec<String>> {
    let sqlite = rusqlite::Connection::open_in_memory().unwrap();
    sqlite
        .execute_batch(
            "CREATE VIRTUAL TABLE t USING fts5(body, tokenize = 'unicode61 remove_diacritics 2');
             CREATE VIRTUAL TABLE v USING fts5vocab(t, 'instance');
             BEGIN;",
        )
        .unwrap();
    for (i, text) in texts.iter().enumerate() {
        sqlite
            .execute(
                "INSERT INTO t(rowid, body) VALUES (?1, ?2)",
                rusqlite::params![i as i64 + 1, text],
            )
            .unwrap();
    }
    sqlite.execute_batch("COMMIT").unwrap();
    let mut by_doc: HashMap<i64, Vec<(i64, String)>> = HashMap::new();
    let mut statement = sqlite.prepare("SELECT doc, offset, term FROM v").unwrap();
    let rows = statement
        .query_map([], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, String>(2)?,
            ))
        })
        .unwrap();
    for row in rows {
        let (doc, offset, term) = row.unwrap();
        by_doc.entry(doc).or_default().push((offset, term));
    }
    (1..=texts.len() as i64)
        .map(|doc| {
            let mut tokens = by_doc.remove(&doc).unwrap_or_default();
            tokens.sort();
            tokens.into_iter().map(|(_, term)| term).collect()
        })
        .collect()
}

/// Asserts the tokenizer gives FTS5's tokens for every text; returns FTS5's tokens.
fn assert_same_tokens(texts: &[String]) -> Vec<Vec<String>> {
    let all = fts5_tokens(texts);
    for (text, expected) in texts.iter().zip(all.iter().cloned()) {
        let got = unicode61_tokens_for_test(text, 2);
        if got != expected {
            let first = got
                .iter()
                .zip(&expected)
                .position(|(a, b)| a != b)
                .unwrap_or(got.len().min(expected.len()));
            panic!(
                "tokens differ at {first}: unicode61 {:?}, FTS5 {:?}, in {:?}",
                got.get(first),
                expected.get(first),
                text.chars().take(200).collect::<String>()
            );
        }
    }
    all
}

/// Text shaped like what an application indexes, in several languages and forms.
#[test]
fn test_fts_unicode61_tokens_equal_fts5_on_real_world_text() {
    let long_word = "x".repeat(41);
    let longest = "y".repeat(40_000);
    let texts: Vec<String> = [
        "Élève à l'école: où sont passés les cœurs, les œufs et la façade? Ça déçoit, naïf!",
        "Die Straße in Köln ist schön; Maßstab, GROSSE Grüße, ẞ und ß.",
        "İstanbul'da ılık bir gün; ISPARTA ıspanak İİ ıı Iı iİ.",
        "Ελληνικά: Αθήνα, ΣΟΦΙΑ σοφία ς, ΐ ΰ ώ.",
        "Русский текст: Ёлка, ЁЖИК, щёки; Українська: їжак, Ґанок.",
        "العربية: مرحبا بالعالم، ٣٤٥ و١٢",
        "中文分词测试，日本語のテキスト、한국어 문장。",
        "emoji 😀 👍🏽 👨‍👩‍👧‍👦 🇫🇷 ❤️ 🫠 and ⌘⇧ symbols ™ © ½ ²",
        "snake_case_name camelCaseName PascalCase foo::bar::Baz $var @attr #tag kebab-case-id",
        "/usr/local/bin/python3 C:\\Users\\x\\AppData ~/.config/app.toml ./src/main.rs:42:7",
        "https://example.com/path/to/page?query=value&other=Ünïcödé#frag-ment",
        "jane.doe+notes@example.com, ops-team@sub.example.org",
        "sha256 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08 done",
        "combining: e\u{0301}cole a\u{0300} \u{0301}alone x\u{0327}\u{0331}y n\u{0303}o",
        "digits ١٢٣ ٤٥ 0x1F 3.14159 1,000,000 ⅷ ①",
        "zero\u{200B}width\u{200D}joiner non\u{00A0}breaking soft\u{00AD}hyphen tab\tend",
        "fullwidth ＡＢＣ ｄｅｆ １２３ and ligatures ﬁ ﬂ æ Æ ŉ",
        "private use \u{E000}\u{F8FF} \u{F0000} \u{10FFFD} and unassigned \u{0378} \u{1FAFF}",
        "deseret 𐐀𐐁 𐐨 and math 𝐀𝐁 𝕏",
        "surrogate-free odd ones \u{FFFE} \u{FFFF} \u{FFFD} \u{0000}nul",
    ]
    .iter()
    .map(|s| s.to_string())
    .chain([
        format!("a word over forty characters {long_word} ends"),
        format!("a token over FTS5's limit {longest} ends"),
    ])
    .collect();
    let tokens = assert_same_tokens(&texts);
    assert_eq!(tokens[0][..5], ["eleve", "a", "l", "ecole", "ou"]);
}

/// Every Unicode scalar value inside a token and at its start, `a<c>a <c>b`, against FTS5.
#[test]
fn test_fts_unicode61_tokens_equal_fts5_for_every_code_point() {
    let chars: Vec<char> = (0..=0x10FFFFu32).filter_map(char::from_u32).collect();
    let texts: Vec<String> = chars
        .chunks(1024)
        .map(|chunk| {
            chunk
                .iter()
                .map(|c| format!("a{c}a {c}b"))
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    let tokens = assert_same_tokens(&texts);
    // Each `a<c>a <c>b` is two tokens or more.
    assert!(tokens.iter().map(Vec::len).sum::<usize>() >= 2 * chars.len());
}

/// An index made with the tokenizer matches as FTS5 would: accents and case folded, long words
/// kept, `_` a separator. Turso's `default` tokenizer found no `café` for `cafe`, and dropped a
/// word over 40 characters, so a search for it failed.
#[turso_macros::test]
fn test_fts_unicode61_index_matches_folded_words(tmp_db: TempDatabase) {
    let conn = tmp_db.connect_limbo();
    conn.execute("CREATE TABLE d(id INTEGER PRIMARY KEY, body TEXT)")
        .unwrap();
    conn.execute(
        "CREATE INDEX d_fts ON d USING fts (body) \
         WITH (tokenizer = 'unicode61', remove_diacritics = 2)",
    )
    .unwrap();
    let long_word = "z".repeat(45);
    let sixty = "q".repeat(60);
    conn.execute(format!(
        "INSERT INTO d VALUES (1, 'Élève à l''école'), (2, 'snake_case_name'), (3, 'a {long_word} b'), \
         (4, 'café'), (5, '{sixty} needle'), (6, 'needle')"
    ))
    .unwrap();
    for (query, expected) in [
        ("eleve", vec![1]),
        ("ÉLÈVE", vec![1]),
        ("ecole", vec![1]),
        ("case", vec![2]),
        (long_word.as_str(), vec![3]),
        ("cafe", vec![4]),
        ("café", vec![4]),
        (sixty.as_str(), vec![5]),
        ("needle", vec![5, 6]),
    ] {
        let rows = limbo_exec_rows(
            &conn,
            &format!("SELECT id FROM d WHERE fts_match(body, '{query}') ORDER BY id"),
        );
        let ids: Vec<i64> = rows
            .iter()
            .map(|row| match row.as_slice() {
                [Value::Integer(id)] => *id,
                other => panic!("unexpected row {other:?}"),
            })
            .collect();
        assert_eq!(ids, expected, "{query}");
    }
    assert!(conn
        .execute("CREATE INDEX d_bad ON d USING fts (body) WITH (remove_diacritics = 2)")
        .is_err());
}
