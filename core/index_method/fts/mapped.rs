//! Segment files kept beside the database and memory-mapped:
//! `WITH (segment_files = 'mapped')`.
//!
//! The registry and chunk rows stay the index's truth. The files are a copy
//! that readers map instead of holding a segment's bytes on the heap: the OS
//! keeps the pages searches read and drops them under memory pressure.
//!
//! - Each segment's files are written once, each to a temporary name, synced
//!   and renamed. Then comes a marker, `<segment id>.ready`, holding the
//!   segment's encoded registry descriptor. A reader maps a segment only when
//!   its marker equals the registry's descriptor and every file has the size
//!   the descriptor records. Anything else is deleted, and the segment is
//!   written again from its chunks.
//! - A crash at any point leaves the registry's segments, old or new. At
//!   worst it leaves temporary files, files of a segment no registry row
//!   names, or a segment without its marker. The first open of the index in a
//!   process deletes them.
//! - A merge writes its segment's files and deletes the files of the segments
//!   it replaces. A rollback deletes the files of the segments it discards,
//!   and `DROP INDEX` deletes the folder.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use tantivy::directory::{Directory, MmapDirectory, OwnedBytes};
use tantivy::index::SegmentId;

use super::format::SegmentDescriptor;
use crate::{LimboError, Result};

const MARKER_EXT: &str = "ready";
const TEMP_TAG: &str = ".tmp-";

/// Makes each temporary name of this process unique.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// One index's folder of segment files.
pub(super) struct MappedSegments {
    folder: PathBuf,
    directory: MmapDirectory,
    swept: AtomicBool,
}

impl std::fmt::Debug for MappedSegments {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappedSegments")
            .field("folder", &self.folder)
            .finish_non_exhaustive()
    }
}

/// The index's own folder beside the database file: `<database>-fts/<index>`.
/// An index name that is not plain ASCII letters, digits, `_` or `-` is
/// hex-encoded after `=`, so it is always one path component and never equals
/// a plain name.
pub(super) fn folder(database_path: &str, index_name: &str) -> PathBuf {
    let plain = !index_name.is_empty()
        && index_name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    let name = if plain {
        index_name.to_string()
    } else {
        index_name
            .bytes()
            .fold(String::from("="), |name, b| name + &format!("{b:02x}"))
    };
    PathBuf::from(format!("{database_path}-fts")).join(name)
}

fn io_error(error: impl std::fmt::Display) -> LimboError {
    LimboError::InternalError(format!("FTS segment files: {error}"))
}

/// Whether every file of a descriptor is named `<segment id>.<ext>`, one plain
/// path component that no temporary name or marker can take.
fn names_are_plain(descriptor: &SegmentDescriptor) -> bool {
    let id = descriptor.segment_id.uuid_string();
    descriptor.files.iter().all(|file| {
        file.name.strip_prefix(id.as_str()).is_some_and(|rest| {
            rest.len() > 1
                && rest.starts_with('.')
                && rest != format!(".{MARKER_EXT}")
                && !rest.contains(['/', '\\'])
                && !rest.contains("..")
                && !rest.contains(TEMP_TAG)
        })
    })
}

impl MappedSegments {
    pub fn open(folder: PathBuf) -> Result<Self> {
        fs::create_dir_all(&folder).map_err(io_error)?;
        let directory = MmapDirectory::open(&folder).map_err(io_error)?;
        Ok(Self {
            folder,
            directory,
            swept: AtomicBool::new(false),
        })
    }

    fn marker_name(id: &SegmentId) -> String {
        format!("{}.{MARKER_EXT}", id.uuid_string())
    }

    /// Whether the folder holds a complete copy of the segment: its marker
    /// equals the descriptor, and every file has the recorded size.
    fn is_complete(&self, descriptor: &SegmentDescriptor) -> bool {
        let Ok(expected) = descriptor.encode() else {
            return false;
        };
        names_are_plain(descriptor)
            && fs::read(self.folder.join(Self::marker_name(&descriptor.segment_id)))
                .is_ok_and(|marker| marker == expected)
            && descriptor.files.iter().all(|file| {
                fs::metadata(self.folder.join(&file.name))
                    .is_ok_and(|meta| meta.is_file() && meta.len() == file.size)
            })
    }

    /// The segment's files, mapped, when the folder holds a complete copy of
    /// it. An incomplete copy is deleted.
    pub fn load(&self, descriptor: &SegmentDescriptor) -> Option<HashMap<String, OwnedBytes>> {
        if !self.is_complete(descriptor) {
            self.remove_segment(&descriptor.segment_id);
            return None;
        }
        let mut files = HashMap::default();
        for file in &descriptor.files {
            let bytes = self
                .directory
                .open_read(Path::new(&file.name))
                .ok()
                .and_then(|slice| slice.read_bytes().ok())?;
            if bytes.len() as u64 != file.size {
                return None;
            }
            files.insert(file.name.clone(), bytes);
        }
        Some(files)
    }

    /// Writes a segment's files, then its marker, and returns them mapped.
    pub fn write(
        &self,
        descriptor: &SegmentDescriptor,
        files: &HashMap<String, OwnedBytes>,
    ) -> Result<HashMap<String, OwnedBytes>> {
        if !names_are_plain(descriptor) {
            return Err(io_error("a file is not named <segment id>.<ext>"));
        }
        let marker = Self::marker_name(&descriptor.segment_id);
        // A marker from a write that did not finish goes before any file.
        match fs::remove_file(self.folder.join(&marker)) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                return Err(io_error(error))
            }
            _ => {}
        }
        for file in &descriptor.files {
            let bytes = files
                .get(&file.name)
                .ok_or_else(|| io_error(format!("no bytes for {}", file.name)))?;
            if bytes.len() as u64 != file.size {
                return Err(io_error(format!("{} has the wrong size", file.name)));
            }
            self.write_file(&file.name, bytes.as_slice())?;
        }
        self.sync_folder()?;
        self.write_file(&marker, &descriptor.encode()?)?;
        self.sync_folder()?;
        self.load(descriptor)
            .ok_or_else(|| io_error("the files just written are not complete"))
    }

    fn write_file(&self, name: &str, bytes: &[u8]) -> Result<()> {
        let temp = self.folder.join(format!(
            "{name}{TEMP_TAG}{}-{}",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let written = (|| {
            let mut file = fs::File::create(&temp)?;
            file.write_all(bytes)?;
            file.sync_all()?;
            fs::rename(&temp, self.folder.join(name))
        })();
        if written.is_err() {
            let _ = fs::remove_file(&temp);
        }
        written.map_err(io_error)
    }

    fn sync_folder(&self) -> Result<()> {
        self.directory.sync_directory().map_err(io_error)
    }

    /// Deletes a segment's marker, then every file named after it. A file the
    /// OS keeps (a mapped file on Windows) is left for the next sweep.
    pub fn remove_segment(&self, id: &SegmentId) {
        let _ = fs::remove_file(self.folder.join(Self::marker_name(id)));
        let prefix = format!("{}.", id.uuid_string());
        let Ok(entries) = fs::read_dir(&self.folder) else {
            return;
        };
        for entry in entries.flatten() {
            if entry.file_name().to_string_lossy().starts_with(&prefix) {
                let _ = fs::remove_file(entry.path());
            }
        }
    }

    /// The first time in this process: deletes every file that is not part of
    /// a complete copy of a visible segment, so a crash leaves nothing behind.
    /// A concurrent writer whose files go writes them again later.
    pub fn sweep(&self, visible: &[SegmentDescriptor]) {
        if self.swept.swap(true, Ordering::AcqRel) {
            return;
        }
        let mut keep: HashSet<String> = HashSet::default();
        for descriptor in visible {
            if self.is_complete(descriptor) {
                keep.insert(Self::marker_name(&descriptor.segment_id));
                keep.extend(descriptor.files.iter().map(|file| file.name.clone()));
            }
        }
        let Ok(entries) = fs::read_dir(&self.folder) else {
            return;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !keep.contains(&name) && entry.file_type().is_ok_and(|kind| kind.is_file()) {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

/// Deletes an index's folder and everything in it.
pub(super) fn remove_folder(folder: &Path) {
    let _ = fs::remove_dir_all(folder);
}
