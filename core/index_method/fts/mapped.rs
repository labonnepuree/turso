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
//! - A merge writes its segment's files. Once its transaction commits, the
//!   segments it replaced are retired: a tombstone `<segment id>.gone` goes
//!   first, then their files. No search writes a retired segment again, in
//!   this process or, through the tombstone, in another, so a purge leaves no
//!   file of a forgotten row once it commits. A search that mapped a retired
//!   file keeps reading it: the file's name is gone at once, and the OS frees
//!   its blocks when the last mapping closes.
//! - A rollback deletes the files of the segments it discards, and
//!   `DROP INDEX` deletes the folder.
//! - Beside its files, before its marker, a segment keeps its document
//!   identities, `<segment id>.ids` (`SegmentIdentities::encode`): building
//!   them decodes and sorts every document's, about 10 ms for 200,000
//!   documents, and a search that reloads the segment maps them instead. A
//!   segment written before they were gets them at its first load.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use tantivy::directory::{Directory, MmapDirectory, OwnedBytes};
use tantivy::index::SegmentId;

use super::format::{SegmentDescriptor, SegmentIdentities};
use crate::{LimboError, Result};

const MARKER_EXT: &str = "ready";
const IDS_EXT: &str = "ids";
const GONE_EXT: &str = "gone";
const TEMP_TAG: &str = ".tmp-";

/// How long a retired segment's tombstone stays, for a search in another
/// process that began before the merge committed: far longer than any
/// statement. This process remembers its retired segments until it ends.
const GONE_KEEP: Duration = Duration::from_secs(3600);

/// Makes each temporary name of this process unique.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// One index's folder of segment files.
pub(super) struct MappedSegments {
    folder: PathBuf,
    directory: MmapDirectory,
    swept: AtomicBool,
    /// Segments a committed merge replaced, in this process: never written
    /// again. Writes publish their marker under this lock.
    retired: Mutex<HashSet<SegmentId>>,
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
                && rest != format!(".{IDS_EXT}")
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
            retired: Mutex::new(HashSet::default()),
        })
    }

    fn marker_name(id: &SegmentId) -> String {
        format!("{}.{MARKER_EXT}", id.uuid_string())
    }

    fn ids_name(id: &SegmentId) -> String {
        format!("{}.{IDS_EXT}", id.uuid_string())
    }

    fn gone_name(id: &SegmentId) -> String {
        format!("{}.{GONE_EXT}", id.uuid_string())
    }

    /// Whether a committed merge replaced the segment, here or in another
    /// process.
    fn is_retired(&self, retired: &HashSet<SegmentId>, id: &SegmentId) -> bool {
        retired.contains(id) || self.folder.join(Self::gone_name(id)).exists()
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
    /// it, with its identities when they are there too. An incomplete copy is
    /// deleted.
    pub fn load(
        &self,
        descriptor: &SegmentDescriptor,
    ) -> Option<(HashMap<String, OwnedBytes>, Option<SegmentIdentities>)> {
        if self.is_retired(&self.retired.lock(), &descriptor.segment_id) {
            return None;
        }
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
        Some((files, self.load_identities(descriptor)))
    }

    fn load_identities(&self, descriptor: &SegmentDescriptor) -> Option<SegmentIdentities> {
        let name = Self::ids_name(&descriptor.segment_id);
        let bytes = self
            .directory
            .open_read(Path::new(&name))
            .ok()?
            .read_bytes()
            .ok()?;
        SegmentIdentities::from_encoded(bytes, descriptor.max_doc)
    }

    /// Keeps the identities of a segment written without them, and returns
    /// them mapped. None when the segment is retired or the write fails.
    pub fn write_identities(
        &self,
        descriptor: &SegmentDescriptor,
        identities: &SegmentIdentities,
    ) -> Option<SegmentIdentities> {
        let id = descriptor.segment_id;
        // Under the lock retirements take, so that none deletes the segment's
        // files before this one lands.
        let retired = self.retired.lock();
        if self.is_retired(&retired, &id) {
            return None;
        }
        self.write_file(&Self::ids_name(&id), &identities.encode())
            .map_err(|error| tracing::warn!(%error, "FTS segment identities not kept"))
            .ok()?;
        drop(retired);
        self.load_identities(descriptor)
    }

    /// Writes a segment's files and identities, then its marker, and returns
    /// them mapped. A retired segment is never written: a search whose
    /// snapshot predates the merge that replaced it keeps it in memory.
    pub fn write(
        &self,
        descriptor: &SegmentDescriptor,
        files: &HashMap<String, OwnedBytes>,
        identities: &SegmentIdentities,
    ) -> Result<(HashMap<String, OwnedBytes>, SegmentIdentities)> {
        if !names_are_plain(descriptor) {
            return Err(io_error("a file is not named <segment id>.<ext>"));
        }
        let id = descriptor.segment_id;
        if self.is_retired(&self.retired.lock(), &id) {
            return Err(io_error("a committed merge replaced this segment"));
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
        self.write_file(&Self::ids_name(&id), &identities.encode())?;
        self.sync_folder()?;
        {
            // A merge that committed while the files were written retired the
            // segment: its files go, written or not. Otherwise the marker
            // goes in before any later retirement, which then deletes it all.
            let retired = self.retired.lock();
            if self.is_retired(&retired, &id) {
                drop(retired);
                self.remove_segment(&id);
                return Err(io_error("a committed merge replaced this segment"));
            }
            self.write_file(&marker, &descriptor.encode()?)?;
            self.sync_folder()?;
        }
        match self.load(descriptor) {
            Some((files, Some(identities))) => Ok((files, identities)),
            _ => Err(io_error("the files just written are not complete")),
        }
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

    /// Deletes a segment's marker, then every file named after it but its
    /// tombstone. A file the OS keeps (a mapped file on Windows) is left for
    /// the next sweep.
    pub fn remove_segment(&self, id: &SegmentId) {
        let _ = fs::remove_file(self.folder.join(Self::marker_name(id)));
        let prefix = format!("{}.", id.uuid_string());
        let gone = Self::gone_name(id);
        let Ok(entries) = fs::read_dir(&self.folder) else {
            return;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with(&prefix) && name != gone {
                let _ = fs::remove_file(entry.path());
            }
        }
    }

    /// Segments a committed merge replaced. Each gets its tombstone, then
    /// loses its files, under the lock writes publish their marker under.
    pub fn retire(&self, ids: &[SegmentId]) {
        let mut retired = self.retired.lock();
        let mut prefixes: HashSet<String> = HashSet::default();
        for id in ids {
            retired.insert(*id);
            let _ = fs::File::create(self.folder.join(Self::gone_name(id)));
            let _ = fs::remove_file(self.folder.join(Self::marker_name(id)));
            prefixes.insert(format!("{}.", id.uuid_string()));
        }
        // One pass over the folder for all of them: a pass per segment read
        // the folder once for each, seconds for a merge of many segments.
        if let Ok(entries) = fs::read_dir(&self.folder) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                let Some(dot) = name.find('.') else {
                    continue;
                };
                if prefixes.contains(&name[..=dot]) && !name.ends_with(&format!(".{GONE_EXT}")) {
                    let _ = fs::remove_file(entry.path());
                }
            }
        }
        drop(retired);
        let _ = self.sync_folder();
        self.remove_old_tombstones();
    }

    fn remove_old_tombstones(&self) {
        let Ok(entries) = fs::read_dir(&self.folder) else {
            return;
        };
        for entry in entries.flatten() {
            if is_old_tombstone(&entry) {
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
                keep.insert(Self::ids_name(&descriptor.segment_id));
                keep.extend(descriptor.files.iter().map(|file| file.name.clone()));
            }
        }
        let Ok(entries) = fs::read_dir(&self.folder) else {
            return;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.ends_with(&format!(".{GONE_EXT}")) && !is_old_tombstone(&entry) {
                continue;
            }
            if !keep.contains(&name) && entry.file_type().is_ok_and(|kind| kind.is_file()) {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

/// A tombstone older than [GONE_KEEP].
fn is_old_tombstone(entry: &fs::DirEntry) -> bool {
    entry
        .file_name()
        .to_string_lossy()
        .ends_with(&format!(".{GONE_EXT}"))
        && entry
            .metadata()
            .and_then(|meta| meta.modified())
            .ok()
            .and_then(|modified| SystemTime::now().duration_since(modified).ok())
            .is_some_and(|age| age > GONE_KEEP)
}

/// Deletes an index's folder and everything in it.
pub(super) fn remove_folder(folder: &Path) {
    let _ = fs::remove_dir_all(folder);
}
