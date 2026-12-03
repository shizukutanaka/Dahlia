//! Folder import: scan a directory tree for images, register them as
//! assets and generate thumbnails into the app data directory.

use std::path::{Path, PathBuf};

use dahlia_core::jobs::{JobHooks, WorkerConfig};
use dahlia_core::storage::{Asset, Db};
use serde::Serialize;

const IMAGE_EXTS: &[&str] = &["jpg", "jpeg", "png", "webp", "bmp", "gif", "heic", "heif"];

#[derive(Serialize)]
pub struct ImportReport {
    pub added: usize,
    pub already_present: usize,
    pub failed: usize,
    pub assets: Vec<Asset>,
    /// The user stopped the import partway; photos registered
    /// before that point stay registered.
    pub cancelled: bool,
}

fn collect_images(dir: &Path, out: &mut Vec<PathBuf>, unreadable: &mut Vec<(PathBuf, String)>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => {
            unreadable.push((dir.to_path_buf(), e.to_string()));
            return;
        }
    };
    let mut entry_error_recorded = false;
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(e) => {
                if !entry_error_recorded {
                    unreadable.push((dir.to_path_buf(), e.to_string()));
                    entry_error_recorded = true;
                }
                continue;
            }
        };
        let path = entry.path();
        let file_type = match entry.file_type() {
            Ok(file_type) => file_type,
            Err(e) => {
                if !entry_error_recorded {
                    unreadable.push((dir.to_path_buf(), e.to_string()));
                    entry_error_recorded = true;
                }
                continue;
            }
        };
        if file_type.is_dir() {
            collect_images(&path, out, unreadable);
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            if IMAGE_EXTS.contains(&ext.to_lowercase().as_str()) {
                out.push(path);
            }
        }
    }
}

fn make_thumbnail(src: &Path, dest: &Path) -> Result<(), String> {
    let img = crate::open_oriented_image(src)?;
    let thumb = img.thumbnail(320, 320);
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    thumb
        .save_with_format(dest, image::ImageFormat::Jpeg)
        .map_err(|e| e.to_string())
}

pub fn import_folder(
    db: &Db,
    cfg: &WorkerConfig,
    thumbs_dir: &Path,
    proxies_dir: &Path,
    project_id: i64,
    folder: &Path,
) -> Result<ImportReport, String> {
    import_folder_hooked(
        db,
        cfg,
        thumbs_dir,
        proxies_dir,
        project_id,
        folder,
        &JobHooks::none(),
    )
}

pub fn import_folder_hooked(
    db: &Db,
    cfg: &WorkerConfig,
    thumbs_dir: &Path,
    proxies_dir: &Path,
    project_id: i64,
    folder: &Path,
    hooks: &JobHooks,
) -> Result<ImportReport, String> {
    let mut files = Vec::new();
    let mut unreadable = Vec::new();
    collect_images(folder, &mut files, &mut unreadable);
    files.sort();
    let existing: std::collections::HashSet<String> = db
        .list_assets(project_id)
        .map(|v| v.into_iter().map(|a| a.path).collect())
        .unwrap_or_default();
    let (mut added, mut present, mut failed) = (0usize, 0usize, 0usize);
    for (path, err) in unreadable {
        failed += 1;
        let path_str = path.to_string_lossy().to_string();
        let _ = db.record_failure(
            project_id,
            None,
            "import",
            &path_str,
            &crate::errors::friendly(&err),
        );
    }
    let mut cancelled = false;
    // HEIC photos whose thumbnails must wait for a JPEG proxy
    // (the image crate cannot decode HEIC itself, W87). Converted
    // in one batch after the registration loop.
    let mut pending_heif: Vec<(i64, PathBuf)> = Vec::new();
    let total = files.len() as u64;
    hooks.report(0, total, None);
    for (i, file) in files.into_iter().enumerate() {
        if hooks.is_cancelled() {
            cancelled = true;
            break;
        }
        let path_str = file.to_string_lossy().to_string();
        let is_new = !existing.contains(&path_str);
        let asset = match db.add_asset(project_id, &path_str, None) {
            Ok(a) => a,
            Err(e) => {
                failed += 1;
                // Keep the failure visible (W11): which file, why.
                let _ = db.record_failure(
                    project_id,
                    None,
                    "import",
                    &path_str,
                    &crate::errors::friendly(&e.to_string()),
                );
                hooks.report(i as u64 + 1, total, None);
                continue;
            }
        };
        if is_new {
            added += 1;
        } else {
            present += 1;
        }
        if asset.thumbnail.is_none() && crate::heif::is_heif_path(&file) {
            pending_heif.push((asset.id, file.clone()));
        } else if asset.thumbnail.is_none() {
            let dest = thumbs_dir.join(format!("{}.jpg", asset.id));
            match make_thumbnail(&file, &dest) {
                Ok(()) => {
                    let _ = db.set_asset_thumbnail(asset.id, &dest.to_string_lossy());
                    let _ = db.clear_failure_for(asset.id, "import");
                }
                Err(e) => {
                    failed += 1;
                    let _ = db.record_failure(
                        project_id,
                        Some(asset.id),
                        "import",
                        &path_str,
                        &crate::errors::friendly(&e),
                    );
                }
            }
        }
        hooks.report(i as u64 + 1, total, None);
    }
    // HEIC proxies + thumbnails. Skipped when the user cancelled:
    // the assets stay registered without thumbnails, and the next
    // import of the same folder picks them up again here.
    if !cancelled && !pending_heif.is_empty() {
        let pending_total = pending_heif.len() as u64;
        hooks.report(0, pending_total, Some("HEIC変換"));
        let results = crate::heif::ensure_proxies(cfg, proxies_dir, &pending_heif);
        for (done, ((asset_id, file), (_, result))) in
            pending_heif.iter().zip(results.iter()).enumerate()
        {
            let path_str = file.to_string_lossy().to_string();
            let dest = thumbs_dir.join(format!("{asset_id}.jpg"));
            let thumb_result = match result {
                Ok(proxy) => make_thumbnail(proxy, &dest),
                Err(conv_err) => Err(conv_err.clone()),
            };
            match thumb_result {
                Ok(()) => {
                    let _ = db.set_asset_thumbnail(*asset_id, &dest.to_string_lossy());
                    let _ = db.clear_failure_for(*asset_id, "import");
                }
                Err(e) => {
                    failed += 1;
                    let _ = db.record_failure(
                        project_id,
                        Some(*asset_id),
                        "import",
                        &path_str,
                        &crate::errors::friendly(&e),
                    );
                }
            }
            hooks.report(done as u64 + 1, pending_total, Some("HEIC変換"));
        }
    }
    let assets = db.list_assets(project_id).map_err(|e| e.to_string())?;
    Ok(ImportReport {
        added,
        already_present: present,
        failed,
        assets,
        cancelled,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "dahlia-import-{name}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn collect_images_reports_unreadable_directory() {
        let missing = temp_path("missing");
        let mut files = Vec::new();
        let mut unreadable = Vec::new();

        collect_images(&missing, &mut files, &mut unreadable);

        assert!(files.is_empty());
        assert_eq!(unreadable.len(), 1);
        assert_eq!(unreadable[0].0, missing);
        assert!(!unreadable[0].1.is_empty());
    }

    #[test]
    fn collect_images_leaves_unreadable_empty_for_readable_tree() {
        let root = temp_path("readable");
        let nested = root.join("nested");
        std::fs::create_dir_all(&nested).unwrap();
        let jpg = root.join("photo.jpg");
        let png = nested.join("image.PNG");
        let txt = root.join("notes.txt");
        std::fs::write(&jpg, b"jpeg").unwrap();
        std::fs::write(&png, b"png").unwrap();
        std::fs::write(&txt, b"notes").unwrap();

        let mut files = Vec::new();
        let mut unreadable = Vec::new();
        collect_images(&root, &mut files, &mut unreadable);

        assert!(unreadable.is_empty());
        assert_eq!(files.len(), 2);
        assert!(files.contains(&jpg));
        assert!(files.contains(&png));
        assert!(!files.contains(&txt));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn collect_images_does_not_recurse_through_symlinked_directory_loop() {
        let root = temp_path("symlink-loop");
        let nested = root.join("nested");
        std::fs::create_dir_all(&nested).unwrap();
        let jpg = root.join("photo.jpg");
        std::fs::write(&jpg, b"jpeg").unwrap();
        if std::os::unix::fs::symlink(&root, nested.join("loop")).is_err() {
            let _ = std::fs::remove_dir_all(&root);
            return;
        }

        let mut files = Vec::new();
        let mut unreadable = Vec::new();
        collect_images(&root, &mut files, &mut unreadable);

        assert_eq!(files, vec![jpg]);
        assert!(unreadable.is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_folder_records_unreadable_directory_failure() {
        let db = Db::open_in_memory().unwrap();
        let project = db.create_project("P").unwrap();
        let cfg = WorkerConfig {
            python: "python3".to_string(),
            workers_dir: PathBuf::new(),
        };
        let missing = temp_path("missing-import");
        let thumbs = temp_path("thumbs");
        let proxies = temp_path("proxies");

        let report = import_folder_hooked(
            &db,
            &cfg,
            &thumbs,
            &proxies,
            project.id,
            &missing,
            &JobHooks::none(),
        )
        .unwrap();

        assert_eq!(report.failed, 1);
        let failures = db.list_failures(project.id).unwrap();
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].stage, "import");
        assert_eq!(failures[0].target, missing.to_string_lossy().to_string());
        assert!(failures[0].asset_id.is_none());
        assert!(!failures[0].message.is_empty());
    }
}
