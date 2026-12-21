use super::*;
use crate::settings::Settings;
use serde_json::json;

#[test]
fn first_run_is_offline_and_existing_preferences_default_to_checks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    assert!(Settings::load(path).unwrap().check_for_updates);
    assert!(!startup(path));
    assert!(startup(path));

    let old = tempfile::tempdir().unwrap();
    let file = old.path().join("settings-rust.json");
    fs::write(&file, "{}").unwrap();
    let mut settings = Settings::load(old.path()).unwrap();
    assert!(settings.check_for_updates && startup(old.path()));
    settings.check_for_updates = false;
    fs::write(file, serde_json::to_vec(&settings).unwrap()).unwrap();
    assert!(!Settings::load(old.path()).unwrap().check_for_updates);
}

fn release(tag: &str) -> Release {
    serde_json::from_value(json!({
        "tag_name": tag, "prerelease": false, "draft": false,
        "assets": [
            {"name": WINDOWS, "id": 20, "size": 6, "digest": format!("sha256:{:x}", Sha256::digest(b"sample"))},
            {"name": MAC, "id": 21, "size": 3, "digest": format!("sha256:{:x}", Sha256::digest(b"zip"))},
            {"name": "SHA256SUMS", "id": 22, "size": 100}
        ]
    })).unwrap()
}

#[test]
fn only_newer_stable_versions_for_the_exact_platform_are_offered() {
    let newer = || release("v3.0.10");
    for (name, id) in [(MAC, 21), (WINDOWS, 20)] {
        let update = newer().newer("3.0.9", name).unwrap().unwrap();
        assert_eq!(update.asset.id, id);
        assert!(newer().newer("3.0.10", name).unwrap().is_none());
        assert!(newer().newer("3.1.0", name).unwrap().is_none());
    }
    assert!(newer().newer("3.0.0", "other.zip").is_err());
    for tag in ["v4.0.0-beta.1", "v4.0.0+build", "v04.0.0", "latest"] {
        assert!(release(tag).newer("3.0.0", MAC).is_err());
    }
    let mut r = newer();
    r.draft = true;
    assert!(r.newer("3.0.0", MAC).is_err());
    let mut r = newer();
    r.prerelease = true;
    assert!(r.newer("3.0.0", MAC).is_err());
    let mut r = newer();
    r.assets[0].digest = None;
    assert!(r.newer("3.0.0", WINDOWS).is_err());
}

#[test]
fn corrupt_short_and_oversized_downloads_are_rejected() {
    let update = sample();
    for invalid in ["bad", "zi", "zipx"] {
        assert!(
            update
                .verify_download(invalid.as_bytes(), Vec::new(), |_| Ok(()))
                .is_err()
        );
    }
    let mut out = Vec::new();
    let mut percent = 0;
    update
        .verify_download("zip".as_bytes(), &mut out, |p| {
            percent = p;
            Ok(())
        })
        .unwrap();
    assert_eq!(percent, 100);
    assert_eq!(out, b"zip");
}

pub(crate) fn sample() -> Update {
    release("v4.0.0").newer("3.0.0", MAC).unwrap().unwrap()
}

pub(crate) fn finished_download() -> Download {
    let (tx, events) = unbounded();
    tx.send(DownloadEvent::Started(tempfile::tempdir().unwrap()))
        .unwrap();
    tx.send(DownloadEvent::Progress(100)).unwrap();
    tx.send(DownloadEvent::Finished(Ok(sample().version)))
        .unwrap();
    Download {
        work: None,
        events,
        percent: 0,
    }
}

#[test]
fn cancelling_a_download_removes_partial_files_and_stops_progress() {
    let dir = tempfile::tempdir().unwrap();
    let work = tempfile::tempdir_in(dir.path()).unwrap();
    let path = work.path().join("update.zip");
    fs::write(&path, "partial").unwrap();
    let (tx, events) = unbounded();
    let mut download = Download {
        work: None,
        events,
        percent: 0,
    };
    tx.send(DownloadEvent::Started(work)).unwrap();
    tx.send(DownloadEvent::Progress(40)).unwrap();
    assert!(download.poll().is_none());
    assert_eq!(download.percent, 40);
    drop(download);
    assert!(!path.exists());
    assert!(tx.send(DownloadEvent::Progress(41)).is_err());
}
