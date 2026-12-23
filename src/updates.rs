use anyhow::{Context, Result, ensure};
use crossbeam_channel::{Receiver, unbounded};
use reqwest::blocking::Client;
use semver::Version;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufReader, Read, Write},
    path::Path,
    time::Duration,
};

mod install;
pub use install::{Staged, backups, in_backup};

// Public project ID stays the same across repository renames. Use asset IDs
// from this release so publishing another latest release cannot change the ZIP.
const RELEASES: &str = "https://api.github.com/repositories/1024306075/releases";
pub const CURRENT: &str = env!("CARGO_PKG_VERSION");
const MAC: &str = "MeetingTranscriptions-macos-arm64.zip";
const WINDOWS: &str = "MeetingTranscriptions-windows-x64.zip";

fn package() -> Option<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => Some(MAC),
        ("windows", "x86_64") => Some(WINDOWS),
        _ => None,
    }
}

pub fn packaged() -> bool {
    package().is_some() && install::destination().is_ok()
}

// Saving preferences is optional. Remember a fresh install's first offline
// launch even if the user never opens Settings.
pub fn startup(dir: &Path) -> bool {
    let marker = dir.join("launched");
    if marker.is_file() || dir.join("settings-rust.json").is_file() {
        return true;
    }
    let _ = fs::create_dir_all(dir).and_then(|_| fs::File::create_new(marker));
    false
}

#[derive(Deserialize)]
struct Release {
    tag_name: String,
    draft: bool,
    prerelease: bool,
    assets: Vec<Asset>,
}

#[derive(Deserialize, Debug)]
struct Asset {
    name: String,
    id: u64,
    size: u64,
    digest: Option<String>,
}

#[derive(Debug)]
pub struct Update {
    pub version: Version,
    asset: Asset,
}

impl Release {
    fn newer(self, current: &str, package: &str) -> Result<Option<Update>> {
        ensure!(
            !self.draft && !self.prerelease,
            "Expected a stable release."
        );
        let tag = self
            .tag_name
            .strip_prefix('v')
            .context("Missing version tag.")?;
        let version = Version::parse(tag).context("Invalid release version.")?;
        ensure!(
            version.pre.is_empty() && version.build.is_empty(),
            "Expected a stable version."
        );
        if version <= Version::parse(current)? {
            return Ok(None);
        }
        let asset = self
            .assets
            .into_iter()
            .find(|a| a.name == package)
            .context("This release has no package for your computer.")?;
        ensure!(
            (1..=2_147_483_648).contains(&asset.size),
            "Invalid package size."
        );
        let digest = asset
            .digest
            .as_deref()
            .and_then(|d| d.strip_prefix("sha256:"));
        ensure!(
            digest.is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())),
            "Missing or invalid package checksum."
        );
        Ok(Some(Update { version, asset }))
    }
}

fn client(timeout: u64) -> Result<Client> {
    Ok(Client::builder()
        .user_agent("MeetingTranscriptions")
        .https_only(true)
        .connect_timeout(Duration::from_secs(8))
        .timeout(Duration::from_secs(timeout))
        .build()?)
}

pub fn check() -> Result<Option<Update>> {
    let name = package().context("No release for this platform.")?;
    let response = client(15)?
        .get(format!("{RELEASES}/latest"))
        .send()
        .context("Could not reach GitHub. Check your connection and try again.")?
        .error_for_status()
        .context("GitHub could not provide the latest release. Try again later.")?;
    let release: Release = serde_json::from_reader(BufReader::new(response.take(1024 * 1024)))
        .context("Could not read the GitHub release.")?;
    release.newer(CURRENT, name)
}

// The window owns the temporary folder, even while the worker is writing.
// Closing the app or cancelling drops both the folder and the receiver.
pub struct Download {
    work: Option<tempfile::TempDir>,
    events: Receiver<DownloadEvent>,
    pub percent: u64,
}

enum DownloadEvent {
    Started(tempfile::TempDir),
    Progress(u64),
    Finished(Result<Version>),
}

impl Download {
    pub fn poll(&mut self) -> Option<Result<Staged>> {
        while let Ok(event) = self.events.try_recv() {
            match event {
                DownloadEvent::Started(work) => self.work = Some(work),
                DownloadEvent::Progress(p) => self.percent = p,
                DownloadEvent::Finished(result) => {
                    return Some(result.and_then(|version| {
                        let work = self.work.take().context("Missing update folder.")?;
                        Ok(Staged::new(work, version))
                    }));
                }
            }
        }
        None
    }
}

impl Update {
    pub fn megabytes(&self) -> u64 {
        self.asset.size.div_ceil(1_000_000)
    }

    pub fn download(self) -> Download {
        let (tx, events) = unbounded();
        std::thread::spawn(move || {
            let result = self.fetch(|event| tx.send(event).context("Download cancelled."));
            let _ = tx.send(DownloadEvent::Finished(result));
        });
        Download {
            work: None,
            events,
            percent: 0,
        }
    }

    fn fetch(self, send: impl Fn(DownloadEvent) -> Result<()>) -> Result<Version> {
        let work = tempfile::Builder::new()
            .prefix(".meeting-update-")
            .tempdir_in(install::destination()?)
            .context("Can't write to the app folder. Install the ZIP manually.")?;
        let dir = work.path().to_owned();
        send(DownloadEvent::Started(work))?;
        let path = dir.join("update.zip");
        let response = client(1800)?
            .get(format!("{RELEASES}/assets/{}", self.asset.id))
            .header(reqwest::header::ACCEPT, "application/octet-stream")
            .send()
            .context("Could not download the update. Check your connection.")?
            .error_for_status()
            .context("This package is unavailable. Check for updates again.")?;
        self.verify_download(response, fs::File::create_new(&path)?, |p| {
            send(DownloadEvent::Progress(p))
        })?;
        install::extract(&path, &dir)?;
        fs::remove_file(path)?;
        install::verify(&dir)?;
        Ok(self.version)
    }

    fn verify_download(
        &self,
        mut source: impl Read,
        mut file: impl Write,
        mut progress: impl FnMut(u64) -> Result<()>,
    ) -> Result<()> {
        let mut hash = Sha256::new();
        let mut buf = vec![0; 128 * 1024];
        let mut bytes = 0;
        let mut percent = 0;
        loop {
            let n = source
                .read(&mut buf)
                .context("The download was interrupted. Try again.")?;
            if n == 0 {
                break;
            }
            bytes += n as u64;
            ensure!(
                bytes <= self.asset.size,
                "Update exceeded the expected size."
            );
            hash.update(&buf[..n]);
            file.write_all(&buf[..n])?;
            let next = bytes * 100 / self.asset.size;
            if percent != next {
                percent = next;
                progress(percent)?;
            }
        }
        ensure!(bytes == self.asset.size, "Incomplete download.");
        let digest = format!("sha256:{:x}", hash.finalize());
        ensure!(
            self.asset.digest.as_deref() == Some(&digest),
            "Update checksum mismatch."
        );
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests;
