use crate::speech::{PARAKEET, WHISPER};
use anyhow::{Context, Result, ensure};
use semver::Version;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use tempfile::TempDir;

const APP: &str = "MeetingTranscriptions.app";
const EXE: &str = "MeetingTranscriptions.exe";
const MAC_EXE: &str = "Contents/MacOS/MeetingTranscriptions";
const WINDOWS_FILES: &[&str] = &[PARAKEET.file, WHISPER.file, "NOTICES.txt", EXE];

pub(super) fn destination() -> Result<PathBuf> {
    let exe = std::env::current_exe()?;
    let dir = if cfg!(target_os = "macos") && exe.ends_with(Path::new(APP).join(MAC_EXE)) {
        exe.ancestors().nth(4)
    } else if cfg!(windows) && exe.ends_with(EXE) {
        exe.parent()
    } else {
        None
    };
    Ok(dir
        .context("Install the packaged app to update in place.")?
        .to_owned())
}

pub(super) fn extract(zip: &Path, work: &Path) -> Result<()> {
    #[cfg(windows)]
    let status = {
        use std::os::windows::process::CommandExt;
        let system = std::env::var_os("SystemRoot").context("Missing Windows folder.")?;
        // Some versions of Expand-Archive call an overwrite overload that
        // Windows PowerShell's .NET Framework lacks. Staging needs no overwrite.
        let extract = r#"
            $ErrorActionPreference = 'Stop'
            Add-Type -AssemblyName System.IO.Compression.FileSystem
            [System.IO.Compression.ZipFile]::ExtractToDirectory($env:MT_ZIP, $env:MT_STAGE)
        "#;
        Command::new(Path::new(&system).join(r"System32\WindowsPowerShell\v1.0\powershell.exe"))
            .creation_flags(0x08000000) // CREATE_NO_WINDOW
            .args(["-NoProfile", "-NonInteractive", "-Command", extract])
            .env("MT_ZIP", zip)
            .env("MT_STAGE", work)
            .status()?
    };
    #[cfg(not(windows))]
    let status = Command::new("/usr/bin/ditto")
        .args(["-x", "-k"])
        .arg(zip)
        .arg(work)
        .status()?;
    ensure!(status.success(), "Could not unpack the update.");
    Ok(())
}

pub struct Staged {
    work: TempDir,
    pub version: Version,
}

pub(super) fn verify(root: &Path) -> Result<()> {
    if cfg!(target_os = "macos") {
        let app = root.join(APP);
        ensure!(
            app.join(MAC_EXE).is_file()
                && [PARAKEET.file, WHISPER.file]
                    .iter()
                    .all(|f| app.join("Contents/Resources").join(f).is_file()),
            "Incomplete Mac package."
        );
        ensure!(
            Command::new("/usr/bin/codesign")
                .args(["--verify", "--strict"])
                .arg(app)
                .status()?
                .success(),
            "App verification failed."
        );
    } else {
        ensure!(
            WINDOWS_FILES.iter().all(|f| root.join(f).is_file()),
            "Incomplete Windows package."
        );
    }
    Ok(())
}

impl Staged {
    pub(super) fn new(work: TempDir, version: Version) -> Self {
        Self { work, version }
    }

    pub fn install(self) -> Result<()> {
        // Keep a backup on the same volume. Windows can rename a running
        // executable but cannot delete it until the process exits.
        let files = if cfg!(target_os = "macos") {
            &[APP][..]
        } else {
            WINDOWS_FILES
        };
        let dest = destination()?;
        replace(self.work.path(), &dest, files, || {
            if cfg!(target_os = "macos") {
                ensure!(
                    Command::new("/usr/bin/open")
                        .arg("-n")
                        .arg(dest.join(APP))
                        .status()?
                        .success(),
                    "Could not reopen the app."
                );
            } else {
                Command::new(dest.join(EXE)).current_dir(&dest).spawn()?;
            }
            Ok(())
        })
    }
}

// A portable Windows install may share its folder with unrelated files.
// Move only the known package entries and restore them on any failure.
fn replace(
    stage: &Path,
    dest: &Path,
    files: &[&str],
    launch: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let backup = tempfile::Builder::new()
        .prefix("MeetingTranscriptions-previous-")
        .tempdir_in(dest)?;
    let mut moves = Vec::new();
    let mut move_item = |from: PathBuf, to: PathBuf| -> Result<()> {
        fs::rename(&from, &to)?;
        moves.push((from, to));
        Ok(())
    };
    let result = (|| {
        for name in files {
            let path = dest.join(name);
            if path.try_exists()? {
                ensure!(
                    *name == APP || path.is_file(),
                    "Unexpected folder in the install location."
                );
                move_item(path.clone(), backup.path().join(name))?;
            }
            move_item(stage.join(name), path)?;
        }
        launch()
    })();
    if let Err(error) = result {
        let mut restored = true;
        for (from, to) in moves.into_iter().rev() {
            if fs::rename(to, from).is_err() {
                restored = false;
            }
        }
        if !restored {
            let _ = backup.keep();
            anyhow::bail!(
                "Could not restore all files. Check the MeetingTranscriptions-previous folder before reinstalling."
            );
        }
        return Err(error.context("Could not install the update. The original app was restored."));
    }
    let _ = backup.keep();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn replace_running_windows_package() -> Result<()> {
        use std::{io, process::Stdio};
        if std::env::var_os("MT_UPDATE_TEST_CHILD").is_some() {
            // Hold the executable open until the parent closes the pipe.
            io::stdin().read_line(&mut String::new())?;
            return Ok(());
        }

        let dest = tempfile::tempdir()?;
        let stage = tempfile::tempdir_in(dest.path())?;
        let input = tempfile::tempdir_in(dest.path())?;
        for file in WINDOWS_FILES {
            fs::write(input.path().join(file), "new")?;
        }
        let zip = stage.path().join("update.zip");
        assert!(
            Command::new("powershell.exe")
                .args([
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    "Compress-Archive -Path * -DestinationPath $env:MT_ZIP -ErrorAction Stop"
                ])
                .current_dir(input.path())
                .env("MT_ZIP", &zip)
                .status()?
                .success()
        );
        extract(&zip, stage.path())?;
        verify(stage.path())?;

        let exe = dest.path().join(EXE);
        fs::copy(std::env::current_exe()?, &exe)?;
        let mut child = Command::new(&exe)
            .args([
                "--exact",
                "updates::install::tests::replace_running_windows_package",
            ])
            .env("MT_UPDATE_TEST_CHILD", "1")
            .stdin(Stdio::piped())
            .spawn()?;
        replace(stage.path(), dest.path(), WINDOWS_FILES, || {
            assert!(child.try_wait()?.is_none());
            assert_eq!(fs::read(&exe)?, b"new");
            Ok(())
        })?;
        assert!(child.wait()?.success());
        Ok(())
    }

    #[test]
    fn partial_replacement_and_failed_launch_both_restore_the_old_install() {
        let root = tempfile::tempdir().unwrap();
        let dest = root.path();
        let stage = tempfile::tempdir_in(dest).unwrap();
        let files = ["model", EXE];
        for name in files {
            fs::write(dest.join(name), "previous").unwrap();
        }
        fs::write(dest.join("unrelated"), "keep").unwrap();
        fs::write(stage.path().join("model"), "new").unwrap();
        assert!(replace(stage.path(), dest, &files, || panic!("incomplete install")).is_err());
        fs::write(stage.path().join(EXE), "new").unwrap();
        assert!(
            replace(stage.path(), dest, &files, || anyhow::bail!(
                "launch failed"
            ))
            .is_err()
        );
        for name in files {
            assert_eq!(fs::read(dest.join(name)).unwrap(), b"previous");
            assert_eq!(fs::read(stage.path().join(name)).unwrap(), b"new");
        }
        replace(stage.path(), dest, &files, || {
            for name in files {
                assert_eq!(fs::read(dest.join(name))?, b"new");
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(fs::read(dest.join("unrelated")).unwrap(), b"keep");
        let backup = fs::read_dir(dest)
            .unwrap()
            .flatten()
            .find(|f| {
                f.file_name()
                    .to_string_lossy()
                    .starts_with("MeetingTranscriptions-previous-")
            })
            .unwrap();
        assert_eq!(fs::read(backup.path().join(EXE)).unwrap(), b"previous");
    }
}
