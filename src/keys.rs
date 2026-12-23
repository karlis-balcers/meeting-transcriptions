//! API keys saved in the macOS Keychain or Windows Credential Manager. Both
//! belong to the user account, so the app needs no installer or signature.
//! Each key belongs to one server and is never sent to another.

use anyhow::{Context, Result, ensure};
use std::{collections::BTreeMap, sync::Mutex};

pub const STORE: &str = if cfg!(target_os = "macos") {
    "macOS Keychain"
} else if cfg!(windows) {
    "Windows Credential Manager"
} else {
    "the system keychain"
};

enum Key {
    Missing,
    // Only its presence is known. macOS can ask for permission to read it.
    Saved,
    Read(String),
    // Kept so that every clip does not ask for permission again.
    Failed(String),
}

static KEYS: Mutex<BTreeMap<String, Key>> = Mutex::new(BTreeMap::new());
// Held while macOS asks for permission. KEYS is not, so the window stays usable.
static READING: Mutex<()> = Mutex::new(());

/// Fast, and never asks for permission.
pub fn saved(server: &str) -> bool {
    let mut keys = KEYS.lock().unwrap();
    let key = keys.entry(server.to_owned()).or_insert_with(|| {
        if store::exists(server).unwrap_or(false) {
            Key::Saved
        } else {
            Key::Missing
        }
    });
    !matches!(key, Key::Missing)
}

/// Can wait for the user to give permission, so call it off the render thread.
pub fn read(server: &str) -> Result<Option<String>> {
    if !saved(server) {
        return Ok(None);
    }
    let _reading = READING.lock().unwrap();
    if !matches!(KEYS.lock().unwrap().get(server), Some(Key::Saved)) {
        return known(server);
    }
    let key = match store::read(server) {
        Ok(key) => Key::Read(key),
        Err(e) => Key::Failed(format!("Could not read the API key from {STORE}: {e:#}")),
    };
    // The key can be replaced or removed while macOS asks for permission.
    if let Some(entry @ Key::Saved) = KEYS.lock().unwrap().get_mut(server) {
        *entry = key;
    }
    known(server)
}

fn known(server: &str) -> Result<Option<String>> {
    match KEYS.lock().unwrap().get(server) {
        Some(Key::Read(key)) => Ok(Some(key.clone())),
        Some(Key::Failed(e)) => Err(anyhow::anyhow!("{e}")),
        _ => Ok(None),
    }
}

/// Ask again after the user denied access, for example on a new recording.
pub fn retry() {
    for key in KEYS.lock().unwrap().values_mut() {
        if matches!(key, Key::Failed(_)) {
            *key = Key::Saved;
        }
    }
}

pub fn check(key: &str) -> Result<&str> {
    let key = key.trim();
    // Windows stores up to 2560 bytes.
    ensure!(
        !key.is_empty() && key.len() <= 2048 && key.chars().all(|c| c.is_ascii_graphic()),
        "This does not look like an API key. Paste it again."
    );
    Ok(key)
}

pub fn save(server: &str, key: &str) -> Result<()> {
    let key = check(key)?;
    store::save(server, key).with_context(|| format!("Could not save the API key in {STORE}"))?;
    set(server, Key::Read(key.to_owned()));
    Ok(())
}

pub fn remove(server: &str) -> Result<()> {
    store::remove(server).with_context(|| format!("Could not remove the API key from {STORE}"))?;
    set(server, Key::Missing);
    Ok(())
}

fn set(server: &str, key: Key) {
    KEYS.lock().unwrap().insert(server.to_owned(), key);
}

// Tests never touch the real keys of the person who runs them.
#[cfg(test)]
use memory as store;
#[cfg(not(test))]
use system as store;

#[cfg(target_os = "macos")]
mod system {
    use anyhow::Result;
    use security_framework::{
        item::{ItemClass, ItemSearchOptions},
        passwords::{delete_generic_password, generic_password, set_generic_password},
        passwords_options::PasswordOptions,
    };

    const SERVICE: &str = "MeetingTranscriptions";
    const NOT_FOUND: i32 = -25300; // errSecItemNotFound

    pub fn exists(server: &str) -> Result<bool> {
        // Attributes alone need no permission, unlike the key itself.
        let found = ItemSearchOptions::new()
            .class(ItemClass::generic_password())
            .service(SERVICE)
            .account(server)
            .load_attributes(true)
            .search();
        match found {
            Ok(items) => Ok(!items.is_empty()),
            Err(e) if e.code() == NOT_FOUND => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    pub fn read(server: &str) -> Result<String> {
        let key = generic_password(PasswordOptions::new_generic_password(SERVICE, server))?;
        Ok(String::from_utf8(key)?)
    }

    pub fn save(server: &str, key: &str) -> Result<()> {
        // An update changes the ad hoc signature, and only the version that
        // created an item can change it without asking. Create a new item.
        remove(server)?;
        Ok(set_generic_password(SERVICE, server, key.as_bytes())?)
    }

    pub fn remove(server: &str) -> Result<()> {
        match delete_generic_password(SERVICE, server) {
            Err(e) if e.code() != NOT_FOUND => Err(e.into()),
            _ => Ok(()),
        }
    }
}

#[cfg(windows)]
mod system {
    use anyhow::Result;
    use windows::{
        Win32::{
            Foundation::ERROR_NOT_FOUND,
            Security::Credentials::{
                CRED_PERSIST_LOCAL_MACHINE, CRED_TYPE_GENERIC, CREDENTIALW, CredDeleteW, CredFree,
                CredReadW, CredWriteW,
            },
        },
        core::{HSTRING, PWSTR},
    };

    fn target(server: &str) -> HSTRING {
        format!("MeetingTranscriptions:{server}").into()
    }

    fn find(server: &str) -> windows::core::Result<Vec<u8>> {
        let mut found = std::ptr::null_mut();
        // SAFETY: On success Windows returns one credential, which stays valid
        // until CredFree. Its key is copied before that.
        unsafe {
            CredReadW(&target(server), CRED_TYPE_GENERIC, None, &mut found)?;
            let key = &*found;
            let key = if key.CredentialBlob.is_null() {
                vec![]
            } else {
                std::slice::from_raw_parts(key.CredentialBlob, key.CredentialBlobSize as usize)
                    .to_vec()
            };
            CredFree(found.cast());
            Ok(key)
        }
    }

    pub fn exists(server: &str) -> Result<bool> {
        match find(server) {
            Ok(_) => Ok(true),
            Err(e) if e.code() == ERROR_NOT_FOUND.to_hresult() => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    pub fn read(server: &str) -> Result<String> {
        Ok(String::from_utf8(find(server)?)?)
    }

    pub fn save(server: &str, key: &str) -> Result<()> {
        let mut target: Vec<u16> = target(server).to_vec();
        target.push(0);
        let mut user: Vec<u16> = "API key\0".encode_utf16().collect();
        let mut key = key.as_bytes().to_vec();
        let credential = CREDENTIALW {
            Type: CRED_TYPE_GENERIC,
            TargetName: PWSTR(target.as_mut_ptr()),
            CredentialBlobSize: key.len() as u32,
            CredentialBlob: key.as_mut_ptr(),
            // Stays on this computer, also with roaming profiles.
            Persist: CRED_PERSIST_LOCAL_MACHINE,
            UserName: PWSTR(user.as_mut_ptr()),
            ..Default::default()
        };
        // SAFETY: The buffers outlive the call, and Windows copies them.
        Ok(unsafe { CredWriteW(&credential, 0) }?)
    }

    pub fn remove(server: &str) -> Result<()> {
        // SAFETY: The name is a valid string for the duration of the call.
        match unsafe { CredDeleteW(&target(server), CRED_TYPE_GENERIC, None) } {
            Err(e) if e.code() != ERROR_NOT_FOUND.to_hresult() => Err(e.into()),
            _ => Ok(()),
        }
    }
}

// Development builds on other systems.
#[cfg(not(any(target_os = "macos", windows, test)))]
mod system {
    use anyhow::{Result, bail};

    pub fn exists(_: &str) -> Result<bool> {
        Ok(false)
    }
    pub fn read(_: &str) -> Result<String> {
        bail!("Not supported on this system.")
    }
    pub fn save(_: &str, _: &str) -> Result<()> {
        bail!("Not supported on this system. Use an environment variable.")
    }
    pub fn remove(_: &str) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
pub mod memory {
    use anyhow::{Context, Result, ensure};
    use std::{collections::BTreeMap, sync::Mutex};

    pub static ITEMS: Mutex<BTreeMap<String, String>> = Mutex::new(BTreeMap::new());

    pub fn exists(server: &str) -> Result<bool> {
        Ok(ITEMS.lock().unwrap().contains_key(server))
    }
    pub fn read(server: &str) -> Result<String> {
        let items = ITEMS.lock().unwrap();
        let key = items.get(server).context("Missing key")?;
        ensure!(key != "denied", "User denied access.");
        Ok(key.clone())
    }
    pub fn save(server: &str, key: &str) -> Result<()> {
        ensure!(!server.contains("unavailable"), "The keychain is locked.");
        ITEMS.lock().unwrap().insert(server.into(), key.into());
        Ok(())
    }
    pub fn remove(server: &str) -> Result<()> {
        ITEMS.lock().unwrap().remove(server);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_can_be_saved_replaced_and_removed() {
        let server = "https://saved.invalid";
        assert!(!saved(server) && read(server).unwrap().is_none());
        for invalid in ["", "  ", "two words", "atslēga", &"x".repeat(2049)] {
            assert!(save(server, invalid).is_err());
        }
        save(server, " first\n").unwrap();
        save(server, "second").unwrap();
        assert_eq!(read(server).unwrap().as_deref(), Some("second"));
        assert_eq!(memory::read(server).unwrap(), "second");
        remove(server).unwrap();
        assert!(!saved(server) && !memory::exists(server).unwrap());
        assert!(save("https://unavailable.invalid", "key").is_err());
        assert!(!saved("https://unavailable.invalid"));
    }

    #[test]
    fn denied_access_is_reported_once_and_can_be_retried() {
        let server = "https://denied.invalid";
        memory::save(server, "denied").unwrap();
        assert!(saved(server));
        assert!(read(server).unwrap_err().to_string().contains("denied"));
        // Allowed in the meantime, but nothing asks until a new attempt.
        memory::save(server, "key").unwrap();
        assert!(saved(server) && read(server).is_err());
        retry();
        assert_eq!(read(server).unwrap().as_deref(), Some("key"));
    }

    #[cfg(any(target_os = "macos", windows))]
    #[test]
    fn the_system_store_works_for_an_app_that_is_not_installed() {
        let server = format!("https://test-{}.invalid", std::process::id());
        assert!(!system::exists(&server).unwrap());
        assert!(system::read(&server).is_err());
        for key in ["first", "second"] {
            system::save(&server, key).unwrap();
            assert!(system::exists(&server).unwrap());
            assert_eq!(system::read(&server).unwrap(), key);
        }
        system::remove(&server).unwrap();
        system::remove(&server).unwrap();
        assert!(!system::exists(&server).unwrap());
    }
}
