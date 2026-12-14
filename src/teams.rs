//! Best-effort compact-view speaker detection. COM stays on its own thread.
use crate::audio::Input;
use crossbeam_channel::{Receiver, Sender};
use std::time::Duration;
use windows::Win32::{System::Com::*, UI::Accessibility::*};

pub fn watch(tx: Sender<Input>, stop: Receiver<()>, pattern: String) {
    std::thread::spawn(move || {
        // SAFETY: this new thread owns the COM apartment and drops all UIA
        // objects before uninitializing it. No COM pointer crosses threads.
        unsafe {
            if CoInitializeEx(None, COINIT_MULTITHREADED).is_err() {
                return;
            }
            if let Ok(api) =
                CoCreateInstance::<_, IUIAutomation>(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
            {
                let mut last = (String::new(), String::new());
                while stop
                    .recv_timeout(Duration::from_millis(300))
                    .is_err_and(|e| e.is_timeout())
                {
                    let current = read(&api, pattern.trim_end_matches('*')).unwrap_or_default();
                    if current != last {
                        last = current.clone();
                        if tx.send(Input::Speaker(current.0, current.1)).is_err() {
                            break;
                        }
                    }
                }
            }
            CoUninitialize();
        }
    });
}

fn read(api: &IUIAutomation, prefix: &str) -> windows::core::Result<(String, String)> {
    // SAFETY: called only by watch in its initialized COM apartment.
    unsafe {
        let all = api.CreateTrueCondition()?;
        let windows = api.GetRootElement()?.FindAll(TreeScope_Children, &all)?;
        for i in 0..windows.Length()? {
            let Ok(window) = windows.GetElement(i) else {
                continue;
            };
            let title = window.CurrentName().unwrap_or_default().to_string();
            if prefix.is_empty() || !title.starts_with(prefix) {
                continue;
            }
            let meeting = title
                .trim_start_matches(prefix)
                .trim_end_matches(" | Microsoft Teams")
                .trim_matches([' ', '-', '|'])
                .to_string();
            let items = window.FindAll(TreeScope_Descendants, &all)?;
            for j in 0..items.Length()? {
                let item = items.GetElement(j)?;
                if item.CurrentControlType()? != UIA_MenuItemControlTypeId {
                    continue;
                }
                let label = item.CurrentName()?.to_string();
                if label.contains("video is on") || label.contains(", Context menu is available") {
                    let mut parts = label
                        .split(',')
                        .next()
                        .unwrap_or_default()
                        .split_whitespace();
                    let mut name = parts.next().unwrap_or_default().to_string();
                    if let Some(initial) = parts
                        .next()
                        .and_then(|word| word.chars().next())
                        .filter(|c| *c != '(')
                    {
                        name.push(' ');
                        name.push(initial);
                    }
                    return Ok((name, meeting));
                }
            }
            return Ok((String::new(), meeting));
        }
    }
    Ok(Default::default())
}
