//! Best-effort Teams speaker detection. COM stays on its own thread.
#[cfg(windows)]
use crate::audio::Input;
#[cfg(windows)]
use crossbeam_channel::{Receiver, Sender};
use std::time::{Duration, Instant};
#[cfg(windows)]
use windows::Win32::{
    Foundation::{HWND, POINT, RECT},
    Graphics::Gdi::*,
    System::Com::*,
    UI::{Accessibility::*, WindowsAndMessaging::*},
};

const HIGHLIGHT_GRACE: Duration = Duration::from_secs(1);
const NAMED_CONFIRMATION: Duration = Duration::from_millis(300);
#[cfg(windows)]
const POLL_INTERVAL: Duration = Duration::from_millis(150);

#[derive(Default)]
pub(crate) struct SpeakerTracker {
    // Each group contains highlights first seen in the same poll.
    highlights: Vec<Vec<(String, Instant)>>,
    confirmed: String,
    pending: Option<(String, Instant, usize)>,
}

impl SpeakerTracker {
    // While confirming a name, keep playback buffered from the first sighting.
    // The confirming poll must use that same time, even if UI Automation is slow.
    pub fn update(&mut self, names: &[String], now: Instant) -> (&str, Instant) {
        for group in &mut self.highlights {
            group.retain_mut(|(name, seen)| {
                if names.contains(name) {
                    *seen = now;
                    return true;
                }
                now.duration_since(*seen) < HIGHLIGHT_GRACE
            });
        }
        self.highlights.retain(|group| !group.is_empty());
        let new: Vec<_> = names
            .iter()
            .filter(|name| {
                !self
                    .highlights
                    .iter()
                    .flatten()
                    .any(|(seen, _)| seen == *name)
            })
            .map(|name| (name.clone(), now))
            .collect();
        if !new.is_empty() {
            self.highlights.push(new);
        }

        // Brief misses preserve the highlight's order. Only highlights seen
        // in this poll can be candidates for a speaker change.
        let candidate = self
            .highlights
            .iter()
            .rev()
            .find_map(|group| {
                let mut visible = group.iter().filter(|(name, _)| names.contains(name));
                let (name, _) = visible.next()?;
                Some(if visible.next().is_none() {
                    name.as_str()
                } else {
                    ""
                })
            })
            .unwrap_or_default();
        let confirmation = if candidate.is_empty() {
            HIGHLIGHT_GRACE
        } else {
            NAMED_CONFIRMATION
        };
        let mut at = now;
        match &mut self.pending {
            _ if candidate == self.confirmed => self.pending = None,
            Some((name, since, samples)) if name == candidate => {
                if !name.is_empty() {
                    at = *since;
                }
                *samples += 1;
                if *samples >= 3 && now.duration_since(*since) >= confirmation {
                    self.confirmed.clone_from(name);
                    self.pending = None;
                }
            }
            _ => self.pending = Some((candidate.to_owned(), now, 1)),
        }
        (&self.confirmed, at)
    }
}

#[cfg(windows)]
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
                let mut was_in_meeting = false;
                let mut window = HWND::default();
                let mut title = String::new();
                let mut last_seen = None::<Instant>;
                let mut speakers = SpeakerTracker::default();
                while stop
                    .recv_timeout(POLL_INTERVAL)
                    .is_err_and(|e| e.is_timeout())
                {
                    let (hwnd, meeting, names) =
                        read(&api, pattern.trim_end_matches('*')).unwrap_or_default();
                    let at = Instant::now();
                    if !hwnd.is_invalid() {
                        last_seen = Some(at);
                    }
                    if !hwnd.is_invalid() && (hwnd != window || meeting != title) {
                        window = hwnd;
                        speakers.highlights.clear();
                        speakers.pending = None;
                        if meeting != title {
                            speakers.confirmed.clear();
                            title = meeting;
                        }
                    }
                    let in_meeting = last_seen.is_some_and(|seen| at - seen < HIGHLIGHT_GRACE);
                    if !in_meeting && was_in_meeting {
                        window = HWND::default();
                        speakers = SpeakerTracker::default();
                    }
                    let (name, at) = speakers.update(&names, at);
                    // Even an unchanged poll tells capture how far it can
                    // safely advance without consuming the next speaker.
                    if (in_meeting || was_in_meeting)
                        && tx
                            .send(Input::Speaker {
                                name: name.to_owned(),
                                title: title.clone(),
                                in_meeting,
                                at,
                            })
                            .is_err()
                    {
                        break;
                    }
                    was_in_meeting = in_meeting;
                }
            }
            CoUninitialize();
        }
    });
}

#[cfg(windows)]
fn read(api: &IUIAutomation, prefix: &str) -> windows::core::Result<(HWND, String, Vec<String>)> {
    // SAFETY: called only by watch in its initialized COM apartment.
    unsafe {
        let all = api.CreateTrueCondition()?;
        let windows = api.GetRootElement()?.FindAll(TreeScope_Children, &all)?;
        let foreground = GetAncestor(GetForegroundWindow(), GA_ROOT);
        let mut gallery = None;
        let mut gallery_count = 0;
        for i in 0..windows.Length()? {
            let Ok(window) = windows.GetElement(i) else {
                continue;
            };
            let title = window.CurrentName().unwrap_or_default().to_string();
            let Ok(hwnd) = window.CurrentNativeWindowHandle() else {
                continue;
            };
            if hwnd.is_invalid() || IsIconic(hwnd).as_bool() {
                continue;
            }
            let full_window = title.ends_with(" | Microsoft Teams")
                && window
                    .CurrentClassName()
                    .is_ok_and(|class| class == "TeamsWebView")
                && !title.starts_with("Meeting compact view");
            let compact = !full_window && !prefix.is_empty() && title.starts_with(prefix);
            if !compact && !full_window {
                continue;
            }
            let meeting = if compact {
                title.trim_start_matches(prefix)
            } else {
                &title
            };
            let meeting = meeting
                .trim_end_matches(" | Microsoft Teams")
                .trim_matches([' ', '-', '|'])
                .to_string();
            let Ok(items) = window.FindAll(TreeScope_Descendants, &all) else {
                continue;
            };
            let mut in_call = false;
            let mut tiles = Vec::new();
            for j in 0..items.Length()? {
                let Ok(item) = items.GetElement(j) else {
                    continue;
                };
                if item
                    .CurrentControlType()
                    .is_ok_and(|kind| kind == UIA_ButtonControlTypeId)
                    && item
                        .CurrentAutomationId()
                        .is_ok_and(|id| id == "hangup-button")
                {
                    in_call = true;
                }
                if !item
                    .CurrentControlType()
                    .is_ok_and(|kind| kind == UIA_MenuItemControlTypeId)
                    || !item
                        .CurrentIsOffscreen()
                        .is_ok_and(|offscreen| !offscreen.as_bool())
                {
                    continue;
                }
                let label = item.CurrentName().unwrap_or_default().to_string();
                let Some((name, details)) = label.split_once(", ") else {
                    continue;
                };
                let participant = details.ends_with("Context menu is available");
                if name.is_empty()
                    || (!participant && !(compact && details.contains("video is on")))
                    || details
                        .split(", ")
                        .any(|part| part.eq_ignore_ascii_case("muted"))
                {
                    continue;
                }
                if let Ok(rect) = item.CurrentBoundingRectangle() {
                    tiles.push((name.to_owned(), rect));
                }
            }
            if compact {
                // Compact view has a single speaker tile in the supported layout.
                let names = match tiles.as_slice() {
                    [(name, _)] => vec![name.clone()],
                    _ => Vec::new(),
                };
                return Ok((hwnd, meeting, names));
            }
            if in_call {
                gallery_count += 1;
                if gallery.is_none() || hwnd == foreground {
                    gallery = Some((hwnd, meeting, tiles));
                }
            }
        }
        if let Some((hwnd, meeting, tiles)) = gallery
            && (gallery_count == 1 || hwnd == foreground)
        {
            let mut names = Vec::new();
            for (name, rect) in tiles {
                if !names.contains(&name) && has_speaker_border(hwnd, rect) {
                    names.push(name);
                }
            }
            return Ok((hwnd, meeting, names));
        }
        Ok(Default::default())
    }
}

#[cfg(windows)]
fn has_speaker_border(hwnd: HWND, rect: RECT) -> bool {
    let width = rect.right.saturating_sub(rect.left);
    let height = rect.bottom.saturating_sub(rect.top);
    if !(50..=8192).contains(&width) || !(40..=8192).contains(&height) {
        return false;
    }
    // SAFETY: GDI resources are owned on this thread. Restore the selected
    // bitmap before deleting it and release the desktop DC before returning.
    unsafe {
        let screen = GetDC(None);
        if screen.is_invalid() {
            return false;
        }
        let memory = CreateCompatibleDC(Some(screen));
        let bitmap = CreateCompatibleBitmap(screen, width, height);
        let mut matched = false;
        if !memory.is_invalid() && !bitmap.is_invalid() {
            let previous = SelectObject(memory, bitmap.into());
            if !previous.is_invalid() {
                if BitBlt(
                    memory,
                    0,
                    0,
                    width,
                    height,
                    Some(screen),
                    rect.left,
                    rect.top,
                    SRCCOPY,
                )
                .is_ok()
                {
                    matched = (0..4)
                        .filter(|&edge| border_edge_matches(memory, hwnd, rect, edge))
                        .take(3)
                        .count()
                        == 3;
                }
                let _ = SelectObject(memory, previous);
            }
        }
        if !bitmap.is_invalid() {
            let _ = DeleteObject(bitmap.into());
        }
        if !memory.is_invalid() {
            let _ = DeleteDC(memory);
        }
        ReleaseDC(None, screen);
        matched
    }
}

#[cfg(windows)]
fn border_edge_matches(memory: HDC, hwnd: HWND, rect: RECT, edge: usize) -> bool {
    let width = rect.right - rect.left;
    let height = rect.bottom - rect.top;
    // Sample the middle 60% to avoid rounded corners and require three edges
    // so a purple patch inside a video or a single line does not count.
    (0..10).any(|offset| {
        (1..=15)
            .filter(|sample| {
                let x = width * (16 + 3 * sample) / 80;
                let y = height * (16 + 3 * sample) / 80;
                let (x, y) = match edge {
                    0 => (x, offset),
                    1 => (x, height - 1 - offset),
                    2 => (offset, y),
                    _ => (width - 1 - offset, y),
                };
                // SAFETY: memory contains a bitmap the caller selected for rect.
                unsafe {
                    let color = GetPixel(memory, x, y).0;
                    let near_purple =
                        |shift, channel: u8| ((color >> shift) as u8).abs_diff(channel) <= 4;
                    near_purple(0, 0x5b)
                        && near_purple(8, 0x5f)
                        && near_purple(16, 0xc7)
                        && GetAncestor(
                            WindowFromPoint(POINT {
                                x: rect.left + x,
                                y: rect.top + y,
                            }),
                            GA_ROOT,
                        ) == hwnd
                }
            })
            .take(13)
            .count()
            == 13
    })
}
