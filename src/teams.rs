//! Teams speaker detection from compact view and gallery highlights.
use crate::speakers::{Meeting, MeetingApp};
use windows::Win32::{
    Foundation::{HWND, POINT, RECT},
    Graphics::Gdi::*,
    UI::{Accessibility::*, WindowsAndMessaging::*},
};

const TITLE_SUFFIX: &str = " | Microsoft Teams";

pub(crate) fn has_meeting_caption(hwnd: HWND, prefix: &str) -> bool {
    let mut caption = [0; 512];
    // SAFETY: GetWindowTextW only writes to the provided buffer.
    let len = unsafe { GetWindowTextW(hwnd, &mut caption) };
    let caption = String::from_utf16_lossy(&caption[..len as usize]);
    caption.ends_with(TITLE_SUFFIX) || (!prefix.is_empty() && caption.starts_with(prefix))
}

pub(crate) fn read(
    windows: &IUIAutomationElementArray,
    all: &IUIAutomationCondition,
    foreground: HWND,
    prefix: &str,
) -> windows::core::Result<Option<Meeting>> {
    // SAFETY: called only by watch in its initialized COM apartment.
    unsafe {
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
            let full_window = title.ends_with(TITLE_SUFFIX)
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
                .trim_end_matches(TITLE_SUFFIX)
                .trim_matches([' ', '-', '|'])
                .to_string();
            let Ok(items) = window.FindAll(TreeScope_Descendants, all) else {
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
                return Ok(Some(Meeting {
                    app: MeetingApp::Teams,
                    window: hwnd,
                    title: meeting,
                    names,
                }));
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
            return Ok(Some(Meeting {
                app: MeetingApp::Teams,
                window: hwnd,
                title: meeting,
                names,
            }));
        }
        Ok(None)
    }
}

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
