//! Active speakers from the Windows Webex meeting window's accessible tiles.
#[cfg(windows)]
use crate::speakers::{Meeting, MeetingApp};
#[cfg(windows)]
use windows::{
    Win32::{
        Foundation::{HWND, LPARAM},
        System::Variant::VARIANT,
        UI::{Accessibility::*, WindowsAndMessaging::*},
    },
    core::BOOL,
};

#[cfg(windows)]
pub(crate) struct Webex {
    quick_view: IUIAutomationCondition,
    controls: IUIAutomationCondition,
    cache: IUIAutomationCacheRequest,
}

#[cfg(windows)]
const LEAVE_BUTTON: &str = "Main_CallStripButton_End";
#[cfg(windows)]
const VIDEO_TILE_PREFIX: &str = "VideoPip_";

#[cfg(windows)]
impl Webex {
    pub fn new(api: &IUIAutomation) -> windows::core::Result<Self> {
        // SAFETY: the watcher owns these objects in its COM apartment.
        unsafe {
            let quick_view =
                api.CreatePropertyCondition(UIA_ClassNamePropertyId, &VARIANT::from("WQuickView"))?;
            let tile = api.CreatePropertyConditionEx(
                UIA_ClassNamePropertyId,
                &VARIANT::from(VIDEO_TILE_PREFIX),
                PropertyConditionFlags_MatchSubstring,
            )?;
            let leave = api.CreatePropertyCondition(
                UIA_AutomationIdPropertyId,
                &VARIANT::from(LEAVE_BUTTON),
            )?;
            let controls = api.CreateOrCondition(&tile, &leave)?;
            let cache = api.CreateCacheRequest()?;
            cache.SetTreeFilter(&api.RawViewCondition()?)?;
            cache.SetAutomationElementMode(AutomationElementMode_None)?;
            for property in [
                UIA_AutomationIdPropertyId,
                UIA_ClassNamePropertyId,
                UIA_IsOffscreenPropertyId,
                UIA_NamePropertyId,
            ] {
                cache.AddProperty(property)?;
            }
            Ok(Self {
                quick_view,
                controls,
                cache,
            })
        }
    }

    pub fn read(
        &self,
        api: &IUIAutomation,
        foreground: HWND,
    ) -> windows::core::Result<Option<Meeting>> {
        // SAFETY: the watcher calls this in the apartment that created the reader.
        unsafe {
            let mut meeting = None;
            let mut count = 0;
            let mut candidates = Vec::<HWND>::new();
            // Enumerating the entire UIA desktop can block on unrelated apps.
            EnumWindows(
                Some(collect_qt_windows),
                LPARAM((&mut candidates as *mut Vec<HWND>) as isize),
            )?;
            for hwnd in candidates {
                let Ok(root) = api.ElementFromHandle(hwnd) else {
                    continue;
                };
                if !root
                    .CurrentClassName()
                    .is_ok_and(|class| class == "CallWindowDialog")
                {
                    continue;
                }
                // The Qt child views contain the call strip and video tiles.
                // Other descendants can repeat the title bar many times.
                let Ok(views) = root.FindAll(TreeScope_Children, &self.quick_view) else {
                    continue;
                };
                let mut in_call = false;
                let mut names = Vec::new();
                for j in 0..views.Length()? {
                    let Ok(view) = views.GetElement(j) else {
                        continue;
                    };
                    let Ok(items) =
                        view.FindAllBuildCache(TreeScope_Descendants, &self.controls, &self.cache)
                    else {
                        continue;
                    };
                    for k in 0..items.Length()? {
                        let Ok(item) = items.GetElement(k) else {
                            continue;
                        };
                        if item.CachedAutomationId().is_ok_and(|id| id == LEAVE_BUTTON) {
                            in_call = true;
                        } else if item
                            .CachedIsOffscreen()
                            .is_ok_and(|offscreen| !offscreen.as_bool())
                            && item
                                .CachedClassName()
                                .is_ok_and(|class| class.to_string().starts_with(VIDEO_TILE_PREFIX))
                        {
                            let label = item.CachedName().unwrap_or_default().to_string();
                            if let Some(name) = speaking_name(&label)
                                && !names.iter().any(|seen| seen == name)
                            {
                                names.push(name.to_owned());
                            }
                        }
                    }
                }
                if !in_call {
                    continue;
                }
                let title = root.CurrentName().unwrap_or_default().to_string();
                let meeting_window = Meeting {
                    app: MeetingApp::Webex,
                    window: hwnd,
                    title,
                    names,
                };
                if hwnd == foreground {
                    return Ok(Some(meeting_window));
                }
                count += 1;
                meeting = Some(meeting_window);
            }
            Ok(meeting.filter(|_| count == 1))
        }
    }
}

#[cfg(windows)]
unsafe extern "system" fn collect_qt_windows(hwnd: HWND, data: LPARAM) -> BOOL {
    // SAFETY: EnumWindows runs the callback synchronously with a pointer to
    // the candidate list. Only this callback accesses the list during the call.
    unsafe {
        let mut class = [0; 128];
        if IsWindowVisible(hwnd).as_bool()
            && !IsIconic(hwnd).as_bool()
            && GetClassNameW(hwnd, &mut class) >= 2
            && class.starts_with(&[b'Q' as u16, b't' as u16])
        {
            let candidates = &mut *(data.0 as *mut Vec<HWND>);
            candidates.push(hwnd);
        }
    }
    BOOL(1)
}

fn speaking_name(label: &str) -> Option<&str> {
    // Work back from the status fields so punctuation in a name is preserved.
    let (name_and_status, video) = label.rsplit_once(", Video ")?;
    let state = video.split(", ").next()?;
    if !matches!(state, "on" | "off") {
        return None;
    }
    let name = name_and_status.strip_suffix(", Speaking")?.trim();
    (!name.is_empty() && !name.ends_with(", Muted")).then_some(name)
}

#[cfg(test)]
mod tests {
    use super::speaking_name;

    #[test]
    fn reads_current_speaker_from_webex_tile() {
        for (label, expected) in [
            (
                "Alex Rivera, Speaking, Video on, List item",
                Some("Alex Rivera"),
            ),
            (
                "Taylor, Sam, Speaking, Video off, List item",
                Some("Taylor, Sam"),
            ),
            ("Speaking, Video on, List item", None),
            ("Sam Taylor, Video on, List item", None),
            ("Sam Taylor, Muted, Video off, List item", None),
            ("Sam Taylor, Muted, Speaking, Video off, List item", None),
            ("Sam Taylor, Not speaking, Video off, List item", None),
        ] {
            assert_eq!(speaking_name(label), expected);
        }
    }
}
