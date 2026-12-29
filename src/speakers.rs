//! Confirm active speakers and coordinate the Windows meeting integrations.
#[cfg(windows)]
use crate::{audio::Input, teams, webex::Webex};
#[cfg(windows)]
use crossbeam_channel::{Receiver, Sender};
use std::time::{Duration, Instant};
#[cfg(windows)]
use windows::Win32::{
    Foundation::HWND,
    System::Com::*,
    UI::{Accessibility::*, WindowsAndMessaging::*},
};

#[cfg(windows)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MeetingApp {
    Teams,
    Webex,
}

#[cfg(windows)]
pub(crate) struct Meeting {
    pub app: MeetingApp,
    pub window: HWND,
    pub title: String,
    pub names: Vec<String>,
}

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
pub fn watch(tx: Sender<Input>, stop: Receiver<()>, pattern: String, webex_enabled: bool) {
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
                let webex = webex_enabled.then(|| Webex::new(&api).ok()).flatten();
                let mut was_in_meeting = false;
                let mut window = HWND::default();
                let mut app = None;
                let mut title = String::new();
                let mut last_seen = None::<Instant>;
                let mut speakers = SpeakerTracker::default();
                while stop
                    .recv_timeout(POLL_INTERVAL)
                    .is_err_and(|e| e.is_timeout())
                {
                    let meeting =
                        read(&api, &pattern, webex.as_ref(), app, window).unwrap_or_default();
                    let at = Instant::now();
                    let mut names = Vec::new();
                    if let Some(meeting) = meeting {
                        last_seen = Some(at);
                        if meeting.window != window || meeting.title != title {
                            speakers.highlights.clear();
                            speakers.pending = None;
                            if meeting.title != title || Some(meeting.app) != app {
                                speakers.confirmed.clear();
                            }
                            app = Some(meeting.app);
                            window = meeting.window;
                            title = meeting.title;
                        }
                        names = meeting.names;
                    }
                    let in_meeting = last_seen.is_some_and(|seen| at - seen < HIGHLIGHT_GRACE);
                    if !in_meeting && was_in_meeting {
                        window = HWND::default();
                        app = None;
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
fn read(
    api: &IUIAutomation,
    pattern: &str,
    webex: Option<&Webex>,
    previous_app: Option<MeetingApp>,
    previous: HWND,
) -> windows::core::Result<Option<Meeting>> {
    // SAFETY: called only by watch in its initialized COM apartment.
    unsafe {
        let foreground = GetAncestor(GetForegroundWindow(), GA_ROOT);
        let webex = webex.and_then(|reader| reader.read(api, foreground).unwrap_or_default());
        let prefix = pattern.trim_end_matches('*');
        // A visible Webex meeting can be polled without walking the UIA
        // desktop. Check Teams when its window is focused or was in use.
        if pattern.is_empty()
            || webex.as_ref().is_some_and(|meeting| {
                meeting.window == foreground
                    || (previous_app != Some(MeetingApp::Teams)
                        && !teams::has_meeting_caption(foreground, prefix))
            })
        {
            return Ok(webex);
        }
        let all = api.CreateTrueCondition()?;
        let windows = api.GetRootElement()?.FindAll(TreeScope_Children, &all)?;
        let teams = teams::read(&windows, &all, foreground, prefix).unwrap_or_default();
        Ok(match (teams, webex) {
            (Some(teams), Some(webex))
                if teams.window != foreground && teams.window != previous =>
            {
                Some(webex)
            }
            (teams, webex) => teams.or(webex),
        })
    }
}
