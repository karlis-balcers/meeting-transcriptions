use crate::{settings::Settings, speech::RATE};
use anyhow::{Context, Result, bail, ensure};
use cpal::{
    Device, SampleFormat, Stream,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use crossbeam_channel::Sender;
use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

pub const MIC: usize = 0;
pub const SYSTEM: usize = 1;

pub enum Input {
    Frame(usize, u32, Vec<f32>, Instant),
    Fault(String),
    #[cfg(any(windows, all(test, target_os = "macos")))]
    Speaker {
        name: String,
        title: String,
        in_meeting: bool,
        at: Instant,
    },
    Mute(bool),
    Rename(String, String),
    Split,
    Reset(u64),
    Stop,
}

#[derive(Default)]
pub struct Devices {
    pub mic: Vec<String>,
    pub system: Vec<String>,
}

fn label(d: &Device) -> Option<String> {
    d.description().ok().map(|d| d.name().to_owned())
}

fn valid_output(d: &Device) -> bool {
    // CoreAudio's input builder uses a physical mic on duplex devices. Never
    // present that as system audio. WASAPI has separate render endpoints.
    !cfg!(target_os = "macos") || !d.supports_input()
}

pub fn devices() -> Result<Devices> {
    let host = cpal::default_host();
    Ok(Devices {
        mic: host.input_devices()?.filter_map(|d| label(&d)).collect(),
        system: host
            .output_devices()?
            .filter(valid_output)
            .filter_map(|d| label(&d))
            .collect(),
    })
}

pub fn open(s: &Settings, tx: &Sender<Input>) -> Result<Vec<Stream>> {
    let host = cpal::default_host();
    let mut streams = vec![];
    if s.mic {
        let d = if s.input_device_name.is_empty() {
            host.default_input_device()
        } else {
            host.input_devices()?
                .find(|d| label(d).as_ref() == Some(&s.input_device_name))
        }
        .context("Microphone unavailable. Choose another device or disable the mic.")?;
        streams.push(
            stream(d, MIC, tx).context(
                "Cannot open microphone. Check microphone permission and input selection.",
            )?,
        );
    }
    if s.system {
        let d = if s.output_device_name.is_empty() {
            host.default_output_device()
        } else {
            host.output_devices()?
                .find(|d| label(d).as_ref() == Some(&s.output_device_name))
        }
        .context("Playback device unavailable. Choose another output or disable system audio.")?;
        ensure!(
            valid_output(&d),
            "This Mac device has a shared input and output. Choose a separate playback device or disable system audio."
        );
        streams.push(stream(d,SYSTEM,tx).context("Cannot capture system audio. Check system audio recording permission or choose mic only.")?);
    }
    for stream in &streams {
        stream.play()?;
    }
    Ok(streams)
}

fn stream(device: Device, source: usize, tx: &Sender<Input>) -> Result<Stream> {
    let config = if source == MIC {
        device.default_input_config()?
    } else {
        device.default_output_config()?
    };
    let rate = config.sample_rate();
    let channels = config.channels() as usize;
    let data_tx = tx.clone();
    let error_tx = tx.clone();
    let failed = Arc::new(AtomicBool::new(false));
    let err_flag = failed.clone();
    let on_error = move |err: cpal::Error| {
        if !matches!(
            err.kind(),
            cpal::ErrorKind::Xrun | cpal::ErrorKind::RealtimeDenied
        ) && !err_flag.swap(true, Ordering::Relaxed)
        {
            let _ = error_tx.send(Input::Fault(format!("Audio device error: {err}")));
        }
    };
    macro_rules! build {
        ($sample:ty) => {{
            device.build_input_stream(
                config.into(),
                move |data: &[$sample], _| {
                    if failed.load(Ordering::Relaxed) {
                        return;
                    }
                    // Leave room for control messages without ever waiting on the audio thread.
                    if data_tx.len() >= 256 {
                        failed.store(true, Ordering::Relaxed);
                        let _ = data_tx.send(Input::Fault(
                            "Capture fell behind. Recording stopped to prevent missing audio."
                                .into(),
                        ));
                        return;
                    }
                    let at = Instant::now();
                    let mono = data
                        .chunks_exact(channels)
                        .map(|frame| {
                            frame
                                .iter()
                                .map(|v| cpal::Sample::to_sample::<f32>(*v))
                                .sum::<f32>()
                                / channels as f32
                        })
                        .collect();
                    let _ = data_tx.send(Input::Frame(source, rate, mono, at));
                },
                on_error,
                None,
            )?
        }};
    }
    Ok(match config.sample_format() {
        SampleFormat::F32 => build!(f32),
        SampleFormat::F64 => build!(f64),
        SampleFormat::I16 => build!(i16),
        SampleFormat::I32 => build!(i32),
        SampleFormat::U16 => build!(u16),
        SampleFormat::U8 => build!(u8),
        SampleFormat::I8 => build!(i8),
        SampleFormat::I24 => build!(cpal::I24),
        format => bail!("Unsupported audio format {format}"),
    })
}

pub struct Clip {
    pub source: usize,
    pub speaker: String,
    pub samples: Vec<f32>,
    pub at: f64,
    pub end: f64,
    pub duration: f64,
}

pub const FRAME: usize = RATE / 50;
const MIN_VOICE: usize = FRAME * 3;
const TEAMS_LOOKBACK: f64 = 1.;
const PAUSE_SEARCH: f64 = 0.32;
const PAUSE_FRAMES: usize = 5;
const TEAMS_HOLDBACK: f64 =
    TEAMS_LOOKBACK + PAUSE_SEARCH + (PAUSE_FRAMES * FRAME) as f64 / RATE as f64;

// Integration over each 16 kHz sample interval. Carry fractional samples across
// device callbacks so 44.1 kHz and 48 kHz sources keep their own clocks.
#[derive(Default)]
pub struct Gate {
    phase: u32,
    sum: f32,
    frame: Vec<f32>,
    lead: VecDeque<f32>,
    speech: Vec<f32>,
    start: f64,
    end: f64,
    voiced: usize,
    draft_len: usize,
    quiet: usize,
    resuming: usize,
    pub peak: f32,
    last: Option<Instant>,
    pub hold_for_teams: bool,
    held: VecDeque<(f64, Vec<f32>, f32)>,
}

impl Gate {
    pub fn push(
        &mut self,
        data: &[f32],
        rate: u32,
        now: f64,
        s: &Settings,
        mut process: impl FnMut(&mut [f32; FRAME]),
        mut emit: impl FnMut(&mut Self),
    ) {
        if data.is_empty() {
            return;
        }
        self.last = Some(Instant::now());
        for (i, &sample) in data.iter().enumerate() {
            let mut left = RATE as u32;
            while left > 0 {
                let take = left.min(rate - self.phase);
                self.sum += sample * take as f32;
                self.phase += take;
                left -= take;
                if self.phase == rate {
                    self.frame.push(self.sum / rate as f32);
                    self.sum = 0.;
                    self.phase = 0;
                    if self.frame.len() == FRAME {
                        let time = now - (data.len() - i - 1) as f64 / rate as f64;
                        process(self.frame.as_mut_slice().try_into().unwrap());
                        let rms = frame_rms(&self.frame);
                        self.peak = self.peak.max(rms);
                        let mut frame = std::mem::take(&mut self.frame);
                        if self.hold_for_teams {
                            self.held.push_back((time, frame, rms));
                        } else {
                            let ready = self.analyze(&mut frame, time, rms, s);
                            self.frame = frame;
                            if ready {
                                emit(self);
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn release_held(&mut self, through: f64, s: &Settings, mut emit: impl FnMut(&mut Self)) {
        while self.held.front().is_some_and(|(at, _, _)| *at <= through) {
            let (at, mut frame, rms) = self.held.pop_front().unwrap();
            if self.analyze(&mut frame, at, rms, s) {
                emit(self);
            }
        }
    }

    #[cfg(any(windows, test))]
    pub fn teams_boundary(&self, observed: f64, change: bool, s: &Settings) -> f64 {
        let target = observed - TEAMS_LOOKBACK;
        if !change {
            return observed - TEAMS_HOLDBACK;
        }
        // A highlight is approximate. Prefer the closest quiet interval of
        // at least 100 ms followed by speech. With no pause, use exactly 1 s.
        let mut best = target;
        let mut distance = PAUSE_SEARCH;
        let mut quiet = 0;
        for (i, &(at, _, rms)) in self.held.iter().enumerate() {
            if rms * 32768. < s.silence_threshold {
                quiet += 1;
            } else {
                if quiet >= PAUSE_FRAMES {
                    let before = self.held[i - quiet].0;
                    let after = self.held[i - 1].0;
                    let cut = target.max(before).min(after);
                    if (cut - target).abs() <= distance {
                        best = cut;
                        distance = (cut - target).abs();
                    }
                }
                quiet = 0;
            }
            if at > target + PAUSE_SEARCH && quiet == 0 {
                break;
            }
        }
        best
    }

    /// Complete a partial device callback, then drain the echo filter in
    /// 16 kHz frames. Never feed 16 kHz padding through a 44.1/48 kHz resampler.
    pub fn drain(
        &mut self,
        now: f64,
        s: &Settings,
        latency: usize,
        mut process: impl FnMut(&mut [f32; FRAME]),
    ) {
        self.phase = 0;
        self.sum = 0.;
        let partial = usize::from(!self.frame.is_empty());
        for i in (0..latency / FRAME + partial).rev() {
            self.frame.resize(FRAME, 0.);
            process(self.frame.as_mut_slice().try_into().unwrap());
            // The caller flushes once immediately after this short tail.
            let mut frame = std::mem::take(&mut self.frame);
            let rms = frame_rms(&frame);
            self.analyze(&mut frame, now - (i * FRAME) as f64 / RATE as f64, rms, s);
            self.frame = frame;
        }
    }

    fn analyze(&mut self, frame: &mut Vec<f32>, time: f64, rms: f32, s: &Settings) -> bool {
        if rms * 32768. >= s.silence_threshold {
            if self.speech.is_empty() {
                // Include the lead-in for recognition only. Timestamp the first
                // voiced frame so a pause between two clips isn't shortened.
                self.start = (time - FRAME as f64 / RATE as f64).max(0.);
                self.speech.extend(self.lead.drain(..));
            }
            // Once a pause is established, a click spanning one or two
            // frames shouldn't restart the timer. Keep the samples while
            // confirming speech, even if it starts right at the deadline.
            self.resuming += FRAME;
            if self.quiet < MIN_VOICE || self.resuming >= MIN_VOICE {
                self.end = time;
                self.voiced += std::mem::take(&mut self.resuming);
                self.quiet = 0;
            }
        } else if self.speech.is_empty() {
            self.lead.extend(frame.drain(..));
            while self.lead.len() > RATE / 5 {
                self.lead.pop_front();
            }
            return false;
        } else {
            self.quiet += FRAME + std::mem::take(&mut self.resuming);
        }
        self.speech.append(frame);
        let limit = s.record_seconds as usize * RATE;
        self.quiet >= (s.silence_duration * RATE as f32) as usize
            || self.speech.len() >= limit
            // Prefer a brief word break near the hard limit to a cut mid-word.
            || (self.speech.len() + RATE >= limit && self.quiet >= FRAME * 8 && self.resuming == 0)
    }

    pub fn idle(&self, s: &Settings) -> bool {
        // A loopback device can stop mid-pause. Count the quiet samples
        // once, then use wall time only for the missing callbacks.
        !self.speech.is_empty()
            && self.held.is_empty()
            && self.last.is_some_and(|t| {
                let gap = if self.hold_for_teams {
                    t.elapsed()
                        .saturating_sub(Duration::from_secs_f64(TEAMS_HOLDBACK))
                } else {
                    t.elapsed()
                };
                gap >= Duration::from_millis(80)
                    && gap.as_secs_f32() + self.quiet as f32 / RATE as f32 >= s.silence_duration
            })
    }

    // Snapshot only the current speaker's released audio. Keep the final
    // recognition window intact so its wording can supersede the entire draft.
    pub fn draft(&mut self) -> Option<Vec<f32>> {
        if self.speech.len() < self.draft_len + RATE || self.quiet > 0 || self.voiced < MIN_VOICE {
            return None;
        }
        self.draft_len = self.speech.len();
        Some(self.speech.clone())
    }

    pub fn flush(&mut self, source: usize, speaker: &str) -> Option<Clip> {
        self.draft_len = 0;
        let mut samples = std::mem::take(&mut self.speech);
        let resuming = std::mem::take(&mut self.resuming);
        let voiced = std::mem::take(&mut self.voiced) + resuming;
        let quiet = std::mem::take(&mut self.quiet);
        self.lead.clear();
        if voiced < MIN_VOICE {
            return None;
        }
        // Stop or the hard limit can land during a new syllable.
        if resuming == 0 {
            samples.truncate(samples.len().saturating_sub(quiet.saturating_sub(RATE / 5)));
        }
        if samples.len() < RATE {
            samples.resize(RATE, 0.);
        }
        Some(Clip {
            source,
            speaker: speaker.to_owned(),
            samples,
            at: self.start,
            end: self.end,
            duration: voiced as f64 / RATE as f64,
        })
    }
}

fn frame_rms(frame: &[f32]) -> f32 {
    (frame.iter().map(|x| x * x).sum::<f32>() / FRAME as f32).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(gate: &mut Gate, s: &Settings, level: f32, frames: usize) -> Vec<Clip> {
        let mut clips = Vec::new();
        gate.push(
            &vec![level; FRAME * frames],
            RATE as u32,
            0.,
            s,
            |_| {},
            |g| clips.extend(g.flush(SYSTEM, "Remote")),
        );
        clips
    }

    #[test]
    fn brief_clicks_do_not_postpone_a_pause_but_resumed_speech_does() {
        let s = Settings {
            silence_duration: 1.,
            ..Default::default()
        };
        let mut gate = Gate::default();
        // A word starts just before the first one-second pause would expire.
        for (level, frames) in [(0.1, 25), (0., 49), (0.1, 25), (0., 24), (0.2, 2), (0., 23)] {
            assert!(feed(&mut gate, &s, level, frames).is_empty());
        }
        let clips = feed(&mut gate, &s, 0., 1);
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].duration, 1.);
        assert_eq!(clips[0].samples.len(), FRAME * (25 + 49 + 25 + 10));
        assert!(feed(&mut gate, &s, 0., 100).is_empty());
    }

    #[test]
    fn playback_going_idle_counts_the_quiet_audio_already_received() {
        let s = Settings {
            silence_duration: 2.,
            ..Default::default()
        };
        let mut gate = Gate::default();
        assert!(feed(&mut gate, &s, 0.1, 25).is_empty());
        assert!(feed(&mut gate, &s, 0., 75).is_empty());
        // WASAPI can stop delivering buffers when playback ends.
        gate.last = Some(Instant::now() - Duration::from_millis(300));
        assert!(!gate.idle(&s));
        gate.last = Some(Instant::now() - Duration::from_millis(510));
        assert!(gate.idle(&s));
        assert_eq!(gate.flush(SYSTEM, "Remote").unwrap().duration, 0.5);
        assert!(!gate.idle(&s));
    }

    #[test]
    fn resamples_split_callbacks_and_flushes_on_silence() {
        for rate in [8000, 16000, 44100, 48000] {
            let mut gate = Gate::default();
            let mut clips = vec![];
            let s = Settings::default();
            for level in [0., 0.15, 0.] {
                for data in vec![level; rate as usize].chunks(137) {
                    gate.push(
                        data,
                        rate,
                        2.,
                        &s,
                        |_| {},
                        |g| clips.extend(g.flush(MIC, "Me")),
                    );
                }
            }
            assert_eq!(clips.len(), 1);
            assert_eq!(clips[0].duration, 1.);
            assert_eq!(clips[0].samples.len(), RATE * 14 / 10);
            assert!(gate.flush(MIC, "Me").is_none());
        }
    }
    #[test]
    fn a_short_gap_near_the_limit_preserves_the_next_word_and_resets_the_draft() {
        let s = Settings {
            record_seconds: 4,
            ..Default::default()
        };
        let mut gate = Gate::default();
        assert!(feed(&mut gate, &s, 0.1, 49).is_empty());
        assert!(gate.draft().is_none());
        assert!(feed(&mut gate, &s, 0.1, 1).is_empty());
        assert_eq!(gate.draft().unwrap(), vec![0.1; RATE]);
        assert!(gate.draft().is_none());
        assert!(feed(&mut gate, &s, 0.1, 100).is_empty());
        assert_eq!(gate.draft().unwrap().len(), RATE * 3);
        assert_eq!(feed(&mut gate, &s, 0., 8)[0].duration, 3.);
        assert!(feed(&mut gate, &s, 0.2, 50).is_empty());
        assert_eq!(gate.draft().unwrap(), vec![0.2; RATE]);
        assert_eq!(gate.flush(SYSTEM, "Next").unwrap().samples, vec![0.2; RATE]);
    }

    #[test]
    fn internal_pauses_are_excluded_from_talk_time_but_not_the_clip_end() {
        let s = Settings::default();
        let mut gate = Gate::default();
        let mut clips = vec![];
        let audio = [
            vec![0.; RATE / 2],
            vec![0.1; RATE],
            vec![0.; RATE / 2],
            vec![0.1; RATE],
            vec![0.; RATE / 2],
            vec![0.1; RATE],
            vec![0.; RATE],
        ]
        .concat();
        gate.push(
            &audio,
            RATE as u32,
            5.5,
            &s,
            |_| {},
            |g| clips.extend(g.flush(MIC, "Me")),
        );
        assert_eq!(clips.len(), 1);
        assert!((clips[0].at - 0.5).abs() < 0.001);
        assert_eq!(clips[0].duration, 3.);
        assert_eq!(clips[0].end, 4.5);
    }

    #[test]
    fn long_speech_is_bounded_and_stop_flushes_once() {
        let mut gate = Gate::default();
        let s = Settings {
            record_seconds: 3,
            ..Settings::default()
        };
        let mut clips = vec![];
        gate.push(
            &vec![0.4; RATE * 4],
            16000,
            4.,
            &s,
            |_| {},
            |g| clips.extend(g.flush(SYSTEM, "A")),
        );
        clips.extend(gate.flush(SYSTEM, "B"));
        assert_eq!(clips.len(), 2);
        assert_eq!(clips[0].duration, 3.);
        assert_eq!(clips[1].at, 3.);
        assert_eq!(clips[1].speaker, "B");
        assert!(gate.flush(SYSTEM, "B").is_none());
    }
}
