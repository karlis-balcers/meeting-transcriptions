//! Microphone-only acoustic echo cancellation on the recording thread.
use crate::{audio::FRAME, speech::RATE};
use sonora::{
    AudioProcessing, Config, StreamConfig,
    config::{EchoCanceller, EchoCanceller3Config, TransparentModeType},
};
use std::collections::VecDeque;

type Block = [f32; FRAME];
const SILENCE: Block = [0.; FRAME];
const TEN_MS: usize = RATE / 100;
// At 16 kHz AEC3 adds two 64-sample blocks. Give late loopback callbacks
// another 52 ms of headroom and keep the total delay an exact frame count.
const LATENCY: usize = 3;
const AEC_LATENCY: usize = 128;
pub const TAIL: usize = LATENCY * FRAME;

pub struct Echo {
    apm: AudioProcessing,
    reference: VecDeque<Block>,
    original: VecDeque<Block>,
    recent_playback: usize,
}

impl Echo {
    pub fn new() -> Self {
        let stream = StreamConfig::new(RATE as u32, 1);
        let mut tuning = EchoCanceller3Config::default();
        tuning.delay.fixed_capture_delay_samples = TAIL - AEC_LATENCY;
        // Detect double-talk sooner and retain more consonants when the local
        // talker is active. Leave suppression of playback alone at its default.
        tuning
            .suppressor
            .dominant_nearend_detection
            .trigger_threshold = 4;
        tuning.suppressor.dominant_nearend_detection.enr_threshold = 0.6;
        tuning.suppressor.nearend_tuning.mask_hf.enr_transparent = 0.4;
        tuning.suppressor.nearend_tuning.mask_hf.enr_suppress = 0.8;
        let apm = AudioProcessing::builder()
            .config(Config {
                echo_canceller: Some(EchoCanceller {
                    transparent_mode: TransparentModeType::Hmm,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .capture_config(stream)
            .render_config(stream)
            .echo_canceller3_config(tuning)
            .build();
        Self {
            apm,
            // One frame of jitter tolerance for independently scheduled devices.
            reference: VecDeque::from([SILENCE]),
            original: VecDeque::from([SILENCE; LATENCY]),
            recent_playback: 0,
        }
    }

    pub fn render(&mut self, frame: &Block) {
        // Never accumulate an unbounded delay if the mic is interrupted.
        if self.reference.len() >= LATENCY {
            self.reference.pop_front();
        }
        self.reference.push_back(*frame);
    }

    pub fn capture(&mut self, mic: &mut Block) {
        // WASAPI may deliver no frames at all when nothing is playing.
        let reference = self.reference.pop_front().unwrap_or(SILENCE);
        if reference.iter().any(|s| s.abs() > 0.0001) {
            self.recent_playback = RATE / FRAME / 2;
        }
        self.original.push_back(*mic);
        let original = self.original.pop_front().unwrap();
        let mut scratch = [0.; TEN_MS];
        for (r, m) in reference
            .as_chunks::<TEN_MS>()
            .0
            .iter()
            .zip(mic.as_chunks_mut::<TEN_MS>().0)
        {
            let input = *m;
            // The render copy is analysis-only. Never filter the system track.
            if self
                .apm
                .process_render_f32(&[r], &mut [&mut scratch])
                .is_err()
                || self.apm.process_capture_f32(&[&input], &mut [m]).is_err()
            {
                *mic = original;
                return;
            }
        }
        // Keep the dry mic at the same latency when playback has been quiet
        // long enough for the acoustic tail to decay.
        if self.recent_playback == 0 {
            *mic = original;
        } else {
            self.recent_playback -= 1;
        }
    }
}
