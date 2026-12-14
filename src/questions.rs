//! Private questions live only in this window. They never enter the recording,
//! speaker statistics, or the context supplied for automatic suggestions.
use crate::store::Line;
use std::collections::HashSet;

#[derive(Default)]
pub enum Reply {
    #[default]
    Local,
    Waiting,
    Suggested(String),
    Failed(String),
}

impl Reply {
    pub fn from_result(result: anyhow::Result<String>) -> Self {
        match result {
            Ok(text) => Self::Suggested(text),
            Err(error) => Self::Failed(format!("{error:#}")),
        }
    }
}

pub struct Question {
    pub line: Option<usize>,
    pub text: String,
    pub reply: Reply,
    // Quote the best match as it stood when a private question was submitted.
    pub excerpt: Option<usize>,
}

impl Question {
    pub fn detected(line: &Line, earlier: &[Line]) -> Self {
        Self {
            line: Some(line.id),
            text: line.text.clone(),
            reply: Reply::Local,
            // Bound the automatic search when restoring a long minimized meeting.
            excerpt: best_match(&line.text, &earlier[earlier.len().saturating_sub(40)..]),
        }
    }

    pub fn typed(text: String, lines: &[Line], use_server: bool) -> Self {
        Self {
            line: None,
            excerpt: best_match(&text, lines),
            text,
            reply: if use_server {
                Reply::Waiting
            } else {
                Reply::Local
            },
        }
    }

    pub fn quote<'a>(&self, lines: &'a [Line]) -> Option<&'a Line> {
        if let Some(id) = self.line {
            // A nearby reply is useful context, but isn't necessarily an answer.
            let i = lines.iter().position(|l| l.id == id)?;
            let question = &lines[i];
            lines[i + 1..]
                .iter()
                .take(3)
                .take_while(|l| l.at <= question.at + question.duration + 45. && l.questions() == 0)
                .find(|l| l.name != question.name)
                .or_else(|| {
                    self.excerpt
                        .and_then(|id| lines[..i].iter().find(|l| l.id == id))
                })
        } else {
            let id = self.excerpt?;
            lines.iter().find(|l| l.id == id)
        }
    }

    pub fn context(&self, lines: &[Line], recent: usize) -> String {
        let start = lines.len().saturating_sub(recent);
        let earlier = self.quote(&lines[..start]).map(Line::format);
        let transcript = earlier
            .into_iter()
            .chain(lines[start..].iter().map(Line::format))
            .collect::<Vec<_>>()
            .join("\n");
        format!(
            "Meeting transcript:\n{transcript}\n\nMy question:\n{}",
            self.text
        )
    }
}

fn best_match(text: &str, lines: &[Line]) -> Option<usize> {
    const SKIP: &str = "the and for when who how did does are was that what why where will has have would should can could this with from our you about which were they said say meeting";
    let words = |s: &str| {
        s.split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.chars().count() > 2)
            .map(str::to_lowercase)
            .collect::<HashSet<_>>()
    };
    let mut terms = words(text);
    for word in SKIP.split_whitespace() {
        terms.remove(word);
    }
    // Prefer a recent statement over simply repeating the question.
    lines
        .iter()
        .filter(|l| l.questions() == 0)
        .filter_map(|line| {
            let score = words(&line.format()).intersection(&terms).count();
            (score > 0).then_some((score, line.id))
        })
        .max_by_key(|&(score, _)| score)
        .map(|(_, id)| id)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn line(id: usize, name: &str, text: &str) -> Line {
        Line {
            id,
            name: name.into(),
            text: text.into(),
            ..Default::default()
        }
    }

    #[test]
    fn offline_questions_show_evidence_and_respect_boundaries() {
        let mut lines = vec![line(8, "Alex", "When can testing start?")];
        let q = Question::detected(&lines[0], &[]);
        assert!(q.quote(&lines).is_none());
        lines.push(line(4, "Robin", "Testing starts on Thursday."));
        lines.push(line(9, "Alex", "I will call the team."));
        assert_eq!(q.quote(&lines).unwrap().id, 4);
        let manual = Question::typed("When is testing?".into(), &lines, false);
        assert!(matches!(manual.reply, Reply::Local));
        assert_eq!(manual.quote(&lines).unwrap().id, 4);
        let ctx = manual.context(&lines, 1);
        assert!(ctx.contains("Robin: Testing") && ctx.contains("Alex: I will"));
        assert!(!ctx.contains("When can"));
        assert!(ctx.ends_with("When is testing?"));
        assert!(
            Question::typed("What is the budget?".into(), &lines, false)
                .quote(&lines)
                .is_none()
        );
        let followup = line(12, "Lee", "When will testing start?");
        let detected = Question::detected(&followup, &lines);
        lines.push(followup);
        assert_eq!(detected.quote(&lines).unwrap().id, 4);
        lines[1].at = 80.;
        assert!(q.quote(&lines).is_none());
    }
}
