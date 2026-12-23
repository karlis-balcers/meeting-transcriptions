use super::*;
use egui::{Rect, Response, StrokeKind};

pub(super) fn dot(ui: &mut Ui, color: Color32) {
    let (r, _) = ui.allocate_exact_size(Vec2::splat(16.), Sense::hover());
    ui.painter()
        .circle_filled(r.center(), 8., color.gamma_multiply(0.15));
    ui.painter().circle_filled(r.center(), 4., color);
}

pub(super) enum Icon {
    Mic(bool),
    Copy,
    More,
}

pub(super) fn icon(ui: &mut Ui, kind: Icon) -> Response {
    let (rect, hit) = ui.allocate_exact_size(Vec2::splat(32.), Sense::click());
    let label = match kind {
        Icon::Mic(false) => "Mute mic",
        Icon::Mic(true) => "Unmute mic",
        Icon::Copy => "Copy transcript",
        Icon::More => "More actions",
    };
    hit.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), label));
    let p = ui.painter();
    let c = rect.center();
    if hit.hovered() || hit.has_focus() {
        p.rect_filled(rect, 9, BORDER);
    }
    let color = match kind {
        Icon::Mic(true) => GOLD,
        _ if hit.hovered() => TEXT,
        _ => MUTED,
    };
    let stroke = Stroke::new(1.6_f32, color);
    match kind {
        Icon::More => {
            for dx in [-6., 0., 6.] {
                p.circle_filled(c + vec2(dx, 0.), 1.65, color);
            }
        }
        Icon::Mic(muted) => {
            p.rect_stroke(
                Rect::from_center_size(c - vec2(0., 3.), vec2(6., 10.)),
                3,
                stroke,
                StrokeKind::Middle,
            );
            p.line_segment([c + vec2(0., 5.), c + vec2(0., 9.)], stroke);
            p.line_segment([c + vec2(-3., 9.), c + vec2(3., 9.)], stroke);
            let arc = (0..=16)
                .map(|i| {
                    let a = i as f32 * std::f32::consts::PI / 16.;
                    c + vec2(6.5 * a.cos(), 6.5 * a.sin() - 1.5)
                })
                .collect();
            p.add(egui::Shape::line(arc, stroke));
            if muted {
                p.line_segment(
                    [c - vec2(8., 8.), c + vec2(8., 8.)],
                    Stroke::new(2_f32, color),
                );
            }
        }
        Icon::Copy => {
            for d in [-2., 2.] {
                p.rect(
                    Rect::from_center_size(c + Vec2::splat(d), vec2(11., 13.)),
                    2,
                    BG,
                    stroke,
                    StrokeKind::Middle,
                );
            }
        }
    }
    hit.on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(label)
}

pub(super) fn nav(ui: &mut Ui, view: &mut View, active: bool) {
    let compact = ui.available_width() < 370.;
    let mut copy = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = if compact { 12. } else { 22. };
        ui.spacing_mut().button_padding = vec2(0., 5.);
        for (tab, label) in [
            (Tab::Transcript, "Transcript"),
            (Tab::Questions, "Questions"),
            (
                Tab::Details,
                if active {
                    "Details"
                } else if compact {
                    "Stats"
                } else {
                    "Statistics"
                },
            ),
        ] {
            let selected = view.tab == tab;
            let name = RichText::new(label)
                .size(if compact { 14. } else { 15. })
                .color(if selected { TEXT } else { MUTED });
            let b = ui.add(Button::new(name).frame(false));
            if b.clicked() {
                view.tab = tab;
                view.focus_input = tab == Tab::Questions;
            }
            if selected {
                let rect = Rect::from_min_size(
                    b.rect.left_bottom() + vec2(0., 3.),
                    vec2(b.rect.width(), 2.),
                );
                ui.painter().rect_filled(rect, 1, ACCENT);
            }
            if tab == Tab::Questions && !view.questions.is_empty() && !compact {
                ui.add_space(-16.);
                let (r, hit) = ui.allocate_exact_size(vec2(24., 18.), Sense::click());
                ui.painter().rect_filled(r, 9, ACCENT.gamma_multiply(0.15));
                let count = view.questions.len();
                ui.painter().text(
                    r.center(),
                    Align2::CENTER_CENTER,
                    if count > 99 {
                        "99+".into()
                    } else {
                        count.to_string()
                    },
                    FontId::proportional(12.),
                    ACCENT,
                );
                if hit.clicked() {
                    view.tab = tab;
                    view.focus_input = true;
                }
            }
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if view.tab == Tab::Transcript && !view.lines.is_empty() {
                copy = icon(ui, Icon::Copy).clicked();
            }
        });
    });
    if copy {
        ui.ctx()
            .copy_text(crate::store::transcript_text(&view.lines, "\n"));
    }
}

pub(super) fn person(
    ui: &mut Ui,
    label: &str,
    color: Color32,
    photo: Option<&egui::TextureHandle>,
) -> bool {
    let (rect, hit) = ui.allocate_exact_size(Vec2::splat(30.), Sense::click());
    if let Some(texture) = photo {
        egui::Image::new(texture)
            .corner_radius(15)
            .paint_at(ui, rect);
    } else {
        let initials = label
            .split_whitespace()
            .filter_map(|s| s.chars().next())
            .take(2)
            .collect::<String>()
            .to_uppercase();
        ui.painter()
            .circle_filled(rect.center(), 15., color.gamma_multiply(0.14));
        ui.painter().text(
            rect.center(),
            Align2::CENTER_CENTER,
            initials,
            FontId::proportional(12.),
            color,
        );
    }
    hit.on_hover_text(label)
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .clicked()
}

pub(super) fn turn(
    ui: &mut Ui,
    lines: &[Line],
    heading: bool,
    color: Color32,
    photo: Option<&egui::TextureHandle>,
    questions: &[Question],
) -> bool {
    let first = &lines[0];
    let mut selected = false;
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 11.;
        if heading {
            selected |= person(ui, &first.name, color, photo);
        } else {
            ui.allocate_space(vec2(30., 0.));
        }
        ui.vertical(|ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 3.;
            ui.spacing_mut().interact_size.y = 17.;
            if heading {
                ui.horizontal(|ui| {
                    ui.spacing_mut().button_padding = Vec2::ZERO;
                    let name = RichText::new(&first.name).color(color).size(14.);
                    let b = ui.add_sized(
                        vec2(
                            (ui.available_width() - 78.).max(40.).min(
                                ui.painter()
                                    .layout_no_wrap(
                                        first.name.clone(),
                                        FontId::proportional(14.),
                                        color,
                                    )
                                    .size()
                                    .x
                                    .ceil()
                                    + 1.,
                            ),
                            19.,
                        ),
                        Button::new(name).frame(false).truncate(),
                    );
                    selected |= b.on_hover_text("Speaker details").clicked();
                    ui.label(
                        RichText::new(clock(first.at as u64))
                            .color(MUTED)
                            .size(12.5),
                    );
                });
            }
            ui.label(RichText::new(store::sentence_text(lines)).size(16.));
            for line in lines {
                if line.questions() > 0
                    && let Some(q) = questions.iter().find(|q| q.line == Some(line.id))
                    && let Reply::Suggested(text) = &q.reply
                {
                    suggestion(ui, text);
                }
                if !line.hits.is_empty() {
                    ui.colored_label(GOLD, line.hits.join(" · "));
                }
                if !line.fact.is_empty() {
                    ui.colored_label(RED, &line.fact);
                }
            }
        });
    });
    selected
}

pub fn download_progress(ui: &mut Ui, percent: u64) {
    ui.add(
        egui::ProgressBar::new(percent as f32 / 100.)
            .desired_width(220.)
            .show_percentage(),
    );
}

pub(super) fn suggestion(ui: &mut Ui, text: &str) {
    Frame::new()
        .inner_margin(Margin::symmetric(10, 8))
        .corner_radius(8)
        .fill(MINT.gamma_multiply(0.08))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new("Suggested reply").size(13.).color(MINT));
            ui.label(text);
        });
}
