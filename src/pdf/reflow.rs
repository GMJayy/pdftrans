use crate::pdf::font::LoadedFont;
use crate::pdf::{Alignment, TextBlock};

#[derive(Debug, Clone)]
pub struct PositionedLine {
    pub text: String,
    pub x: f32,
    pub baseline_y: f32,
}

#[derive(Debug, Clone)]
pub struct ReflowResult {
    pub lines: Vec<PositionedLine>,
    pub final_font_size: f32,
}

/// Reflows translated text into the original block's bounding box and per-line slots
/// (preserving curved image-wrap margins, centered headings, and strict table-cell bounds)
/// with O(N) incremental width tracking, NaN/Inf safety, and adaptive auto-shrink.
pub fn reflow_block(
    block: &TextBlock,
    translated: &str,
    font: &LoadedFont,
    min_scale: f32,
) -> ReflowResult {
    let base_fs = if block.font_size.is_finite() {
        block.font_size.clamp(5.5, 144.0)
    } else {
        10.0
    };
    let base_lh = if block.line_height.is_finite() {
        block.line_height.clamp(base_fs * 1.12, base_fs * 3.0)
    } else {
        base_fs * 1.22
    };
    let raw_h = block.rect.height();
    let baseline_span = if block.lines.len() >= 2 {
        (block.lines[0].baseline_y - block.lines.last().unwrap().baseline_y).abs()
    } else {
        0.0
    };
    let box_h = if baseline_span.is_finite() && baseline_span > 0.0 {
        baseline_span + base_fs
    } else if raw_h.is_finite() {
        raw_h.max(base_lh)
    } else {
        base_lh
    };
    let max_h = if block.is_tight_box {
        box_h
    } else {
        box_h + base_fs * 0.12
    };

    let safe_min_scale = if min_scale.is_finite() {
        min_scale
    } else {
        0.68
    };

    let has_curved_slots = block.alignment == Alignment::Left
        && block.line_slots.len() >= 3
        && {
            let interior = &block.line_slots[..block.line_slots.len() - 1];
            let min_x0 = interior
                .iter()
                .filter(|s| s.x0.is_finite())
                .map(|s| s.x0)
                .fold(f32::INFINITY, f32::min);
            let max_x0 = interior
                .iter()
                .filter(|s| s.x0.is_finite())
                .map(|s| s.x0)
                .fold(f32::NEG_INFINITY, f32::max);
            min_x0.is_finite() && max_x0.is_finite() && (max_x0 - min_x0) > base_fs * 3.2
        };

    // Split words and safely break pathological super-long tokens (e.g. 5000-char URLs/garbage)
    // so reflow never hangs or overflows off the page.
    let raw_words: Vec<&str> = translated.split_whitespace().collect();
    if raw_words.is_empty() {
        return ReflowResult {
            lines: Vec::new(),
            final_font_size: base_fs,
        };
    }

    let mut words: Vec<&str> = Vec::with_capacity(raw_words.len());
    for w in raw_words {
        if w.len() <= 96 {
            words.push(w);
        } else {
            // Chunk long unbreakable strings at UTF-8 char boundaries (~64 chars)
            let mut start = 0;
            let mut count = 0;
            for (idx, _) in w.char_indices() {
                if count == 64 {
                    words.push(&w[start..idx]);
                    start = idx;
                    count = 0;
                }
                count += 1;
            }
            if start < w.len() {
                words.push(&w[start..]);
            }
        }
    }

    let mut scale = 1.0f32;
    let mut best_lines: Vec<PositionedLine> = Vec::new();
    let mut best_fs = base_fs;

    let effective_min = if block.is_tight_box {
        safe_min_scale.clamp(0.45, 0.56)
    } else {
        safe_min_scale.clamp(0.45, 1.0)
    };

    // Bounded iteration count (at most 16 steps) guarantees termination even under float quirks
    for _ in 0..16 {
        if scale < effective_min - 1e-4 {
            break;
        }
        let fs = (base_fs * scale).max(5.0);
        let lh = (base_lh * scale.powf(0.88)).max(fs * 1.08);
        let wrapped = wrap_with_slots(&words, font, fs, lh, block, has_curved_slots);

        // N lines span (N - 1) * lh between first and last baseline plus one glyph height (~fs).
        let used_h = if wrapped.len() <= 1 {
            fs
        } else {
            (wrapped.len() - 1) as f32 * lh + fs
        };
        let fits_orig_lines = !block.lines.is_empty() && wrapped.len() <= block.lines.len();
        best_fs = fs;
        best_lines = wrapped;

        if fits_orig_lines || used_h <= max_h {
            break;
        }
        scale -= 0.04;
    }

    // Prevent single-line headings/display titles or tight badges (e.g. white "NOTE" in a dark box)
    // from wrapping or overflowing horizontally past their container.
    if block.lines.len() == 1
        && ((block.kind == crate::pdf::BlockKind::Heading || base_fs >= 18.0) && best_lines.len() > 1
            || block.is_tight_box)
    {
        let single_text = words.join(" ");
        let base_w = font.measure_text_pt(&single_text, base_fs);
        let box_w = if block.rect.width().is_finite() {
            block.rect.width().max(base_fs * 2.0)
        } else {
            0.0
        };
        if base_w > box_w * 0.98 && box_w > 0.0 {
            let fit_scale = ((box_w * 0.98) / base_w).clamp(0.35, 1.0);
            let fs = (base_fs * fit_scale).max(4.8);
            let lh = (base_lh * fit_scale.powf(0.88)).max(fs * 1.08);
            let wrapped = wrap_with_slots(&words, font, fs, lh, block, has_curved_slots);
            if wrapped.len() < best_lines.len() || (block.is_tight_box && fs < best_fs) {
                best_fs = fs;
                best_lines = wrapped;
            }
        }
    }

    // Analytical vertical-fit fallback for tight table cells / callouts that still overflow max_h
    if block.is_tight_box && best_lines.len() > 1 {
        let cur_lh = (base_lh * (best_fs / base_fs).powf(0.88)).max(best_fs * 1.08);
        let used_h = (best_lines.len() - 1) as f32 * cur_lh + best_fs;
        if used_h > max_h && max_h > 0.0 {
            let ratio = (max_h / used_h).sqrt().clamp(0.38, 0.96);
            let fs = (best_fs * ratio).max(4.8);
            let lh = (fs * 1.04).max(5.2);
            let wrapped = wrap_with_slots(&words, font, fs, lh, block, has_curved_slots);
            if wrapped.len() <= best_lines.len() {
                best_fs = fs;
                best_lines = wrapped;
            }
        }
    }

    ReflowResult {
        lines: best_lines,
        final_font_size: best_fs,
    }
}

fn wrap_with_slots(
    words: &[&str],
    font: &LoadedFont,
    font_size: f32,
    line_height: f32,
    block: &TextBlock,
    has_curved_slots: bool,
) -> Vec<PositionedLine> {
    let default_x0 = if block.rect.x0.is_finite() {
        block.rect.x0
    } else {
        36.0
    };
    let raw_x1 = if block.rect.x1.is_finite() {
        block.rect.x1
    } else {
        default_x0 + 400.0
    };
    let default_x1 = raw_x1.max(default_x0 + font_size * 4.0);
    let top_y = if block.rect.y1.is_finite() {
        block.rect.y1
    } else {
        700.0
    };

    let slot_for_line = |line_idx: usize| -> (f32, f32) {
        if has_curved_slots {
            if let Some(slot) = block.line_slots.get(line_idx) {
                if slot.x0.is_finite() {
                    let rx1 = default_x1.max(slot.x0 + font_size * 4.0);
                    return (slot.x0, rx1);
                }
            }
            return (default_x0, default_x1);
        }
        if block.alignment == Alignment::Left && block.line_slots.len() >= 2 {
            let s0 = block.line_slots[0].x0;
            let s1 = block.line_slots[1].x0;
            if line_idx == 0 && s0.is_finite() {
                let indent = s0 - default_x0;
                let max_indent = ((default_x1 - default_x0) * 0.35).max(font_size * 3.2);
                if indent > font_size * 0.6 && indent < max_indent {
                    return (s0, default_x1);
                }
            } else if line_idx >= 1 && s0.is_finite() && s1.is_finite() {
                // Hanging indent (bullet or numbered list where wrapped lines sit right of line 0)
                let hang = s1 - s0;
                if hang > font_size * 0.6 && hang < font_size * 3.2 {
                    return (s1, default_x1);
                }
            }
        }
        (default_x0, default_x1)
    };

    let mut raw_lines: Vec<(String, f32, f32, f32)> = Vec::new();
    let mut cur = String::new();
    let mut cur_w = 0.0f32;
    let mut line_idx = 0usize;
    let (mut cur_x0, mut cur_x1) = slot_for_line(0);
    let mut max_w = (cur_x1 - cur_x0).max(font_size * 2.5);
    let space_w = font.measure_text_pt(" ", font_size);

    for &word in words {
        let word_w = font.measure_text_pt(word, font_size);
        let candidate_w = if cur.is_empty() {
            word_w
        } else {
            cur_w + space_w + word_w
        };

        if !cur.is_empty() && candidate_w > max_w {
            raw_lines.push((std::mem::take(&mut cur), cur_x0, cur_x1, cur_w));
            cur_w = 0.0;
            line_idx += 1;
            let (nx0, nx1) = slot_for_line(line_idx);
            cur_x0 = nx0;
            cur_x1 = nx1;
            max_w = (cur_x1 - cur_x0).max(font_size * 2.5);
        }

        // If a single unbreakable token (e.g. long URL or path) still exceeds max_w,
        // split it cleanly at natural URL/path delimiters or char boundaries so it never overflows.
        if cur.is_empty() && word_w > max_w {
            let chunks = split_long_token_to_width(word, font, font_size, max_w);
            let last_i = chunks.len().saturating_sub(1);
            for (ci, chunk) in chunks.into_iter().enumerate() {
                let cw = font.measure_text_pt(&chunk, font_size);
                if ci < last_i {
                    raw_lines.push((chunk, cur_x0, cur_x1, cw));
                    line_idx += 1;
                    let (nx0, nx1) = slot_for_line(line_idx);
                    cur_x0 = nx0;
                    cur_x1 = nx1;
                    max_w = (cur_x1 - cur_x0).max(font_size * 2.5);
                } else {
                    cur = chunk;
                    cur_w = cw;
                }
            }
            continue;
        }

        if cur.is_empty() {
            cur.push_str(word);
            cur_w = word_w;
        } else {
            cur.push(' ');
            cur.push_str(word);
            cur_w += space_w + word_w;
        }
    }

    if !cur.is_empty() {
        raw_lines.push((cur, cur_x0, cur_x1, cur_w));
    }

    let first_baseline_y = block
        .lines
        .first()
        .map(|l| l.baseline_y)
        .filter(|y| y.is_finite())
        .unwrap_or(top_y - font_size * 0.85);

    let mut out = Vec::with_capacity(raw_lines.len());
    for (idx, (line_text, sx0, sx1, line_w)) in raw_lines.into_iter().enumerate() {
        let x = match block.alignment {
            Alignment::Left => sx0,
            Alignment::Center => (sx0 + sx1) * 0.5 - line_w * 0.5,
            Alignment::Right => sx1 - line_w,
        };
        let baseline_y = first_baseline_y - (idx as f32 * line_height);
        out.push(PositionedLine {
            text: line_text,
            x,
            baseline_y,
        });
    }

    out
}


fn split_long_token_to_width(
    token: &str,
    font: &LoadedFont,
    font_size: f32,
    max_w: f32,
) -> Vec<String> {
    let mut parts = Vec::new();
    let mut rest = token;
    while !rest.is_empty() {
        if font.measure_text_pt(rest, font_size) <= max_w {
            parts.push(rest.to_string());
            break;
        }
        let mut best_fit_end = 0usize;
        let mut best_delim_end = 0usize;
        for (idx, ch) in rest.char_indices() {
            let next_end = idx + ch.len_utf8();
            if font.measure_text_pt(&rest[..next_end], font_size) <= max_w {
                best_fit_end = next_end;
                if matches!(ch, '/' | '-' | '_' | '?' | '&' | '.') {
                    best_delim_end = next_end;
                }
            } else {
                break;
            }
        }
        // Prefer splitting at a natural delimiter if it uses at least 35% of the line
        let cut = if best_delim_end > 0 && best_delim_end * 3 >= best_fit_end {
            best_delim_end
        } else if best_fit_end > 0 {
            best_fit_end
        } else {
            rest.chars().next().map(|c| c.len_utf8()).unwrap_or(rest.len())
        };
        parts.push(rest[..cut].to_string());
        rest = &rest[cut..];
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf::{BlockKind, ColorRgb, FontFamilyKind, Rect};
    use std::path::Path;

    fn load_test_font() -> Option<LoadedFont> {
        for p in [
            "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        ] {
            if Path::new(p).exists() {
                return LoadedFont::from_file("Test", Path::new(p)).ok();
            }
        }
        None
    }

    #[test]
    fn reflow_handles_nan_inf_and_pathological_long_word() {
        let Some(font) = load_test_font() else {
            return;
        };
        let block = TextBlock {
            id: 0,
            lines: Vec::new(),
            rect: Rect {
                x0: f32::NAN,
                y0: f32::NEG_INFINITY,
                x1: f32::INFINITY,
                y1: f32::NAN,
            },
            line_slots: Vec::new(),
            alignment: Alignment::Left,
            dominant_font: FontFamilyKind::Serif,
            font_size: f32::NAN,
            line_height: f32::INFINITY,
            color: ColorRgb::default(),
            kind: BlockKind::Prose,
            yolo_class: None,
            translate: true,
            masked_text: String::new(),
            placeholders: Vec::new(),
            translated_text: None,
            is_tight_box: false,
        };

        let huge_word = "A".repeat(20_000);
        let res = reflow_block(&block, &huge_word, &font, f32::NAN);
        assert!(res.final_font_size.is_finite());
        assert!(res.lines.len() > 100);
        assert!(res.lines.iter().all(|l| l.x.is_finite() && l.baseline_y.is_finite()));
    }

    #[test]
    fn reflow_wraps_long_url_within_box_width() {
        let Some(font) = load_test_font() else {
            return;
        };
        let block = TextBlock {
            id: 1,
            lines: Vec::new(),
            rect: Rect::new(72.0, 500.0, 420.0, 560.0),
            line_slots: Vec::new(),
            alignment: Alignment::Left,
            dominant_font: FontFamilyKind::Serif,
            font_size: 10.5,
            line_height: 13.0,
            color: ColorRgb::default(),
            kind: BlockKind::Prose,
            yolo_class: None,
            translate: true,
            masked_text: String::new(),
            placeholders: Vec::new(),
            translated_text: None,
            is_tight_box: false,
        };
        let url = "http://metadata.google.internal/computeMetadata/v1beta1/instance/service-accounts/default/token";
        let res = reflow_block(&block, url, &font, 0.68);
        assert!(res.lines.len() >= 2);
        let box_w = block.rect.width();
        for line in &res.lines {
            let w = font.measure_text_pt(&line.text, res.final_font_size);
            assert!(w <= box_w + 1.0, "line '{}' overflowed {} > {}", line.text, w, box_w);
        }
    }

    #[test]
    fn reflow_anchors_to_exact_baseline_and_does_not_shrink_same_line_count() {
        use crate::pdf::{TextLine, TextRun};
        let Some(font) = load_test_font() else {
            return;
        };
        let mk_line = |y_base: f32| TextLine {
            runs: vec![TextRun {
                text: "Sample line of body text".to_string(),
                rect: Rect::new(72.0, y_base - 2.0, 400.0, y_base + 9.0),
                font_name: "Serif".to_string(),
                font_size: 10.0,
                is_bold: false,
                is_italic: false,
                is_mono: false,
                is_sans: false,
                color: ColorRgb::default(),
            }],
            rect: Rect::new(72.0, y_base - 2.0, 400.0, y_base + 9.0),
            baseline_y: y_base,
            font_size: 10.0,
            in_table: false,
            yolo_region_id: None,
            yolo_class: None,
        };
        let block = TextBlock {
            id: 2,
            lines: vec![mk_line(600.0), mk_line(588.0), mk_line(576.0)],
            rect: Rect::new(72.0, 574.0, 400.0, 609.0),
            line_slots: Vec::new(),
            alignment: Alignment::Left,
            dominant_font: FontFamilyKind::Serif,
            font_size: 10.0,
            line_height: 12.0,
            color: ColorRgb::default(),
            kind: BlockKind::Prose,
            yolo_class: None,
            translate: true,
            masked_text: String::new(),
            placeholders: Vec::new(),
            translated_text: None,
            is_tight_box: false,
        };
        let text = "Baris pertama teks terjemahan yang pas lebarnya agar menjadi tiga baris penuh di dalam kotak paragraf asli tanpa menyusutkan ukuran huruf.";
        let res = reflow_block(&block, text, &font, 0.68);
        assert_eq!(res.lines.len(), 3);
        assert!((res.final_font_size - 10.0).abs() < 1e-3, "should not shrink: {}", res.final_font_size);
        assert!((res.lines[0].baseline_y - 600.0).abs() < 1e-3, "baseline drifted: {}", res.lines[0].baseline_y);
        assert!((res.lines[1].baseline_y - 588.0).abs() < 1e-3);
        assert!((res.lines[2].baseline_y - 576.0).abs() < 1e-3);
    }

    #[test]
    fn single_line_display_heading_scales_to_stay_one_line() {
        use crate::pdf::{TextLine, TextRun};
        let Some(font) = load_test_font() else {
            return;
        };
        let line = TextLine {
            runs: vec![TextRun {
                text: "PART III".to_string(),
                rect: Rect::new(181.3, 479.7, 397.6, 541.6),
                font_name: "HeroicCondensed-Bold".to_string(),
                font_size: 58.0,
                is_bold: true,
                is_italic: false,
                is_mono: false,
                is_sans: true,
                color: ColorRgb::default(),
            }],
            rect: Rect::new(181.3, 479.7, 397.6, 541.6),
            baseline_y: 482.0,
            font_size: 58.0,
            in_table: false,
            yolo_region_id: None,
            yolo_class: None,
        };
        let block = TextBlock {
            id: 3,
            lines: vec![line],
            rect: Rect::new(181.3, 479.7, 397.6, 541.6),
            line_slots: Vec::new(),
            alignment: Alignment::Left,
            dominant_font: FontFamilyKind::SansBold,
            font_size: 58.0,
            line_height: 62.0,
            color: ColorRgb::default(),
            kind: BlockKind::Heading,
            yolo_class: None,
            translate: true,
            masked_text: String::new(),
            placeholders: Vec::new(),
            translated_text: None,
            is_tight_box: false,
        };
        let res = reflow_block(&block, "BAGIAN III", &font, 0.68);
        assert_eq!(res.lines.len(), 1, "display heading must not wrap onto 2 lines: {:?}", res.lines);
        let rendered_w = font.measure_text_pt(&res.lines[0].text, res.final_font_size);
        assert!(rendered_w <= block.rect.width() + 1.0, "overflowed: {} > {}", rendered_w, block.rect.width());
    }

}
