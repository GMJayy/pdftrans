use crate::pdf::layout_ai::{DocLayoutYolo, YoloClass, YoloRegion};
use crate::pdf::{
    Alignment, CharInfo, ColorRgb, FontFamilyKind, LineSlot, PageLayout, Rect, TextBlock, TextLine,
    TextRun,
};
use anyhow::{Context, Result};
use pdfium_render::prelude::*;
use std::path::Path;

pub struct HybridExtractor {
    pdfium: Pdfium,
}

#[derive(Debug, Default)]
struct VectorHints {
    /// Horizontal table borders & shaded-row top/bottom Y-coordinates.
    h_dividers: Vec<(f32, f32, f32)>, // (y, x0, x1)
    /// Vertical table borders X-coordinates.
    v_dividers: Vec<(f32, f32, f32)>, // (x, y0, y1)
    /// Detected table/box bands (from shaded row fills, rule pairs, or DocLayout-YOLO Table regions).
    table_bands: Vec<Rect>,
}

impl VectorHints {
    fn is_in_table(&self, y: f32, x0: f32, x1: f32) -> bool {
        self.table_bands
            .iter()
            .any(|b| y >= b.y0 - 4.0 && y <= b.y1 + 22.0 && x1 >= b.x0 - 4.0 && x0 <= b.x1 + 4.0)
    }

    fn has_h_divider_between(&self, y_low: f32, y_high: f32, x0: f32, x1: f32) -> bool {
        self.h_dividers.iter().any(|&(hy, hx0, hx1)| {
            hy > y_low + 0.5 && hy < y_high - 0.5 && hx1 >= x0 + 4.0 && hx0 <= x1 - 4.0
        })
    }

    fn has_v_divider_between(&self, x_left: f32, x_right: f32, y: f32) -> bool {
        self.v_dividers.iter().any(|&(vx, vy0, vy1)| {
            vx > x_left + 0.5 && vx < x_right - 0.5 && y >= vy0 - 2.0 && y <= vy1 + 2.0
        })
    }
}

impl HybridExtractor {
    pub fn new(pdfium_lib_path: &Path) -> Result<Self> {
        let bindings = if pdfium_lib_path.exists() {
            Pdfium::bind_to_library(pdfium_lib_path).with_context(|| {
                format!(
                    "Failed to load libpdfium from {}",
                    pdfium_lib_path.display()
                )
            })?
        } else {
            Pdfium::bind_to_system_library().with_context(|| {
                format!(
                    "libpdfium.so not found at {} or system library paths. Run `pdftrans setup` first.",
                    pdfium_lib_path.display()
                )
            })?
        };
        Ok(Self {
            pdfium: Pdfium::new(bindings),
        })
    }

    pub fn page_count(&self, pdf_path: &Path) -> Result<usize> {
        let doc = self
            .pdfium
            .load_pdf_from_file(pdf_path, None)
            .with_context(|| format!("Pdfium failed to open {}", pdf_path.display()))?;
        Ok(doc.pages().len() as usize)
    }

    pub fn extract_pages(
        &self,
        pdf_path: &Path,
        page_indices: &[usize],
        yolo: Option<&DocLayoutYolo>,
    ) -> Result<Vec<PageLayout>> {
        let doc = self
            .pdfium
            .load_pdf_from_file(pdf_path, None)
            .with_context(|| format!("Pdfium failed to open {}", pdf_path.display()))?;

        let total = doc.pages().len() as usize;
        let mut layouts = Vec::with_capacity(page_indices.len());

        for &idx in page_indices {
            crate::signal::check_cancelled()?;
            if idx >= total || idx > u16::MAX as usize {
                continue;
            }
            let page = doc
                .pages()
                .get(idx as u16)
                .with_context(|| format!("Failed to load page {}", idx + 1))?;
            layouts.push(self.extract_single_page(&page, idx, yolo)?);
        }

        Ok(layouts)
    }

    fn extract_single_page(
        &self,
        page: &PdfPage,
        page_index: usize,
        yolo: Option<&DocLayoutYolo>,
    ) -> Result<PageLayout> {
        let (origin_x, origin_y) = crate::pdf::page_origin(page);
        let width = page.width().value;
        let height = page.height().value;

        // shortcut: skip /Rotate != 0 pages instead of rotating line-grouping & reflow axes; upgrade when rotated-page translation is needed
        if !matches!(page.rotation().unwrap_or(PdfPageRenderRotation::None), PdfPageRenderRotation::None) {
            return Ok(PageLayout {
                page_index,
                origin_y,
                width,
                height,
                blocks: Vec::new(),
                image_rects: Vec::new(),
                yolo_regions: Vec::new(),
                has_full_bleed_bg: false,
            });
        }

        let mut image_rects = Vec::new();
        let mut has_full_bleed_bg = false;
        let mut hints = VectorHints::default();

        // Run DocLayout-YOLO ONNX semantic layout detection when available
        let yolo_regions = if let Some(detector) = yolo {
            match detector.detect_page(page) {
                Ok(regions) => regions,
                Err(e) => {
                    eprintln!("Warning: DocLayout-YOLO failed on page {}: {e}", page_index + 1);
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };

        // Feed YOLO-detected Table regions directly into VectorHints (enables borderless table support!)
        for reg in &yolo_regions {
            if reg.class == YoloClass::Table {
                hints.table_bands.push(reg.rect);
            }
        }

        for obj in page.objects().iter() {
            match obj.object_type() {
                PdfPageObjectType::Image => {
                    if let Ok(b) = obj.bounds() {
                        let r = Rect::new(
                            b.left().value,
                            b.bottom().value,
                            b.right().value,
                            b.top().value,
                        );
                        if r.width() >= width * 0.80 && r.height() >= height * 0.80 {
                            has_full_bleed_bg = true;
                        }
                        if r.width() < width * 0.92 || r.height() < height * 0.92 {
                            image_rects.push(r);
                        }
                    }
                }
                PdfPageObjectType::Path => {
                    if let Ok(b) = obj.bounds() {
                        let r = Rect::new(
                            b.left().value,
                            b.bottom().value,
                            b.right().value,
                            b.top().value,
                        );
                        // Thin horizontal line (table rule / code fence)
                        if r.width() >= 45.0 && r.height() <= 3.5 {
                            hints.h_dividers.push(((r.y0 + r.y1) * 0.5, r.x0, r.x1));
                        }
                        // Thin vertical line (table column border)
                        else if r.height() >= 18.0 && r.width() <= 3.5 {
                            hints.v_dividers.push(((r.x0 + r.x1) * 0.5, r.y0, r.y1));
                        }
                        // Wide shaded rectangle (table row shading or callout box)
                        else if r.width() >= width * 0.35
                            && r.height() >= 10.0
                            && r.height() <= height * 0.65
                        {
                            hints.h_dividers.push((r.y0, r.x0, r.x1));
                            hints.h_dividers.push((r.y1, r.x0, r.x1));
                            hints.table_bands.push(r);
                        }
                    }
                }
                _ => {}
            }
        }

        // If a page has >= 2 wide shaded rectangles stacked vertically, expand bounding table region
        if hints.table_bands.len() >= 2 {
            let mut merged = hints.table_bands[0];
            for b in &hints.table_bands[1..] {
                // Only merge bands that are reasonably close vertically (within 60pt)
                let v_gap = (merged.y0 - b.y1).max(b.y0 - merged.y1);
                if v_gap < 60.0 {
                    merged = merged.union(*b);
                }
            }
            hints.table_bands.push(merged);
        }

        let text = page.text().context("Failed to extract page text via Pdfium")?;
        let mut chars: Vec<CharInfo> = Vec::new();

        for ch_obj in text.chars().iter() {
            let Some(raw_ch) = ch_obj.unicode_char() else {
                continue;
            };
            if raw_ch == '\r' || raw_ch == '\n' || raw_ch == '\u{feff}' {
                continue;
            }
            // Skip vertically/diagonally rotated glyphs (chart Y-axis labels, diagonal watermarks) so they stay untouched
            if let Ok(deg) = ch_obj.angle_degrees() {
                if is_rotated_glyph_angle(deg) {
                    continue;
                }
            }
            let bounds = match ch_obj.loose_bounds() {
                Ok(b) => b,
                Err(_) => match ch_obj.tight_bounds() {
                    Ok(b) => b,
                    Err(_) => continue,
                },
            };
            let rect = Rect::new(
                bounds.left().value,
                bounds.bottom().value,
                bounds.right().value,
                bounds.top().value,
            );
            if !rect.x0.is_finite()
                || !rect.y0.is_finite()
                || !rect.x1.is_finite()
                || !rect.y1.is_finite()
                || (rect.width() <= 0.0 && raw_ch != ' ')
            {
                continue;
            }
            // Skip hidden print slugs / bleed-area text outside the visible CropBox
            let cx = rect.center_x();
            let cy = rect.center_y();
            if cx < origin_x - 4.0
                || cx > origin_x + width + 4.0
                || cy < origin_y - 4.0
                || cy > origin_y + height + 4.0
            {
                continue;
            }

            let font_name = ch_obj.font_name();
            let font_size = ch_obj.scaled_font_size().value.max(4.0);
            let fn_lower = font_name.to_lowercase();

            // Normalize soft hyphens and legacy ZapfDingbats/Wingdings bullet glyphs to real Unicode
            let ch = normalize_extracted_char(raw_ch, &fn_lower);

            let (is_sans, is_bold) =
                detect_font_style(ch_obj.font_weight(), &fn_lower, ch_obj.font_is_sans_serif(), font_size);

            let is_italic = ch_obj.font_is_italic()
                || fn_lower.contains("italic")
                || fn_lower.contains("oblique")
                || fn_lower.contains("slant");

            let is_mono = (ch_obj.font_is_fixed_pitch() && !ch_obj.font_is_proportional_pitch())
                || fn_lower.contains("mono")
                || fn_lower.contains("courier")
                || fn_lower.contains("consolas")
                || fn_lower.contains("code")
                || fn_lower.contains("typewriter")
                || fn_lower.contains("inconsolata")
                || fn_lower.contains("menlo")
                || fn_lower.contains("dejavusansmono");

            let color = ch_obj
                .fill_color()
                .map(|c| ColorRgb {
                    r: c.red() as f32 / 255.0,
                    g: c.green() as f32 / 255.0,
                    b: c.blue() as f32 / 255.0,
                })
                .unwrap_or_default();

            let origin_y = ch_obj
                .origin_y()
                .map(|p| p.value)
                .ok()
                .filter(|v| v.is_finite())
                .unwrap_or(rect.y0 + rect.height() * 0.2);

            chars.push(CharInfo {
                ch,
                rect,
                origin_y,
                font_name,
                font_size,
                is_bold,
                is_italic,
                is_mono,
                is_sans,
                color,
            });
        }

        if let Some(gutter) = detect_column_gutter(&chars, origin_x, width) {
            hints.v_dividers.push(gutter);
        }
        let mut lines = group_chars_into_lines(chars, &hints);
        if !yolo_regions.is_empty() {
            assign_yolo_regions(&mut lines, &yolo_regions);
        }
        let blocks = group_lines_into_blocks(lines, origin_x, width, height, &hints);

        Ok(PageLayout {
            page_index,
            origin_y,
            width,
            height,
            blocks,
            image_rects,
            yolo_regions,
            has_full_bleed_bg,
        })
    }
}

/// Assigns each extracted TextLine to its best enclosing DocLayout-YOLO semantic region.
#[inline]
fn is_rotated_glyph_angle(deg: f32) -> bool {
    if !deg.is_finite() {
        return false;
    }
    let norm = deg.rem_euclid(360.0);
    norm > 12.0 && norm < 348.0
}

/// Detects a clean 2-column vertical gutter (>= 10pt wide) near the page center so narrow-gutter
/// academic papers and modules split into columns even when DocLayout-YOLO is disabled.
fn detect_column_gutter(chars: &[CharInfo], origin_x: f32, page_width: f32) -> Option<(f32, f32, f32)> {
    if page_width < 200.0 || chars.len() < 80 {
        return None;
    }
    let bin_w = 2.0f32;
    let scan_x0 = origin_x + page_width * 0.35;
    let scan_x1 = origin_x + page_width * 0.65;
    let num_bins = ((scan_x1 - scan_x0) / bin_w).ceil().max(1.0) as usize;
    let mut occupied = vec![false; num_bins];
    let mut body_count = 0usize;
    let mut y_min = f32::INFINITY;
    let mut y_max = f32::NEG_INFINITY;

    for c in chars {
        if c.ch.is_whitespace() || c.font_size >= 13.5 {
            continue;
        }
        body_count += 1;
        y_min = y_min.min(c.rect.y0);
        y_max = y_max.max(c.rect.y1);
        if c.rect.x1 <= scan_x0 || c.rect.x0 >= scan_x1 {
            continue;
        }
        let b0 = (((c.rect.x0 - scan_x0) / bin_w).floor().max(0.0) as usize).min(num_bins - 1);
        let b1 = (((c.rect.x1 - scan_x0) / bin_w).floor().max(0.0) as usize).min(num_bins - 1);
        for slot in &mut occupied[b0..=b1] {
            *slot = true;
        }
    }
    if body_count < 80 || !y_min.is_finite() || !y_max.is_finite() {
        return None;
    }

    let mut best_start = 0usize;
    let mut best_len = 0usize;
    let mut cur_start = 0usize;
    let mut cur_len = 0usize;
    for (i, &occ) in occupied.iter().enumerate() {
        if !occ {
            if cur_len == 0 {
                cur_start = i;
            }
            cur_len += 1;
            if cur_len > best_len {
                best_len = cur_len;
                best_start = cur_start;
            }
        } else {
            cur_len = 0;
        }
    }
    // Require at least 10pt empty vertical gap (5 consecutive 2pt bins)
    if best_len < 5 {
        return None;
    }
    let gutter_x = scan_x0 + (best_start as f32 + best_len as f32 * 0.5) * bin_w;
    let left_n = chars
        .iter()
        .filter(|c| !c.ch.is_whitespace() && c.font_size < 13.5 && c.rect.x1 <= gutter_x)
        .count();
    let right_n = chars
        .iter()
        .filter(|c| !c.ch.is_whitespace() && c.font_size < 13.5 && c.rect.x0 >= gutter_x)
        .count();
    if left_n * 100 >= body_count * 15 && right_n * 100 >= body_count * 15 {
        Some((gutter_x, y_min, y_max))
    } else {
        None
    }
}

fn assign_yolo_regions(lines: &mut [TextLine], regions: &[YoloRegion]) {
    for line in lines.iter_mut() {
        let cx = line.rect.center_x();
        let cy = line.rect.center_y();
        let mut best: Option<(usize, YoloClass, f32)> = None;

        for reg in regions {
            let containment = line.rect.containment_in(reg.rect);
            let center_inside = reg.rect.contains_point(cx, cy, 2.0);
            // Figure boxes often bleed slightly above/below artwork; require strong containment
            // so adjacent prose lines are never stolen from their paragraph.
            let matches_reg = if reg.class == YoloClass::Figure {
                containment >= 0.70
            } else {
                containment >= 0.45 || (center_inside && containment >= 0.25)
            };
            if matches_reg {
                // Score prefers higher containment and higher YOLO confidence;
                // prioritize specific regions (Figure, Table, IsolateFormula, Abandon, Title) over broad PlainText
                let specificity_bonus = match reg.class {
                    YoloClass::PlainText => 0.0,
                    _ => 0.08,
                };
                let score = containment * 0.65 + reg.conf * 0.35 + specificity_bonus;
                if best.map(|b| score > b.2).unwrap_or(true) {
                    best = Some((reg.id, reg.class, score));
                }
            }
        }

        if let Some((rid, cls, _)) = best {
            line.yolo_region_id = Some(rid);
            line.yolo_class = Some(cls);
            if cls == YoloClass::Table {
                line.in_table = true;
            }
        }
    }
}

fn group_chars_into_lines(mut chars: Vec<CharInfo>, hints: &VectorHints) -> Vec<TextLine> {
    if chars.is_empty() {
        return Vec::new();
    }

    chars.sort_by(|a, b| {
        let ay = (a.rect.y0 + a.rect.y1) * 0.5;
        let by = (b.rect.y0 + b.rect.y1) * 0.5;
        by.partial_cmp(&ay)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.rect
                    .x0
                    .partial_cmp(&b.rect.x0)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    let mut bands: Vec<Vec<CharInfo>> = Vec::new();
    for c in chars {
        let cy = (c.rect.y0 + c.rect.y1) * 0.5;
        let mut placed = false;
        for band in bands.iter_mut().rev().take(6) {
            let ref_c = &band[0];
            let ref_y = (ref_c.rect.y0 + ref_c.rect.y1) * 0.5;
            let tol = ref_c.font_size.max(c.font_size) * 0.45;
            if (cy - ref_y).abs() <= tol {
                band.push(c.clone());
                placed = true;
                break;
            }
        }
        if !placed {
            bands.push(vec![c]);
        }
    }

    let mut lines: Vec<TextLine> = Vec::new();

    for mut band in bands {
        band.sort_by(|a, b| {
            a.rect
                .x0
                .partial_cmp(&b.rect.x0)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let band_y = (band[0].rect.y0 + band[0].rect.y1) * 0.5;
        let band_x0 = band.first().map(|c| c.rect.x0).unwrap_or(0.0);
        let band_x1 = band.last().map(|c| c.rect.x1).unwrap_or(0.0);
        let in_table = hints.is_in_table(band_y, band_x0, band_x1);

        let has_explicit_spaces = band.iter().any(|c| c.ch == ' ');

        // Split horizontal band into separate column segments
        let mut segments: Vec<Vec<CharInfo>> = Vec::new();
        let mut cur_seg: Vec<CharInfo> = Vec::new();

        for c in band {
            if let Some(prev) = cur_seg.last() {
                let last_non_ws = cur_seg.iter().rev().find(|x| !x.ch.is_whitespace());
                let (gap, ref_fs, ref_x1) = if let Some(lnw) = last_non_ws {
                    (c.rect.x0 - lnw.rect.x1, lnw.font_size.max(c.font_size), lnw.rect.x1)
                } else {
                    (c.rect.x0 - prev.rect.x1, prev.font_size.max(c.font_size), prev.rect.x1)
                };

                let col_split_gap = if in_table {
                    ref_fs * 0.78
                } else if ref_fs >= 13.0 {
                    ref_fs * 2.6
                } else {
                    ref_fs * 1.85
                };

                let crosses_v_border = hints.has_v_divider_between(ref_x1, c.rect.x0, band_y);
                let color_flip = last_non_ws
                    .map(|lnw| is_contrast_inversion(lnw.color, c.color))
                    .unwrap_or(false);

                if !c.ch.is_whitespace() && (gap > col_split_gap || crosses_v_border || color_flip) {
                    if !cur_seg.is_empty() {
                        segments.push(cur_seg);
                        cur_seg = Vec::new();
                    }
                }
            }
            cur_seg.push(c);
        }
        if !cur_seg.is_empty() {
            segments.push(cur_seg);
        }

        for seg in segments {
            let line = build_text_line(seg, in_table, has_explicit_spaces);
            if !line.plain_text().trim().is_empty() {
                lines.push(line);
            }
        }
    }

    lines.sort_by(|a, b| {
        b.rect
            .y1
            .partial_cmp(&a.rect.y1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.rect
                    .x0
                    .partial_cmp(&b.rect.x0)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    lines
}

fn build_text_line(chars: Vec<CharInfo>, in_table: bool, has_explicit_spaces: bool) -> TextLine {
    let start = chars
        .iter()
        .position(|c| !c.ch.is_whitespace())
        .unwrap_or(0);
    let end = chars
        .iter()
        .rposition(|c| !c.ch.is_whitespace())
        .map(|i| i + 1)
        .unwrap_or(chars.len());
    let trimmed = &chars[start..end];

    let glyphs: Vec<&CharInfo> = trimmed.iter().filter(|c| !c.ch.is_whitespace()).collect();
    let mut origin_ys: Vec<f32> = glyphs.iter().map(|c| c.origin_y).filter(|y| y.is_finite()).collect();
    origin_ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_origin_y = origin_ys.get(origin_ys.len() / 2).copied();
    if glyphs.is_empty() {
        return TextLine {
            runs: Vec::new(),
            rect: Rect::default(),
            baseline_y: 0.0,
            font_size: 10.0,
            in_table,
            yolo_region_id: None,
            yolo_class: None,
        };
    }

    let avg_fs = glyphs[0].font_size;
    let mut pos_gaps: Vec<f32> = glyphs
        .windows(2)
        .map(|w| (w[1].rect.x0 - w[0].rect.x1).max(0.0))
        .collect();
    pos_gaps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_gap = if pos_gaps.is_empty() {
        0.0
    } else {
        pos_gaps[(pos_gaps.len() * 4) / 10]
    };

    let is_wide_tracked = med_gap > avg_fs * 0.065;

    let mut runs: Vec<TextRun> = Vec::new();
    if is_wide_tracked {
        for c in glyphs {
            if let Some(last) = runs.last_mut() {
                let same_style = last.is_mono == c.is_mono
                    && last.is_bold == c.is_bold
                    && last.is_italic == c.is_italic
                    && last.is_sans == c.is_sans
                    && (last.font_size - c.font_size).abs() <= 0.8;
                let gap = c.rect.x0 - last.rect.x1;
                let word_space_thresh = (c.font_size * 0.22).max(med_gap * 2.15 + 0.6);

                if same_style && gap < c.font_size * 2.2 {
                    if gap > word_space_thresh && !last.text.ends_with(' ') {
                        last.text.push(' ');
                    }
                    last.text.push(c.ch);
                    last.rect = last.rect.union(c.rect);
                    continue;
                }
            }
            runs.push(TextRun {
                text: c.ch.to_string(),
                rect: c.rect,
                font_name: c.font_name.clone(),
                font_size: c.font_size,
                is_bold: c.is_bold,
                is_italic: c.is_italic,
                is_mono: c.is_mono,
                is_sans: c.is_sans,
                color: c.color,
            });
        }
    } else {
        let synthetic_space_ratio = if has_explicit_spaces { 0.45 } else { 0.25 };
        for c in trimmed {
            if let Some(last) = runs.last_mut() {
                let same_style = last.is_mono == c.is_mono
                    && last.is_bold == c.is_bold
                    && last.is_italic == c.is_italic
                    && last.is_sans == c.is_sans
                    && (last.font_size - c.font_size).abs() <= 0.8;
                let gap = c.rect.x0 - last.rect.x1;

                if same_style && gap < c.font_size * 1.5 {
                    if gap > c.font_size * synthetic_space_ratio
                        && !last.text.ends_with(' ')
                        && c.ch != ' '
                    {
                        last.text.push(' ');
                    }
                    last.text.push(c.ch);
                    if c.ch != ' ' {
                        last.rect = last.rect.union(c.rect);
                    }
                    continue;
                }
            }
            runs.push(TextRun {
                text: c.ch.to_string(),
                rect: c.rect,
                font_name: c.font_name.clone(),
                font_size: c.font_size,
                is_bold: c.is_bold,
                is_italic: c.is_italic,
                is_mono: c.is_mono,
                is_sans: c.is_sans,
                color: c.color,
            });
        }
    }

    if runs.is_empty() {
        return TextLine {
            runs,
            rect: Rect::default(),
            baseline_y: 0.0,
            font_size: 10.0,
            in_table,
            yolo_region_id: None,
            yolo_class: None,
        };
    }
    let mut rect = runs[0].rect;
    let mut weighted_fs = 0.0f32;
    let mut total_len = 0.0f32;
    for r in &runs {
        rect = rect.union(r.rect);
        let len = r.text.trim().chars().count() as f32;
        weighted_fs += r.font_size * len;
        total_len += len;
    }
    let font_size = if total_len > 0.0 {
        weighted_fs / total_len
    } else {
        runs[0].font_size
    };

    let baseline_y = median_origin_y.unwrap_or(rect.y0 + rect.height() * 0.18);

    TextLine {
        runs,
        rect,
        baseline_y,
        font_size,
        in_table,
        yolo_region_id: None,
        yolo_class: None,
    }
}

fn group_lines_into_blocks(
    lines: Vec<TextLine>,
    origin_x: f32,
    page_width: f32,
    _page_height: f32,
    hints: &VectorHints,
) -> Vec<TextBlock> {
    if lines.is_empty() {
        return Vec::new();
    }

    let mut groups: Vec<Vec<TextLine>> = Vec::new();

    for line in lines {
        let mut best_group: Option<usize> = None;
        let mut best_dy = f32::MAX;

        for (gi, g) in groups.iter().enumerate() {
            let Some(prev) = g.last() else { continue; };

            // Never merge across table vs non-table boundary
            if prev.in_table != line.in_table {
                continue;
            }

            // Never merge Table-of-Contents dot-leader lines or back-of-book Index entries
            let prev_plain = prev.plain_text();
            let curr_plain = line.plain_text();
            if crate::pdf::classifier::is_toc_or_dot_leader_line(&prev_plain)
                || crate::pdf::classifier::is_toc_or_dot_leader_line(&curr_plain)
                || is_index_entry_line(&prev_plain)
                || is_index_entry_line(&curr_plain)
            {
                continue;
            }

            // Never merge across distinct DocLayout-YOLO semantic regions (e.g. Title vs PlainText, Caption vs Body, Figure vs Prose).
            // Allow adjacent PlainText boxes to merge if they share the exact left margin and tight line spacing (fixes YOLO mid-paragraph splits).
            if prev.yolo_region_id.is_some()
                && line.yolo_region_id.is_some()
                && prev.yolo_region_id != line.yolo_region_id
            {
                let both_plain = prev.yolo_class == Some(YoloClass::PlainText)
                    && line.yolo_class == Some(YoloClass::PlainText);
                let same_para_flow = both_plain
                    && (prev.rect.x0 - line.rect.x0).abs() <= 3.0
                    && (prev.rect.y0 - line.rect.y1) <= ((prev.font_size + line.font_size) * 0.28);
                if !same_para_flow {
                    continue;
                }
            }
            if prev.yolo_class != line.yolo_class
                && matches!(
                    (prev.yolo_class, line.yolo_class),
                    (Some(YoloClass::Figure), _)
                        | (_, Some(YoloClass::Figure))
                        | (Some(YoloClass::Title), _)
                        | (_, Some(YoloClass::Title))
                        | (Some(YoloClass::FigureCaption), _)
                        | (_, Some(YoloClass::FigureCaption))
                        | (Some(YoloClass::TableCaption), _)
                        | (_, Some(YoloClass::TableCaption))
                        | (Some(YoloClass::Abandon), _)
                        | (_, Some(YoloClass::Abandon))
                )
            {
                continue;
            }

            let dy = prev.rect.y0 - line.rect.y1;
            let avg_fs = (prev.font_size + line.font_size) * 0.5;

            if dy < -avg_fs * 0.35 || dy > avg_fs * 0.95 {
                continue;
            }

            // NEVER merge across a horizontal PDF vector rule or shaded-row edge!
            let union_x0 = prev.rect.x0.min(line.rect.x0);
            let union_x1 = prev.rect.x1.max(line.rect.x1);
            if hints.has_h_divider_between(line.rect.y1, prev.rect.y0, union_x0, union_x1) {
                continue;
            }

            // Font size compatibility
            if (prev.font_size - line.font_size).abs() > 1.3 {
                continue;
            }

            // Mono block vs prose separation
            let prev_mono = prev.mono_ratio() >= 0.7;
            let curr_mono = line.mono_ratio() >= 0.7;
            if prev_mono != curr_mono {
                continue;
            }

            // Sans vs Serif and Bold vs Regular separation
            let prev_sans = dominant_is_sans(prev);
            let curr_sans = dominant_is_sans(&line);
            if prev_sans != curr_sans && !prev_mono {
                continue;
            }
            let prev_bold = dominant_is_bold(prev);
            let curr_bold = dominant_is_bold(&line);
            if prev_bold != curr_bold && !prev_mono {
                continue;
            }
            // Separate distinct text colors (e.g. colored callout label above black prose)
            if let (Some(pc), Some(cc)) = (
                prev.runs.first().map(|r| r.color),
                line.runs.first().map(|r| r.color),
            ) {
                let color_diff = (pc.r - cc.r).abs() + (pc.g - cc.g).abs() + (pc.b - cc.b).abs();
                if color_diff > 0.35 && !prev_mono {
                    continue;
                }
            }

            // Table-cell strict alignment & list-item preservation
            if line.in_table {
                let left_diff = (prev.rect.x0 - line.rect.x0).abs();
                if left_diff > 4.5 || dy > avg_fs * 0.55 {
                    continue;
                }
                let prev_txt = prev.plain_text();
                let curr_txt = line.plain_text();
                let prev_t = prev_txt.trim();
                let curr_t = curr_txt.trim();
                if is_url_or_domain_line(prev_t) || is_url_or_domain_line(curr_t) {
                    continue;
                }
                let prev_words = prev_t.split_whitespace().count();
                let next_starts_upper = curr_t
                    .chars()
                    .next()
                    .map(|c| c.is_uppercase())
                    .unwrap_or(false);
                if prev_words <= 3
                    && next_starts_upper
                    && !prev_t.ends_with(',')
                    && !prev_t.ends_with('-')
                    && !prev_t.ends_with("by")
                    && !prev_t.ends_with("of")
                    && !prev_t.ends_with("for")
                    && !prev_t.ends_with("to")
                    && !prev_t.ends_with("is")
                {
                    continue;
                }
            } else {
                let overlap_x = prev.rect.x1.min(line.rect.x1) - prev.rect.x0.max(line.rect.x0);
                let min_w = prev.rect.width().min(line.rect.width()).max(1.0);
                let left_diff = (prev.rect.x0 - line.rect.x0).abs();
                let center_diff = (prev.rect.center_x() - line.rect.center_x()).abs();

                let is_centered_pair = center_diff < 8.0 && overlap_x > min_w * 0.4;
                let horizontally_aligned = is_centered_pair
                    || (overlap_x > min_w * 0.25
                        && (left_diff < page_width * 0.22
                            || (prev.rect.x1 - line.rect.x1).abs() < 24.0));

                if !horizontally_aligned {
                    continue;
                }

                // Do not merge a new indented paragraph into an already multi-line paragraph
                if g.len() >= 2 && !is_centered_pair {
                    let base_x0 = g[1].rect.x0;
                    if line.rect.x0 - base_x0 > avg_fs * 0.9
                        && line.rect.x0 - base_x0 < avg_fs * 3.5
                    {
                        continue;
                    }
                }
            }

            let trimmed = line.plain_text();
            if starts_with_list_marker(trimmed.trim_start()) {
                continue;
            }

            if dy < best_dy {
                best_dy = dy;
                best_group = Some(gi);
            }
        }

        if let Some(gi) = best_group {
            groups[gi].push(line);
        } else {
            groups.push(vec![line]);
        }
    }

    let mut blocks: Vec<TextBlock> = groups
        .into_iter()
        .enumerate()
        .map(|(id, lines)| build_text_block(id, lines))
        .collect();

    // Detect standalone page-centered single-line blocks (e.g. title page author/city, centered chapter titles)
    // while avoiding flush-left 1-line paragraphs that share a column x0 with other blocks on the page.
    let page_x1 = origin_x + page_width;
    let page_cx = origin_x + page_width * 0.5;
    let x0_snap: Vec<(f32, Rect)> = blocks.iter().map(|b| (b.rect.x0, b.rect)).collect();
    for (i, b) in blocks.iter_mut().enumerate() {
        if b.lines.len() == 1 && !b.is_tight_box && b.alignment == Alignment::Left {
            let cx = b.rect.center_x();
            let left_m = b.rect.x0 - origin_x;
            let right_m = page_x1 - b.rect.x1;
            let has_same_left_col = x0_snap
                .iter()
                .enumerate()
                .any(|(j, (ox0, _))| j != i && (*ox0 - b.rect.x0).abs() <= 4.0);
            let has_horiz_neighbor = x0_snap.iter().enumerate().any(|(j, (_, orect))| {
                j != i && (b.rect.y1.min(orect.y1) - b.rect.y0.max(orect.y0)) > 0.0
            });
            if (cx - page_cx).abs() <= 9.0
                && left_m > page_width * 0.15
                && right_m > page_width * 0.15
                && !has_same_left_col
                && !has_horiz_neighbor
            {
                b.alignment = Alignment::Center;
                // Expand symmetrically around cx so slightly longer translations stay on 1 centered line
                let half_avail = (cx - (origin_x + 36.0))
                    .min(page_x1 - 36.0 - cx)
                    .max(b.rect.width() * 0.5);
                let target_half = (b.rect.width() * 0.75 + 24.0).min(half_avail);
                b.rect.x0 = cx - target_half;
                b.rect.x1 = cx + target_half;
            }
        }
    }

    // Detect standalone single-line right-aligned blocks (e.g. edition/subtitle lines sharing x1
    // with a right-aligned title block, or isolated flush-right lines) and expand them leftward.
    let right_anchors: Vec<f32> = blocks
        .iter()
        .filter(|b| b.alignment == Alignment::Right)
        .map(|b| b.rect.x1)
        .collect();
    for (i, b) in blocks.iter_mut().enumerate() {
        if b.lines.len() == 1 && !b.is_tight_box && b.alignment == Alignment::Left {
            let left_m = b.rect.x0 - origin_x;
            let right_m = page_x1 - b.rect.x1;
            let has_same_left_col = x0_snap
                .iter()
                .enumerate()
                .any(|(j, (ox0, _))| j != i && (*ox0 - b.rect.x0).abs() <= 4.0);
            let has_horiz_neighbor = x0_snap.iter().enumerate().any(|(j, (_, orect))| {
                j != i && (b.rect.y1.min(orect.y1) - b.rect.y0.max(orect.y0)) > 0.0
            });
            let matches_right_anchor = right_anchors
                .iter()
                .any(|&rx| (b.rect.x1 - rx).abs() <= 5.0);
            let flush_right_isolated = left_m > page_width * 0.45 && right_m < page_width * 0.25;
            if !has_same_left_col
                && !has_horiz_neighbor
                && (matches_right_anchor || flush_right_isolated)
            {
                b.alignment = Alignment::Right;
                // Expand leftward so longer translations grow left while staying flush-right at x1
                b.rect.x0 = (origin_x + 36.0).min(b.rect.x0);
            }
        }
    }

    // Expand each tight table-cell block or single-line left-aligned block up to the next
    // true same-row horizontal neighbor (y_overlap > 0.0) or the page's right text margin.
    // Using y_overlap > 0.0 prevents indented paragraphs below a heading from clamping the heading's width.
    let page_right_margin = blocks
        .iter()
        .map(|b| b.rect.x1)
        .filter(|x| x.is_finite() && *x < page_x1 - 12.0)
        .fold(page_x1 - 48.0, f32::max)
        .min(page_x1 - 36.0);
    let snapshot: Vec<(Rect, bool)> = blocks.iter().map(|b| (b.rect, b.is_tight_box)).collect();
    for (i, b) in blocks.iter_mut().enumerate() {
        // Keep light-on-dark badges (e.g. white "NOTE" in a dark box) clamped to their dark container
        let is_light_badge = b.lines.len() == 1 && color_luma(b.color) >= 0.72;
        let is_single_left = b.lines.len() == 1 && b.alignment == Alignment::Left;
        if is_light_badge || (!b.is_tight_box && !is_single_left) {
            continue;
        }
        let mut next_x0 = page_right_margin + 8.0;
        for (j, (other, other_tight)) in snapshot.iter().enumerate() {
            if i == j || (!other_tight && b.is_tight_box) {
                continue;
            }
            let y_overlap = b.rect.y1.min(other.y1) - b.rect.y0.max(other.y0);
            if y_overlap > 0.0 && other.x0 > b.rect.x0 + 6.0 {
                if other.x0 < next_x0 {
                    next_x0 = other.x0;
                }
            }
        }
        let available_x1 = (next_x0 - 8.0).max(b.rect.x1);
        b.rect.x1 = available_x1;
    }

    blocks
}

fn starts_with_list_marker(t: &str) -> bool {
    if t.starts_with("• ")
        || t.starts_with("- ")
        || t.starts_with("▪ ")
        || t.starts_with("▸ ")
        || t.starts_with("○ ")
        || t.starts_with("◆ ")
        || t.starts_with("❖ ")
    {
        return true;
    }
    // Numbered list items: "1. ", "12) ", "(1) "
    let s = t.strip_prefix('(').unwrap_or(t);
    let digits = s.bytes().take_while(|b| b.is_ascii_digit()).count();
    if (1..=3).contains(&digits) {
        let rest = &s[digits..];
        if rest.starts_with(". ") || rest.starts_with(") ") {
            return true;
        }
    }
    false
}

fn is_url_or_domain_line(s: &str) -> bool {
    let t = s.trim();
    t.starts_with("http://")
        || t.starts_with("https://")
        || t.starts_with("*.")
        || (t.contains(".com") && !t.contains(' '))
        || (t.contains(".net") && !t.contains(' '))
        || (t.contains(".org") && !t.contains(' '))
}

fn dominant_is_bold(line: &TextLine) -> bool {
    let mut bold = 0usize;
    let mut total = 0usize;
    for r in &line.runs {
        if r.is_mono {
            continue;
        }
        let n = r.text.trim().chars().count();
        total += n;
        if r.is_bold {
            bold += n;
        }
    }
    total > 0 && bold * 2 >= total
}

fn dominant_is_sans(line: &TextLine) -> bool {
    let mut sans = 0usize;
    let mut total = 0usize;
    for r in &line.runs {
        if r.is_mono {
            continue;
        }
        let n = r.text.trim().chars().count();
        total += n;
        if r.is_sans {
            sans += n;
        }
    }
    total > 0 && sans * 2 >= total
}

fn normalize_extracted_char(raw_ch: char, fn_lower: &str) -> char {
    if raw_ch == '\u{0002}' || raw_ch == '\u{00ad}' || raw_ch == '\u{2010}' {
        return '-';
    }
    if fn_lower.contains("dingbat")
        || fn_lower.contains("wingding")
        || fn_lower.contains("webding")
    {
        return match raw_ch {
            'l' => '•',
            'm' => '○',
            'n' | 'o' | 'p' | 'q' | 'r' => '▪',
            't' | 'u' => '◆',
            'v' | 'w' => '❖',
            '4' => '✓',
            '8' => '✗',
            _ => raw_ch,
        };
    }
    raw_ch
}

fn detect_font_style(
    weight: Option<PdfFontWeight>,
    fn_lower: &str,
    is_sans_flag: bool,
    font_size: f32,
) -> (bool, bool) {
    let is_sans = is_sans_flag
        || fn_lower.contains("sans")
        || fn_lower.contains("futura")
        || fn_lower.contains("helvetica")
        || fn_lower.contains("arial")
        || fn_lower.contains("heroic")
        || fn_lower.contains("dogma")
        || fn_lower.contains("gothic")
        || fn_lower.contains("inter")
        || fn_lower.contains("roboto")
        || fn_lower.contains("calibri")
        || fn_lower.contains("myriad")
        || fn_lower.contains("formata")
        || fn_lower.contains("frutiger")
        || fn_lower.contains("univers")
        || fn_lower.contains("franklin")
        || fn_lower.contains("avenir")
        || fn_lower.contains("segoe");

    let is_heavy = weight
        .map(|w| {
            matches!(
                w,
                PdfFontWeight::Weight600
                    | PdfFontWeight::Weight700Bold
                    | PdfFontWeight::Weight800
                    | PdfFontWeight::Weight900
            )
        })
        .unwrap_or(false)
        || fn_lower.contains("bold")
        || fn_lower.contains("heavy")
        || fn_lower.contains("black")
        || fn_lower.contains("semibold")
        || fn_lower.contains("demi");

    let is_medium = weight
        .map(|w| matches!(w, PdfFontWeight::Weight500))
        .unwrap_or(false)
        || fn_lower.contains("medium")
        || fn_lower.contains("-med")
        || fn_lower.ends_with("med");

    let is_bold = is_heavy || (is_medium && (is_sans || font_size >= 11.5));
    (is_sans, is_bold)
}

fn detect_alignment(lines: &[TextLine]) -> Alignment {
    if lines.len() >= 2 {
        let c0 = lines[0].rect.center_x();
        let x0 = lines[0].rect.x0;
        let x1 = lines[0].rect.x1;
        let all_centered = lines
            .iter()
            .skip(1)
            .all(|l| (l.rect.center_x() - c0).abs() <= 7.5);
        // Require BOTH left and right edges to shift symmetrically around the same center
        // so centered titles (whether line 0 is wider or narrower than line 1) are detected,
        // while first-line-indented prose (same right margin) stays Left-aligned.
        let any_left_shift = lines.iter().skip(1).any(|l| (l.rect.x0 - x0).abs() > 8.0);
        let any_right_shift = lines.iter().skip(1).any(|l| (l.rect.x1 - x1).abs() > 8.0);
        if all_centered && any_left_shift && any_right_shift {
            return Alignment::Center;
        }

        // Flush-right blocks share x1 while x0 varies; exclude first-line-indented justified prose.
        let all_right = lines.iter().skip(1).all(|l| (l.rect.x1 - x1).abs() <= 4.5);
        if all_right && any_left_shift {
            let line0_wider = lines[1].rect.x0 > x0 + 8.0;
            let deep_shift = x0 - lines[1].rect.x0 > lines[0].font_size * 3.0;
            let ragged_rest = lines.len() >= 3
                && lines
                    .iter()
                    .skip(2)
                    .any(|l| (l.rect.x0 - lines[1].rect.x0).abs() > 8.0);
            if line0_wider || deep_shift || ragged_rest {
                return Alignment::Right;
            }
        }
    }
    Alignment::Left
}

fn build_text_block(id: usize, lines: Vec<TextLine>) -> TextBlock {
    if lines.is_empty() {
        return TextBlock {
            id,
            lines,
            rect: Rect::default(),
            line_slots: Vec::new(),
            alignment: Alignment::Left,
            dominant_font: FontFamilyKind::Serif,
            font_size: 10.0,
            line_height: 12.0,
            color: ColorRgb::default(),
            kind: crate::pdf::BlockKind::Prose,
            yolo_class: None,
            translate: false,
            masked_text: String::new(),
            placeholders: Vec::new(),
            translated_text: None,
            is_tight_box: false,
        };
    }
    let mut rect = lines[0].rect;
    let mut line_slots = Vec::with_capacity(lines.len());
    let alignment = detect_alignment(&lines);
    let in_table = lines.iter().any(|l| l.in_table);
    let yolo_class = lines.iter().find_map(|l| l.yolo_class);

    let mut serif_n = 0usize;
    let mut serif_bold_n = 0usize;
    let mut serif_italic_n = 0usize;
    let mut sans_n = 0usize;
    let mut sans_bold_n = 0usize;
    let mut mono_n = 0usize;

    let mut weighted_fs = 0.0f32;
    let mut total_chars = 0usize;
    let mut color = lines.first().and_then(|l| l.runs.first()).map(|r| r.color).unwrap_or_default();

    for l in &lines {
        rect = rect.union(l.rect);
        line_slots.push(LineSlot {
            x0: l.rect.x0,
            x1: l.rect.x1,
        });
        for r in &l.runs {
            let n = r.text.chars().filter(|c| !c.is_whitespace()).count();
            total_chars += n;
            weighted_fs += r.font_size * (n as f32);
            if n > 0 {
                color = r.color;
            }
            if r.is_mono {
                mono_n += n;
            } else if r.is_sans {
                if r.is_bold {
                    sans_bold_n += n;
                } else {
                    sans_n += n;
                }
            } else if r.is_bold {
                serif_bold_n += n;
            } else if r.is_italic {
                serif_italic_n += n;
            } else {
                serif_n += n;
            }
        }
    }

    let font_size = if total_chars > 0 {
        weighted_fs / total_chars as f32
    } else {
        lines[0].font_size
    };

    let line_height = if lines.len() >= 2 {
        let mut sum = 0.0f32;
        for w in lines.windows(2) {
            sum += (w[0].baseline_y - w[1].baseline_y).abs();
        }
        (sum / (lines.len() - 1) as f32).clamp(font_size * 1.05, font_size * 1.6)
    } else {
        font_size * 1.22
    };

    let dominant_font = [
        (FontFamilyKind::Serif, serif_n),
        (FontFamilyKind::SerifBold, serif_bold_n),
        (FontFamilyKind::SerifItalic, serif_italic_n),
        (FontFamilyKind::Sans, sans_n),
        (FontFamilyKind::SansBold, sans_bold_n),
        (FontFamilyKind::Mono, mono_n),
    ]
    .into_iter()
    .max_by_key(|&(_, count)| count)
    .map(|(k, _)| k)
    .unwrap_or(FontFamilyKind::Serif);

    let is_single_line = lines.len() == 1;
    TextBlock {
        id,
        lines,
        rect,
        line_slots,
        alignment,
        dominant_font,
        font_size,
        line_height,
        color,
        kind: crate::pdf::BlockKind::Prose,
        yolo_class,
        translate: true,
        masked_text: String::new(),
        placeholders: Vec::new(),
        translated_text: None,
        is_tight_box: in_table || (is_single_line && color_luma(color) >= 0.72),
    }
}

#[inline]
fn color_luma(c: ColorRgb) -> f32 {
    0.299 * c.r + 0.587 * c.g + 0.114 * c.b
}

#[inline]
fn is_contrast_inversion(a: ColorRgb, b: ColorRgb) -> bool {
    let la = color_luma(a);
    let lb = color_luma(b);
    (la >= 0.72 && lb <= 0.35) || (la <= 0.35 && lb >= 0.72)
}

/// Detects back-of-book index entries ending with page numbers (e.g. "encryption, 312, 338-339")
/// so consecutive index entries are never merged into a single reflowed paragraph.
fn is_index_entry_line(text: &str) -> bool {
    let t = text.trim();
    if t.len() > 80 {
        return false;
    }
    let Some((_, tail)) = t.rsplit_once(", ") else {
        return false;
    };
    let tail = tail.trim();
    !tail.is_empty()
        && tail
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, ',' | ' ' | '-' | '\u{2013}' | '\u{2014}'))
        && tail.chars().any(|c| c.is_ascii_digit())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_line(x0: f32, x1: f32, y: f32) -> TextLine {
        TextLine {
            runs: vec![TextRun {
                text: "Sample".to_string(),
                rect: Rect::new(x0, y, x1, y + 14.0),
                font_name: "Sans".to_string(),
                font_size: 14.0,
                is_bold: true,
                is_italic: false,
                is_mono: false,
                is_sans: true,
                color: ColorRgb::default(),
            }],
            rect: Rect::new(x0, y, x1, y + 14.0),
            baseline_y: y + 2.0,
            font_size: 14.0,
            in_table: false,
            yolo_region_id: None,
            yolo_class: None,
        }
    }

    #[test]
    fn detect_alignment_centers_narrow_over_wide_and_keeps_indented_prose_left() {
        // Centered subtitle where line 0 is narrower than line 1 (e.g. title pages)
        let centered = vec![mk_line(93.2, 414.4, 404.0), mk_line(60.0, 445.5, 379.0)];
        assert_eq!(detect_alignment(&centered), Alignment::Center);

        // Normal first-line-indented left-aligned paragraph (same right margin)
        let indented = vec![mk_line(138.0, 446.0, 404.0), mk_line(120.0, 446.0, 390.0)];
        assert_eq!(detect_alignment(&indented), Alignment::Left);
    }

    #[test]
    fn single_line_heading_above_indented_paragraph_expands_full_width() {
        let heading = mk_line(72.0, 130.0, 600.0);
        let mut indented_para = mk_line(92.0, 440.0, 582.0);
        indented_para.runs[0].is_bold = false; // 4pt gap below heading, indented +20pt
        let blocks = group_lines_into_blocks(
            vec![heading, indented_para],
            0.0,
            504.0,
            666.0,
            &VectorHints::default(),
        );
        assert_eq!(blocks.len(), 2);
        // Heading must NOT be clamped to indented_para.x0 (92.0); it must expand to page right margin (~440.0+)
        assert!(
            blocks[0].rect.x1 >= 430.0,
            "heading width was clamped by paragraph below: x1={}",
            blocks[0].rect.x1
        );
    }

    #[test]
    fn nonzero_cropbox_detects_center_and_right_margin() {
        // CropBox [55.0, 50.0, 585.0, 716.0] => origin_x=55, width=530, page_cx=320, page_x1=585
        let centered_title = mk_line(260.0, 380.0, 600.0);
        let left_heading = mk_line(105.0, 210.0, 520.0);
        let blocks = group_lines_into_blocks(
            vec![centered_title, left_heading],
            55.0,
            530.0,
            666.0,
            &VectorHints::default(),
        );
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].alignment, Alignment::Center);
        // Right margin should expand near page_x1 - 48 = 537, not 530 - 48 = 482
        assert!(blocks[1].rect.x1 > 520.0, "expected x1 > 520, got {}", blocks[1].rect.x1);
    }

    #[test]
    fn dingbat_bullets_and_medium_sans_bold_normalize_universally() {
        assert_eq!(normalize_extracted_char('n', "oblonp+zapfdingbats"), '▪');
        assert_eq!(normalize_extracted_char('l', "wingdings-regular"), '•');
        assert_eq!(normalize_extracted_char('n', "palatino-roman"), 'n');

        let (sans, bold) = detect_font_style(None, "oblinp+formata-medium", false, 14.0);
        assert!(sans && bold);
        let (sans_body, bold_body) = detect_font_style(None, "palatino-roman", false, 10.0);
        assert!(!sans_body && !bold_body);
    }

    #[test]
    fn right_aligned_multiline_and_single_line_blocks_preserve_right_anchor() {
        // Multi-line flush-right title (line 0 wider than line 1, same x1=460)
        let title = vec![mk_line(180.0, 460.0, 520.0), mk_line(210.0, 460.0, 496.0)];
        assert_eq!(detect_alignment(&title), Alignment::Right);

        // Single-line subtitle sharing x1=460 with the right-aligned title stays Right and expands leftward
        let sub = mk_line(350.0, 460.0, 440.0);
        let blocks = group_lines_into_blocks(
            vec![title[0].clone(), title[1].clone(), sub],
            55.0,
            530.0,
            666.0,
            &VectorHints::default(),
        );
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].alignment, Alignment::Right);
        assert_eq!(blocks[1].alignment, Alignment::Right);
        assert!((blocks[1].rect.x1 - 460.0).abs() < 0.5);
        assert!(blocks[1].rect.x0 < 100.0);
    }

    #[test]
    fn numbered_list_items_and_unicode_hyphens_handled_universally() {
        assert_eq!(normalize_extracted_char('\u{2010}', "palatino-roman"), '-');
        assert!(starts_with_list_marker("1. First step"));
        assert!(starts_with_list_marker("(2) Second step"));
        assert!(!starts_with_list_marker("2011 Wiley Publishing"));
    }

    #[test]
    fn rotated_glyph_angles_and_two_column_gutter_detected_universally() {
        assert!(!is_rotated_glyph_angle(0.0));
        assert!(!is_rotated_glyph_angle(355.0));
        assert!(is_rotated_glyph_angle(90.0));
        assert!(is_rotated_glyph_angle(45.0));
        assert!(is_rotated_glyph_angle(270.0));

        // Simulate 2-column paper (width 500, left col [40..235], right col [250..460], 15pt gutter at x=242.5)
        let mut chars = Vec::new();
        for row in 0..10 {
            let y = 600.0 - row as f32 * 14.0;
            for i in 0..12 {
                let lx = 40.0 + i as f32 * 15.0;
                chars.push(CharInfo {
                    ch: 'a',
                    rect: Rect::new(lx, y, lx + 8.0, y + 10.0),
                    origin_y: y + 2.0,
                    font_name: "Times".into(),
                    font_size: 10.0,
                    is_bold: false,
                    is_italic: false,
                    is_mono: false,
                    is_sans: false,
                    color: ColorRgb::default(),
                });
                let rx = 252.0 + i as f32 * 15.0;
                chars.push(CharInfo {
                    ch: 'b',
                    rect: Rect::new(rx, y, rx + 8.0, y + 10.0),
                    origin_y: y + 2.0,
                    font_name: "Times".into(),
                    font_size: 10.0,
                    is_bold: false,
                    is_italic: false,
                    is_mono: false,
                    is_sans: false,
                    color: ColorRgb::default(),
                });
            }
        }
        let g = detect_column_gutter(&chars, 0.0, 500.0).expect("should detect 15pt column gutter");
        assert!(g.0 > 220.0 && g.0 < 260.0, "unexpected gutter_x={}", g.0);
    }

    #[test]
    fn inline_inverted_badge_splits_from_adjacent_body_text() {
        let white = ColorRgb { r: 1.0, g: 1.0, b: 1.0 };
        let black = ColorRgb { r: 0.0, g: 0.0, b: 0.0 };
        let mut chars = Vec::new();
        for (i, ch) in "NOTE".chars().enumerate() {
            let x = 164.0 + i as f32 * 7.5;
            chars.push(CharInfo {
                ch,
                rect: Rect::new(x, 545.0, x + 7.0, 556.0),
                origin_y: 545.3,
                font_name: "Arial-Bold".into(),
                font_size: 11.0,
                is_bold: true,
                is_italic: false,
                is_mono: false,
                is_sans: true,
                color: white,
            });
        }
        for (i, ch) in "For an attacker".chars().enumerate() {
            let x = 200.5 + i as f32 * 5.0;
            chars.push(CharInfo {
                ch,
                rect: Rect::new(x, 545.0, x + 4.5, 554.0),
                origin_y: 545.3,
                font_name: "Arial-Bold".into(),
                font_size: 9.0,
                is_bold: true,
                is_italic: false,
                is_mono: false,
                is_sans: true,
                color: black,
            });
        }
        let lines = group_chars_into_lines(chars, &VectorHints::default());
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].plain_text().trim(), "NOTE");
        assert_eq!(lines[1].plain_text().trim(), "For an attacker");
    }
}
