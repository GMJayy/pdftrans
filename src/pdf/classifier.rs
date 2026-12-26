use crate::config::Glossary;
use crate::pdf::layout_ai::YoloClass;
use crate::pdf::{BlockKind, FontFamilyKind, PageLayout, TextBlock};
use regex::{Captures, Regex};
use std::sync::OnceLock;

fn url_or_path_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?x)
            https?://[^\s\)\]>,"']+ |
            \bwww\.[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+(?:/[^\s\)\]>,"']*)? |
            \b(?:GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s+/[^\s,"']* |
            \b(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?\b |
            \b[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{0,4}){2,7}\b |
            (?:\s|^)(/[a-zA-Z0-9._-]+(?:/[a-zA-Z0-9._?=&%-]+)+) |
            \b[a-zA-Z0-9_.-]+\.(?:php|js|ts|tsx|jsx|py|rb|go|java|sh|html|htm|xml|json|sql|conf|cfg|ini|env|yaml|yml|toml|exe|so|dll|pem|crt|key|log|txt|pdf|rs)\b
        "#)
        .unwrap()
    })
}

fn unmask_zxc_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\bZXC\s*(\d+)\b").unwrap())
}

#[inline]
fn is_page_number_token(t: &str) -> bool {
    if t.is_empty() || t.len() > 8 {
        return false;
    }
    if t.chars().all(|c| c.is_ascii_digit()) {
        return true;
    }
    // Roman numerals used in front-matter TOC (e.g. vii, xix, xxiv)
    t.chars()
        .all(|c| matches!(c.to_ascii_lowercase(), 'i' | 'v' | 'x' | 'l' | 'c' | 'd' | 'm'))
}

/// Zero-regex O(N) Table-of-Contents dot-leader check supporting both dense ("....")
/// and spaced (". . . .") leaders with Arabic or Roman page numbers.
#[inline]
pub fn is_toc_or_dot_leader_line(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    // Check dense dot leaders ("....")
    if let Some((_, tail)) = trimmed.rsplit_once("....") {
        let t = tail.trim_start_matches('.').trim();
        if t.is_empty() || is_page_number_token(t) {
            return true;
        }
    }
    // Check spaced dot leaders (". . ." or ".\u{00a0}.\u{00a0}.")
    let normalized = trimmed.replace('\u{00a0}', " ");
    if let Some((_, tail)) = normalized.rsplit_once(". . .") {
        let t = tail.trim_start_matches(|c: char| c == '.' || c.is_whitespace()).trim();
        if t.is_empty() || is_page_number_token(t) {
            return true;
        }
    }
    // Fallback: dense run of 3+ ". ." sequences in a TOC line ending with a page number
    if normalized.matches(". .").count() >= 3 {
        if let Some(last_tok) = normalized.split_whitespace().last() {
            if is_page_number_token(last_tok.trim_start_matches('.')) {
                return true;
            }
        }
    }
    false
}

fn parse_roman_lower(s: &str) -> Option<u32> {
    if s.is_empty() || s.len() > 8 || !s.chars().all(|c| c.is_ascii_lowercase()) {
        return None;
    }
    let val = |c: char| -> Option<u32> {
        match c {
            'i' => Some(1),
            'v' => Some(5),
            'x' => Some(10),
            'l' => Some(50),
            'c' => Some(100),
            _ => None,
        }
    };
    let mut total = 0u32;
    let mut prev = 0u32;
    for c in s.chars().rev() {
        let v = val(c)?;
        if v < prev {
            total = total.checked_sub(v)?;
        } else {
            total += v;
            prev = v;
        }
    }
    (1..=250).contains(&total).then_some(total)
}

fn parse_toc_page_num(tok: &str) -> Option<u32> {
    if tok.chars().all(|c| c.is_ascii_digit()) {
        let n: u32 = tok.parse().ok()?;
        // Offset Arabic numbers above Roman front-matter (1..=250) so sequences stay monotonic
        return (1..=5000).contains(&n).then_some(1000 + n);
    }
    parse_roman_lower(tok)
}

/// Detects modern dotless Table-of-Contents pages (left titles + right-aligned monotonic page numbers,
/// either on the same extracted line or split into separate left/right column blocks).
fn is_dotless_toc_page(layout: &PageLayout, total_lines: usize) -> bool {
    if total_lines < 5 {
        return false;
    }
    let all_lines: Vec<(&crate::pdf::TextLine, String)> = layout
        .blocks
        .iter()
        .flat_map(|b| b.lines.iter())
        .map(|l| (l, l.plain_text()))
        .collect();

    let mut rows: Vec<(f32, u32)> = Vec::new();
    for (idx, (line, raw)) in all_lines.iter().enumerate() {
        let t = raw.trim();
        if t.is_empty() {
            continue;
        }
        let mut parts = t.split_whitespace();
        let Some(last) = parts.next_back() else {
            continue;
        };
        let Some(pnum) = parse_toc_page_num(last) else {
            continue;
        };
        if parts.clone().next().is_some() {
            // Case A: inline "Title ... 159"
            let alpha_count = t[..t.len() - last.len()]
                .chars()
                .filter(|c| c.is_alphabetic())
                .count();
            if alpha_count >= 2 {
                rows.push((line.rect.center_y(), pnum));
            }
        } else {
            // Case B: standalone right-column page number paired with a left-column title on the same Y row
            let has_left_title = all_lines.iter().enumerate().any(|(j, (other, otext))| {
                if j == idx || other.rect.x1 >= line.rect.x0 - 4.0 {
                    return false;
                }
                let y_ov = line.rect.y1.min(other.rect.y1) - line.rect.y0.max(other.rect.y0);
                let min_h = line.rect.height().min(other.rect.height()).max(1.0);
                y_ov > min_h * 0.35 && otext.chars().filter(|c| c.is_alphabetic()).count() >= 2
            });
            if has_left_title {
                rows.push((line.rect.center_y(), pnum));
            }
        }
    }

    if rows.len() < 5 || rows.len() * 10 < total_lines * 3 {
        return false;
    }
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut distinct = std::collections::HashSet::new();
    for &(_, n) in &rows {
        distinct.insert(n);
    }
    if distinct.len() < 3 {
        return false;
    }
    let pairs = rows.len() - 1;
    let non_decreasing = rows.windows(2).filter(|w| w[0].1 <= w[1].1).count();
    non_decreasing * 10 >= pairs * 7
}

pub fn classify_page(layout: &mut PageLayout, _glossary: &Glossary) {
    let origin_y = layout.origin_y;
    let page_w = layout.width;
    let page_h = layout.height;

    // Protect full-bleed graphical book covers / back-covers / posters so cover typography
    // and marketing artwork over full-page background images are never mangled.
    if layout.has_full_bleed_bg && !layout.blocks.is_empty() {
        let has_display_title = layout.blocks.iter().any(|b| b.font_size >= 26.0);
        let light_text_blocks = layout
            .blocks
            .iter()
            .filter(|b| (b.color.r + b.color.g + b.color.b) > 2.1)
            .count();
        let mostly_light_on_dark = light_text_blocks * 2 >= layout.blocks.len();
        if layout.page_index == 0 || has_display_title || mostly_light_on_dark {
            for b in &mut layout.blocks {
                b.kind = BlockKind::SymbolOrNumber;
                b.translate = false;
            }
            return;
        }
    }

    // Protect entire Table-of-Contents pages (including chapter/part headers without dot leaders)
    // so chapter numbers, titles, dot leaders, and right-aligned page numbers stay intact.
    let total_lines: usize = layout.blocks.iter().map(|b| b.lines.len()).sum();
    let toc_lines: usize = layout
        .blocks
        .iter()
        .flat_map(|b| b.lines.iter())
        .filter(|l| is_toc_or_dot_leader_line(&l.plain_text()))
        .count();
    if (toc_lines >= 4 && toc_lines * 4 >= total_lines) || is_dotless_toc_page(layout, total_lines) {
        for b in &mut layout.blocks {
            b.kind = BlockKind::TocEntry;
            b.translate = false;
        }
        return;
    }

    let rects: Vec<_> = layout.blocks.iter().map(|b| b.rect).collect();
    let has_horiz_neighbor: Vec<bool> = rects
        .iter()
        .enumerate()
        .map(|(i, r)| {
            rects.iter().enumerate().any(|(j, other)| {
                if i == j {
                    return false;
                }
                let y_overlap = r.y1.min(other.y1) - r.y0.max(other.y0);
                let min_h = r.height().min(other.height()).max(1.0);
                y_overlap > min_h * 0.35
            })
        })
        .collect();

    for (idx, block) in layout.blocks.iter_mut().enumerate() {
        classify_block(block, origin_y, page_w, page_h, has_horiz_neighbor[idx]);
    }
}

fn classify_block(block: &mut TextBlock, origin_y: f32, page_w: f32, page_h: f32, has_horiz_neighbor: bool) {
    let raw_joined = join_block_lines_plain(block);
    let trimmed = raw_joined.trim();

    // 0. DocLayout-YOLO semantic protection
    if let Some(cls) = block.yolo_class {
        match cls {
            YoloClass::Abandon => {
                block.kind = BlockKind::HeaderFooter;
                block.translate = false;
                return;
            }
            YoloClass::IsolateFormula => {
                block.kind = BlockKind::SymbolOrNumber;
                block.translate = false;
                return;
            }
            YoloClass::Figure => {
                let words = trimmed.split_whitespace().count();
                if words <= 5 || block.lines.len() <= 2 {
                    block.kind = BlockKind::SymbolOrNumber;
                    block.translate = false;
                    return;
                }
            }
            _ => {}
        }
    }

    // 1. Empty or pure digits / symbols / callouts
    let alpha_count = trimmed.chars().filter(|c| c.is_alphabetic()).count();
    let total_non_ws = trimmed.chars().filter(|c| !c.is_whitespace()).count();
    if alpha_count < 2 || total_non_ws == 0 {
        block.kind = BlockKind::SymbolOrNumber;
        block.translate = false;
        return;
    }

    let is_symbol_font = block.lines.iter().all(|l| {
        l.runs.iter().all(|r| {
            let f = r.font_name.to_lowercase();
            f.contains("annotation")
                || f.contains("symbol")
                || f.contains("wingding")
                || f.contains("dingbat")
        })
    });
    if is_symbol_font {
        block.kind = BlockKind::SymbolOrNumber;
        block.translate = false;
        return;
    }

    // 2. Running header / footer
    if block.lines.len() <= 2
        && (block.rect.y0 > origin_y + page_h * 0.925 || block.rect.y1 < origin_y + page_h * 0.075)
        && trimmed.len() < 90
    {
        block.kind = BlockKind::HeaderFooter;
        block.translate = false;
        return;
    }

    // 3. Code block detection
    let avg_mono: f32 = block.lines.iter().map(|l| l.mono_ratio()).sum::<f32>()
        / block.lines.len().max(1) as f32;
    if block.dominant_font == FontFamilyKind::Mono || avg_mono >= 0.65 || looks_like_code(trimmed) {
        block.kind = BlockKind::CodeBlock;
        block.translate = false;
        return;
    }

    // 4. TOC dot-leader entries (zero-regex, dense & spaced leaders, Arabic & Roman numerals)
    if is_toc_or_dot_leader_line(trimmed)
        || block
            .lines
            .iter()
            .any(|l| is_toc_or_dot_leader_line(&l.plain_text()))
    {
        block.kind = BlockKind::TocEntry;
        block.translate = false;
        return;
    }

    // 5. Table cell, heading, or prose
    if block.yolo_class == Some(YoloClass::Table)
        || (has_horiz_neighbor && block.rect.width() < page_w * 0.48)
    {
        block.kind = BlockKind::TableCell;
        block.is_tight_box = true;
    } else if block.yolo_class == Some(YoloClass::Title)
        || block.font_size >= 12.2
        || (matches!(
            block.dominant_font,
            FontFamilyKind::SansBold | FontFamilyKind::SerifBold
        ) && block.lines.len() <= 3
            && trimmed.len() < 120)
    {
        block.kind = BlockKind::Heading;
    } else {
        block.kind = BlockKind::Prose;
    }

    // 6. Build masked text preserving inline monospace runs and URLs/IPs/paths as placeholders
    let (masked, placeholders) = build_masked_text(block);
    block.masked_text = masked;
    block.placeholders = placeholders;

    if trimmed.starts_with("*.") && !trimmed.contains(' ') {
        block.translate = false;
        return;
    }

    let remaining_words = block
        .masked_text
        .split_whitespace()
        .filter(|w| !w.starts_with("ZXC") && w.chars().any(|c| c.is_alphabetic()))
        .count();
    block.translate = remaining_words > 0;
}

fn looks_like_code(text: &str) -> bool {
    let t = text.trim();
    if t.starts_with("GET ")
        || t.starts_with("POST ")
        || t.starts_with("PUT ")
        || t.starts_with("DELETE ")
        || t.starts_with("HTTP/1.")
        || t.starts_with("HTTP/2")
        || t.starts_with("Host:")
        || t.starts_with("Cookie:")
        || t.starts_with("Set-Cookie:")
        || t.starts_with("User-Agent:")
        || t.starts_with("Content-Type:")
        || t.starts_with("Content-Length:")
        || t.starts_with("Authorization:")
        || t.starts_with("Accept:")
        || t.starts_with("Referer:")
        || t.starts_with("Location:")
        || t.starts_with("Server:")
        || t.starts_with("curl ")
        || t.starts_with("nmap ")
        || t.starts_with("$ ")
        || t.starts_with("#!/")
        || t.starts_with("<script")
        || t.starts_with("SELECT ")
        || t.starts_with("INSERT ")
        || t.starts_with("UNION ")
        || t.starts_with("import ")
        || t.starts_with("def ")
        || t.starts_with("function ")
        || t.starts_with("<?php")
    {
        return true;
    }

    let sym_count = t
        .chars()
        .filter(|c| matches!(c, '{' | '}' | '[' | ']' | ';' | '=' | '<' | '>' | '\\' | '|'))
        .count();
    let len = t.chars().count().max(1);
    sym_count >= 4 && (sym_count as f32 / len as f32) > 0.14
}

fn join_block_lines_plain(block: &TextBlock) -> String {
    let mut out = String::new();
    for (i, line) in block.lines.iter().enumerate() {
        let lt = line.plain_text();
        let lt = lt.trim();
        if lt.is_empty() {
            continue;
        }
        if i > 0 {
            if out.ends_with('-')
                && !out.ends_with("--")
                && lt.chars().next().map(|c| c.is_lowercase()).unwrap_or(false)
            {
                out.pop();
            } else {
                out.push(' ');
            }
        }
        out.push_str(lt);
    }
    out
}

/// Mask inline monospace spans and URLs/IPs/file paths with MarianMT-safe tokens (`ZXC0`, `ZXC1`, ...).
fn build_masked_text(block: &TextBlock) -> (String, Vec<String>) {
    let mut placeholders: Vec<String> = Vec::new();
    let mut raw = String::new();

    for (li, line) in block.lines.iter().enumerate() {
        if li > 0 {
            if raw.ends_with('-')
                && !raw.ends_with("--")
                && line
                    .plain_text()
                    .trim_start()
                    .chars()
                    .next()
                    .map(|c| c.is_lowercase())
                    .unwrap_or(false)
            {
                raw.pop();
            } else if !raw.ends_with(' ') {
                raw.push(' ');
            }
        }

        for (ri, run) in line.runs.iter().enumerate() {
            if ri > 0 {
                let gap = run.rect.x0 - line.runs[ri - 1].rect.x1;
                if gap > line.font_size * 0.22
                    && !raw.ends_with(' ')
                    && !run.text.starts_with(' ')
                {
                    raw.push(' ');
                }
            }

            let t = run.text.trim();
            if run.is_mono && !t.is_empty() && t.len() >= 2 {
                let idx = placeholders.len();
                placeholders.push(t.to_string());
                if !raw.is_empty() && !raw.ends_with(' ') && !raw.ends_with('(') {
                    raw.push(' ');
                }
                raw.push_str(&format!("ZXC{idx}"));
                if run.text.ends_with(' ') {
                    raw.push(' ');
                }
            } else {
                raw.push_str(&run.text);
            }
        }
    }

    // Fast-path byte scan: skip URL/IP/path regex completely if no trigger characters exist
    let has_trigger = raw
        .bytes()
        .any(|b| matches!(b, b'/' | b':' | b'.'));
    let final_text = if has_trigger {
        let re = url_or_path_regex();
        let mut out = String::with_capacity(raw.len());
        let mut last = 0usize;
        for m in re.find_iter(&raw) {
            out.push_str(&raw[last..m.start()]);
            let raw_m = m.as_str();
            let leading_ws = if raw_m.chars().next().map(|c| c.is_whitespace()).unwrap_or(false) {
                " "
            } else {
                ""
            };
            let trimmed_ws = raw_m.trim();
            let core = trimmed_ws.trim_end_matches(|c| matches!(c, '.' | ';' | ':'));
            let trailing_punct = &trimmed_ws[core.len()..];
            if !core.starts_with("ZXC") && core.len() >= 4 {
                let idx = placeholders.len();
                placeholders.push(core.to_string());
                out.push_str(leading_ws);
                out.push_str(&format!("ZXC{idx}"));
                out.push_str(trailing_punct);
            } else {
                out.push_str(raw_m);
            }
            last = m.end();
        }
        out.push_str(&raw[last..]);
        out
    } else {
        raw
    };

    let normalized = final_text.split_whitespace().collect::<Vec<_>>().join(" ");
    (normalized, placeholders)
}

/// Restore `ZXC{i}` placeholders back to original inline code/URLs in a single O(N) pass.
pub fn unmask_text(translated: &str, placeholders: &[String]) -> String {
    if placeholders.is_empty()
        || (!translated.contains("ZXC")
            && !translated.contains("zxc")
            && !translated.contains("Zxc"))
    {
        return translated.to_string();
    }
    unmask_zxc_regex()
        .replace_all(translated, |caps: &Captures| {
            if let Some(idx) = caps.get(1).and_then(|m| m.as_str().parse::<usize>().ok()) {
                if let Some(orig) = placeholders.get(idx) {
                    return orig.clone();
                }
            }
            caps[0].to_string()
        })
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_leader_fast_check() {
        assert!(is_toc_or_dot_leader_line("Chapter 1: Picking a Program ......... 29"));
        assert!(!is_toc_or_dot_leader_line("Wait... what happened?"));
        assert!(!is_toc_or_dot_leader_line("No dots here 123"));
    }

    #[test]
    fn url_ip_path_regex_precision() {
        let re = url_or_path_regex();
        let sample = "Visit https://example.com/a?b=1 or www.google.com at 192.168.1.10:8080 or 2001:db8::ff00:42:8329 and check /etc/passwd or app.py.";
        let matches: Vec<&str> = re.find_iter(sample).map(|m| m.as_str().trim()).collect();
        assert!(matches.contains(&"https://example.com/a?b=1"));
        assert!(matches.contains(&"www.google.com"));
        assert!(matches.contains(&"192.168.1.10:8080"));
        assert!(matches.contains(&"2001:db8::ff00:42:8329"));
        assert!(matches.contains(&"/etc/passwd"));
        assert!(matches.contains(&"app.py"));
    }

    #[test]
    fn unmask_zxc_handles_case_and_double_digits() {
        let ph: Vec<String> = (0..12).map(|i| format!("CODE_{i}")).collect();
        let res = unmask_text("See ZXC10, zxc1, and ZXC 11.", &ph);
        assert_eq!(res, "See CODE_10, CODE_1, and CODE_11.");
    }

    #[test]
    fn url_placeholder_preserves_trailing_sentence_period_and_whitespace() {
        use crate::pdf::{Alignment, ColorRgb, Rect, TextLine, TextRun};
        let block = TextBlock {
            id: 0,
            lines: vec![TextLine {
                runs: vec![TextRun {
                    text: "Visit https://example.com/docs.	Check /etc/passwd.".to_string(),
                    rect: Rect::new(0.0, 0.0, 200.0, 10.0),
                    font_name: "Serif".to_string(),
                    font_size: 10.0,
                    is_bold: false,
                    is_italic: false,
                    is_mono: false,
                    is_sans: false,
                    color: ColorRgb::default(),
                }],
                rect: Rect::new(0.0, 0.0, 200.0, 10.0),
                baseline_y: 2.0,
                font_size: 10.0,
                in_table: false,
                yolo_region_id: None,
                yolo_class: None,
            }],
            rect: Rect::new(0.0, 0.0, 200.0, 10.0),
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
        let (masked, ph) = build_masked_text(&block);
        assert_eq!(masked, "Visit ZXC0. Check ZXC1.");
        assert_eq!(ph, vec!["https://example.com/docs", "/etc/passwd"]);
    }

    #[test]
    fn toc_spaced_dot_leaders_and_roman_numerals_detected() {
        assert!(is_toc_or_dot_leader_line("Preface . . . . . . . . . xix"));
        assert!(is_toc_or_dot_leader_line("Chapter 3: How the Internet Works . . . . . 33"));
        assert!(is_toc_or_dot_leader_line("PART I: THE INDUSTRY . . . . . . . . . 1"));
        assert!(!is_toc_or_dot_leader_line("This is normal prose ending in 2026."));
    }

    #[test]
    fn toc_page_protects_chapter_headings_without_dot_leaders() {
        use crate::pdf::{Alignment, ColorRgb, Rect, TextLine, TextRun};
        let mk_block = |id: usize, txt: &str, y: f32| TextBlock {
            id,
            lines: vec![TextLine {
                runs: vec![TextRun {
                    text: txt.to_string(),
                    rect: Rect::new(48.0, y, 400.0, y + 10.0),
                    font_name: "SansBold".to_string(),
                    font_size: 10.0,
                    is_bold: true,
                    is_italic: false,
                    is_mono: false,
                    is_sans: true,
                    color: ColorRgb::default(),
                }],
                rect: Rect::new(48.0, y, 400.0, y + 10.0),
                baseline_y: y + 2.0,
                font_size: 10.0,
                in_table: false,
                yolo_region_id: None,
                yolo_class: None,
            }],
            rect: Rect::new(48.0, y, 400.0, y + 10.0),
            line_slots: Vec::new(),
            alignment: Alignment::Left,
            dominant_font: FontFamilyKind::SansBold,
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
        let mut page = PageLayout {
            page_index: 10,
            origin_y: 0.0,
            width: 504.0,
            height: 666.0,
            blocks: vec![
                mk_block(0, "8 CLICKJACKING 143", 500.0),
                mk_block(1, "Mechanisms . . . . . . . . . . . 144", 480.0),
                mk_block(2, "Prevention . . . . . . . . . . . 149", 465.0),
                mk_block(3, "Hunting for Clickjacking . . . . 150", 450.0),
                mk_block(4, "Bypassing Protections . . . . . 151", 435.0),
            ],
            image_rects: Vec::new(),
            yolo_regions: Vec::new(),
            has_full_bleed_bg: false,
        };
        classify_page(&mut page, &Glossary::default());
        assert!(page.blocks.iter().all(|b| !b.translate && b.kind == BlockKind::TocEntry));
    }


    #[test]
    fn running_header_respects_nonzero_cropbox_origin_y() {
        use crate::pdf::{Alignment, ColorRgb, Rect, TextLine, TextRun};
        // CropBox y in [50, 716] (height 666): top threshold is 50 + 616.05 = 666.05
        // A body line at y=630 must stay translatable, while a running header at y=680 is protected.
        let make_block = |id: usize, y0: f32, text: &str| TextBlock {
            id,
            lines: vec![TextLine {
                runs: vec![TextRun {
                    text: text.to_string(),
                    rect: Rect::new(100.0, y0, 300.0, y0 + 10.0),
                    font_name: "Times".to_string(),
                    font_size: 10.0,
                    is_bold: false,
                    is_italic: false,
                    is_mono: false,
                    is_sans: false,
                    color: ColorRgb::default(),
                }],
                rect: Rect::new(100.0, y0, 300.0, y0 + 10.0),
                baseline_y: y0 + 2.0,
                font_size: 10.0,
                in_table: false,
                yolo_region_id: None,
                yolo_class: None,
            }],
            rect: Rect::new(100.0, y0, 300.0, y0 + 10.0),
            line_slots: vec![],
            alignment: Alignment::Left,
            dominant_font: FontFamilyKind::Serif,
            font_size: 10.0,
            line_height: 12.0,
            color: ColorRgb::default(),
            kind: BlockKind::Prose,
            yolo_class: None,
            translate: true,
            masked_text: String::new(),
            placeholders: vec![],
            translated_text: None,
            is_tight_box: false,
        };
        let mut page = PageLayout {
            page_index: 10,
            origin_y: 50.0,
            width: 530.0,
            height: 666.0,
            blocks: vec![
                make_block(0, 680.0, "Chapter 1  Web Application Security"),
                make_block(1, 630.0, "This is the first body sentence on the page."),
            ],
            image_rects: vec![],
            yolo_regions: vec![],
            has_full_bleed_bg: false,
        };
        classify_page(&mut page, &Glossary::default());
        assert_eq!(page.blocks[0].kind, BlockKind::HeaderFooter);
        assert!(!page.blocks[0].translate);
        assert_eq!(page.blocks[1].kind, BlockKind::Prose);
        assert!(page.blocks[1].translate);
    }

    #[test]
    fn dotless_toc_page_is_protected_while_random_numeric_rows_stay_translatable() {
        use crate::pdf::{Alignment, ColorRgb, Rect, TextLine, TextRun};
        let mk_block = |id: usize, y: f32, x0: f32, x1: f32, text: &str| TextBlock {
            id,
            lines: vec![TextLine {
                runs: vec![TextRun {
                    text: text.to_string(),
                    rect: Rect::new(x0, y, x1, y + 10.0),
                    font_name: "Palatino".to_string(),
                    font_size: 10.0,
                    is_bold: false,
                    is_italic: false,
                    is_mono: false,
                    is_sans: false,
                    color: ColorRgb::default(),
                }],
                rect: Rect::new(x0, y, x1, y + 10.0),
                baseline_y: y + 2.0,
                font_size: 10.0,
                in_table: false,
                yolo_region_id: None,
                yolo_class: None,
            }],
            rect: Rect::new(x0, y, x1, y + 10.0),
            line_slots: vec![],
            alignment: Alignment::Left,
            dominant_font: FontFamilyKind::Serif,
            font_size: 10.0,
            line_height: 12.0,
            color: ColorRgb::default(),
            kind: BlockKind::Prose,
            yolo_class: None,
            translate: true,
            masked_text: String::new(),
            placeholders: vec![],
            translated_text: None,
            is_tight_box: false,
        };

        // Split-column dotless TOC (titles on left, monotonic page numbers on right)
        let mut toc_page = PageLayout {
            page_index: 12,
            origin_y: 50.0,
            width: 530.0,
            height: 666.0,
            blocks: vec![
                mk_block(0, 560.0, 100.0, 350.0, "Chapter 6 Attacking Authentication"),
                mk_block(1, 560.0, 460.0, 485.0, "159"),
                mk_block(2, 545.0, 120.0, 350.0, "Authentication Technologies"),
                mk_block(3, 545.0, 460.0, 485.0, "160"),
                mk_block(4, 530.0, 120.0, 350.0, "Bad Passwords"),
                mk_block(5, 530.0, 460.0, 485.0, "161"),
                mk_block(6, 515.0, 120.0, 350.0, "Brute-Forcible Login"),
                mk_block(7, 515.0, 460.0, 485.0, "162"),
                mk_block(8, 500.0, 120.0, 350.0, "Verbose Failure Messages"),
                mk_block(9, 500.0, 460.0, 485.0, "166"),
            ],
            image_rects: vec![],
            yolo_regions: vec![],
            has_full_bleed_bg: false,
        };
        classify_page(&mut toc_page, &Glossary::default());
        assert!(toc_page.blocks.iter().all(|b| !b.translate && b.kind == BlockKind::TocEntry));

        // Non-monotonic numbers (e.g. a stats/table page) must NOT be misclassified as TOC
        let mut non_toc = PageLayout {
            page_index: 40,
            origin_y: 50.0,
            width: 530.0,
            height: 666.0,
            blocks: vec![
                mk_block(0, 560.0, 100.0, 400.0, "Total requests processed 840"),
                mk_block(1, 545.0, 100.0, 400.0, "Failed login attempts 12"),
                mk_block(2, 530.0, 100.0, 400.0, "Active sessions right now 305"),
                mk_block(3, 515.0, 100.0, 400.0, "Blocked IP addresses 44"),
                mk_block(4, 500.0, 100.0, 400.0, "Timeout errors logged 9"),
            ],
            image_rects: vec![],
            yolo_regions: vec![],
            has_full_bleed_bg: false,
        };
        classify_page(&mut non_toc, &Glossary::default());
        assert!(non_toc.blocks.iter().any(|b| b.translate && b.kind != BlockKind::TocEntry));
    }
}
