pub mod classifier;
pub mod extractor;
pub mod font;
pub mod layout_ai;
pub mod reflow;
pub mod writer;

use crate::pdf::layout_ai::{YoloClass, YoloRegion};

/// Axis-aligned rectangle in standard PDF coordinate space (origin = bottom-left, units = pt).
#[derive(Debug, Clone, Copy, Default)]
pub struct Rect {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl Rect {
    pub fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        Self {
            x0: x0.min(x1),
            y0: y0.min(y1),
            x1: x0.max(x1),
            y1: y0.max(y1),
        }
    }

    pub fn width(&self) -> f32 {
        (self.x1 - self.x0).max(0.0)
    }

    pub fn height(&self) -> f32 {
        (self.y1 - self.y0).max(0.0)
    }

    pub fn area(&self) -> f32 {
        self.width() * self.height()
    }

    pub fn center_x(&self) -> f32 {
        (self.x0 + self.x1) * 0.5
    }

    pub fn center_y(&self) -> f32 {
        (self.y0 + self.y1) * 0.5
    }

    pub fn union(&self, other: Rect) -> Rect {
        Rect {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }

    pub fn intersection_area(&self, other: Rect) -> f32 {
        let ix = (self.x1.min(other.x1) - self.x0.max(other.x0)).max(0.0);
        let iy = (self.y1.min(other.y1) - self.y0.max(other.y0)).max(0.0);
        ix * iy
    }

    pub fn containment_in(&self, container: Rect) -> f32 {
        let a = self.area();
        if a <= 0.0 {
            return 0.0;
        }
        self.intersection_area(container) / a
    }

    pub fn contains_point(&self, x: f32, y: f32, tol: f32) -> bool {
        x >= self.x0 - tol && x <= self.x1 + tol && y >= self.y0 - tol && y <= self.y1 + tol
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorRgb {
    pub r: f32,
    pub g: f32,
    pub b: f32,
}

impl Default for ColorRgb {
    fn default() -> Self {
        Self {
            r: 0.0,
            g: 0.0,
            b: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FontFamilyKind {
    Serif,
    SerifBold,
    SerifItalic,
    Sans,
    SansBold,
    Mono,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum Alignment {
    Left,
    Center,
    Right,
}

#[derive(Debug, Clone)]
pub struct CharInfo {
    pub ch: char,
    pub rect: Rect,
    pub origin_y: f32,
    pub font_name: String,
    pub font_size: f32,
    pub is_bold: bool,
    pub is_italic: bool,
    pub is_mono: bool,
    pub is_sans: bool,
    pub color: ColorRgb,
}

#[derive(Debug, Clone)]
pub struct TextRun {
    pub text: String,
    pub rect: Rect,
    pub font_name: String,
    pub font_size: f32,
    pub is_bold: bool,
    pub is_italic: bool,
    pub is_mono: bool,
    pub is_sans: bool,
    pub color: ColorRgb,
}

#[derive(Debug, Clone)]
pub struct TextLine {
    pub runs: Vec<TextRun>,
    pub rect: Rect,
    pub baseline_y: f32,
    pub font_size: f32,
    pub in_table: bool,
    pub yolo_region_id: Option<usize>,
    pub yolo_class: Option<YoloClass>,
}

impl TextLine {
    pub fn plain_text(&self) -> String {
        let mut out = String::new();
        for (i, r) in self.runs.iter().enumerate() {
            if i > 0 {
                let prev_end = self.runs[i - 1].rect.x1;
                let gap = r.rect.x0 - prev_end;
                if gap > self.font_size * 0.25
                    && !out.ends_with(' ')
                    && !r.text.starts_with(' ')
                {
                    out.push(' ');
                }
            }
            out.push_str(&r.text);
        }
        out
    }

    pub fn mono_ratio(&self) -> f32 {
        let mut mono_chars = 0usize;
        let mut total_chars = 0usize;
        for r in &self.runs {
            let n = r.text.chars().filter(|c| !c.is_whitespace()).count();
            total_chars += n;
            if r.is_mono {
                mono_chars += n;
            }
        }
        if total_chars == 0 {
            0.0
        } else {
            mono_chars as f32 / total_chars as f32
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockKind {
    Prose,
    Heading,
    TableCell,
    CodeBlock,
    HeaderFooter,
    SymbolOrNumber,
    TocEntry,
}

/// A horizontal slot per line, enabling curved text-wrap around circular images.
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct LineSlot {
    pub x0: f32,
    pub x1: f32,
}

#[derive(Debug, Clone)]
pub struct TextBlock {
    pub id: usize,
    pub lines: Vec<TextLine>,
    pub rect: Rect,
    /// Per-line horizontal bounds from original layout (preserves curved wrap margins & indentation).
    pub line_slots: Vec<LineSlot>,
    pub alignment: Alignment,
    pub dominant_font: FontFamilyKind,
    pub font_size: f32,
    pub line_height: f32,
    pub color: ColorRgb,
    pub kind: BlockKind,
    pub yolo_class: Option<YoloClass>,
    pub translate: bool,
    /// Joined text prepared for translation (with inline code masked as `ZXC0`, etc.).
    pub masked_text: String,
    /// Mapping of placeholder index -> original inline code/URL text.
    pub placeholders: Vec<String>,
    /// Final translated text (after unmasking/verification).
    pub translated_text: Option<String>,
    /// Whether this block sits inside a detected table cell or narrow column.
    pub is_tight_box: bool,
}

#[derive(Debug, Clone)]
pub struct PageLayout {
    pub page_index: usize, // 0-based
    pub origin_y: f32,
    pub width: f32,
    pub height: f32,
    pub blocks: Vec<TextBlock>,
    /// Bounding boxes of raster images on this page (used to avoid overlapping text).
    pub image_rects: Vec<Rect>,
    /// Semantic layout regions detected by DocLayout-YOLO (empty if --no-yolo).
    pub yolo_regions: Vec<YoloRegion>,
    /// True when the page has a full-bleed background image (>= 80% width and height), typical of covers/posters.
    pub has_full_bleed_bg: bool,
}

/// Returns the bottom-left `(origin_x, origin_y)` of the visible page box (CropBox intersected with MediaBox).
pub fn page_origin(page: &pdfium_render::prelude::PdfPage) -> (f32, f32) {
    let media = page.boundaries().media().ok().map(|b| b.bounds);
    let crop = page.boundaries().crop().ok().map(|b| b.bounds);
    let (ox, oy) = match (crop, media) {
        (Some(c), Some(m)) => (
            c.left().value.max(m.left().value),
            c.bottom().value.max(m.bottom().value),
        ),
        (Some(c), None) => (c.left().value, c.bottom().value),
        (None, Some(m)) => (m.left().value, m.bottom().value),
        (None, None) => (0.0, 0.0),
    };
    (
        if ox.is_finite() { ox } else { 0.0 },
        if oy.is_finite() { oy } else { 0.0 },
    )
}
