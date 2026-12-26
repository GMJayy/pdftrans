use crate::pdf::Rect;
use anyhow::{anyhow, Result};
use ndarray::Array4;
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use pdfium_render::prelude::*;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

static SHARED_ORT_ENV: OnceLock<Result<Arc<Environment>, String>> = OnceLock::new();

/// Initializes and shares a single ONNX Runtime Environment across DocLayout-YOLO and MarianMT.
pub fn shared_ort_env(ort_lib_path: &Path) -> Result<Arc<Environment>> {
    let res = SHARED_ORT_ENV.get_or_init(|| {
        if !ort_lib_path.exists() {
            return Err(format!(
                "libonnxruntime.so not found at {}. Run `pdftrans setup` first.",
                ort_lib_path.display()
            ));
        }
        let env = ort::init_from(ort_lib_path)
            .map_err(|e| format!("Failed to load {}: {e}", ort_lib_path.display()))?
            .with_name("pdftrans")
            .build()
            .map_err(|e| format!("Failed to initialize ONNX Runtime environment: {e}"))?;
        Ok(Arc::new(env))
    });
    match res {
        Ok(env) => Ok(Arc::clone(env)),
        Err(e) => Err(anyhow!("{e}")),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YoloClass {
    Title,          // 0
    PlainText,      // 1
    Abandon,        // 2 (headers, footers, page numbers)
    Figure,         // 3
    FigureCaption,  // 4
    Table,          // 5
    TableCaption,   // 6
    TableFootnote,  // 7
    IsolateFormula, // 8
    FormulaCaption, // 9
}

impl YoloClass {
    fn from_id(id: usize) -> Option<Self> {
        match id {
            0 => Some(Self::Title),
            1 => Some(Self::PlainText),
            2 => Some(Self::Abandon),
            3 => Some(Self::Figure),
            4 => Some(Self::FigureCaption),
            5 => Some(Self::Table),
            6 => Some(Self::TableCaption),
            7 => Some(Self::TableFootnote),
            8 => Some(Self::IsolateFormula),
            9 => Some(Self::FormulaCaption),
            _ => None,
        }
    }

}

#[derive(Debug, Clone)]
pub struct YoloRegion {
    pub id: usize,
    pub class: YoloClass,
    pub rect: Rect, // PDF coordinate space (origin = bottom-left, units = pt)
    pub conf: f32,
}

pub struct DocLayoutYolo {
    _env: Arc<Environment>,
    session: Mutex<Session>,
}

impl DocLayoutYolo {
    pub fn load(model_path: &Path, ort_lib_path: &Path, threads: usize) -> Result<Self> {
        if !model_path.exists() {
            return Err(anyhow!(
                "DocLayout-YOLO ONNX model not found at {}",
                model_path.display()
            ));
        }
        let env = shared_ort_env(ort_lib_path)?;
        let session = Session::builder(&env)
            .map_err(|e| anyhow!("YOLO session builder error: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("YOLO opt level error: {e}"))?
            .with_intra_threads(threads.clamp(1, 4))
            .map_err(|e| anyhow!("YOLO thread error: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("Failed to load DocLayout-YOLO {}: {e}", model_path.display()))?;

        Ok(Self {
            _env: env,
            session: Mutex::new(session),
        })
    }

    /// Renders a PDF page via Pdfium to a stride-32 aligned 1024px BGR tensor and runs DocLayout-YOLO.
    pub fn detect_page(&self, page: &PdfPage) -> Result<Vec<YoloRegion>> {
        crate::signal::check_cancelled()?;
        let (origin_x, origin_y) = crate::pdf::page_origin(page);
        let page_w = page.width().value;
        let page_h = page.height().value;
        if !page_w.is_finite() || !page_h.is_finite() || page_w <= 0.0 || page_h <= 0.0 {
            return Ok(Vec::new());
        }

        // Render page with max dimension <= 1024px
        let target_max = 1024.0f32;
        let scale = (target_max / page_w.max(page_h)).min(2.0);
        let render_w = ((page_w * scale).round() as i32).max(32);
        let render_h = ((page_h * scale).round() as i32).max(32);

        let config = PdfRenderConfig::new()
            .set_target_width(render_w)
            .set_maximum_height(render_h);
        let bitmap = page
            .render_with_config(&config)
            .map_err(|e| anyhow!("Pdfium render failed: {e}"))?;

        let img_w = bitmap.width() as usize;
        let img_h = bitmap.height() as usize;
        if img_w == 0 || img_h == 0 {
            return Ok(Vec::new());
        }
        let bgra = bitmap.as_raw_bytes();

        // Pad to next multiple of stride = 32 with gray (114/255)
        let pad_w = ((img_w + 31) / 32) * 32;
        let pad_h = ((img_h + 31) / 32) * 32;
        let pad_left = (pad_w - img_w) / 2;
        let pad_top = (pad_h - img_h) / 2;

        let mut tensor = Array4::<f32>::from_elem((1, 3, pad_h, pad_w), 114.0 / 255.0);
        // Pdfium bitmap bytes are BGRA (4 bytes/pixel) and DocLayout-YOLO expects BGR in [0, 1]
        let inv255 = 1.0f32 / 255.0;
        for y in 0..img_h {
            let row_off = y * img_w * 4;
            let ty = y + pad_top;
            for x in 0..img_w {
                let off = row_off + x * 4;
                if off + 2 < bgra.len() {
                    let tx = x + pad_left;
                    tensor[[0, 0, ty, tx]] = bgra[off] as f32 * inv255;     // B
                    tensor[[0, 1, ty, tx]] = bgra[off + 1] as f32 * inv255; // G
                    tensor[[0, 2, ty, tx]] = bgra[off + 2] as f32 * inv255; // R
                }
            }
        }

        let mut sess = self.session.lock().map_err(|_| anyhow!("YOLO session mutex poisoned"))?;
        let input_ref = TensorRef::from_array_view(tensor.view())
            .map_err(|e| anyhow!("YOLO tensor view error: {e}"))?;
        let outputs = sess
            .run(ort::inputs!["images" => input_ref])
            .map_err(|e| anyhow!("YOLO inference error: {e}"))?;

        if outputs.len() == 0 {
            return Ok(Vec::new());
        }
        let preds = outputs[0]
            .try_extract_array::<f32>()
            .map_err(|e| anyhow!("YOLO output extract error: {e}"))?;

        // Output shape: [1, N, 6] => [x1, y1, x2, y2, conf, class_id]
        let shape = preds.shape();
        if shape.len() != 3 || shape[0] == 0 || shape[2] < 6 {
            return Ok(Vec::new());
        }
        let n = shape[1];

        let sx = page_w / img_w as f32;
        let sy = page_h / img_h as f32;

        let mut regions = Vec::new();
        for i in 0..n {
            let conf = preds[[0, i, 4]];
            if !conf.is_finite() || conf < 0.28 {
                continue;
            }
            let raw_cls = preds[[0, i, 5]];
            if !raw_cls.is_finite() || raw_cls < 0.0 {
                continue;
            }
            let cls_id = raw_cls.round() as usize;
            let Some(class) = YoloClass::from_id(cls_id) else {
                continue;
            };

            let x1_img = (preds[[0, i, 0]] - pad_left as f32).clamp(0.0, img_w as f32);
            let y1_img = (preds[[0, i, 1]] - pad_top as f32).clamp(0.0, img_h as f32);
            let x2_img = (preds[[0, i, 2]] - pad_left as f32).clamp(0.0, img_w as f32);
            let y2_img = (preds[[0, i, 3]] - pad_top as f32).clamp(0.0, img_h as f32);

            // Convert rendered CropBox image coordinates (top-left origin) into raw PDF user space
            let rect = yolo_img_box_to_pdf_rect(x1_img, y1_img, x2_img, y2_img, sx, sy, page_h, origin_x, origin_y);
            if !rect.x0.is_finite() || !rect.y0.is_finite() || rect.width() < 2.0 || rect.height() < 2.0 {
                continue;
            }
            regions.push(YoloRegion {
                id: regions.len(),
                class,
                rect,
                conf,
            });
        }

        // Sort highest confidence first
        regions.sort_by(|a, b| {
            b.conf
                .partial_cmp(&a.conf)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Ok(regions)
    }
}

fn yolo_img_box_to_pdf_rect(
    x1_img: f32,
    y1_img: f32,
    x2_img: f32,
    y2_img: f32,
    sx: f32,
    sy: f32,
    page_h: f32,
    origin_x: f32,
    origin_y: f32,
) -> Rect {
    Rect::new(
        origin_x + x1_img * sx,
        origin_y + (page_h - y2_img * sy),
        origin_x + x2_img * sx,
        origin_y + (page_h - y1_img * sy),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yolo_box_maps_into_nonzero_cropbox_user_space() {
        // CropBox [55.0, 50.0, 585.0, 716.0] => page_w=530, page_h=666, rendered 1:1
        let r = yolo_img_box_to_pdf_rect(100.0, 66.0, 400.0, 266.0, 1.0, 1.0, 666.0, 55.0, 50.0);
        assert!((r.x0 - 155.0).abs() < 1e-3);
        assert!((r.x1 - 455.0).abs() < 1e-3);
        assert!((r.y0 - 450.0).abs() < 1e-3);
        assert!((r.y1 - 650.0).abs() < 1e-3);
    }
}
