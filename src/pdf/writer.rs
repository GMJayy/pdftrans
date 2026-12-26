use crate::pdf::font::{EmbeddedFont, FontRegistry};
use crate::pdf::reflow::reflow_block;
use crate::pdf::{FontFamilyKind, PageLayout, Rect};
use crate::signal::check_cancelled;
use anyhow::{Context, Result};
use flate2::write::ZlibEncoder;
use flate2::Compression;
use lopdf::content::{Content, Operation};
use lopdf::{dictionary, Dictionary, Document, Object, ObjectId, Stream, StringFormat};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::Path;

#[derive(Debug, Clone, Copy)]
struct Matrix([f32; 6]); // [a, b, c, d, e, f]

impl Matrix {
    fn identity() -> Self {
        Self([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    }

    fn translate(tx: f32, ty: f32) -> Self {
        Self([1.0, 0.0, 0.0, 1.0, tx, ty])
    }

    fn concat(self, other: Self) -> Self {
        let [a1, b1, c1, d1, e1, f1] = self.0;
        let [a2, b2, c2, d2, e2, f2] = other.0;
        Self([
            a1 * a2 + b1 * c2,
            a1 * b2 + b1 * d2,
            c1 * a2 + d1 * c2,
            c1 * b2 + d1 * d2,
            e1 * a2 + f1 * c2 + e2,
            e1 * b2 + f1 * d2 + f2,
        ])
    }

    fn transform_point(self, x: f32, y: f32) -> (f32, f32) {
        let [a, b, c, d, e, f] = self.0;
        (a * x + c * y + e, b * x + d * y + f)
    }
}

fn obj_as_f32(obj: &Object) -> Option<f32> {
    match obj {
        Object::Real(v) if v.is_finite() => Some(*v),
        Object::Integer(v) => Some(*v as f32),
        _ => None,
    }
}

fn dict_matrix(doc: &Document, dict: &Dictionary) -> Matrix {
    if let Ok(obj) = dict.get(b"Matrix") {
        let resolved = match obj {
            Object::Reference(id) => doc.get_object(*id).ok(),
            other => Some(other),
        };
        if let Some(Object::Array(arr)) = resolved {
            if arr.len() == 6 {
                if let (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) = (
                    obj_as_f32(&arr[0]),
                    obj_as_f32(&arr[1]),
                    obj_as_f32(&arr[2]),
                    obj_as_f32(&arr[3]),
                    obj_as_f32(&arr[4]),
                    obj_as_f32(&arr[5]),
                ) {
                    return Matrix([a, b, c, d, e, f]);
                }
            }
        }
    }
    Matrix::identity()
}

pub struct WriteOptions {
    pub bilingual: bool,
    pub keep_only_selected_pages: bool,
    pub min_font_scale: f32,
}

/// Applies in-place content-stream rewriting (including cycle-safe recursive `/Subtype /Form`
/// XObject stripping) and writes atomically via a temporary file so an interrupt never
/// produces a corrupted half-written PDF.
pub fn write_translated_pdf(
    input_path: &Path,
    output_path: &Path,
    layouts: &[PageLayout],
    font_registry: &mut FontRegistry,
    opts: &WriteOptions,
) -> Result<()> {
    check_cancelled()?;
    let mut doc = load_pdf_resilient(input_path)?;

    // 1. Precompute reflow & record all used Unicode glyphs for font subsetting
    let mut page_reflows: HashMap<usize, Vec<(usize, crate::pdf::reflow::ReflowResult)>> =
        HashMap::new();

    for layout in layouts {
        check_cancelled()?;
        let mut results = Vec::new();
        for block in &layout.blocks {
            if !block.translate {
                continue;
            }
            let Some(ref translated) = block.translated_text else {
                continue;
            };
            if translated.trim().is_empty() {
                continue;
            }
            let reflowed = {
                let Some(font) = font_registry.get(block.dominant_font) else {
                    continue;
                };
                reflow_block(block, translated, font, opts.min_font_scale)
            };
            for line in &reflowed.lines {
                font_registry.record_text(block.dominant_font, &line.text);
            }
            results.push((block.id, reflowed));
        }
        page_reflows.insert(layout.page_index, results);
    }

    check_cancelled()?;
    // 2. Embed subsetted Type0/Identity-H fonts into the document
    let embedded_fonts = font_registry.embed_into_doc(&mut doc)?;

    let pages_map = doc.get_pages();
    let selected_set: HashSet<usize> = layouts.iter().map(|l| l.page_index).collect();

    let mut bilingual_originals: HashMap<usize, ObjectId> = HashMap::new();
    if opts.bilingual {
        for layout in layouts {
            let page_num_1 = (layout.page_index + 1) as u32;
            if let Some(&orig_page_id) = pages_map.get(&page_num_1) {
                if let Ok(orig_obj) = doc.get_object(orig_page_id).cloned() {
                    let clone_id = doc.add_object(orig_obj);
                    bilingual_originals.insert(layout.page_index, clone_id);
                }
            }
        }
    }

    // 3. Rewrite each target page in place
    for layout in layouts {
        check_cancelled()?;
        let page_num_1 = (layout.page_index + 1) as u32;
        let Some(&page_id) = pages_map.get(&page_num_1) else {
            continue;
        };

        let Some(reflows) = page_reflows.get(&layout.page_index) else {
            continue;
        };
        if reflows.is_empty() {
            continue;
        }

        let translated_ids: HashSet<usize> = reflows.iter().map(|(id, _)| *id).collect();
        let translated_rects: Vec<Rect> = layout
            .blocks
            .iter()
            .filter(|b| translated_ids.contains(&b.id))
            .flat_map(|b| b.lines.iter().map(|l| l.rect))
            .collect();
        let protected_rects: Vec<Rect> = layout
            .blocks
            .iter()
            .filter(|b| !translated_ids.contains(&b.id))
            .flat_map(|b| b.lines.iter().map(|l| l.rect))
            .collect();

        // Pdfium returns coordinates in raw PDF user space (not relative to CropBox origin).
        let mut page_resources = get_resources_dict(&doc, page_id);
        let raw_content = doc.get_page_content(page_id).unwrap_or_default();
        let mut visited_forms: HashSet<ObjectId> = HashSet::new();
        let mut ops = match Content::decode(&raw_content) {
            Ok(c) => {
                let (stripped, _changed) = strip_translated_text_ops_recursive(
                    &mut doc,
                    &mut page_resources,
                    c.operations,
                    Matrix::identity(),
                    &translated_rects,
                    &protected_rects,
                    0.0,
                    0.0,
                    0,
                    &mut visited_forms,
                );
                stripped
            }
            Err(_) => Vec::new(),
        };

        // Isolate original page graphics state (leftover cm / clipping paths) so translated Tm is always identity user space
        if !ops.is_empty() {
            ops.insert(0, Operation::new("q", vec![]));
            ops.push(Operation::new("Q", vec![]));
        }
        ops.push(Operation::new("q", vec![]));
        for (block_id, reflow) in reflows {
            let Some(block) = layout.blocks.get(*block_id) else {
                continue;
            };
            let Some(ef) = embedded_fonts
                .get(&block.dominant_font)
                .or_else(|| embedded_fonts.get(&FontFamilyKind::Serif))
            else {
                continue;
            };

            ops.push(Operation::new(
                "rg",
                vec![
                    Object::Real(block.color.r),
                    Object::Real(block.color.g),
                    Object::Real(block.color.b),
                ],
            ));

            ops.push(Operation::new("BT", vec![]));
            ops.push(Operation::new(
                "Tf",
                vec![
                    Object::Name(ef.pdf_name.as_bytes().to_vec()),
                    Object::Real(reflow.final_font_size),
                ],
            ));

            for line in &reflow.lines {
                let cid_bytes = ef.encode_utf8_to_cid_bytes(&line.text);
                if cid_bytes.is_empty() {
                    continue;
                }
                ops.push(Operation::new(
                    "Tm",
                    vec![
                        Object::Real(1.0),
                        Object::Real(0.0),
                        Object::Real(0.0),
                        Object::Real(1.0),
                        Object::Real(line.x),
                        Object::Real(line.baseline_y),
                    ],
                ));
                ops.push(Operation::new(
                    "Tj",
                    vec![Object::String(cid_bytes, StringFormat::Hexadecimal)],
                ));
            }
            ops.push(Operation::new("ET", vec![]));
        }
        ops.push(Operation::new("Q", vec![]));

        let new_content = Content { operations: ops };
        let encoded = new_content.encode()?;
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(&encoded)?;
        let compressed = encoder.finish()?;

        let new_stream_id = doc.add_object(Stream::new(
            dictionary! {
                "Filter" => "FlateDecode",
            },
            compressed,
        ));

        attach_fonts_and_resources_to_page(&mut doc, page_id, page_resources, &embedded_fonts)?;

        if let Ok(page_dict) = doc.get_object_mut(page_id).and_then(|o| o.as_dict_mut()) {
            page_dict.set("Contents", Object::Reference(new_stream_id));
        }
    }

    if opts.bilingual || opts.keep_only_selected_pages {
        rebuild_page_tree(
            &mut doc,
            &pages_map,
            &selected_set,
            &bilingual_originals,
            opts.bilingual,
            opts.keep_only_selected_pages,
        )?;
    }

    // Remove stale XRef/Linearized objects, prune orphans, renumber 1..=N so /Size == max_id + 1,
    // and compress streams so strict PDF validators and Linux file-explorer thumbnailers succeed cleanly.
    prepare_doc_for_clean_save(&mut doc);

    check_cancelled()?;
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!("Failed to create output directory {}", parent.display())
            })?;
        }
    }
    // Atomic save via temporary sibling file so Ctrl+C or disk-full never corrupts output_path
    let tmp_path = output_path.with_extension(format!("pdftrans.{}.tmp", std::process::id()));
    let save_res: Result<()> = (|| {
        doc.save(&tmp_path)?;
        Ok(())
    })();
    if let Err(e) = save_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| format!("Failed to save PDF to {}", output_path.display()));
    }
    if let Err(e) = check_cancelled() {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    fs::rename(&tmp_path, output_path).with_context(|| {
        let _ = fs::remove_file(&tmp_path);
        format!(
            "Failed to finalize translated PDF at {}",
            output_path.display()
        )
    })?;

    Ok(())
}

#[allow(clippy::too_many_arguments)]
/// Splits a single `TJ` array at the first large horizontal column jump (<= -1500 glyph units)
/// so a translated left segment can be rendered invisibly (`3 Tr`) while keeping a protected right column intact.
fn split_tj_on_column_jump(op: &Operation) -> Option<(Vec<Object>, Vec<Object>)> {
    let Object::Array(items) = op.operands.first()? else {
        return None;
    };
    let jump_idx = items.iter().position(|o| {
        obj_as_f32(o).map(|v| v <= -1500.0).unwrap_or(false)
    })?;
    if jump_idx + 1 >= items.len() {
        return None;
    }
    let has_trailing_str = items[jump_idx + 1..]
        .iter()
        .any(|o| matches!(o, Object::String(_, _)));
    if !has_trailing_str {
        return None;
    }
    Some((items[..=jump_idx].to_vec(), items[jump_idx + 1..].to_vec()))
}

fn strip_translated_text_ops_recursive(
    doc: &mut Document,
    resources: &mut Dictionary,
    operations: Vec<Operation>,
    initial_ctm: Matrix,
    translated_rects: &[Rect],
    protected_rects: &[Rect],
    origin_x: f32,
    origin_y: f32,
    depth: usize,
    visited_forms: &mut HashSet<ObjectId>,
) -> (Vec<Operation>, bool) {
    let mut out = Vec::with_capacity(operations.len());
    let mut ctm_stack: Vec<Matrix> = Vec::new();
    let mut ctm = initial_ctm;
    let mut tm = Matrix::identity();
    let mut tlm = Matrix::identity();
    let mut leading: f32 = 0.0;
    let mut in_text = false;
    let mut modified = false;

    let is_in_translated = |px: f32, py: f32| -> bool {
        let rx = px - origin_x;
        let ry = py - origin_y;
        if protected_rects.iter().any(|r| r.contains_point(rx, ry, 0.8)) {
            return false;
        }
        translated_rects
            .iter()
            .any(|r| r.contains_point(rx, ry, 3.0))
    };

    for mut op in operations {
        match op.operator.as_str() {
            "q" => {
                ctm_stack.push(ctm);
                out.push(op);
            }
            "Q" => {
                if let Some(prev) = ctm_stack.pop() {
                    ctm = prev;
                }
                out.push(op);
            }
            "cm" => {
                if op.operands.len() == 6 {
                    if let (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) = (
                        obj_as_f32(&op.operands[0]),
                        obj_as_f32(&op.operands[1]),
                        obj_as_f32(&op.operands[2]),
                        obj_as_f32(&op.operands[3]),
                        obj_as_f32(&op.operands[4]),
                        obj_as_f32(&op.operands[5]),
                    ) {
                        ctm = Matrix([a, b, c, d, e, f]).concat(ctm);
                    }
                }
                out.push(op);
            }
            "Do" if depth < 8 => {
                if let Some(Object::Name(xname)) = op.operands.first().cloned() {
                    if let Some(new_form_id) = try_strip_form_xobject(
                        doc,
                        resources,
                        &xname,
                        ctm,
                        translated_rects,
                        protected_rects,
                        origin_x,
                        origin_y,
                        depth + 1,
                        visited_forms,
                    ) {
                        let new_name = format!(
                            "{}_pt{}",
                            String::from_utf8_lossy(&xname),
                            new_form_id.0
                        )
                        .into_bytes();
                        set_xobject_entry(doc, resources, &new_name, new_form_id);
                        op.operands[0] = Object::Name(new_name);
                        modified = true;
                    }
                }
                out.push(op);
            }
            "BT" => {
                in_text = true;
                tm = Matrix::identity();
                tlm = Matrix::identity();
                out.push(op);
            }
            "ET" => {
                in_text = false;
                out.push(op);
            }
            "Tm" => {
                if op.operands.len() == 6 {
                    if let (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) = (
                        obj_as_f32(&op.operands[0]),
                        obj_as_f32(&op.operands[1]),
                        obj_as_f32(&op.operands[2]),
                        obj_as_f32(&op.operands[3]),
                        obj_as_f32(&op.operands[4]),
                        obj_as_f32(&op.operands[5]),
                    ) {
                        tm = Matrix([a, b, c, d, e, f]);
                        tlm = tm;
                    }
                }
                out.push(op);
            }
            "Td" => {
                if op.operands.len() == 2 {
                    if let (Some(tx), Some(ty)) = (
                        obj_as_f32(&op.operands[0]),
                        obj_as_f32(&op.operands[1]),
                    ) {
                        tlm = Matrix::translate(tx, ty).concat(tlm);
                        tm = tlm;
                    }
                }
                out.push(op);
            }
            "TD" => {
                if op.operands.len() == 2 {
                    if let (Some(tx), Some(ty)) = (
                        obj_as_f32(&op.operands[0]),
                        obj_as_f32(&op.operands[1]),
                    ) {
                        leading = -ty;
                        tlm = Matrix::translate(tx, ty).concat(tlm);
                        tm = tlm;
                    }
                }
                out.push(op);
            }
            "TL" => {
                if let Some(l) = op.operands.first().and_then(obj_as_f32) {
                    leading = l;
                }
                out.push(op);
            }
            "T*" => {
                tlm = Matrix::translate(0.0, -leading).concat(tlm);
                tm = tlm;
                out.push(op);
            }
            "Tj" | "TJ" => {
                if in_text {
                    let (lx, ly) = tm.transform_point(0.0, 0.0);
                    let (px, py) = ctm.transform_point(lx, ly);
                    if is_in_translated(px, py) {
                        modified = true;
                        if op.operator == "TJ" {
                            let rx = px - origin_x;
                            let ry = py - origin_y;
                            let has_right_protected = protected_rects.iter().any(|r| {
                                r.y0 <= ry + 4.0 && r.y1 >= ry - 4.0 && r.x0 > rx + 15.0
                            });
                            if has_right_protected {
                                if let Some((left_part, right_part)) = split_tj_on_column_jump(&op) {
                                    // Render translated left part invisibly (3 Tr) to advance Tm exactly to protected right column
                                    out.push(Operation::new("Tr", vec![Object::Integer(3)]));
                                    out.push(Operation::new("TJ", vec![Object::Array(left_part)]));
                                    out.push(Operation::new("Tr", vec![Object::Integer(0)]));
                                    out.push(Operation::new("TJ", vec![Object::Array(right_part)]));
                                    continue;
                                }
                            }
                        }
                        continue;
                    }
                }
                out.push(op);
            }
            "'" | "\"" => {
                tlm = Matrix::translate(0.0, -leading).concat(tlm);
                tm = tlm;
                if in_text {
                    let (lx, ly) = tm.transform_point(0.0, 0.0);
                    let (px, py) = ctm.transform_point(lx, ly);
                    if is_in_translated(px, py) {
                        modified = true;
                        // Preserve Tw (word spacing) and Tc (char spacing) side effects of `"` operator
                        if op.operator == "\"" && op.operands.len() == 3 {
                            out.push(Operation::new("Tw", vec![op.operands[0].clone()]));
                            out.push(Operation::new("Tc", vec![op.operands[1].clone()]));
                        }
                        out.push(Operation::new("T*", vec![]));
                        continue;
                    }
                }
                out.push(op);
            }
            _ => out.push(op),
        }
    }

    (out, modified)
}

#[allow(clippy::too_many_arguments)]
fn try_strip_form_xobject(
    doc: &mut Document,
    parent_resources: &Dictionary,
    xname: &[u8],
    parent_ctm: Matrix,
    translated_rects: &[Rect],
    protected_rects: &[Rect],
    origin_x: f32,
    origin_y: f32,
    depth: usize,
    visited_forms: &mut HashSet<ObjectId>,
) -> Option<ObjectId> {
    let xobj_ref = {
        let xobj_dict = match parent_resources.get(b"XObject").ok()? {
            Object::Dictionary(d) => d,
            Object::Reference(rid) => doc.get_object(*rid).ok()?.as_dict().ok()?,
            _ => return None,
        };
        match xobj_dict.get(xname).ok()? {
            Object::Reference(id) => *id,
            _ => return None,
        }
    };

    // Cycle detection: never recurse into an already-active Form XObject
    if !visited_forms.insert(xobj_ref) {
        return None;
    }

    let result = (|| -> Option<ObjectId> {
        let form_stream = doc.get_object(xobj_ref).ok()?.as_stream().ok()?.clone();
        let is_form = form_stream
            .dict
            .get(b"Subtype")
            .ok()
            .and_then(|o| o.as_name().ok())
            .map(|n| n == b"Form")
            .unwrap_or(false);
        if !is_form {
            return None;
        }

        let form_matrix = dict_matrix(doc, &form_stream.dict);
        let combined_ctm = form_matrix.concat(parent_ctm);

        let mut form_resources = match form_stream.dict.get(b"Resources") {
            Ok(Object::Dictionary(d)) => d.clone(),
            Ok(Object::Reference(rid)) => doc
                .get_object(*rid)
                .ok()
                .and_then(|o| o.as_dict().ok())
                .cloned()
                .unwrap_or_default(),
            _ => Dictionary::new(),
        };

        let decompressed = form_stream.decompressed_content().ok()?;
        let content = Content::decode(&decompressed).ok()?;
        let (new_ops, changed) = strip_translated_text_ops_recursive(
            doc,
            &mut form_resources,
            content.operations,
            combined_ctm,
            translated_rects,
            protected_rects,
            origin_x,
            origin_y,
            depth,
            visited_forms,
        );

        if !changed {
            return None;
        }

        let encoded = Content { operations: new_ops }.encode().ok()?;
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(&encoded).ok()?;
        let compressed = encoder.finish().ok()?;

        let mut new_dict = form_stream.dict.clone();
        new_dict.set("Filter", Object::Name(b"FlateDecode".to_vec()));
        new_dict.remove(b"DecodeParms");
        new_dict.remove(b"Length");
        if !form_resources.is_empty() {
            let res_id = doc.add_object(Object::Dictionary(form_resources));
            new_dict.set("Resources", Object::Reference(res_id));
        }

        Some(doc.add_object(Stream::new(new_dict, compressed)))
    })();

    visited_forms.remove(&xobj_ref);
    result
}

fn set_xobject_entry(doc: &Document, resources: &mut Dictionary, name: &[u8], target_id: ObjectId) {
    let mut xobj_dict = match resources.get(b"XObject") {
        Ok(Object::Dictionary(d)) => d.clone(),
        Ok(Object::Reference(rid)) => doc
            .get_object(*rid)
            .ok()
            .and_then(|o| o.as_dict().ok())
            .cloned()
            .unwrap_or_default(),
        _ => Dictionary::new(),
    };
    xobj_dict.set(name.to_vec(), Object::Reference(target_id));
    resources.set("XObject", Object::Dictionary(xobj_dict));
}

/// Walks up the PDF `/Pages` tree (with a cycle-safe depth cap) to resolve inheritable
/// page attributes such as `/Resources`, `/CropBox`, and `/MediaBox` (ISO 32000-1 §7.7.3.4).
fn get_inheritable_attr<'a>(
    doc: &'a Document,
    mut node_id: ObjectId,
    key: &[u8],
) -> Option<&'a Object> {
    let mut visited = HashSet::new();
    for _ in 0..32 {
        if !visited.insert(node_id) {
            break;
        }
        let dict = doc.get_object(node_id).ok()?.as_dict().ok()?;
        if let Ok(obj) = dict.get(key) {
            return Some(obj);
        }
        match dict.get(b"Parent") {
            Ok(Object::Reference(parent_id)) => node_id = *parent_id,
            _ => break,
        }
    }
    None
}

fn get_resources_dict(doc: &Document, page_id: ObjectId) -> Dictionary {
    match get_inheritable_attr(doc, page_id, b"Resources") {
        Some(Object::Dictionary(d)) => d.clone(),
        Some(Object::Reference(rid)) => doc
            .get_object(*rid)
            .ok()
            .and_then(|o| o.as_dict().ok())
            .cloned()
            .unwrap_or_default(),
        _ => Dictionary::new(),
    }
}

#[cfg(test)]
fn get_page_origin(doc: &Document, page_id: ObjectId) -> (f32, f32) {
    let box_obj = get_inheritable_attr(doc, page_id, b"CropBox")
        .or_else(|| get_inheritable_attr(doc, page_id, b"MediaBox"));
    if let Some(obj) = box_obj {
        let resolved = match obj {
            Object::Reference(id) => doc.get_object(*id).ok(),
            other => Some(other),
        };
        if let Some(Object::Array(arr)) = resolved {
            if arr.len() >= 4 {
                let x0 = obj_as_f32(&arr[0]).unwrap_or(0.0);
                let y0 = obj_as_f32(&arr[1]).unwrap_or(0.0);
                return (x0, y0);
            }
        }
    }
    (0.0, 0.0)
}

fn attach_fonts_and_resources_to_page(
    doc: &mut Document,
    page_id: ObjectId,
    mut resources_dict: Dictionary,
    embedded_fonts: &HashMap<FontFamilyKind, EmbeddedFont>,
) -> Result<()> {
    let mut font_dict = match resources_dict.get(b"Font") {
        Ok(Object::Dictionary(d)) => d.clone(),
        Ok(Object::Reference(fid)) => doc.get_object(*fid)?.as_dict()?.clone(),
        _ => Dictionary::new(),
    };

    for ef in embedded_fonts.values() {
        font_dict.set(ef.pdf_name.as_bytes(), Object::Reference(ef.object_id));
    }

    resources_dict.set("Font", Object::Dictionary(font_dict));
    let new_res_id = doc.add_object(Object::Dictionary(resources_dict));

    if let Ok(page_dict) = doc.get_object_mut(page_id).and_then(|o| o.as_dict_mut()) {
        page_dict.set("Resources", Object::Reference(new_res_id));
    }
    Ok(())
}

fn rebuild_page_tree(
    doc: &mut Document,
    pages_map: &std::collections::BTreeMap<u32, ObjectId>,
    selected_set: &HashSet<usize>,
    bilingual_originals: &HashMap<usize, ObjectId>,
    bilingual: bool,
    keep_only_selected: bool,
) -> Result<()> {
    let catalog_id = doc
        .trailer
        .get(b"Root")
        .context("Missing /Root in trailer")?
        .as_reference()?;
    let pages_root_id = doc
        .get_object(catalog_id)?
        .as_dict()?
        .get(b"Pages")?
        .as_reference()?;

    let mut new_kids: Vec<Object> = Vec::new();
    for (&page_num_1, &page_id) in pages_map {
        let idx = (page_num_1 - 1) as usize;
        if keep_only_selected && !selected_set.contains(&idx) {
            continue;
        }
        if bilingual {
            if let Some(&orig_clone_id) = bilingual_originals.get(&idx) {
                if let Ok(d) = doc.get_object_mut(orig_clone_id).and_then(|o| o.as_dict_mut()) {
                    d.set("Parent", Object::Reference(pages_root_id));
                }
                new_kids.push(Object::Reference(orig_clone_id));
            }
        }
        if let Ok(d) = doc.get_object_mut(page_id).and_then(|o| o.as_dict_mut()) {
            d.set("Parent", Object::Reference(pages_root_id));
        }
        new_kids.push(Object::Reference(page_id));
    }

    let count = new_kids.len() as i64;
    if let Ok(root_pages) = doc.get_object_mut(pages_root_id).and_then(|o| o.as_dict_mut()) {
        root_pages.set("Kids", Object::Array(new_kids));
        root_pages.set("Count", Object::Integer(count));
    }

    if keep_only_selected {
        if let Ok(cat) = doc.get_object_mut(catalog_id).and_then(|o| o.as_dict_mut()) {
            cat.remove(b"Outlines");
            cat.remove(b"StructTreeRoot");
            cat.remove(b"Names");
            cat.remove(b"Dests");
            cat.remove(b"PageLabels");
            cat.remove(b"OpenAction");
        }
    }

    Ok(())
}


fn load_pdf_resilient(input_path: &Path) -> Result<Document> {
    let first_err = match Document::load(input_path) {
        Ok(doc) => return Ok(doc),
        Err(e) => e,
    };

    // Fallback 1: strip leading UTF-8 BOM or stray bytes before `%PDF-` in memory
    if let Ok(raw) = fs::read(input_path) {
        if let Some(pos) = raw.windows(5).position(|w| w == b"%PDF-") {
            if pos > 0 {
                if let Ok(doc) = Document::load_mem(&raw[pos..]) {
                    return Ok(doc);
                }
            }
        }
    }

    // Fallback 2: repair malformed cross-reference table via `qpdf` when available in PATH
    let repaired = std::env::temp_dir().join(format!("pdftrans_qpdf_{}.pdf", std::process::id()));
    let qpdf_ok = std::process::Command::new("qpdf")
        .arg(input_path)
        .arg(&repaired)
        .output()
        .map(|o| (o.status.success() || o.status.code() == Some(3)) && repaired.exists())
        .unwrap_or(false);
    if qpdf_ok {
        let loaded = Document::load(&repaired);
        let _ = fs::remove_file(&repaired);
        if let Ok(doc) = loaded {
            return Ok(doc);
        }
    } else {
        let _ = fs::remove_file(&repaired);
    }

    Err(anyhow::anyhow!(
        "lopdf failed to load {}: {first_err}",
        input_path.display()
    ))
}

fn prepare_doc_for_clean_save(doc: &mut Document) {
    let stale_ids: Vec<ObjectId> = doc
        .objects
        .iter()
        .filter_map(|(&id, obj)| {
            let dict = match obj {
                Object::Dictionary(d) => d,
                Object::Stream(s) => &s.dict,
                _ => return None,
            };
            let is_xref = dict
                .get(b"Type")
                .ok()
                .and_then(|o| o.as_name().ok())
                .map(|n| n == b"XRef")
                .unwrap_or(false);
            let is_linearized = dict.has(b"Linearized");
            (is_xref || is_linearized).then_some(id)
        })
        .collect();
    for id in stale_ids {
        doc.objects.remove(&id);
    }
    doc.trailer.remove(b"Prev");
    doc.trailer.remove(b"XRefStm");
    doc.prune_objects();
    doc.renumber_objects();
    doc.compress();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cyclic_form_xobject_does_not_hang() {
        let mut doc = Document::with_version("1.5");
        let form_id = doc.new_object_id();
        // Self-referencing Form XObject: invokes `/Self Do` inside itself!
        let mut xobjs = Dictionary::new();
        xobjs.set("Self", Object::Reference(form_id));
        let mut res = Dictionary::new();
        res.set("XObject", Object::Dictionary(xobjs));
        let stream = Stream::new(
            dictionary! {
                "Type" => "XObject",
                "Subtype" => "Form",
                "Resources" => Object::Dictionary(res.clone()),
            },
            b"/Self Do".to_vec(),
        );
        doc.objects.insert(form_id, Object::Stream(stream));

        let ops = vec![Operation::new("Do", vec![Object::Name(b"Self".to_vec())])];
        let mut visited = HashSet::new();
        let (out, changed) = strip_translated_text_ops_recursive(
            &mut doc,
            &mut res,
            ops,
            Matrix::identity(),
            &[],
            &[],
            0.0,
            0.0,
            0,
            &mut visited,
        );
        assert_eq!(out.len(), 1);
        assert!(!changed);
        assert!(visited.is_empty());
    }

    #[test]
    fn stripping_double_quote_operator_preserves_tw_tc_and_leading() {
        let mut doc = Document::with_version("1.5");
        let mut res = Dictionary::new();
        let ops = vec![
            Operation::new("BT", vec![]),
            Operation::new("TL", vec![Object::Real(12.0)]),
            Operation::new("Td", vec![Object::Real(100.0), Object::Real(500.0)]),
            Operation::new(
                "\"",
                vec![
                    Object::Real(1.5),
                    Object::Real(0.25),
                    Object::string_literal("hello"),
                ],
            ),
            Operation::new("ET", vec![]),
        ];
        let translated = vec![Rect::new(90.0, 480.0, 200.0, 510.0)];
        let mut visited = HashSet::new();
        let (out, changed) = strip_translated_text_ops_recursive(
            &mut doc,
            &mut res,
            ops,
            Matrix::identity(),
            &translated,
            &[],
            0.0,
            0.0,
            0,
            &mut visited,
        );
        assert!(changed);
        let op_names: Vec<&str> = out.iter().map(|o| o.operator.as_str()).collect();
        assert_eq!(op_names, vec!["BT", "TL", "Td", "Tw", "Tc", "T*", "ET"]);
    }

    #[test]
    fn inherited_resources_and_mediabox_resolved_from_parent() {
        let mut doc = Document::with_version("1.5");
        let parent_id = doc.new_object_id();
        let page_id = doc.new_object_id();

        let mut res = Dictionary::new();
        res.set("XObject", Object::Dictionary(Dictionary::new()));

        let parent_dict = dictionary! {
            "Type" => "Pages",
            "Resources" => Object::Dictionary(res),
            "MediaBox" => vec![
                Object::Real(18.0),
                Object::Real(24.0),
                Object::Real(612.0),
                Object::Real(792.0),
            ],
            "Kids" => vec![Object::Reference(page_id)],
            "Count" => 1i64,
        };
        let page_dict = dictionary! {
            "Type" => "Page",
            "Parent" => Object::Reference(parent_id),
        };
        doc.objects.insert(parent_id, Object::Dictionary(parent_dict));
        doc.objects.insert(page_id, Object::Dictionary(page_dict));

        let resolved_res = get_resources_dict(&doc, page_id);
        assert!(resolved_res.get(b"XObject").is_ok());
        assert_eq!(get_page_origin(&doc, page_id), (18.0, 24.0));
    }

    #[test]
    fn prepare_doc_for_clean_save_strips_linearized_and_compacts_max_id() {
        let mut doc = Document::with_version("1.6");
        let pages_id = doc.new_object_id();
        let page_id = doc.new_object_id();
        let catalog_id = doc.new_object_id();
        let lin_id = (50, 0);
        doc.objects.insert(
            lin_id,
            Object::Dictionary(dictionary! { "Linearized" => 1i64 }),
        );
        doc.max_id = 50;
        doc.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Kids" => vec![Object::Reference(page_id)],
                "Count" => 1i64,
            }),
        );
        doc.objects.insert(
            page_id,
            Object::Dictionary(dictionary! {
                "Type" => "Page",
                "Parent" => Object::Reference(pages_id),
            }),
        );
        doc.objects.insert(
            catalog_id,
            Object::Dictionary(dictionary! {
                "Type" => "Catalog",
                "Pages" => Object::Reference(pages_id),
            }),
        );
        doc.trailer.set("Root", Object::Reference(catalog_id));
        doc.trailer.set("Prev", Object::Integer(1234));

        prepare_doc_for_clean_save(&mut doc);
        assert!(!doc.trailer.has(b"Prev"));
        assert!(doc.max_id <= 4, "expected compacted max_id <= 4, got {}", doc.max_id);
        assert!(doc.objects.values().all(|o| {
            !matches!(o, Object::Dictionary(d) if d.has(b"Linearized"))
        }));
    }

    #[test]
    fn multi_column_tj_preserves_protected_right_segment_with_invisible_tr() {
        let mut doc = Document::with_version("1.5");
        let mut res = Dictionary::new();
        let tj_arr = Object::Array(vec![
            Object::string_literal("Left prose"),
            Object::Integer(-4500),
            Object::string_literal("159"),
        ]);
        let ops = vec![
            Operation::new("BT", vec![]),
            Operation::new(
                "Tm",
                vec![
                    Object::Real(1.0),
                    Object::Real(0.0),
                    Object::Real(0.0),
                    Object::Real(1.0),
                    Object::Real(100.0),
                    Object::Real(500.0),
                ],
            ),
            Operation::new("TJ", vec![tj_arr]),
            Operation::new("ET", vec![]),
        ];
        let translated = vec![Rect::new(95.0, 495.0, 220.0, 512.0)];
        let protected = vec![Rect::new(420.0, 495.0, 450.0, 512.0)];
        let mut visited = HashSet::new();
        let (out, changed) = strip_translated_text_ops_recursive(
            &mut doc,
            &mut res,
            ops,
            Matrix::identity(),
            &translated,
            &protected,
            0.0,
            0.0,
            0,
            &mut visited,
        );
        assert!(changed);
        let op_names: Vec<&str> = out.iter().map(|o| o.operator.as_str()).collect();
        assert_eq!(op_names, vec!["BT", "Tm", "Tr", "TJ", "Tr", "TJ", "ET"]);
    }
}
