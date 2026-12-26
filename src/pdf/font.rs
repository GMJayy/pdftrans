use crate::config::FontPaths;
use crate::pdf::FontFamilyKind;
use anyhow::{anyhow, Context, Result};
use flate2::write::ZlibEncoder;
use flate2::Compression;
use lopdf::{dictionary, Document, Object, ObjectId, Stream};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::Path;
use subsetter::GlyphRemapper;
use ttf_parser::Face;

pub struct LoadedFont {
    pub name: String,
    pub data: Vec<u8>,
    pub units_per_em: u16,
    pub ascender: i16,
    pub descender: i16,
    /// Pre-cached ASCII glyph advances (font design units) for zero-parse O(1) measurement.
    ascii_advances: [u16; 128],
    /// Pre-cached ASCII original GIDs for fast glyph recording.
    ascii_gids: [Option<u16>; 128],
    /// Original GID -> Unicode char (for ToUnicode CMap)
    used_gids: BTreeMap<u16, char>,
}

impl LoadedFont {
    pub fn from_file(name: &str, path: &Path) -> Result<Self> {
        let data = fs::read(path)
            .with_context(|| format!("Failed to read TTF font {}", path.display()))?;
        let face = Face::parse(&data, 0)
            .with_context(|| format!("Invalid TTF font {}", path.display()))?;
        let units_per_em = face.units_per_em().max(1);
        let fallback_adv = units_per_em / 2;
        let space_gid = face.glyph_index(' ').unwrap_or(ttf_parser::GlyphId(0));

        let mut ascii_advances = [fallback_adv; 128];
        let mut ascii_gids = [None; 128];
        for b in 0u8..128 {
            let ch = b as char;
            let gid_opt = face.glyph_index(ch);
            ascii_gids[b as usize] = gid_opt.map(|g| g.0);
            let gid = gid_opt.unwrap_or(space_gid);
            ascii_advances[b as usize] = face.glyph_hor_advance(gid).unwrap_or(fallback_adv);
        }

        Ok(Self {
            name: name.to_string(),
            units_per_em,
            ascender: face.ascender(),
            descender: face.descender(),
            ascii_advances,
            ascii_gids,
            data,
            used_gids: BTreeMap::new(),
        })
    }

    #[inline]
    pub fn measure_text_pt(&self, text: &str, font_size: f32) -> f32 {
        let scale = font_size / self.units_per_em as f32;
        if text.is_ascii() {
            let mut sum = 0u32;
            for &b in text.as_bytes() {
                sum += self.ascii_advances[b as usize] as u32;
            }
            return sum as f32 * scale;
        }

        let face = Face::parse(&self.data, 0).ok();
        let fallback_adv = self.units_per_em / 2;
        let mut sum = 0u32;
        for ch in text.chars() {
            if (ch as u32) < 128 {
                sum += self.ascii_advances[ch as usize] as u32;
            } else if let Some(ref f) = face {
                let gid = resolve_glyph_with_fallback(f, ch)
                    .map(|(g, _)| g)
                    .or_else(|| f.glyph_index(' '))
                    .unwrap_or(ttf_parser::GlyphId(0));
                sum += f.glyph_hor_advance(gid).unwrap_or(fallback_adv) as u32;
            } else {
                sum += fallback_adv as u32;
            }
        }
        sum as f32 * scale
    }

    pub fn record_text(&mut self, text: &str) {
        if !text.is_empty() {
            // Always record space glyph when a font is active so fallback encoding never emits .notdef (GID 0)
            if let Some(space_gid) = self.ascii_gids[b' ' as usize] {
                self.used_gids.entry(space_gid).or_insert(' ');
            }
        }
        let mut non_ascii = false;
        for ch in text.chars() {
            let code = ch as u32;
            if code < 128 {
                if let Some(gid) = self.ascii_gids[code as usize] {
                    self.used_gids.entry(gid).or_insert(ch);
                }
            } else {
                non_ascii = true;
            }
        }
        if non_ascii {
            if let Ok(face) = Face::parse(&self.data, 0) {
                for ch in text.chars() {
                    if (ch as u32) >= 128 {
                        if let Some((gid, resolved_ch)) = resolve_glyph_with_fallback(&face, ch) {
                            self.used_gids.entry(gid.0).or_insert(resolved_ch);
                        }
                    }
                }
            }
        }
    }

    pub fn has_used_glyphs(&self) -> bool {
        !self.used_gids.is_empty()
    }
}

fn resolve_glyph_with_fallback(face: &Face, ch: char) -> Option<(ttf_parser::GlyphId, char)> {
    if let Some(gid) = face.glyph_index(ch) {
        return Some((gid, ch));
    }
    let fallbacks: &[char] = match ch {
        '▪' => &['■', '•'],
        '■' | '▸' | '○' | '◆' | '❖' => &['•'],
        '✓' => &['•'],
        '✗' => &['×', '•'],
        _ => &[],
    };
    for &fb in fallbacks {
        if let Some(gid) = face.glyph_index(fb) {
            return Some((gid, fb));
        }
    }
    None
}

pub struct EmbeddedFont {
    pub pdf_name: String, // e.g. "PTF0"
    pub object_id: ObjectId,
    /// Original GID -> Remapped subset GID
    pub gid_map: HashMap<u16, u16>,
    /// Pre-cached ASCII char -> remapped subset GID for zero-parse encoding.
    ascii_remapped: [u16; 128],
    /// Raw font bytes for non-ASCII char->orig_gid lookup during encoding.
    pub data: Vec<u8>,
}

impl EmbeddedFont {
    pub fn encode_utf8_to_cid_bytes(&self, text: &str) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(text.len() * 2);
        if text.is_ascii() {
            for &b in text.as_bytes() {
                let new_gid = self.ascii_remapped[b as usize];
                bytes.push((new_gid >> 8) as u8);
                bytes.push((new_gid & 0xFF) as u8);
            }
            return bytes;
        }

        let face = Face::parse(&self.data, 0).ok();
        let space_gid = self.ascii_remapped[b' ' as usize];
        for ch in text.chars() {
            let code = ch as u32;
            let new_gid = if code < 128 {
                self.ascii_remapped[code as usize]
            } else if let Some(ref f) = face {
                let orig_gid = resolve_glyph_with_fallback(f, ch)
                    .map(|(g, _)| g.0)
                    .or_else(|| f.glyph_index(' ').map(|g| g.0))
                    .unwrap_or(0);
                self.gid_map.get(&orig_gid).copied().unwrap_or(space_gid)
            } else {
                space_gid
            };
            bytes.push((new_gid >> 8) as u8);
            bytes.push((new_gid & 0xFF) as u8);
        }
        bytes
    }
}

pub struct FontRegistry {
    fonts: HashMap<FontFamilyKind, LoadedFont>,
}

impl FontRegistry {
    pub fn load(paths: &FontPaths) -> Result<Self> {
        let mut fonts = HashMap::new();
        fonts.insert(
            FontFamilyKind::Serif,
            LoadedFont::from_file("PTSerif", &paths.serif)?,
        );
        fonts.insert(
            FontFamilyKind::SerifBold,
            LoadedFont::from_file("PTSerifBold", &paths.serif_bold)?,
        );
        fonts.insert(
            FontFamilyKind::SerifItalic,
            LoadedFont::from_file("PTSerifItalic", &paths.serif_italic)?,
        );
        fonts.insert(
            FontFamilyKind::Sans,
            LoadedFont::from_file("PTSans", &paths.sans)?,
        );
        fonts.insert(
            FontFamilyKind::SansBold,
            LoadedFont::from_file("PTSansBold", &paths.sans_bold)?,
        );
        fonts.insert(
            FontFamilyKind::Mono,
            LoadedFont::from_file("PTMono", &paths.mono)?,
        );
        Ok(Self { fonts })
    }

    pub fn get(&self, kind: FontFamilyKind) -> Option<&LoadedFont> {
        self.fonts
            .get(&kind)
            .or_else(|| self.fonts.get(&FontFamilyKind::Serif))
    }

    pub fn record_text(&mut self, kind: FontFamilyKind, text: &str) {
        if let Some(f) = self.fonts.get_mut(&kind) {
            f.record_text(text);
        } else if let Some(f) = self.fonts.get_mut(&FontFamilyKind::Serif) {
            f.record_text(text);
        }
    }

    /// Subset and embed all used fonts into the target `lopdf::Document`.
    pub fn embed_into_doc(
        &self,
        doc: &mut Document,
    ) -> Result<HashMap<FontFamilyKind, EmbeddedFont>> {
        let mut embedded = HashMap::new();
        let order = [
            FontFamilyKind::Serif,
            FontFamilyKind::SerifBold,
            FontFamilyKind::SerifItalic,
            FontFamilyKind::Sans,
            FontFamilyKind::SansBold,
            FontFamilyKind::Mono,
        ];

        for (idx, kind) in order.iter().enumerate() {
            let Some(font) = self.fonts.get(kind) else {
                continue;
            };
            if !font.has_used_glyphs() {
                continue;
            }
            let pdf_name = format!("PTF{idx}");
            let ef = embed_single_font(doc, font, &pdf_name)?;
            embedded.insert(*kind, ef);
        }

        Ok(embedded)
    }
}

fn embed_single_font(doc: &mut Document, font: &LoadedFont, pdf_name: &str) -> Result<EmbeddedFont> {
    let face = Face::parse(&font.data, 0)
        .map_err(|e| anyhow!("Failed to parse font {}: {e}", font.name))?;

    let mut remapper = GlyphRemapper::new();
    remapper.remap(0);
    for &orig_gid in font.used_gids.keys() {
        remapper.remap(orig_gid);
    }

    let (font_bytes, gid_map): (Vec<u8>, HashMap<u16, u16>) =
        match subsetter::subset(&font.data, 0, &remapper) {
            Ok(sub_bytes) => {
                let mut map = HashMap::new();
                map.insert(0, 0);
                for &orig_gid in font.used_gids.keys() {
                    if let Some(new_gid) = remapper.get(orig_gid) {
                        map.insert(orig_gid, new_gid);
                    }
                }
                (sub_bytes, map)
            }
            Err(_) => {
                let mut map = HashMap::new();
                map.insert(0, 0);
                for &orig_gid in font.used_gids.keys() {
                    map.insert(orig_gid, orig_gid);
                }
                (font.data.clone(), map)
            }
        };

    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&font_bytes)?;
    let compressed_font = encoder.finish()?;

    let font_file_id = doc.add_object(Stream::new(
        dictionary! {
            "Length1" => font_bytes.len() as i64,
            "Filter" => "FlateDecode",
        },
        compressed_font,
    ));

    let scale_1000 = 1000.0 / font.units_per_em as f32;
    let ascent = (font.ascender as f32 * scale_1000) as i64;
    let descent = (font.descender as f32 * scale_1000) as i64;
    let bbox = face.global_bounding_box();
    let font_bbox = vec![
        Object::Integer((bbox.x_min as f32 * scale_1000) as i64),
        Object::Integer((bbox.y_min as f32 * scale_1000) as i64),
        Object::Integer((bbox.x_max as f32 * scale_1000) as i64),
        Object::Integer((bbox.y_max as f32 * scale_1000) as i64),
    ];

    let base_font = format!("PDFTRN+{}", font.name);

    let descriptor_id = doc.add_object(dictionary! {
        "Type" => "FontDescriptor",
        "FontName" => Object::Name(base_font.as_bytes().to_vec()),
        "Flags" => 32i64,
        "FontBBox" => font_bbox,
        "ItalicAngle" => 0i64,
        "Ascent" => ascent,
        "Descent" => descent,
        "CapHeight" => (ascent * 7 / 10),
        "StemV" => 80i64,
        "FontFile2" => font_file_id,
    });

    let mut new_gid_widths: BTreeMap<u16, i64> = BTreeMap::new();
    for (&orig_gid, &new_gid) in &gid_map {
        let adv = face
            .glyph_hor_advance(ttf_parser::GlyphId(orig_gid))
            .unwrap_or(font.units_per_em / 2);
        new_gid_widths.insert(new_gid, (adv as f32 * scale_1000).round() as i64);
    }
    let mut w_array: Vec<Object> = Vec::with_capacity(new_gid_widths.len() * 2);
    for (ngid, w) in &new_gid_widths {
        w_array.push(Object::Integer(*ngid as i64));
        w_array.push(Object::Array(vec![Object::Integer(*w)]));
    }

    let cid_font_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "CIDFontType2",
        "BaseFont" => Object::Name(base_font.as_bytes().to_vec()),
        "CIDSystemInfo" => dictionary! {
            "Registry" => Object::string_literal("Adobe"),
            "Ordering" => Object::string_literal("Identity"),
            "Supplement" => 0i64,
        },
        "FontDescriptor" => descriptor_id,
        "DW" => 500i64,
        "W" => w_array,
        "CIDToGIDMap" => "Identity",
    });

    let tounicode_bytes = build_tounicode_cmap(&font.used_gids, &gid_map);
    let mut enc_tu = ZlibEncoder::new(Vec::new(), Compression::default());
    enc_tu.write_all(&tounicode_bytes)?;
    let compressed_tu = enc_tu.finish()?;

    let tounicode_id = doc.add_object(Stream::new(
        dictionary! {
            "Filter" => "FlateDecode",
        },
        compressed_tu,
    ));

    let type0_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type0",
        "BaseFont" => Object::Name(base_font.as_bytes().to_vec()),
        "Encoding" => "Identity-H",
        "DescendantFonts" => vec![Object::Reference(cid_font_id)],
        "ToUnicode" => tounicode_id,
    });

    let space_orig = font.ascii_gids[b' ' as usize].unwrap_or(0);
    let space_remapped = gid_map.get(&space_orig).copied().unwrap_or(0);
    let mut ascii_remapped = [space_remapped; 128];
    for b in 0usize..128 {
        if let Some(orig) = font.ascii_gids[b] {
            ascii_remapped[b] = gid_map.get(&orig).copied().unwrap_or(space_remapped);
        }
    }

    Ok(EmbeddedFont {
        pdf_name: pdf_name.to_string(),
        object_id: type0_id,
        gid_map,
        ascii_remapped,
        data: font.data.clone(),
    })
}

fn build_tounicode_cmap(
    used_gids: &BTreeMap<u16, char>,
    gid_map: &HashMap<u16, u16>,
) -> Vec<u8> {
    let mut mappings: BTreeMap<u16, char> = BTreeMap::new();
    for (&orig_gid, &ch) in used_gids {
        if let Some(&new_gid) = gid_map.get(&orig_gid) {
            mappings.insert(new_gid, ch);
        }
    }

    let mut cmap = String::new();
    cmap.push_str("/CIDInit /ProcSet findresource begin\n");
    cmap.push_str("12 dict begin\n");
    cmap.push_str("begincmap\n");
    cmap.push_str("/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n");
    cmap.push_str("/CMapName /Adobe-Identity-UCS def\n");
    cmap.push_str("/CMapType 2 def\n");
    cmap.push_str("1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n");

    let entries: Vec<(u16, char)> = mappings.into_iter().collect();
    for chunk in entries.chunks(100) {
        cmap.push_str(&format!("{} beginbfchar\n", chunk.len()));
        for &(gid, ch) in chunk {
            let mut utf16 = [0u16; 2];
            let encoded = ch.encode_utf16(&mut utf16);
            if encoded.len() == 1 {
                cmap.push_str(&format!("<{:04X}> <{:04X}>\n", gid, encoded[0]));
            } else {
                cmap.push_str(&format!(
                    "<{:04X}> <{:04X}{:04X}>\n",
                    gid, encoded[0], encoded[1]
                ));
            }
        }
        cmap.push_str("endbfchar\n");
    }

    cmap.push_str("endcmap\n");
    cmap.push_str("CMapName currentdict /CMap defineresource pop\n");
    cmap.push_str("end\nend\n");
    cmap.into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn font_records_space_glyph_for_single_word_subsetting() {
        let candidates = [
            "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        ];
        let Some(p) = candidates.iter().find(|p| Path::new(p).exists()) else {
            return;
        };
        let mut font = LoadedFont::from_file("Test", Path::new(p)).unwrap();
        font.record_text("Ringkasan");
        let space_gid = font.ascii_gids[b' ' as usize].unwrap();
        assert!(font.used_gids.contains_key(&space_gid));
    }
}
