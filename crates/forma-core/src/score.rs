use crate::mesh::PolyMesh;
use crate::render::{encode_png_rgb, PreparedRenderMesh};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Cursor, Write};
use std::path::Path;
use std::time::Instant;

const SCORE_CANVAS: usize = 256;
const SCORE_PAD: usize = 16;

#[derive(Debug, Clone)]
pub struct ScoreOptions {
    pub view: String,
    pub sweep: bool,
    pub bg_tolerance: f32,
    pub align_bottom: bool,
    pub diff_out: Option<std::path::PathBuf>,
}

impl Default for ScoreOptions {
    fn default() -> Self {
        Self {
            view: "iso".into(),
            sweep: false,
            bg_tolerance: 32.0,
            align_bottom: true,
            diff_out: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BandMetric {
    pub name: String,
    pub ref_width_pct: f64,
    pub model_width_pct: f64,
    pub width_delta_pct: f64,
    pub iou: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridCellMetric {
    pub cell: String,
    pub missing_pct: f64,
    pub excess_pct: f64,
    pub iou: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreReport {
    pub view: String,
    pub swept: bool,
    pub elapsed_ms: f64,
    pub composite_score: f64,
    pub silhouette_iou: f64,
    pub silhouette_precision: f64,
    pub silhouette_recall: f64,
    pub edge_f1: f64,
    pub palette_similarity: f64,
    pub aspect_ratio_ref: f64,
    pub aspect_ratio_model: f64,
    pub aspect_ratio_delta_pct: f64,
    pub height_bands: Vec<BandMetric>,
    pub grid_3x3: Vec<GridCellMetric>,
    pub hints: Vec<String>,
    pub diff_path: Option<String>,
    pub text: String,
}

#[derive(Debug, Clone)]
struct RefImage {
    width: usize,
    height: usize,
    rgba: Vec<u8>,
}

#[derive(Debug, Clone)]
struct NormalizedFrame {
    size: usize,
    rgb: Vec<u8>,
    mask: Vec<bool>,
    aspect_ratio: f64,
}

fn load_reference_image(path: &Path) -> Result<RefImage, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("cannot read reference image '{}': {e}", path.display()))?;
    if bytes.len() < 8 {
        return Err(format!("reference image '{}' is too small", path.display()));
    }
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        decode_png_rgba(&bytes)
    } else if bytes.starts_with(&[0xFF, 0xD8]) {
        decode_jpeg_rgba(&bytes)
    } else {
        Err(format!(
            "unsupported image format for '{}' (expected PNG or JPEG)",
            path.display()
        ))
    }
}

fn decode_png_rgba(bytes: &[u8]) -> Result<RefImage, String> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("PNG decode header failed: {e}"))?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("PNG decode frame failed: {e}"))?;
    let w = info.width as usize;
    let h = info.height as usize;
    let data = &buf[..info.buffer_size()];
    let mut rgba = Vec::with_capacity(w * h * 4);
    match info.color_type {
        png::ColorType::Rgba => rgba.extend_from_slice(data),
        png::ColorType::Rgb => {
            for px in data.chunks_exact(3) {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        png::ColorType::Grayscale => {
            for &g in data {
                rgba.extend_from_slice(&[g, g, g, 255]);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for px in data.chunks_exact(2) {
                rgba.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
        }
        other => {
            return Err(format!("unsupported PNG color type {other:?}"));
        }
    }
    Ok(RefImage {
        width: w,
        height: h,
        rgba,
    })
}

fn decode_jpeg_rgba(bytes: &[u8]) -> Result<RefImage, String> {
    let mut decoder = jpeg_decoder::Decoder::new(Cursor::new(bytes));
    let data = decoder
        .decode()
        .map_err(|e| format!("JPEG decode failed: {e}"))?;
    let info = decoder
        .info()
        .ok_or_else(|| "JPEG metadata unavailable".to_string())?;
    let w = info.width as usize;
    let h = info.height as usize;
    let mut rgba = Vec::with_capacity(w * h * 4);
    match info.pixel_format {
        jpeg_decoder::PixelFormat::RGB24 => {
            for px in data.chunks_exact(3) {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        jpeg_decoder::PixelFormat::L8 => {
            for &g in &data {
                rgba.extend_from_slice(&[g, g, g, 255]);
            }
        }
        jpeg_decoder::PixelFormat::CMYK32 => {
            for px in data.chunks_exact(4) {
                let c = px[0] as f32 / 255.0;
                let m = px[1] as f32 / 255.0;
                let y = px[2] as f32 / 255.0;
                let k = px[3] as f32 / 255.0;
                let r = ((1.0 - c) * (1.0 - k) * 255.0).clamp(0.0, 255.0) as u8;
                let g = ((1.0 - m) * (1.0 - k) * 255.0).clamp(0.0, 255.0) as u8;
                let b = ((1.0 - y) * (1.0 - k) * 255.0).clamp(0.0, 255.0) as u8;
                rgba.extend_from_slice(&[r, g, b, 255]);
            }
        }
        other => {
            return Err(format!("unsupported JPEG pixel format {other:?}"));
        }
    }
    Ok(RefImage {
        width: w,
        height: h,
        rgba,
    })
}

fn median_u8(mut vals: Vec<u8>) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_unstable();
    vals[vals.len() / 2] as f32
}

#[inline]
fn rgb_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    (dr * dr + dg * dg + db * db).sqrt()
}

fn flood_fill_bg(img: &RefImage, tol: f32) -> Vec<bool> {
    let w = img.width;
    let h = img.height;
    let mut row_bg = vec![[0.0f32; 3]; h];
    let border_w = (w / 40).clamp(2, 8);
    for y in 0..h {
        let mut rs = Vec::with_capacity(border_w * 2);
        let mut gs = Vec::with_capacity(border_w * 2);
        let mut bs = Vec::with_capacity(border_w * 2);
        for x in 0..border_w.min(w) {
            let i = (y * w + x) * 4;
            rs.push(img.rgba[i]);
            gs.push(img.rgba[i + 1]);
            bs.push(img.rgba[i + 2]);
        }
        for x in w.saturating_sub(border_w)..w {
            let i = (y * w + x) * 4;
            rs.push(img.rgba[i]);
            gs.push(img.rgba[i + 1]);
            bs.push(img.rgba[i + 2]);
        }
        row_bg[y] = [median_u8(rs), median_u8(gs), median_u8(bs)];
    }

    let mut cr = Vec::new();
    let mut cg = Vec::new();
    let mut cb = Vec::new();
    let corner = (w.min(h) / 24).clamp(2, 10);
    for &(sx, sy) in &[
        (0, 0),
        (w.saturating_sub(corner), 0),
        (0, h.saturating_sub(corner)),
        (w.saturating_sub(corner), h.saturating_sub(corner)),
    ] {
        for y in sy..(sy + corner).min(h) {
            for x in sx..(sx + corner).min(w) {
                let i = (y * w + x) * 4;
                cr.push(img.rgba[i]);
                cg.push(img.rgba[i + 1]);
                cb.push(img.rgba[i + 2]);
            }
        }
    }
    let global_bg = [median_u8(cr), median_u8(cg), median_u8(cb)];

    let mut is_bg = vec![false; w * h];
    let mut q: VecDeque<(usize, usize)> = VecDeque::with_capacity(w * 2 + h * 2);

    let px_rgb = |x: usize, y: usize| -> [f32; 3] {
        let i = (y * w + x) * 4;
        [
            img.rgba[i] as f32,
            img.rgba[i + 1] as f32,
            img.rgba[i + 2] as f32,
        ]
    };

    let matches_bg = |x: usize, y: usize| -> bool {
        let c = px_rgb(x, y);
        rgb_dist(c, row_bg[y]) <= tol || rgb_dist(c, global_bg) <= tol * 0.9
    };

    for x in 0..w {
        for y in [0, h - 1] {
            let idx = y * w + x;
            if !is_bg[idx] && matches_bg(x, y) {
                is_bg[idx] = true;
                q.push_back((x, y));
            }
        }
    }
    for y in 0..h {
        for x in [0, w - 1] {
            let idx = y * w + x;
            if !is_bg[idx] && matches_bg(x, y) {
                is_bg[idx] = true;
                q.push_back((x, y));
            }
        }
    }

    while let Some((x, y)) = q.pop_front() {
        let neighbors = [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ];
        for (nx, ny) in neighbors {
            if nx < w && ny < h {
                let nidx = ny * w + nx;
                if !is_bg[nidx] && matches_bg(nx, ny) {
                    is_bg[nidx] = true;
                    q.push_back((nx, ny));
                }
            }
        }
    }

    is_bg.into_iter().map(|b| !b).collect()
}

fn filter_small_speckles(mask: &mut [bool], w: usize, h: usize) {
    let total_fg = mask.iter().filter(|&&b| b).count();
    if total_fg < 64 {
        return;
    }
    let min_keep = (total_fg / 150).max(8);
    let mut visited = vec![false; w * h];
    let mut comp = Vec::new();
    let mut stack = Vec::new();
    for idx in 0..(w * h) {
        if !mask[idx] || visited[idx] {
            continue;
        }
        comp.clear();
        stack.clear();
        visited[idx] = true;
        stack.push(idx);
        while let Some(cur) = stack.pop() {
            comp.push(cur);
            let x = cur % w;
            let y = cur / w;
            if x > 0 {
                let n = cur - 1;
                if mask[n] && !visited[n] {
                    visited[n] = true;
                    stack.push(n);
                }
            }
            if x + 1 < w {
                let n = cur + 1;
                if mask[n] && !visited[n] {
                    visited[n] = true;
                    stack.push(n);
                }
            }
            if y > 0 {
                let n = cur - w;
                if mask[n] && !visited[n] {
                    visited[n] = true;
                    stack.push(n);
                }
            }
            if y + 1 < h {
                let n = cur + w;
                if mask[n] && !visited[n] {
                    visited[n] = true;
                    stack.push(n);
                }
            }
        }
        if comp.len() < min_keep {
            for &c in &comp {
                mask[c] = false;
            }
        }
    }
}

fn extract_ref_mask(img: &RefImage, bg_tol: f32) -> Result<Vec<bool>, String> {
    let total = img.width * img.height;
    if total == 0 {
        return Err("reference image has zero pixels".into());
    }
    let transparent = img.rgba.chunks_exact(4).filter(|px| px[3] < 128).count();
    let mut mask = if transparent * 50 >= total {
        img.rgba.chunks_exact(4).map(|px| px[3] >= 128).collect()
    } else {
        let mut m = flood_fill_bg(img, bg_tol);
        let fg = m.iter().filter(|&&b| b).count();
        if fg * 100 < total || fg * 100 > total * 97 {
            for alt in [bg_tol * 0.5, bg_tol * 1.6, 18.0, 48.0] {
                let cand = flood_fill_bg(img, alt);
                let c_fg = cand.iter().filter(|&&b| b).count();
                if c_fg * 100 >= total && c_fg * 100 <= total * 96 {
                    m = cand;
                    break;
                }
            }
        }
        m
    };
    filter_small_speckles(&mut mask, img.width, img.height);
    let fg = mask.iter().filter(|&&b| b).count();
    if fg < 16 {
        return Err("could not isolate foreground subject in reference image (try adjusting --bg-tol)".into());
    }
    Ok(mask)
}

fn mask_bbox(mask: &[bool], w: usize, h: usize) -> Option<(usize, usize, usize, usize)> {
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut any = false;
    for y in 0..h {
        let row = &mask[y * w..(y + 1) * w];
        for (x, &fg) in row.iter().enumerate() {
            if fg {
                any = true;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    if any {
        Some((min_x, min_y, max_x, max_y))
    } else {
        None
    }
}

fn normalize_rgb_mask(
    rgb: &[u8],
    stride_channels: usize,
    mask: &[bool],
    w: usize,
    h: usize,
    canvas: usize,
    pad: usize,
    align_bottom: bool,
) -> Result<NormalizedFrame, String> {
    let (min_x, min_y, max_x, max_y) =
        mask_bbox(mask, w, h).ok_or_else(|| "empty foreground silhouette".to_string())?;
    let bw = (max_x - min_x + 1) as f64;
    let bh = (max_y - min_y + 1) as f64;
    let active = (canvas - pad * 2) as f64;
    let scale = active / bw.max(bh);
    let scaled_w = bw * scale;
    let scaled_h = bh * scale;
    let dst_x0 = (canvas as f64 - scaled_w) * 0.5;
    let dst_y0 = if align_bottom {
        (canvas - pad) as f64 - scaled_h
    } else {
        (canvas as f64 - scaled_h) * 0.5
    };

    let mut out_rgb = vec![0u8; canvas * canvas * 3];
    let mut out_mask = vec![false; canvas * canvas];
    let has_rgb = !rgb.is_empty();

    for dy in 0..canvas {
        let fy = ((dy as f64 + 0.5) - dst_y0) / scale + min_y as f64 - 0.5;
        if fy < min_y as f64 - 0.5 || fy > max_y as f64 + 0.5 {
            continue;
        }
        let y0 = (fy.floor() as isize).clamp(0, (h - 1) as isize) as usize;
        let y1 = (y0 + 1).min(h - 1);
        let wy = (fy - y0 as f64).clamp(0.0, 1.0);

        for dx in 0..canvas {
            let fx = ((dx as f64 + 0.5) - dst_x0) / scale + min_x as f64 - 0.5;
            if fx < min_x as f64 - 0.5 || fx > max_x as f64 + 0.5 {
                continue;
            }
            let x0 = (fx.floor() as isize).clamp(0, (w - 1) as isize) as usize;
            let x1 = (x0 + 1).min(w - 1);
            let wx = (fx - x0 as f64).clamp(0.0, 1.0);

            let m00 = if mask[y0 * w + x0] { 1.0 } else { 0.0 };
            let m10 = if mask[y0 * w + x1] { 1.0 } else { 0.0 };
            let m01 = if mask[y1 * w + x0] { 1.0 } else { 0.0 };
            let m11 = if mask[y1 * w + x1] { 1.0 } else { 0.0 };
            let mf = (m00 * (1.0 - wx) + m10 * wx) * (1.0 - wy)
                + (m01 * (1.0 - wx) + m11 * wx) * wy;
            let dst_i = dy * canvas + dx;
            if mf >= 0.5 {
                out_mask[dst_i] = true;
            }
            if has_rgb {
                let i00 = (y0 * w + x0) * stride_channels;
                let i10 = (y0 * w + x1) * stride_channels;
                let i01 = (y1 * w + x0) * stride_channels;
                let i11 = (y1 * w + x1) * stride_channels;
                for c in 0..3 {
                    let v0 = rgb[i00 + c] as f64 * (1.0 - wx) + rgb[i10 + c] as f64 * wx;
                    let v1 = rgb[i01 + c] as f64 * (1.0 - wx) + rgb[i11 + c] as f64 * wx;
                    out_rgb[dst_i * 3 + c] =
                        (v0 * (1.0 - wy) + v1 * wy).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }

    Ok(NormalizedFrame {
        size: canvas,
        rgb: out_rgb,
        mask: out_mask,
        aspect_ratio: bw / bh.max(1e-6),
    })
}

fn mask_iou(a: &[bool], b: &[bool]) -> (f64, usize, usize, usize, usize) {
    let mut inter = 0usize;
    let mut union = 0usize;
    let mut cnt_a = 0usize;
    let mut cnt_b = 0usize;
    for (&fa, &fb) in a.iter().zip(b.iter()) {
        if fa {
            cnt_a += 1;
        }
        if fb {
            cnt_b += 1;
        }
        if fa && fb {
            inter += 1;
        }
        if fa || fb {
            union += 1;
        }
    }
    let iou = if union > 0 {
        inter as f64 / union as f64
    } else {
        0.0
    };
    (iou, inter, union, cnt_a, cnt_b)
}

fn compute_edge_map(rgb: &[u8], mask: &[bool], s: usize) -> Vec<bool> {
    let mut luma = vec![0.0f32; s * s];
    for i in 0..(s * s) {
        if mask[i] {
            let c = i * 3;
            luma[i] =
                0.299 * rgb[c] as f32 + 0.587 * rgb[c + 1] as f32 + 0.114 * rgb[c + 2] as f32;
        }
    }
    let mut mag = vec![0.0f32; s * s];
    let mut boundary = vec![false; s * s];
    let mut fg_mags = Vec::with_capacity(s * s / 2);

    for y in 1..(s - 1) {
        for x in 1..(s - 1) {
            let i = y * s + x;
            if !mask[i] {
                continue;
            }
            let is_outer = !mask[i - 1] || !mask[i + 1] || !mask[i - s] || !mask[i + s];
            if is_outer {
                boundary[i] = true;
                continue;
            }
            let tl = luma[i - s - 1];
            let tc = luma[i - s];
            let tr = luma[i - s + 1];
            let ml = luma[i - 1];
            let mr = luma[i + 1];
            let bl = luma[i + s - 1];
            let bc = luma[i + s];
            let br = luma[i + s + 1];
            let gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
            let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
            let m = gx.abs() + gy.abs();
            mag[i] = m;
            fg_mags.push(m);
        }
    }

    let thresh = if fg_mags.is_empty() {
        60.0f32
    } else {
        fg_mags.sort_unstable_by(|a, b| a.total_cmp(b));
        let p82 = fg_mags[(fg_mags.len() * 82) / 100];
        p82.max(48.0)
    };

    let mut edges = vec![false; s * s];
    for i in 0..(s * s) {
        edges[i] = boundary[i] || mag[i] >= thresh;
    }
    edges
}

fn dilate_binary(src: &[bool], s: usize, radius: usize) -> Vec<bool> {
    let mut tmp = vec![false; s * s];
    for y in 0..s {
        let row = y * s;
        for x in 0..s {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius).min(s - 1);
            let mut hit = false;
            for kx in x0..=x1 {
                if src[row + kx] {
                    hit = true;
                    break;
                }
            }
            tmp[row + x] = hit;
        }
    }
    let mut out = vec![false; s * s];
    for y in 0..s {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius).min(s - 1);
        for x in 0..s {
            let mut hit = false;
            for ky in y0..=y1 {
                if tmp[ky * s + x] {
                    hit = true;
                    break;
                }
            }
            out[y * s + x] = hit;
        }
    }
    out
}

fn palette_cosine_similarity(ref_rgb: &[u8], ref_mask: &[bool], mod_rgb: &[u8], mod_mask: &[bool]) -> f64 {
    let mut href = [0.0f64; 64];
    let mut hmod = [0.0f64; 64];
    for (i, &fg) in ref_mask.iter().enumerate() {
        if fg {
            let r = (ref_rgb[i * 3] >> 6) as usize;
            let g = (ref_rgb[i * 3 + 1] >> 6) as usize;
            let b = (ref_rgb[i * 3 + 2] >> 6) as usize;
            href[(r << 4) | (g << 2) | b] += 1.0;
        }
    }
    for (i, &fg) in mod_mask.iter().enumerate() {
        if fg {
            let r = (mod_rgb[i * 3] >> 6) as usize;
            let g = (mod_rgb[i * 3 + 1] >> 6) as usize;
            let b = (mod_rgb[i * 3 + 2] >> 6) as usize;
            hmod[(r << 4) | (g << 2) | b] += 1.0;
        }
    }
    let mut dot = 0.0;
    let mut nr = 0.0;
    let mut nm = 0.0;
    for k in 0..64 {
        dot += href[k] * hmod[k];
        nr += href[k] * href[k];
        nm += hmod[k] * hmod[k];
    }
    if nr > 0.0 && nm > 0.0 {
        (dot / (nr.sqrt() * nm.sqrt())).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn compute_bands_and_grid(
    ref_mask: &[bool],
    mod_mask: &[bool],
    s: usize,
) -> (Vec<BandMetric>, Vec<GridCellMetric>, (usize, usize, usize, usize)) {
    let union_mask: Vec<bool> = ref_mask
        .iter()
        .zip(mod_mask.iter())
        .map(|(&a, &b)| a || b)
        .collect();
    let (ux0, uy0, ux1, uy1) = mask_bbox(&union_mask, s, s).unwrap_or((0, 0, s - 1, s - 1));
    let uw = (ux1 - ux0 + 1).max(1) as f64;
    let uh = (uy1 - uy0 + 1).max(1);

    let band_names = [
        "base (0-20%)",
        "lower (20-40%)",
        "mid (40-60%)",
        "upper (60-80%)",
        "top (80-100%)",
    ];
    let mut bands = Vec::with_capacity(5);
    for (bi, &name) in band_names.iter().enumerate() {
        let y_bot = uy1 - (bi * uh) / 5;
        let y_top = uy1.saturating_sub(((bi + 1) * uh) / 5).max(uy0);
        let mut ref_w_sum = 0.0;
        let mut mod_w_sum = 0.0;
        let mut rows = 0usize;
        let mut inter = 0usize;
        let mut union = 0usize;
        for y in y_top..=y_bot {
            rows += 1;
            let mut rmin = s;
            let mut rmax = 0usize;
            let mut rany = false;
            let mut mmin = s;
            let mut mmax = 0usize;
            let mut many = false;
            for x in ux0..=ux1 {
                let rf = ref_mask[y * s + x];
                let mf = mod_mask[y * s + x];
                if rf {
                    rany = true;
                    rmin = rmin.min(x);
                    rmax = rmax.max(x);
                }
                if mf {
                    many = true;
                    mmin = mmin.min(x);
                    mmax = mmax.max(x);
                }
                if rf && mf {
                    inter += 1;
                }
                if rf || mf {
                    union += 1;
                }
            }
            if rany {
                ref_w_sum += (rmax - rmin + 1) as f64;
            }
            if many {
                mod_w_sum += (mmax - mmin + 1) as f64;
            }
        }
        let ref_pct = if rows > 0 {
            100.0 * (ref_w_sum / rows as f64) / uw
        } else {
            0.0
        };
        let mod_pct = if rows > 0 {
            100.0 * (mod_w_sum / rows as f64) / uw
        } else {
            0.0
        };
        let iou = if union > 0 {
            inter as f64 / union as f64
        } else {
            1.0
        };
        bands.push(BandMetric {
            name: name.into(),
            ref_width_pct: (ref_pct * 10.0).round() / 10.0,
            model_width_pct: (mod_pct * 10.0).round() / 10.0,
            width_delta_pct: ((mod_pct - ref_pct) * 10.0).round() / 10.0,
            iou: (iou * 1000.0).round() / 1000.0,
        });
    }

    let row_labels = ["top", "mid", "bot"];
    let col_labels = ["left", "center", "right"];
    let mut grid = Vec::with_capacity(9);
    let uw_i = ux1 - ux0 + 1;
    let uh_i = uy1 - uy0 + 1;
    for gy in 0..3 {
        let cy0 = uy0 + (gy * uh_i) / 3;
        let cy1 = uy0 + ((gy + 1) * uh_i) / 3;
        for gx in 0..3 {
            let cx0 = ux0 + (gx * uw_i) / 3;
            let cx1 = ux0 + ((gx + 1) * uw_i) / 3;
            let mut inter = 0usize;
            let mut union = 0usize;
            let mut miss = 0usize;
            let mut excess = 0usize;
            let mut cell_area = 0usize;
            for y in cy0..cy1.min(s) {
                for x in cx0..cx1.min(s) {
                    cell_area += 1;
                    let rf = ref_mask[y * s + x];
                    let mf = mod_mask[y * s + x];
                    if rf && mf {
                        inter += 1;
                    }
                    if rf || mf {
                        union += 1;
                    }
                    if rf && !mf {
                        miss += 1;
                    }
                    if !rf && mf {
                        excess += 1;
                    }
                }
            }
            let denom = cell_area.max(1) as f64;
            let iou = if union > 0 {
                inter as f64 / union as f64
            } else {
                1.0
            };
            grid.push(GridCellMetric {
                cell: format!("{}-{}", row_labels[gy], col_labels[gx]),
                missing_pct: ((100.0 * miss as f64 / denom) * 10.0).round() / 10.0,
                excess_pct: ((100.0 * excess as f64 / denom) * 10.0).round() / 10.0,
                iou: (iou * 1000.0).round() / 1000.0,
            });
        }
    }

    (bands, grid, (ux0, uy0, ux1, uy1))
}

fn build_hints(
    iou: f64,
    edge_f1: f64,
    palette_sim: f64,
    ar_ref: f64,
    ar_mod: f64,
    ar_delta_pct: f64,
    bands: &[BandMetric],
    grid: &[GridCellMetric],
) -> Vec<String> {
    let mut hints = Vec::new();
    if ar_delta_pct.abs() >= 8.0 {
        let dir = if ar_delta_pct > 0.0 {
            "too wide/squat"
        } else {
            "too narrow/tall"
        };
        hints.push(format!(
            "overall proportions {dir} ({ar_delta_pct:+.1}%: model W/H={ar_mod:.2} vs ref {ar_ref:.2})"
        ));
    }

    let mut worst_bands: Vec<&BandMetric> = bands
        .iter()
        .filter(|b| b.width_delta_pct.abs() >= 7.0)
        .collect();
    worst_bands.sort_by(|a, b| {
        b.width_delta_pct
            .abs()
            .total_cmp(&a.width_delta_pct.abs())
    });
    for b in worst_bands.into_iter().take(2) {
        let verb = if b.width_delta_pct > 0.0 {
            "too wide — trim or narrow"
        } else {
            "too narrow — add mass or widen"
        };
        hints.push(format!(
            "{} is {:+.1}% {verb} (model {:.0}% vs ref {:.0}%)",
            b.name, b.width_delta_pct, b.model_width_pct, b.ref_width_pct
        ));
    }

    let mut worst_miss: Vec<&GridCellMetric> =
        grid.iter().filter(|c| c.missing_pct >= 10.0).collect();
    worst_miss.sort_by(|a, b| b.missing_pct.total_cmp(&a.missing_pct));
    if let Some(c) = worst_miss.first() {
        hints.push(format!(
            "{} missing {:.1}% silhouette mass (add protruding geometry here)",
            c.cell, c.missing_pct
        ));
    }

    let mut worst_excess: Vec<&GridCellMetric> =
        grid.iter().filter(|c| c.excess_pct >= 10.0).collect();
    worst_excess.sort_by(|a, b| b.excess_pct.total_cmp(&a.excess_pct));
    if let Some(c) = worst_excess.first() {
        hints.push(format!(
            "{} has {:.1}% excess geometry outside reference silhouette",
            c.cell, c.excess_pct
        ));
    }

    if iou >= 0.78 && edge_f1 < 0.62 {
        hints.push(format!(
            "outer silhouette is close (IoU {:.1}%) but internal detail edges lag (Edge F1 {:.1}%) — add panel recesses, bevel breaks, ribs, or armor trim",
            iou * 100.0,
            edge_f1 * 100.0
        ));
    }

    if palette_sim < 0.68 {
        hints.push(format!(
            "material palette diverges (sim {:.2}) — match basecoat and accent colors closer to reference",
            palette_sim
        ));
    }

    if hints.is_empty() {
        hints.push("strong silhouette, edge, and proportion lock against reference".into());
    }
    hints.truncate(6);
    hints
}

fn write_diff_png(
    path: &Path,
    ref_norm: &NormalizedFrame,
    mod_norm: &NormalizedFrame,
    ref_edges: &[bool],
    mod_edges: &[bool],
    union_bbox: (usize, usize, usize, usize),
) -> Result<(), String> {
    let s = ref_norm.size;
    let sep = 2usize;
    let out_w = s * 3 + sep * 2;
    let out_h = s;
    let mut rgb = vec![24u8; out_w * out_h * 3];

    let set_px = |buf: &mut [u8], x: usize, y: usize, col: [u8; 3]| {
        let i = (y * out_w + x) * 3;
        buf[i] = col[0];
        buf[i + 1] = col[1];
        buf[i + 2] = col[2];
    };

    for y in 0..s {
        for x in 0..sep {
            set_px(&mut rgb, s + x, y, [72, 82, 98]);
            set_px(&mut rgb, s * 2 + sep + x, y, [72, 82, 98]);
        }
    }

    let ref_edges_dil = dilate_binary(ref_edges, s, 2);
    let mod_edges_dil = dilate_binary(mod_edges, s, 2);
    let (_ux0, uy0, _ux1, uy1) = union_bbox;
    let uh = (uy1 - uy0 + 1).max(1);
    let mut band_rows = [0usize; 4];
    for bi in 1..5 {
        band_rows[bi - 1] = uy1.saturating_sub((bi * uh) / 5);
    }

    for y in 0..s {
        let is_band_line = band_rows.contains(&y);
        for x in 0..s {
            let idx = y * s + x;
            let rf = ref_norm.mask[idx];
            let mf = mod_norm.mask[idx];

            let r_col = if rf {
                [
                    ref_norm.rgb[idx * 3],
                    ref_norm.rgb[idx * 3 + 1],
                    ref_norm.rgb[idx * 3 + 2],
                ]
            } else {
                [28, 32, 40]
            };
            set_px(&mut rgb, x, y, r_col);

            let m_col = if mf {
                [
                    mod_norm.rgb[idx * 3],
                    mod_norm.rgb[idx * 3 + 1],
                    mod_norm.rgb[idx * 3 + 2],
                ]
            } else {
                [28, 32, 40]
            };
            set_px(&mut rgb, s * 2 + sep * 2 + x, y, m_col);

            let mut d_col = match (rf, mf) {
                (true, true) => {
                    let shade = (mod_norm.rgb[idx * 3] as u16
                        + mod_norm.rgb[idx * 3 + 1] as u16
                        + mod_norm.rgb[idx * 3 + 2] as u16)
                        / 3;
                    let g = (112 + (shade * 64) / 255).min(210) as u8;
                    let r = (36 + (shade * 30) / 255).min(110) as u8;
                    let b = (62 + (shade * 36) / 255).min(130) as u8;
                    [r, g, b]
                }
                (true, false) => [232, 62, 58],
                (false, true) => [54, 146, 242],
                (false, false) => {
                    if is_band_line {
                        [46, 52, 64]
                    } else {
                        [20, 24, 32]
                    }
                }
            };

            if rf && mf && ((ref_edges[idx] && mod_edges_dil[idx]) || (mod_edges[idx] && ref_edges_dil[idx])) {
                d_col = [240, 248, 255];
            } else if is_band_line && (rf || mf) {
                d_col = [
                    d_col[0].saturating_add(16),
                    d_col[1].saturating_add(16),
                    d_col[2].saturating_add(16),
                ];
            }
            set_px(&mut rgb, s + sep + x, y, d_col);
        }
    }

    let png_bytes = encode_png_rgb(out_w as u32, out_h as u32, &rgb);
    let f = File::create(path).map_err(|e| format!("create diff '{}': {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&png_bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

fn find_best_camera_view(
    prepared: &PreparedRenderMesh,
    ref_img: &RefImage,
    ref_mask: &[bool],
    align_bottom: bool,
) -> Result<String, String> {
    let coarse_canvas = 96usize;
    let coarse_pad = 6usize;
    let ref_coarse = normalize_rgb_mask(
        &[],
        4,
        ref_mask,
        ref_img.width,
        ref_img.height,
        coarse_canvas,
        coarse_pad,
        align_bottom,
    )?;

    let mut candidates: Vec<(f64, f64, f64)> = Vec::new();
    for &el in &[15.0f64, 30.0, 45.0] {
        for step in 0..12 {
            let az = -150.0 + (step as f64) * 30.0;
            let view = format!("cam:{az:.0},{el:.0}");
            let (mw, mh, mmask) = prepared.render_silhouette_mask(coarse_canvas, &view)?;
            if let Ok(mod_norm) =
                normalize_rgb_mask(&[], 3, &mmask, mw, mh, coarse_canvas, coarse_pad, align_bottom)
            {
                let (iou, _, _, _, _) = mask_iou(&ref_coarse.mask, &mod_norm.mask);
                candidates.push((iou, az, el));
            }
        }
    }
    for &(az, el) in &[(45.0, 29.0), (0.0, 0.0), (90.0, 0.0), (180.0, 0.0), (-90.0, 0.0)] {
        let view = format!("cam:{az:.0},{el:.0}");
        let (mw, mh, mmask) = prepared.render_silhouette_mask(coarse_canvas, &view)?;
        if let Ok(mod_norm) =
            normalize_rgb_mask(&[], 3, &mmask, mw, mh, coarse_canvas, coarse_pad, align_bottom)
        {
            let (iou, _, _, _, _) = mask_iou(&ref_coarse.mask, &mod_norm.mask);
            candidates.push((iou, az, el));
        }
    }

    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut best = candidates
        .first()
        .copied()
        .unwrap_or((0.0, 45.0, 29.0));

    let fine_canvas = 128usize;
    let fine_pad = 8usize;
    let ref_fine = normalize_rgb_mask(
        &[],
        4,
        ref_mask,
        ref_img.width,
        ref_img.height,
        fine_canvas,
        fine_pad,
        align_bottom,
    )?;

    let seeds: Vec<(f64, f64)> = candidates
        .iter()
        .take(2)
        .map(|&(_, az, el)| (az, el))
        .collect();
    best.0 = -1.0;

    for (seed_az, seed_el) in seeds {
        for daz in [-10.0, -5.0, 0.0, 5.0, 10.0] {
            for del in [-6.0, -3.0, 0.0, 3.0, 6.0] {
                let az = seed_az + daz;
                let el = (seed_el + del).clamp(-85.0, 85.0);
                let view = format!("cam:{az:.0},{el:.0}");
                let (mw, mh, mmask) = prepared.render_silhouette_mask(fine_canvas, &view)?;
                if let Ok(mod_norm) = normalize_rgb_mask(
                    &[],
                    3,
                    &mmask,
                    mw,
                    mh,
                    fine_canvas,
                    fine_pad,
                    align_bottom,
                ) {
                    let (iou, _, _, _, _) = mask_iou(&ref_fine.mask, &mod_norm.mask);
                    if iou > best.0 {
                        best = (iou, az, el);
                    }
                }
            }
        }
    }

    let mut az_norm = best.1 % 360.0;
    if az_norm > 180.0 {
        az_norm -= 360.0;
    } else if az_norm <= -180.0 {
        az_norm += 360.0;
    }
    Ok(format!("cam:{:.0},{:.0}", az_norm, best.2))
}

pub fn score_mesh_against_ref(
    mesh: &PolyMesh,
    ref_path: &Path,
    opts: &ScoreOptions,
) -> Result<ScoreReport, String> {
    let t0 = Instant::now();
    let ref_img = load_reference_image(ref_path)?;
    let ref_mask = extract_ref_mask(&ref_img, opts.bg_tolerance)?;
    let ref_norm = normalize_rgb_mask(
        &ref_img.rgba,
        4,
        &ref_mask,
        ref_img.width,
        ref_img.height,
        SCORE_CANVAS,
        SCORE_PAD,
        opts.align_bottom,
    )?;

    let prepared = PreparedRenderMesh::new(mesh)?;
    let do_sweep = opts.sweep || opts.view.trim().eq_ignore_ascii_case("auto");
    let chosen_view = if do_sweep {
        find_best_camera_view(&prepared, &ref_img, &ref_mask, opts.align_bottom)?
    } else {
        opts.view.clone()
    };

    let rendered = prepared.render_view(SCORE_CANVAS, &chosen_view)?;
    let mod_mask: Vec<bool> = rendered.zbuf.iter().map(|&z| z < 1.5).collect();
    let mod_norm = normalize_rgb_mask(
        &rendered.rgb,
        3,
        &mod_mask,
        rendered.width,
        rendered.height,
        SCORE_CANVAS,
        SCORE_PAD,
        opts.align_bottom,
    )?;

    let (sil_iou, inter, _union, cnt_ref, cnt_mod) = mask_iou(&ref_norm.mask, &mod_norm.mask);
    let sil_prec = if cnt_mod > 0 {
        inter as f64 / cnt_mod as f64
    } else {
        0.0
    };
    let sil_rec = if cnt_ref > 0 {
        inter as f64 / cnt_ref as f64
    } else {
        0.0
    };

    let ref_edges = compute_edge_map(&ref_norm.rgb, &ref_norm.mask, SCORE_CANVAS);
    let mod_edges = compute_edge_map(&mod_norm.rgb, &mod_norm.mask, SCORE_CANVAS);
    let ref_edges_dil = dilate_binary(&ref_edges, SCORE_CANVAS, 2);
    let mod_edges_dil = dilate_binary(&mod_edges, SCORE_CANVAS, 2);
    let mut mod_e_hit = 0usize;
    let mut mod_e_tot = 0usize;
    let mut ref_e_hit = 0usize;
    let mut ref_e_tot = 0usize;
    for i in 0..(SCORE_CANVAS * SCORE_CANVAS) {
        if mod_edges[i] {
            mod_e_tot += 1;
            if ref_edges_dil[i] {
                mod_e_hit += 1;
            }
        }
        if ref_edges[i] {
            ref_e_tot += 1;
            if mod_edges_dil[i] {
                ref_e_hit += 1;
            }
        }
    }
    let edge_prec = if mod_e_tot > 0 {
        mod_e_hit as f64 / mod_e_tot as f64
    } else {
        0.0
    };
    let edge_rec = if ref_e_tot > 0 {
        ref_e_hit as f64 / ref_e_tot as f64
    } else {
        0.0
    };
    let edge_f1 = if edge_prec + edge_rec > 0.0 {
        2.0 * edge_prec * edge_rec / (edge_prec + edge_rec)
    } else {
        0.0
    };

    let palette_sim =
        palette_cosine_similarity(&ref_norm.rgb, &ref_norm.mask, &mod_norm.rgb, &mod_norm.mask);
    let composite = 100.0 * (0.55 * sil_iou + 0.30 * edge_f1 + 0.15 * palette_sim);
    let ar_delta_pct =
        100.0 * (mod_norm.aspect_ratio - ref_norm.aspect_ratio) / ref_norm.aspect_ratio.max(1e-6);

    let (height_bands, grid_3x3, union_bbox) =
        compute_bands_and_grid(&ref_norm.mask, &mod_norm.mask, SCORE_CANVAS);
    let hints = build_hints(
        sil_iou,
        edge_f1,
        palette_sim,
        ref_norm.aspect_ratio,
        mod_norm.aspect_ratio,
        ar_delta_pct,
        &height_bands,
        &grid_3x3,
    );

    let diff_path = if let Some(ref p) = opts.diff_out {
        write_diff_png(p, &ref_norm, &mod_norm, &ref_edges, &mod_edges, union_bbox)?;
        Some(p.display().to_string())
    } else {
        None
    };

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut lines = Vec::new();
    lines.push(format!(
        "SCORE {composite:.1}/100 [{elapsed_ms:.1}ms] view={chosen_view}{} sil_iou={:.1}% (P={:.1}% R={:.1}%) edge_f1={:.1}% palette={:.2} ar={:.2} vs {:.2} ({ar_delta_pct:+.1}%)",
        if do_sweep { " (swept)" } else { "" },
        sil_iou * 100.0,
        sil_prec * 100.0,
        sil_rec * 100.0,
        edge_f1 * 100.0,
        palette_sim,
        mod_norm.aspect_ratio,
        ref_norm.aspect_ratio,
    ));
    let band_str: Vec<String> = height_bands
        .iter()
        .map(|b| {
            format!(
                "{}={:+.0}%w(iou={:.0}%)",
                b.name.split_whitespace().next().unwrap_or(&b.name),
                b.width_delta_pct,
                b.iou * 100.0
            )
        })
        .collect();
    lines.push(format!("bands: {}", band_str.join(" | ")));
    let hot_cells: Vec<String> = grid_3x3
        .iter()
        .filter(|c| c.missing_pct >= 8.0 || c.excess_pct >= 8.0)
        .map(|c| format!("{}(-{:.0}%/+{:.0}%)", c.cell, c.missing_pct, c.excess_pct))
        .collect();
    if !hot_cells.is_empty() {
        lines.push(format!("hotspots(-miss/+excess): {}", hot_cells.join(", ")));
    }
    for h in &hints {
        lines.push(format!("hint: {h}"));
    }
    if let Some(ref dp) = diff_path {
        lines.push(format!("diff_png: {dp}"));
    }

    Ok(ScoreReport {
        view: chosen_view,
        swept: do_sweep,
        elapsed_ms: (elapsed_ms * 100.0).round() / 100.0,
        composite_score: (composite * 10.0).round() / 10.0,
        silhouette_iou: (sil_iou * 10000.0).round() / 10000.0,
        silhouette_precision: (sil_prec * 10000.0).round() / 10000.0,
        silhouette_recall: (sil_rec * 10000.0).round() / 10000.0,
        edge_f1: (edge_f1 * 10000.0).round() / 10000.0,
        palette_similarity: (palette_sim * 10000.0).round() / 10000.0,
        aspect_ratio_ref: (ref_norm.aspect_ratio * 1000.0).round() / 1000.0,
        aspect_ratio_model: (mod_norm.aspect_ratio * 1000.0).round() / 1000.0,
        aspect_ratio_delta_pct: (ar_delta_pct * 10.0).round() / 10.0,
        height_bands,
        grid_3x3,
        hints,
        diff_path,
        text: lines.join("\n"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Material;
    use crate::primitives;
    use crate::render::render_view_png;

    #[test]
    fn self_score_matches_near_perfect() {
        let mut mesh = primitives::make_box(2.0, 1.4, 3.0, 1);
        mesh.materials.push(Material {
            name: "steel".into(),
            color: [0.22, 0.30, 0.42, 1.0],
            ..Default::default()
        });
        let tmp = std::env::temp_dir().join("forma_test_self_score_ref.png");
        let diff = std::env::temp_dir().join("forma_test_self_score_diff.png");
        render_view_png(&mesh, &tmp, 256, "iso").unwrap();

        let opts = ScoreOptions {
            view: "iso".into(),
            sweep: false,
            diff_out: Some(diff.clone()),
            ..Default::default()
        };
        let rep = score_mesh_against_ref(&mesh, &tmp, &opts).unwrap();
        assert!(rep.silhouette_iou > 0.96, "iou={}", rep.silhouette_iou);
        assert!(rep.edge_f1 > 0.90, "edge_f1={}", rep.edge_f1);
        assert!(rep.composite_score > 94.0, "score={}", rep.composite_score);
        let diff_bytes = std::fs::read(&diff).unwrap();
        assert!(diff_bytes.starts_with(&[0x89, b'P', b'N', b'G']));
        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(&diff);
    }

    #[test]
    fn mismatch_and_sweep_recover_view_and_detect_proportion_error() {
        let mut ref_mesh = primitives::make_box(4.0, 1.0, 1.2, 1);
        ref_mesh.materials.push(Material {
            name: "oxide".into(),
            color: [0.75, 0.28, 0.18, 1.0],
            ..Default::default()
        });
        let tmp = std::env::temp_dir().join("forma_test_sweep_ref.png");
        render_view_png(&ref_mesh, &tmp, 256, "cam:25,30").unwrap();

        let sweep_rep = score_mesh_against_ref(
            &ref_mesh,
            &tmp,
            &ScoreOptions {
                view: "auto".into(),
                sweep: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            sweep_rep.silhouette_iou > 0.92,
            "sweep failed to recover angle: view={} iou={}",
            sweep_rep.view,
            sweep_rep.silhouette_iou
        );

        let mut tall_mesh = primitives::make_box(1.0, 1.0, 4.0, 2);
        tall_mesh.materials.push(Material {
            name: "slate".into(),
            color: [0.20, 0.24, 0.30, 1.0],
            ..Default::default()
        });
        let bad_rep = score_mesh_against_ref(
            &tall_mesh,
            &tmp,
            &ScoreOptions {
                view: "cam:25,30".into(),
                sweep: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(bad_rep.silhouette_iou < 0.55, "iou={}", bad_rep.silhouette_iou);
        assert!(bad_rep.aspect_ratio_delta_pct < -30.0, "ar_delta={}", bad_rep.aspect_ratio_delta_pct);
        assert!(bad_rep.hints.iter().any(|h| h.contains("too narrow")));
        let _ = std::fs::remove_file(&tmp);
    }
}
