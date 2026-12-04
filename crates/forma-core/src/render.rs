//! Ultra-fast (<5 ms), zero-dependency pure-Rust headless software 3D preview renderer.
//!
//! Renders a 2x2 multi-view studio contact sheet (Front / Right / Top / Isometric 3/4) or
//! single named views with Z-buffered Studio PBR shading (linear-space GGX microfacet specular,
//! analytic studio IBL reflections, Schlick Fresnel, ACES filmic tone mapping, and crease-aware
//! smooth shading), sharp feature-edge overlays, branchless SSAO-lite, and a zero-dependency
//! pure-Rust PNG encoder (for VLM visual inspection without needing a GPU, X11/Wayland, or Blender).

use crate::math::Vec3;
use crate::mesh::{Material, PolyMesh};
use std::cell::RefCell;
use std::f32::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::OnceLock;

thread_local! {
    static RENDER_POOL: RefCell<Framebuffer> = RefCell::new(Framebuffer {
        w: 0,
        h: 0,
        rgb: Vec::new(),
        zbuf: Vec::new(),
    });
}

struct Framebuffer {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
    zbuf: Vec<f32>,
}

impl Framebuffer {
    fn reset(&mut self, w: usize, h: usize) {
        self.w = w;
        self.h = h;
        let rgb_len = w * h * 3;
        if self.rgb.len() != rgb_len {
            self.rgb.resize(rgb_len, 0);
        }
        let inv_h = 1.0f32 / (h.max(1) as f32);
        // Subtle studio vertical gradient — fill 8 pixels (24 bytes) at a time for SIMD stores
        for (y, row) in self.rgb.chunks_exact_mut(w * 3).enumerate() {
            let t = y as f32 * inv_h;
            let r = (246.0 - 12.0 * t) as u8;
            let g = (248.0 - 11.0 * t) as u8;
            let b = (252.0 - 8.0 * t) as u8;
            let pat = [
                r, g, b, r, g, b, r, g, b, r, g, b,
                r, g, b, r, g, b, r, g, b, r, g, b,
            ];
            let mut chunks = row.chunks_exact_mut(24);
            for dst in &mut chunks {
                dst.copy_from_slice(&pat);
            }
            for dst in chunks.into_remainder().chunks_exact_mut(3) {
                dst[0] = r;
                dst[1] = g;
                dst[2] = b;
            }
        }
        let z_len = w * h;
        if self.zbuf.len() != z_len {
            self.zbuf.resize(z_len, 2.0);
        }
        // Valid projected depth is strictly in [0.0, 1.0]; 2.0 is finite sentinel for fast branchless SSAO.
        self.zbuf.fill(2.0);
    }

    #[inline]
    fn set_px(&mut self, x: i32, y: i32, r: u8, g: u8, b: u8) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return;
        }
        let idx = (y as usize * self.w + x as usize) * 3;
        self.rgb[idx] = r;
        self.rgb[idx + 1] = g;
        self.rgb[idx + 2] = b;
    }

    fn raster_tri(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        color: [u8; 3],
        vp: (i32, i32, i32, i32), // (x0, y0, x1, y1)
    ) {
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        let abs_area = area.abs();
        if abs_area < 1e-4 {
            return;
        }

        let min_x = p0[0].min(p1[0]).min(p2[0]).floor() as i32;
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil() as i32;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor() as i32;
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil() as i32;

        let x0 = min_x.max(vp.0);
        let x1 = max_x.min(vp.2 - 1);
        let y0 = min_y.max(vp.1);
        let y1 = max_y.min(vp.3 - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }

        let sign = area.signum();
        let inv_area_s = 1.0 / abs_area;

        // Precompute exact partial derivatives of w0, w1, w2 wrt px and py (Pineda half-space rasterizer)
        // w0(px,py) = ((p1.x - px)*(p2.y - py) - (p2.x - px)*(p1.y - py)) * sign
        //   dw0/dpx = (p1.y - p2.y) * sign,  dw0/dpy = (p2.x - p1.x) * sign
        let e0_dx = (p1[1] - p2[1]) * sign;
        let e0_dy = (p2[0] - p1[0]) * sign;
        let e1_dx = (p2[1] - p0[1]) * sign;
        let e1_dy = (p0[0] - p2[0]) * sign;
        let e2_dx = (p0[1] - p1[1]) * sign;
        let e2_dy = (p1[0] - p0[0]) * sign;

        let z0_s = p0[2];
        let dz_dw1 = (p1[2] - p0[2]) * inv_area_s;
        let dz_dw2 = (p2[2] - p0[2]) * inv_area_s;
        let dz_dx = e1_dx * dz_dw1 + e2_dx * dz_dw2;
        let dz_dy = e1_dy * dz_dw1 + e2_dy * dz_dw2;

        let px0 = x0 as f32 + 0.5;
        let py0 = y0 as f32 + 0.5;
        let mut w0_row = ((p1[0] - px0) * (p2[1] - py0) - (p2[0] - px0) * (p1[1] - py0)) * sign;
        let mut w1_row = ((p2[0] - px0) * (p0[1] - py0) - (p0[0] - px0) * (p2[1] - py0)) * sign;
        let mut w2_row = ((p0[0] - px0) * (p1[1] - py0) - (p1[0] - px0) * (p0[1] - py0)) * sign;
        let mut z_row = z0_s + w1_row * dz_dw1 + w2_row * dz_dw2;

        let c0 = color[0];
        let c1 = color[1];
        let c2 = color[2];
        let x0u = x0 as usize;
        let x1u = x1 as usize;
        for y in y0..=y1 {
            let row = y as usize * self.w;
            let z_slice = &mut self.zbuf[row + x0u..=row + x1u];
            let rgb_slice = &mut self.rgb[(row + x0u) * 3..(row + x1u + 1) * 3];
            let mut w0 = w0_row;
            let mut w1 = w1_row;
            let mut w2 = w2_row;
            let mut z = z_row;
            let mut entered = false;
            for (dx, zslot) in z_slice.iter_mut().enumerate() {
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    entered = true;
                    if z < *zslot {
                        *zslot = z;
                        let ci = dx * 3;
                        rgb_slice[ci] = c0;
                        rgb_slice[ci + 1] = c1;
                        rgb_slice[ci + 2] = c2;
                    }
                } else if entered {
                    // Triangle is convex: once we exit on this scanline we cannot re-enter!
                    break;
                }
                w0 += e0_dx;
                w1 += e1_dx;
                w2 += e2_dx;
                z += dz_dx;
            }
            w0_row += e0_dy;
            w1_row += e1_dy;
            w2_row += e2_dy;
            z_row += dz_dy;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn raster_tri_smooth(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        n0: [f32; 3],
        n1: [f32; 3],
        n2: [f32; 3],
        mat: &PreviewMaterial,
        lights: &StudioLights,
        vp: (i32, i32, i32, i32), // (x0, y0, x1, y1)
    ) {
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        let abs_area = area.abs();
        if abs_area < 1e-4 {
            return;
        }

        let min_x = p0[0].min(p1[0]).min(p2[0]).floor() as i32;
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil() as i32;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor() as i32;
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil() as i32;

        let x0 = min_x.max(vp.0);
        let x1 = max_x.min(vp.2 - 1);
        let y0 = min_y.max(vp.1);
        let y1 = max_y.min(vp.3 - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }

        let sign = area.signum();
        let inv_area_s = 1.0 / abs_area;

        let e0_dx = (p1[1] - p2[1]) * sign;
        let e0_dy = (p2[0] - p1[0]) * sign;
        let e1_dx = (p2[1] - p0[1]) * sign;
        let e1_dy = (p0[0] - p2[0]) * sign;
        let e2_dx = (p0[1] - p1[1]) * sign;
        let e2_dy = (p1[0] - p0[0]) * sign;

        let dz_dw1 = (p1[2] - p0[2]) * inv_area_s;
        let dz_dw2 = (p2[2] - p0[2]) * inv_area_s;
        let dz_dx = e1_dx * dz_dw1 + e2_dx * dz_dw2;
        let dz_dy = e1_dy * dz_dw1 + e2_dy * dz_dw2;

        let dnx_dw1 = (n1[0] - n0[0]) * inv_area_s;
        let dnx_dw2 = (n2[0] - n0[0]) * inv_area_s;
        let dnx_dx = e1_dx * dnx_dw1 + e2_dx * dnx_dw2;
        let dnx_dy = e1_dy * dnx_dw1 + e2_dy * dnx_dw2;

        let dny_dw1 = (n1[1] - n0[1]) * inv_area_s;
        let dny_dw2 = (n2[1] - n0[1]) * inv_area_s;
        let dny_dx = e1_dx * dny_dw1 + e2_dx * dny_dw2;
        let dny_dy = e1_dy * dny_dw1 + e2_dy * dny_dw2;

        let dnz_dw1 = (n1[2] - n0[2]) * inv_area_s;
        let dnz_dw2 = (n2[2] - n0[2]) * inv_area_s;
        let dnz_dx = e1_dx * dnz_dw1 + e2_dx * dnz_dw2;
        let dnz_dy = e1_dy * dnz_dw1 + e2_dy * dnz_dw2;

        let px0 = x0 as f32 + 0.5;
        let py0 = y0 as f32 + 0.5;
        let mut w0_row = ((p1[0] - px0) * (p2[1] - py0) - (p2[0] - px0) * (p1[1] - py0)) * sign;
        let mut w1_row = ((p2[0] - px0) * (p0[1] - py0) - (p0[0] - px0) * (p2[1] - py0)) * sign;
        let mut w2_row = ((p0[0] - px0) * (p1[1] - py0) - (p1[0] - px0) * (p0[1] - py0)) * sign;

        let mut z_row = p0[2] + w1_row * dz_dw1 + w2_row * dz_dw2;
        let mut nx_row = n0[0] + w1_row * dnx_dw1 + w2_row * dnx_dw2;
        let mut ny_row = n0[1] + w1_row * dny_dw1 + w2_row * dny_dw2;
        let mut nz_row = n0[2] + w1_row * dnz_dw1 + w2_row * dnz_dw2;

        let lut = tonemap_lut();
        let x0u = x0 as usize;
        let x1u = x1 as usize;
        for y in y0..=y1 {
            let row = y as usize * self.w;
            let z_slice = &mut self.zbuf[row + x0u..=row + x1u];
            let rgb_slice = &mut self.rgb[(row + x0u) * 3..(row + x1u + 1) * 3];
            let mut w0 = w0_row;
            let mut w1 = w1_row;
            let mut w2 = w2_row;
            let mut z = z_row;
            let mut nx = nx_row;
            let mut ny = ny_row;
            let mut nz = nz_row;
            let mut entered = false;
            for (dx, zslot) in z_slice.iter_mut().enumerate() {
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    entered = true;
                    if z < *zslot {
                        *zslot = z;
                        let len_sq = nx * nx + ny * ny + nz * nz;
                        let inv_len = if len_sq > 1e-10 { len_sq.sqrt().recip() } else { 1.0 };
                        let col = mat.shade([nx * inv_len, ny * inv_len, nz * inv_len], lights, lut);
                        let ci = dx * 3;
                        rgb_slice[ci] = col[0];
                        rgb_slice[ci + 1] = col[1];
                        rgb_slice[ci + 2] = col[2];
                    }
                } else if entered {
                    break;
                }
                w0 += e0_dx;
                w1 += e1_dx;
                w2 += e2_dx;
                z += dz_dx;
                nx += dnx_dx;
                ny += dny_dx;
                nz += dnz_dx;
            }
            w0_row += e0_dy;
            w1_row += e1_dy;
            w2_row += e2_dy;
            z_row += dz_dy;
            nx_row += dnx_dy;
            ny_row += dny_dy;
            nz_row += dnz_dy;
        }
    }

    fn draw_line_z(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        color: [u8; 3],
        vp: (i32, i32, i32, i32),
    ) {
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let steps = dx.abs().max(dy.abs()).ceil() as i32;
        let max_steps = (self.w.max(self.h) * 2).max(2048) as i32;
        if steps <= 0 || steps > max_steps {
            return;
        }
        let inv = 1.0 / (steps as f32);
        for s in 0..=steps {
            let t = s as f32 * inv;
            let x = (p0[0] + dx * t).round() as i32;
            let y = (p0[1] + dy * t).round() as i32;
            if x < vp.0 || x >= vp.2 || y < vp.1 || y >= vp.3 {
                continue;
            }
            let z = p0[2] + (p1[2] - p0[2]) * t - 0.0025;
            let pi = y as usize * self.w + x as usize;
            if z <= self.zbuf[pi] + 0.001 {
                let ci = pi * 3;
                // Crisp dark blend
                self.rgb[ci] = ((self.rgb[ci] as u16 * 3 + color[0] as u16 * 5) / 8) as u8;
                self.rgb[ci + 1] = ((self.rgb[ci + 1] as u16 * 3 + color[1] as u16 * 5) / 8) as u8;
                self.rgb[ci + 2] = ((self.rgb[ci + 2] as u16 * 3 + color[2] as u16 * 5) / 8) as u8;
            }
        }
    }

    fn draw_label(&mut self, mut x: i32, y: i32, text: &str) {
        for ch in text.bytes() {
            let glyph: [u8; 5] = match ch {
                b'A' => [0b010, 0b101, 0b111, 0b101, 0b101],
                b'B' => [0b110, 0b101, 0b110, 0b101, 0b110],
                b'C' => [0b011, 0b100, 0b100, 0b100, 0b011],
                b'E' => [0b111, 0b100, 0b110, 0b100, 0b111],
                b'F' => [0b111, 0b100, 0b110, 0b100, 0b100],
                b'G' => [0b011, 0b100, 0b101, 0b101, 0b011],
                b'H' => [0b101, 0b101, 0b111, 0b101, 0b101],
                b'I' => [0b111, 0b010, 0b010, 0b010, 0b111],
                b'K' => [0b101, 0b101, 0b110, 0b101, 0b101],
                b'L' => [0b100, 0b100, 0b100, 0b100, 0b111],
                b'N' => [0b101, 0b111, 0b111, 0b101, 0b101],
                b'O' => [0b111, 0b101, 0b101, 0b101, 0b111],
                b'P' => [0b110, 0b101, 0b110, 0b100, 0b100],
                b'R' => [0b110, 0b101, 0b110, 0b101, 0b101],
                b'S' => [0b011, 0b100, 0b010, 0b001, 0b110],
                b'T' => [0b111, 0b010, 0b010, 0b010, 0b010],
                _ => [0; 5],
            };
            for (row, &bits) in glyph.iter().enumerate() {
                for col in 0..3 {
                    if (bits >> (2 - col)) & 1 != 0 {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                self.set_px(x + col * 2 + dx, y + row as i32 * 2 + dy, 70, 82, 102);
                            }
                        }
                    }
                }
            }
            x += 8;
        }
    }
}

struct OrthoCam {
    right: Vec3,
    up: Vec3,
    fwd: Vec3, // pointing from camera toward scene
}

impl OrthoCam {
    fn from_dir(view_dir: Vec3, world_up: Vec3) -> Self {
        let fwd = view_dir.normalized();
        let right = fwd.cross(world_up).normalized();
        let up = right.cross(fwd).normalized();
        Self { right, up, fwd }
    }
}

fn project_view_bounds(verts: &[Vec3], cam: &OrthoCam) -> (f64, f64, f64, f64, f64, f64) {
    let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut d_min, mut d_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &p in verts {
        let u = p.dot(cam.right);
        let v = p.dot(cam.up);
        let d = p.dot(cam.fwd);
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
        d_min = d_min.min(d);
        d_max = d_max.max(d);
    }
    (u_min, u_max, v_min, v_max, d_min, d_max)
}

type ViewSpec<'a> = (&'a str, OrthoCam, (i32, i32, i32, i32));

#[inline(always)]
fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    c * (c * (c * 0.30530601 + 0.68217111) + 0.01252288)
}

fn tonemap_lut() -> &'static [u8; 1024] {
    static LUT: OnceLock<[u8; 1024]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0u8; 1024];
        for (i, slot) in table.iter_mut().enumerate() {
            let u = (i as f32) / 1023.0;
            let linear = if u >= 0.9995 { 2000.0 } else { u / (1.0 - u) };
            // Narkowicz ACES filmic tone curve calibrated for studio exposure, followed by exact sRGB encoding.
            let x = linear * 0.72;
            let mapped = ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0);
            let srgb = if mapped <= 0.0031308 {
                mapped * 12.92
            } else {
                1.055 * mapped.powf(1.0 / 2.4) - 0.055
            };
            *slot = (srgb.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
        table
    })
}

#[inline(always)]
fn tonemap_srgb_u8(linear: f32, lut: &[u8; 1024]) -> u8 {
    let x = linear.max(0.0);
    let idx = ((x / (x + 1.0)) * 1023.0) as usize;
    lut[idx.min(1023)]
}

#[inline(always)]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline(always)]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn vec3_to_f32(v: Vec3) -> [f32; 3] {
    [v.x as f32, v.y as f32, v.z as f32]
}

struct StudioLights {
    right: [f32; 3],
    up: [f32; 3],
    view: [f32; 3],
    key_dir: [f32; 3],
    key_half: [f32; 3],
    key_fresnel_pow5: f32,
    fill_dir: [f32; 3],
    fill_half: [f32; 3],
    fill_fresnel_pow5: f32,
}

impl StudioLights {
    fn from_cam(cam: &OrthoCam) -> Self {
        let view_v = -cam.fwd;
        let key_v = (cam.right * 0.48 + cam.up * 0.66 + view_v * 0.58).normalized();
        let fill_v = (-cam.right * 0.66 + cam.up * 0.28 + view_v * 0.68).normalized();
        let key_h = (key_v + view_v).normalized();
        let fill_h = (fill_v + view_v).normalized();
        let key_om = (1.0 - view_v.dot(key_h).clamp(0.0, 1.0)) as f32;
        let fill_om = (1.0 - view_v.dot(fill_h).clamp(0.0, 1.0)) as f32;
        let key_om2 = key_om * key_om;
        let fill_om2 = fill_om * fill_om;
        Self {
            right: vec3_to_f32(cam.right),
            up: vec3_to_f32(cam.up),
            view: vec3_to_f32(view_v),
            key_dir: vec3_to_f32(key_v),
            key_half: vec3_to_f32(key_h),
            key_fresnel_pow5: key_om2 * key_om2 * key_om,
            fill_dir: vec3_to_f32(fill_v),
            fill_half: vec3_to_f32(fill_h),
            fill_fresnel_pow5: fill_om2 * fill_om2 * fill_om,
        }
    }
}

struct PreviewMaterial {
    diffuse_over_pi: [f32; 3],
    diffuse_ibl: [f32; 3],
    f0: [f32; 3],
    f90_ibl: [f32; 3],
    multi_scatter: [f32; 3],
    roughness: f32,
    r2: f32,
    alpha: f32,
    a2: f32,
    a2_m1: f32,
    env_sky_e0: f32,
    env_sky_e1: f32,
    env_band_inv_w: f32,
    env_band_strength: f32,
    env_key_w: f32,
    env_key_scale: f32,
    env_left_w: f32,
    env_left_scale: f32,
}

impl PreviewMaterial {
    fn from_params(color_srgb: [f32; 3], metallic: f32, roughness: f32) -> Self {
        let metallic = metallic.clamp(0.0, 1.0);
        let roughness = roughness.clamp(0.05, 1.0);
        let base_lin = [
            srgb_to_linear(color_srgb[0]),
            srgb_to_linear(color_srgb[1]),
            srgb_to_linear(color_srgb[2]),
        ];
        let one_minus_m = 1.0 - metallic;
        let diffuse_ibl = [
            base_lin[0] * one_minus_m,
            base_lin[1] * one_minus_m,
            base_lin[2] * one_minus_m,
        ];
        let inv_pi = 1.0 / PI;
        let diffuse_over_pi = [
            diffuse_ibl[0] * inv_pi,
            diffuse_ibl[1] * inv_pi,
            diffuse_ibl[2] * inv_pi,
        ];
        let f0 = [
            0.04 + (base_lin[0] - 0.04) * metallic,
            0.04 + (base_lin[1] - 0.04) * metallic,
            0.04 + (base_lin[2] - 0.04) * metallic,
        ];
        let max_r = 1.0 - roughness;
        let f90_ibl = [f0[0].max(max_r), f0[1].max(max_r), f0[2].max(max_r)];
        // Cheap multi-scattering energy boost so rough metals stay rich rather than overly dark.
        let ms_k = 0.45 * roughness * metallic;
        let multi_scatter = [
            1.0 + f0[0] * ms_k,
            1.0 + f0[1] * ms_k,
            1.0 + f0[2] * ms_k,
        ];
        let r2 = roughness * roughness;
        let alpha = r2;
        let a2 = alpha * alpha;
        Self {
            diffuse_over_pi,
            diffuse_ibl,
            f0,
            f90_ibl,
            multi_scatter,
            roughness,
            r2,
            alpha,
            a2,
            a2_m1: a2 - 1.0,
            env_sky_e0: -0.22 - 0.55 * r2,
            env_sky_e1: 0.24 + 0.55 * r2,
            env_band_inv_w: 1.0 / (0.12 + 0.52 * r2),
            env_band_strength: 0.52 * (1.0 - 0.85 * roughness),
            env_key_w: 0.10 + 0.90 * r2,
            env_key_scale: 1.0 / (1.0 + 3.2 * r2),
            env_left_w: 0.09 + 0.85 * r2,
            env_left_scale: 1.0 / (1.0 + 3.0 * r2),
        }
    }

    fn from_material(material: &Material) -> Self {
        Self::from_params(
            [material.color[0], material.color[1], material.color[2]],
            material.metallic,
            material.roughness,
        )
    }

    fn fallback() -> Self {
        Self::from_params([0.66, 0.75, 0.86], 0.0, 0.65)
    }

    /// Evaluate analytic prefiltered studio HDRI radiance along reflection direction `r`.
    #[inline(always)]
    fn sample_studio_env(&self, rx: f32, ry: f32) -> [f32; 3] {
        // Studio dome sweep: warm neutral floor -> dark horizon band -> bright studio ceiling.
        let sky_t = smoothstep(self.env_sky_e0, self.env_sky_e1, ry);
        let mut er = 0.24 + (0.78 - 0.24) * sky_t;
        let mut eg = 0.23 + (0.83 - 0.23) * sky_t;
        let mut eb = 0.23 + (0.91 - 0.23) * sky_t;

        // Crisp dark horizon contrast band (signature studio metal reflection cue).
        let band_d = ((ry + 0.05).abs() * self.env_band_inv_w).min(1.0);
        let band = (1.0 - band_d) * (1.0 - band_d) * self.env_band_strength;
        let band_keep = 1.0 - band;
        er *= band_keep;
        eg *= band_keep;
        eb *= band_keep;

        // Overhead-right warm key softbox panel.
        let kdx = rx - 0.42;
        let kdy = ry - 0.56;
        let kd2 = kdx * kdx * 1.15 + kdy * kdy * 1.55;
        let kt = self.env_key_w / (self.env_key_w + kd2);
        let key_box = kt * kt * self.env_key_scale;
        er += 2.25 * key_box;
        eg += 2.16 * key_box;
        eb += 2.02 * key_box;

        // Left cool vertical strip softbox.
        let ldx = rx + 0.78;
        let ldy = ry - 0.12;
        let ld2 = ldx * ldx * 2.5 + ldy * ldy * 0.48;
        let lt = self.env_left_w / (self.env_left_w + ld2);
        let left_box = lt * lt * self.env_left_scale;
        er += 1.20 * left_box;
        eg += 1.34 * left_box;
        eb += 1.58 * left_box;

        // Soft warm lower-right bounce card so metallic undersides keep readable form.
        let bdx = rx - 0.55;
        let bdy = ry + 0.58;
        let bd2 = bdx * bdx + bdy * bdy;
        let bounce = 0.18 / (0.35 + self.r2 + bd2);
        er += 0.52 * bounce;
        eg += 0.48 * bounce;
        eb += 0.44 * bounce;

        [er, eg, eb]
    }

    /// Evaluate linear-space Studio PBR (GGX direct key/fill + analytic studio IBL) and tonemap to sRGB.
    #[inline(always)]
    fn shade(&self, n: [f32; 3], lights: &StudioLights, lut: &[u8; 1024]) -> [u8; 3] {
        let ndotv = dot3(n, lights.view).clamp(0.02, 1.0);
        let alpha = self.alpha;
        let one_minus_a = 1.0 - alpha;
        let v_term = ndotv * one_minus_a + alpha;

        // Direct key light (warm studio softbox).
        let ndotl_k = dot3(n, lights.key_dir).max(0.0);
        let (mut r_lin, mut g_lin, mut b_lin) = if ndotl_k > 0.0 {
            let ndoth = dot3(n, lights.key_half).max(0.0);
            let denom = ndoth * ndoth * self.a2_m1 + 1.0;
            let d_ggx = self.a2 / (PI * denom * denom).max(1e-6);
            // Hammon height-correlated GGX visibility approximation (no sqrt).
            let vis = 0.5 / (ndotl_k * v_term + ndotv * (ndotl_k * one_minus_a + alpha)).max(1e-5);
            let spec_k = d_ggx * vis;
            let fp = lights.key_fresnel_pow5;
            let fk0 = self.f0[0] + (1.0 - self.f0[0]) * fp;
            let fk1 = self.f0[1] + (1.0 - self.f0[1]) * fp;
            let fk2 = self.f0[2] + (1.0 - self.f0[2]) * fp;
            let irr_r = ndotl_k * 1.48;
            let irr_g = ndotl_k * 1.43;
            let irr_b = ndotl_k * 1.36;
            (
                irr_r * (self.diffuse_over_pi[0] * (1.0 - fk0) + spec_k * fk0 * self.multi_scatter[0]),
                irr_g * (self.diffuse_over_pi[1] * (1.0 - fk1) + spec_k * fk1 * self.multi_scatter[1]),
                irr_b * (self.diffuse_over_pi[2] * (1.0 - fk2) + spec_k * fk2 * self.multi_scatter[2]),
            )
        } else {
            (0.0, 0.0, 0.0)
        };

        // Direct fill light (cool left studio fill).
        let ndotl_f = dot3(n, lights.fill_dir).max(0.0);
        if ndotl_f > 0.0 {
            let ndoth = dot3(n, lights.fill_half).max(0.0);
            let denom = ndoth * ndoth * self.a2_m1 + 1.0;
            let d_ggx = self.a2 / (PI * denom * denom).max(1e-6);
            let vis = 0.5 / (ndotl_f * v_term + ndotv * (ndotl_f * one_minus_a + alpha)).max(1e-5);
            let spec_f = d_ggx * vis;
            let fp = lights.fill_fresnel_pow5;
            let ff0 = self.f0[0] + (1.0 - self.f0[0]) * fp;
            let ff1 = self.f0[1] + (1.0 - self.f0[1]) * fp;
            let ff2 = self.f0[2] + (1.0 - self.f0[2]) * fp;
            let irr_r = ndotl_f * 0.44;
            let irr_g = ndotl_f * 0.48;
            let irr_b = ndotl_f * 0.55;
            r_lin += irr_r * (self.diffuse_over_pi[0] * (1.0 - ff0) + spec_f * ff0 * self.multi_scatter[0]);
            g_lin += irr_g * (self.diffuse_over_pi[1] * (1.0 - ff1) + spec_f * ff1 * self.multi_scatter[1]);
            b_lin += irr_b * (self.diffuse_over_pi[2] * (1.0 - ff2) + spec_f * ff2 * self.multi_scatter[2]);
        }

        // Schlick-Roughness Fresnel for studio IBL (Lagarde approximation).
        let omv = 1.0 - ndotv;
        let omv2 = omv * omv;
        let fres_v = omv2 * omv2 * omv;
        let fi0 = self.f0[0] + (self.f90_ibl[0] - self.f0[0]) * fres_v;
        let fi1 = self.f0[1] + (self.f90_ibl[1] - self.f0[1]) * fres_v;
        let fi2 = self.f0[2] + (self.f90_ibl[2] - self.f0[2]) * fres_v;

        // Diffuse studio hemisphere irradiance.
        let up_t = 0.5 + 0.5 * dot3(n, lights.up);
        let amb_r = 0.34 + (0.86 - 0.34) * up_t;
        let amb_g = 0.34 + (0.90 - 0.34) * up_t;
        let amb_b = 0.36 + (0.97 - 0.36) * up_t;
        r_lin += self.diffuse_ibl[0] * (1.0 - fi0) * amb_r * 0.72;
        g_lin += self.diffuse_ibl[1] * (1.0 - fi1) * amb_g * 0.72;
        b_lin += self.diffuse_ibl[2] * (1.0 - fi2) * amb_b * 0.72;

        // Specular studio IBL along reflected view vector R = 2*(N.V)*N - V.
        let two_ndotv = 2.0 * ndotv;
        let ref_v = [
            two_ndotv * n[0] - lights.view[0],
            two_ndotv * n[1] - lights.view[1],
            two_ndotv * n[2] - lights.view[2],
        ];
        let rx = dot3(ref_v, lights.right);
        let ry = dot3(ref_v, lights.up);
        let env = self.sample_studio_env(rx, ry);
        // Subtle roughness attenuation for dielectric specular environment reflection.
        let ibl_scale = 1.0 - 0.25 * self.roughness * (1.0 - self.f0[0].max(self.f0[1]).max(self.f0[2]));
        r_lin += env[0] * fi0 * self.multi_scatter[0] * ibl_scale;
        g_lin += env[1] * fi1 * self.multi_scatter[1] * ibl_scale;
        b_lin += env[2] * fi2 * self.multi_scatter[2] * ibl_scale;

        [
            tonemap_srgb_u8(r_lin, lut),
            tonemap_srgb_u8(g_lin, lut),
            tonemap_srgb_u8(b_lin, lut),
        ]
    }
}

struct RenderTri {
    verts: [usize; 3],
    face_normal: [f32; 3],
    corner_normals: [[f32; 3]; 3],
    mat_idx: u16,
    is_smooth: bool,
}

fn render_views_to_png(
    mesh: &PolyMesh,
    size: usize,
    views: &[ViewSpec<'_>],
    draw_crosshairs: bool,
) -> Result<Vec<u8>, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot render empty mesh".into());
    }
    let size = size.clamp(128, 2048);
    let half = size / 2;

    let materials: Vec<PreviewMaterial> = mesh
        .materials
        .iter()
        .map(PreviewMaterial::from_material)
        .collect();
    let fallback_mat = PreviewMaterial::fallback();

    // Pass 1: face normals, face areas (for weighted normals), edge runs, and CSR vertex->face adjacency.
    let nv = mesh.verts.len();
    let nf = mesh.faces.len();
    let mut face_normals: Vec<Vec3> = Vec::with_capacity(nf);
    let mut face_weights: Vec<f64> = Vec::with_capacity(nf);
    let mut edge_runs: Vec<(u64, u32)> = Vec::with_capacity(nf * 4);
    let mut v_counts: Vec<u32> = vec![0; nv];
    let mut total_corners = 0usize;

    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = mesh.face_normal(fi);
        face_normals.push(n);
        let area = mesh.face_area(fi).max(1e-12);
        // Quadratic face-area weighting keeps large planar CAD faces flat next to narrow bevel strips
        // (matching Blender's Weighted Normal modifier) while leaving uniform curved meshes smooth.
        face_weights.push(area * area);
        let nv_f = f.verts.len();
        let valid_n = n.len_sq() > 1e-18;
        for i in 0..nv_f {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % nv_f];
            if u != v {
                let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
                edge_runs.push(((lo << 32) | hi, fi as u32));
            }
            if valid_n && u < nv {
                v_counts[u] += 1;
                total_corners += 1;
            }
        }
    }

    // Build flat CSR vertex->incident-face list (zero per-vertex heap allocations).
    let smooth_deg = mesh.smooth_angle_deg.unwrap_or(32.0).clamp(0.0, 180.0);
    let do_smooth = smooth_deg > 1e-3;
    let cos_smooth = smooth_deg.to_radians().cos();

    let mut v_offsets: Vec<u32> = Vec::new();
    let mut v_faces: Vec<u32> = Vec::new();
    if do_smooth {
        v_offsets.resize(nv + 1, 0);
        let mut acc = 0u32;
        for i in 0..nv {
            v_offsets[i] = acc;
            acc += v_counts[i];
        }
        v_offsets[nv] = acc;
        v_faces.resize(total_corners, 0);
        let mut cursor = v_offsets[..nv].to_vec();
        for (fi, f) in mesh.faces.iter().enumerate() {
            if face_normals[fi].len_sq() <= 1e-18 {
                continue;
            }
            for &vi in &f.verts {
                if vi < nv {
                    let pos = cursor[vi] as usize;
                    v_faces[pos] = fi as u32;
                    cursor[vi] += 1;
                }
            }
        }
    }

    // Pre-extract indexed triangles with crease-preserving smooth corner normals & material index.
    let mut tris: Vec<RenderTri> = Vec::with_capacity(nf * 2);
    let mut face_corner_n: Vec<[f32; 3]> = Vec::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        let fn0 = face_normals[fi];
        if fn0.len_sq() <= 1e-18 {
            continue;
        }
        let fn0_f32 = vec3_to_f32(fn0);
        let mat_idx = if (f.mat_id as usize) < materials.len() {
            f.mat_id
        } else {
            u16::MAX
        };

        face_corner_n.clear();
        let mut face_is_smooth = false;
        if do_smooth {
            let w0 = face_weights[fi];
            for &vi in &f.verts {
                let mut sum = fn0 * w0;
                if vi < nv {
                    let start = v_offsets[vi] as usize;
                    let end = v_offsets[vi + 1] as usize;
                    for &nfi_u32 in &v_faces[start..end] {
                        let nfi = nfi_u32 as usize;
                        if nfi == fi {
                            continue;
                        }
                        let fn1 = face_normals[nfi];
                        if fn0.dot(fn1) >= cos_smooth - 1e-6 {
                            sum += fn1 * face_weights[nfi];
                        }
                    }
                }
                let cn = if sum.len_sq() > 1e-18 {
                    vec3_to_f32(sum.normalized())
                } else {
                    fn0_f32
                };
                if dot3(cn, fn0_f32) < 0.9995 {
                    face_is_smooth = true;
                }
                face_corner_n.push(cn);
            }
        }

        for tri in mesh.triangulate_face(fi) {
            let corner_normals = if face_is_smooth {
                let lookup = |vi: usize| -> [f32; 3] {
                    f.verts
                        .iter()
                        .position(|&v| v == vi)
                        .map_or(fn0_f32, |ci| face_corner_n[ci])
                };
                [lookup(tri[0]), lookup(tri[1]), lookup(tri[2])]
            } else {
                [fn0_f32; 3]
            };
            tris.push(RenderTri {
                verts: tri,
                face_normal: fn0_f32,
                corner_normals,
                mat_idx,
                is_smooth: face_is_smooth,
            });
        }
    }

    // Collect crisp feature edges (dihedral > 26 deg or boundary) with zero per-edge heap allocations
    edge_runs.sort_unstable_by_key(|&(k, _)| k);
    let cos_thresh = 26.0f64.to_radians().cos();
    let mut feature_edges: Vec<(usize, usize)> = Vec::new();
    let mut ei = 0usize;
    while ei < edge_runs.len() {
        let key = edge_runs[ei].0;
        let mut ej = ei + 1;
        while ej < edge_runs.len() && edge_runs[ej].0 == key {
            ej += 1;
        }
        let is_sharp = if ej - ei != 2 {
            true
        } else {
            let n0 = face_normals[edge_runs[ei].1 as usize];
            let n1 = face_normals[edge_runs[ei + 1].1 as usize];
            n0.len_sq() > 1e-18 && n1.len_sq() > 1e-18 && n0.dot(n1) < cos_thresh
        };
        if is_sharp {
            feature_edges.push(((key >> 32) as usize, (key & 0xFFFF_FFFF) as usize));
        }
        ei = ej;
    }

    // Reusable per-view projected vertex buffer (each vertex projected ONCE per view)
    let mut proj_verts: Vec<[f32; 3]> = vec![[0.0; 3]; nv];

    RENDER_POOL.with(|pool| {
        let mut fb = pool.borrow_mut();
        fb.reset(size, size);

        for (label, cam, vp) in views {
            let vpw = (vp.2 - vp.0) as f64;
            let vph = (vp.3 - vp.1) as f64;
            let (u_min, u_max, v_min, v_max, d_min, d_max) = project_view_bounds(&mesh.verts, cam);
            let u_mid = 0.5 * (u_min + u_max);
            let v_mid = 0.5 * (v_min + v_max);
            let u_span = (u_max - u_min).max(1e-4);
            let v_span = (v_max - v_min).max(1e-4);
            let d_span = (d_max - d_min).max(1e-4);
            let inv_d_span = 1.0 / d_span;
            let label_pad = 22.0f64.min(vph * 0.12);
            let scale = (0.86 * vpw / u_span).min(0.86 * (vph - label_pad) / v_span);
            let cx = vp.0 as f64 + 0.5 * vpw;
            let cy = vp.1 as f64 + 0.5 * label_pad + 0.5 * vph;

            for (dst, &p) in proj_verts.iter_mut().zip(&mesh.verts) {
                let sx = cx + (p.dot(cam.right) - u_mid) * scale;
                let sy = cy - (p.dot(cam.up) - v_mid) * scale;
                let sz = (p.dot(cam.fwd) - d_min) * inv_d_span;
                *dst = [sx as f32, sy as f32, sz as f32];
            }

            let lights = StudioLights::from_cam(cam);
            let fwd_f32 = vec3_to_f32(cam.fwd);
            let lut = tonemap_lut();

            // Tight screen bounds derived directly from projected extents (zero per-triangle overhead!)
            let half_u = 0.5 * (u_max - u_min) * scale;
            let half_v = 0.5 * (v_max - v_min) * scale;
            let ssao_vp = (
                ((cx - half_u).floor() as i32 - 2).max(vp.0),
                ((cy - half_v).floor() as i32 - 2).max(vp.1),
                ((cx + half_u).ceil() as i32 + 2).min(vp.2),
                ((cy + half_v).ceil() as i32 + 2).min(vp.3),
            );

            for tri in &tris {
                // Backface cull on outward-wound solids (cam.fwd points into scene, so front normals have dot < 0)
                if dot3(tri.face_normal, fwd_f32) > 0.05 {
                    continue;
                }
                let mat = if tri.mat_idx != u16::MAX {
                    &materials[tri.mat_idx as usize]
                } else {
                    &fallback_mat
                };
                let p0 = proj_verts[tri.verts[0]];
                let p1 = proj_verts[tri.verts[1]];
                let p2 = proj_verts[tri.verts[2]];
                if tri.is_smooth {
                    fb.raster_tri_smooth(
                        p0,
                        p1,
                        p2,
                        tri.corner_normals[0],
                        tri.corner_normals[1],
                        tri.corner_normals[2],
                        mat,
                        &lights,
                        *vp,
                    );
                } else {
                    let col = mat.shade(tri.face_normal, &lights, lut);
                    fb.raster_tri(p0, p1, p2, col, *vp);
                }
            }

            // Crisp dark feature edges
            for &(a, b) in &feature_edges {
                fb.draw_line_z(proj_verts[a], proj_verts[b], [32, 42, 58], *vp);
            }

            // Fast branchless 3x3 depth-discontinuity silhouette & screen-space cavity AO pass
            apply_ssao_and_silhouettes(&mut fb, ssao_vp);

            fb.draw_label(vp.0 + 8, vp.1 + 8, label);
        }

        if draw_crosshairs {
            for x in 0..size as i32 {
                fb.set_px(x, half as i32, 196, 204, 218);
            }
            for y in 0..size as i32 {
                fb.set_px(half as i32, y, 196, 204, 218);
            }
        }

        Ok(encode_png_rgb(size as u32, size as u32, &fb.rgb))
    })
}

/// Render a 2x2 multi-view orthographic + isometric contact sheet of `mesh` into a PNG file.
/// `size` is the total square width & height in pixels (e.g. `512` -> four 256x256 views).
pub fn render_quad_png(mesh: &PolyMesh, path: &Path, size: usize) -> Result<(), String> {
    let bytes = render_quad_png_bytes(mesh, size)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Render a 2x2 studio contact sheet directly to PNG bytes in memory (<3 ms for 512x512).
/// Each quadrant independently frames the mesh's exact 2D projected extents so elongated props stay readable.
pub fn render_quad_png_bytes(mesh: &PolyMesh, size: usize) -> Result<Vec<u8>, String> {
    let size = size.clamp(128, 2048);
    let half = size / 2;
    let views: [ViewSpec<'_>; 4] = [
        ("F", OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z), (0, 0, half as i32, half as i32)),
        ("R", OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z), (half as i32, 0, size as i32, half as i32)),
        ("T", OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y), (0, half as i32, half as i32, size as i32)),
        (
            "ISO",
            OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z),
            (half as i32, half as i32, size as i32, size as i32),
        ),
    ];
    render_views_to_png(mesh, size, &views, true)
}

/// Render a named view (`quad`, `front`, `back`, `right`, `left`, `top`, `iso`) directly to PNG bytes.
pub fn render_view_png_bytes(mesh: &PolyMesh, size: usize, view: &str) -> Result<Vec<u8>, String> {
    let size = size.clamp(128, 2048);
    let vp = (0, 0, size as i32, size as i32);
    match view.to_ascii_lowercase().as_str() {
        "quad" | "all" => render_quad_png_bytes(mesh, size),
        "front" | "f" => render_views_to_png(
            mesh,
            size,
            &[("FRONT", OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z), vp)],
            false,
        ),
        "back" | "b" => render_views_to_png(
            mesh,
            size,
            &[("BACK", OrthoCam::from_dir(Vec3::new(0.0, -1.0, 0.0), Vec3::Z), vp)],
            false,
        ),
        "right" | "r" => render_views_to_png(
            mesh,
            size,
            &[("RIGHT", OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z), vp)],
            false,
        ),
        "left" | "l" => render_views_to_png(
            mesh,
            size,
            &[("LEFT", OrthoCam::from_dir(Vec3::new(1.0, 0.0, 0.0), Vec3::Z), vp)],
            false,
        ),
        "top" | "t" => render_views_to_png(
            mesh,
            size,
            &[("TOP", OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y), vp)],
            false,
        ),
        "iso" | "hero" => render_views_to_png(
            mesh,
            size,
            &[("ISO", OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z), vp)],
            false,
        ),
        other => Err(format!(
            "unknown render view '{other}' (expected quad|front|back|right|left|top|iso)"
        )),
    }
}

/// Render a named view (`quad`, `front`, `back`, `right`, `left`, `top`, `iso`) to a PNG file.
pub fn render_view_png(mesh: &PolyMesh, path: &Path, size: usize, view: &str) -> Result<(), String> {
    let bytes = render_view_png_bytes(mesh, size, view)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Fast branchless screen-space ambient occlusion (cavity darkening) + outer/step depth silhouette pass.
fn apply_ssao_and_silhouettes(fb: &mut Framebuffer, vp: (i32, i32, i32, i32)) {
    let x0 = (vp.0 + 1).max(1) as usize;
    let x1 = (vp.2 - 1).min(fb.w as i32 - 1) as usize;
    let y0 = (vp.1 + 1).max(1) as usize;
    let y1 = (vp.3 - 1).min(fb.h as i32 - 1) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let w = fb.w;
    let zbuf = &fb.zbuf;
    for y in y0..y1 {
        let prev = &zbuf[(y - 1) * w..y * w];
        let cur = &zbuf[y * w..(y + 1) * w];
        let next = &zbuf[(y + 1) * w..(y + 2) * w];
        let rgb_row = &mut fb.rgb[y * w * 3..(y + 1) * w * 3];
        for x in x0..x1 {
            let z = cur[x];
            if z > 1.5 {
                continue;
            }
            let n0 = cur[x - 1];
            let n1 = cur[x + 1];
            let n2 = prev[x];
            let n3 = next[x];
            let n4 = prev[x - 1];
            let n5 = prev[x + 1];
            let n6 = next[x - 1];
            let n7 = next[x + 1];
            // Branchless SIMD-friendly min/max across all 8 neighbors: skips ~85% of flat interior pixels!
            let max_n = n0.max(n1).max(n2.max(n3)).max(n4.max(n5).max(n6.max(n7)));
            let min_n = n0.min(n1).min(n2.min(n3)).min(n4.min(n5).min(n6.min(n7)));
            let max_dz = z - min_n;
            if max_n > 1.5 || max_dz > 0.045 {
                let ci = x * 3;
                rgb_row[ci] = ((rgb_row[ci] as u16 * 3 + 150) >> 3) as u8;
                rgb_row[ci + 1] = ((rgb_row[ci + 1] as u16 * 3 + 190) >> 3) as u8;
                rgb_row[ci + 2] = ((rgb_row[ci + 2] as u16 * 3 + 260) >> 3) as u8;
            } else if max_dz > 0.0025 {
                let mut occl = 0.0f32;
                for nz in [n0, n1, n2, n3, n4, n5, n6, n7] {
                    let dz = z - nz;
                    if dz > 0.0025 {
                        occl += dz;
                    }
                }
                let factor = 1.0 - (occl * 2.8).min(0.32);
                let ci = x * 3;
                rgb_row[ci] = (rgb_row[ci] as f32 * factor) as u8;
                rgb_row[ci + 1] = (rgb_row[ci + 1] as f32 * factor) as u8;
                rgb_row[ci + 2] = (rgb_row[ci + 2] as f32 * factor) as u8;
            }
        }
    }
}

const fn rev_bits(val: u32, n: u8) -> u16 {
    let mut rev = 0u32;
    let mut i = 0u8;
    while i < n {
        if (val >> (n - 1 - i)) & 1 != 0 {
            rev |= 1 << i;
        }
        i += 1;
    }
    rev as u16
}

const FIXED_LIT_LUT: [(u16, u8); 288] = {
    let mut t = [(0u16, 0u8); 288];
    let mut s = 0usize;
    while s < 288 {
        let (code, bits) = if s <= 143 {
            (0x30 + s as u32, 8u8)
        } else if s <= 255 {
            (0x190 + (s - 144) as u32, 9u8)
        } else if s <= 279 {
            ((s - 256) as u32, 7u8)
        } else {
            (0xC0 + (s - 280) as u32, 8u8)
        };
        t[s] = (rev_bits(code, bits), bits);
        s += 1;
    }
    t
};

const FIXED_DIST5_LUT: [u16; 32] = {
    let mut t = [0u16; 32];
    let mut d = 0usize;
    while d < 32 {
        t[d] = rev_bits(d as u32, 5);
        d += 1;
    }
    t
};

const FIXED_LEN_LUT: [(u16, u8, u8); 259] = {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
        115, 131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    let mut t = [(0u16, 0u8, 0u8); 259];
    let mut len = 3usize;
    while len <= 258 {
        let mut li = 0usize;
        while li + 1 < 29 && (LEN_BASE[li + 1] as usize) <= len {
            li += 1;
        }
        t[len] = (257 + li as u16, LEN_EXTRA[li], (len - LEN_BASE[li] as usize) as u8);
        len += 1;
    }
    t
};

#[inline(always)]
fn match_len_word(raw: &[u8], i: usize, dist: usize, max_len: usize) -> usize {
    let src = i - dist;
    let mut l = 3usize;
    if dist >= 8 {
        while l + 8 <= max_len {
            let a = u64::from_ne_bytes(raw[i + l..i + l + 8].try_into().unwrap());
            let b = u64::from_ne_bytes(raw[src + l..src + l + 8].try_into().unwrap());
            if a != b {
                let diff = a ^ b;
                #[cfg(target_endian = "little")]
                let eq = (diff.trailing_zeros() >> 3) as usize;
                #[cfg(target_endian = "big")]
                let eq = (diff.leading_zeros() >> 3) as usize;
                return l + eq;
            }
            l += 8;
        }
    } else if dist == 1 {
        let b0 = raw[i];
        let pat = u64::from_ne_bytes([b0; 8]);
        while l + 8 <= max_len {
            let a = u64::from_ne_bytes(raw[i + l..i + l + 8].try_into().unwrap());
            if a != pat {
                let diff = a ^ pat;
                #[cfg(target_endian = "little")]
                let eq = (diff.trailing_zeros() >> 3) as usize;
                #[cfg(target_endian = "big")]
                let eq = (diff.leading_zeros() >> 3) as usize;
                return l + eq;
            }
            l += 8;
        }
    }
    while l < max_len && raw[i + l] == raw[src + l] {
        l += 1;
    }
    l
}

#[inline(always)]
fn dist_code_fast(dist: usize) -> (u32, u8, u32) {
    // Exact O(1) RFC 1951 distance code via leading_zeros (for dist in 1..=32768)
    let d = (dist - 1) as u32;
    if d < 4 {
        (d, 0, 0)
    } else {
        let msb = 31 - d.leading_zeros();
        let extra = (msb - 1) as u8;
        let code = (msb << 1) + ((d >> extra) & 1);
        let rem = d & ((1u32 << extra) - 1);
        (code, extra, rem)
    }
}

struct BitWriter {
    out: Vec<u8>,
    bitbuf: u64,
    bitcnt: u8,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            bitbuf: 0,
            bitcnt: 0,
        }
    }
    #[inline(always)]
    fn write_bits_lsb(&mut self, val: u32, n: u8) {
        self.bitbuf |= (val as u64) << self.bitcnt;
        self.bitcnt += n;
        if self.bitcnt >= 32 {
            self.out.extend_from_slice(&(self.bitbuf as u32).to_le_bytes());
            self.bitbuf >>= 32;
            self.bitcnt -= 32;
        }
    }
    #[inline(always)]
    fn write_bits_msb(&mut self, val: u32, n: u8) {
        if n == 5 && val < 32 {
            self.write_bits_lsb(FIXED_DIST5_LUT[val as usize] as u32, 5);
        } else {
            self.write_bits_lsb(rev_bits(val, n) as u32, n);
        }
    }
    #[inline(always)]
    fn write_fixed_lit(&mut self, sym: u16) {
        let (code, bits) = FIXED_LIT_LUT[sym as usize];
        self.write_bits_lsb(code as u32, bits);
    }
    #[inline(always)]
    fn write_match(&mut self, len: usize, dist: usize) {
        let (sym, l_extra, l_rem) = FIXED_LEN_LUT[len];
        self.write_fixed_lit(sym);
        if l_extra > 0 {
            self.write_bits_lsb(l_rem as u32, l_extra);
        }
        let (di, d_extra, d_rem) = dist_code_fast(dist);
        self.write_bits_msb(di, 5);
        if d_extra > 0 {
            self.write_bits_lsb(d_rem, d_extra);
        }
    }
    fn finish(mut self) -> Vec<u8> {
        while self.bitcnt >= 8 {
            self.out.push((self.bitbuf & 0xFF) as u8);
            self.bitbuf >>= 8;
            self.bitcnt -= 8;
        }
        if self.bitcnt > 0 {
            self.out.push((self.bitbuf & 0xFF) as u8);
        }
        self.out
    }
}

/// Zero-dependency pure-Rust L1-streaming PNG encoder (2-row ring buffer = ~3 KB instead of 786 KB!).
/// Combines PNG Sub-filter + RFC 1951 Fixed-Huffman LZ77/RLE + incremental Adler-32 in one L1-hot pass.
fn encode_png_rgb(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
    let row_len = (w as usize) * 3;
    let stride = 1 + row_len;
    let raw_len = (h as usize) * stride;
    let check_stride = stride <= 32768;

    let mut cur_row = vec![0u8; stride];
    let mut prev_row = vec![0u8; stride];

    let mut bw = BitWriter::new(raw_len / 6 + 64);
    bw.out.push(0x78); // zlib CMF
    bw.out.push(0x01); // zlib FLG (0x7801 % 31 == 0)
    bw.write_bits_lsb(1, 1); // BFINAL = 1
    bw.write_bits_lsb(1, 2); // BTYPE = 01 (Fixed Huffman)

    const ADLER_MOD: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;

    for y in 0..(h as usize) {
        // 1. Sub-filter scanline into L1-resident `cur_row`
        cur_row[0] = 1u8;
        let off = y * row_len;
        let src_row = &rgb[off..off + row_len];
        cur_row[1..4].copy_from_slice(&src_row[0..3]);
        for ((d, &cur), &left) in cur_row[4..]
            .iter_mut()
            .zip(&src_row[3..])
            .zip(&src_row[..row_len - 3])
        {
            *d = cur.wrapping_sub(left);
        }

        // 2. Incremental 8x-unrolled Adler-32 directly from L1 cache
        for chunk in cur_row.chunks(5552) {
            let mut iter = chunk.chunks_exact(8);
            for c in &mut iter {
                let b0 = c[0] as u32;
                let b1 = c[1] as u32;
                let b2 = c[2] as u32;
                let b3 = c[3] as u32;
                let b4 = c[4] as u32;
                let b5 = c[5] as u32;
                let b6 = c[6] as u32;
                let b7 = c[7] as u32;
                s2 += s1 * 8 + b0 * 8 + b1 * 7 + b2 * 6 + b3 * 5 + b4 * 4 + b5 * 3 + b6 * 2 + b7;
                s1 += b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7;
            }
            for &b in iter.remainder() {
                s1 += b as u32;
                s2 += s1;
            }
            s1 %= ADLER_MOD;
            s2 %= ADLER_MOD;
        }

        // 3. Deflate `cur_row` directly from L1 cache (RLE dist=1 + prev-scanline dist=stride)
        let has_prev = y > 0 && check_stride;
        let mut i = 0usize;
        while i < stride {
            let b0 = cur_row[i];
            if b0 == 0 && i >= 1 && cur_row[i - 1] == 0 && i + 3 <= stride && cur_row[i + 1] == 0 && cur_row[i + 2] == 0 {
                let mut end = i + 3;
                while end + 8 <= stride && u64::from_ne_bytes(cur_row[end..end + 8].try_into().unwrap()) == 0 {
                    end += 8;
                }
                while end < stride && cur_row[end] == 0 {
                    end += 1;
                }
                let mut rem = end - i;
                while rem >= 258 {
                    bw.write_match(258, 1);
                    rem -= 258;
                }
                if rem >= 3 {
                    bw.write_match(rem, 1);
                } else {
                    for _ in 0..rem {
                        bw.write_fixed_lit(0);
                    }
                }
                i = end;
                continue;
            }
            let max_len = (stride - i).min(258);
            if max_len >= 3 {
                let b1 = cur_row[i + 1];
                let b2 = cur_row[i + 2];
                if i >= 1 && b0 == cur_row[i - 1] && b0 == b1 && b0 == b2 {
                    let l = match_len_word(&cur_row, i, 1, max_len);
                    bw.write_match(l, 1);
                    i += l;
                    continue;
                }
                if has_prev && prev_row[i] == b0 && prev_row[i + 1] == b1 && prev_row[i + 2] == b2 {
                    let mut l = 3usize;
                    while l + 8 <= max_len {
                        let a = u64::from_ne_bytes(cur_row[i + l..i + l + 8].try_into().unwrap());
                        let b = u64::from_ne_bytes(prev_row[i + l..i + l + 8].try_into().unwrap());
                        if a != b {
                            let diff = a ^ b;
                            #[cfg(target_endian = "little")]
                            let eq = (diff.trailing_zeros() >> 3) as usize;
                            #[cfg(target_endian = "big")]
                            let eq = (diff.leading_zeros() >> 3) as usize;
                            l += eq;
                            break;
                        }
                        l += 8;
                    }
                    while l < max_len && cur_row[i + l] == prev_row[i + l] {
                        l += 1;
                    }
                    bw.write_match(l, stride);
                    i += l;
                    continue;
                }
            }
            bw.write_fixed_lit(b0 as u16);
            i += 1;
        }
        std::mem::swap(&mut prev_row, &mut cur_row);
    }

    bw.write_fixed_lit(256); // End of block
    let mut zlib = bw.finish();
    let adler = (s2 << 16) | s1;
    zlib.extend_from_slice(&adler.to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]); // PNG signature

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type 2 = truecolor RGB
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    png
}

fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let crc = crc32(tag, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Render a crisp vector 1200x900 orthographic + isometric SVG technical blueprint into a String
/// (using metres for dimension labels).
pub fn render_blueprint_svg_string(mesh: &PolyMesh, title: &str) -> Result<String, String> {
    render_blueprint_svg_string_with_unit(mesh, title, crate::units::Unit::Meter)
}

/// Render a crisp vector 1200x900 orthographic + isometric SVG technical blueprint into a String,
/// labeling dimensions and volume with `unit`.
pub fn render_blueprint_svg_string_with_unit(
    mesh: &PolyMesh,
    title: &str,
    unit: crate::units::Unit,
) -> Result<String, String> {
    let unit_sym = unit.symbol();
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot draw blueprint of empty mesh".into());
    }
    let inv = crate::invariants::MeshInvariants::compute(mesh);
    let bb = mesh.aabb();
    let sz = bb.size();

    // Collect crisp feature edges in deterministic lexicographic order (dihedral > 22 deg or boundary)
    let face_normals: Vec<Vec3> = (0..mesh.faces.len()).map(|fi| mesh.face_normal(fi)).collect();
    let mut edge_runs: Vec<(u64, u32)> = Vec::with_capacity(mesh.faces.len() * 4);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v {
                let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
                edge_runs.push(((lo << 32) | hi, fi as u32));
            }
        }
    }
    edge_runs.sort_unstable_by_key(|&(k, _)| k);
    let cos_thresh = 22.0f64.to_radians().cos();
    let mut feature_edges: Vec<(Vec3, Vec3)> = Vec::new();
    let mut ei = 0usize;
    while ei < edge_runs.len() {
        let key = edge_runs[ei].0;
        let mut ej = ei + 1;
        while ej < edge_runs.len() && edge_runs[ej].0 == key {
            ej += 1;
        }
        if ej - ei != 2 || face_normals[edge_runs[ei].1 as usize].dot(face_normals[edge_runs[ei + 1].1 as usize]) < cos_thresh {
            let u = (key >> 32) as usize;
            let v = (key & 0xFFFF_FFFF) as usize;
            feature_edges.push((mesh.verts[u], mesh.verts[v]));
        }
        ei = ej;
    }

    let w = 1200.0f64;
    let h = 900.0f64;
    let mut svg = String::with_capacity(feature_edges.len() * 140 + 4096);
    svg.push_str(&format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="1200" height="900">
<rect width="{w}" height="{h}" fill="#f8fafc"/>
<rect x="20" y="20" width="1160" height="860" fill="none" stroke="#1e293b" stroke-width="2"/>
<line x1="600" y1="20" x2="600" y2="880" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="6,4"/>
<line x1="20" y1="450" x2="1180" y2="450" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="6,4"/>
<defs><marker id="arr" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/></marker></defs>
"##
    ));

    let views: [(&str, OrthoCam, (f64, f64, f64, f64), Option<(f64, f64)>); 4] = [
        ("FRONT (X-Z)", OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z), (20.0, 20.0, 580.0, 430.0), Some((sz.x, sz.z))),
        ("RIGHT (Y-Z)", OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z), (600.0, 20.0, 580.0, 430.0), Some((sz.y, sz.z))),
        ("TOP (X-Y)", OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y), (20.0, 450.0, 580.0, 430.0), Some((sz.x, sz.y))),
        ("ISOMETRIC 3/4", OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z), (600.0, 450.0, 580.0, 340.0), None),
    ];

    for (label, cam, (vx, vy, vw, vh), dims) in &views {
        let (u_min, u_max, v_min, v_max, _, _) = project_view_bounds(&mesh.verts, cam);
        let u_mid = 0.5 * (u_min + u_max);
        let v_mid = 0.5 * (v_min + v_max);
        let u_span = (u_max - u_min).max(1e-4);
        let v_span = (v_max - v_min).max(1e-4);
        let avail_w = if dims.is_some() { vw - 120.0 } else { vw - 50.0 };
        let avail_h = if dims.is_some() { vh - 105.0 } else { vh - 60.0 };
        let scale = (avail_w.max(40.0) / u_span).min(avail_h.max(40.0) / v_span);
        let cx = vx + if dims.is_some() { 0.46 * vw } else { 0.5 * vw };
        let cy = vy + if dims.is_some() { 0.48 * vh } else { 0.52 * vh };

        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-family="ui-monospace, Menlo, monospace" font-size="13" font-weight="700" fill="#475569">{label}</text>"##,
            vx + 16.0,
            vy + 26.0
        ));
        svg.push('\n');

        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;

        svg.push_str(r##"<g stroke="#0f172a" stroke-width="1.35" stroke-linecap="round">"##);
        for &(a, b) in &feature_edges {
            let x0 = cx + (a.dot(cam.right) - u_mid) * scale;
            let y0 = cy - (a.dot(cam.up) - v_mid) * scale;
            let x1 = cx + (b.dot(cam.right) - u_mid) * scale;
            let y1 = cy - (b.dot(cam.up) - v_mid) * scale;
            min_x = min_x.min(x0).min(x1);
            max_x = max_x.max(x0).max(x1);
            min_y = min_y.min(y0).min(y1);
            max_y = max_y.max(y0).max(y1);
            if (x1 - x0).hypot(y1 - y0) > 0.3 {
                svg.push_str(&format!(
                    r#"<line x1="{x0:.2}" y1="{y0:.2}" x2="{x1:.2}" y2="{y1:.2}"/>"#
                ));
            }
        }
        svg.push_str("</g>\n");

        // Automatic engineering dimension callouts on orthographic views
        if let Some((dim_h, dim_v)) = dims {
            if min_x.is_finite() {
                let dy = max_y + 24.0;
                svg.push_str(&format!(
                    r##"<g stroke="#2563eb" stroke-width="1.1" fill="#2563eb" font-family="ui-monospace, Menlo, monospace" font-size="12">
<line x1="{min_x:.1}" y1="{max_y:.1}" x2="{min_x:.1}" y2="{:.1}" stroke-opacity="0.45"/>
<line x1="{max_x:.1}" y1="{max_y:.1}" x2="{max_x:.1}" y2="{:.1}" stroke-opacity="0.45"/>
<line x1="{min_x:.1}" y1="{dy:.1}" x2="{max_x:.1}" y2="{dy:.1}" marker-start="url(#arr)" marker-end="url(#arr)"/>
<text x="{:.1}" y="{:.1}" text-anchor="middle" stroke="none">{dim_h:.3} {unit_sym}</text>
"##,
                    dy + 5.0, dy + 5.0, 0.5 * (min_x + max_x), dy + 16.0
                ));
                let dx = max_x + 24.0;
                svg.push_str(&format!(
                    r##"<line x1="{max_x:.1}" y1="{min_y:.1}" x2="{:.1}" y2="{min_y:.1}" stroke-opacity="0.45"/>
<line x1="{max_x:.1}" y1="{max_y:.1}" x2="{:.1}" y2="{max_y:.1}" stroke-opacity="0.45"/>
<line x1="{dx:.1}" y1="{min_y:.1}" x2="{dx:.1}" y2="{max_y:.1}" marker-start="url(#arr)" marker-end="url(#arr)"/>
<text x="{:.1}" y="{:.1}" stroke="none">{dim_v:.3} {unit_sym}</text>
</g>
"##,
                    dx + 5.0, dx + 5.0, dx + 8.0, 0.5 * (min_y + max_y) + 4.0
                ));
            }
        }
    }

    // ISO Engineering Title Block
    let wt_str = if inv.watertight && inv.non_manifold_edges == 0 { "WATERTIGHT (NM=0)" } else { "NON-MANIFOLD" };
    let esc_title = title.replace('&', "&amp;").replace('<', "&lt;");
    let version = env!("CARGO_PKG_VERSION");
    svg.push_str(&format!(
        r##"<g font-family="ui-monospace, Menlo, monospace">
<rect x="615" y="795" width="555" height="75" fill="#ffffff" stroke="#1e293b" stroke-width="1.5"/>
<line x1="615" y1="825" x2="1170" y2="825" stroke="#1e293b" stroke-width="1"/>
<line x1="900" y1="825" x2="900" y2="870" stroke="#1e293b" stroke-width="1"/>
<text x="628" y="815" font-size="14" font-weight="700" fill="#0f172a">PART: {esc_title}</text>
<text x="1158" y="815" text-anchor="end" font-size="12" font-weight="700" fill="#2563eb">FORMA v{version} CAD</text>
<text x="628" y="844" font-size="11" fill="#334155">SIZE: {:.3} x {:.3} x {:.3} {unit_sym}</text>
<text x="628" y="861" font-size="11" fill="#334155">VOL:  {:.4} {unit_sym}^3  |  GENUS: {}</text>
<text x="912" y="844" font-size="11" fill="#334155">MESH: V={} F={}</text>
<text x="912" y="861" font-size="11" font-weight="700" fill="#059669">{wt_str}</text>
</g>
</svg>
"##,
        sz.x, sz.y, sz.z, inv.volume, inv.genus, inv.verts, inv.faces
    ));
    Ok(svg)
}

/// Export a crisp vector 1200x900 orthographic + isometric SVG technical blueprint to disk (in metres).
pub fn write_blueprint_svg(mesh: &PolyMesh, title: &str, path: &Path) -> Result<(), String> {
    write_blueprint_svg_with_unit(mesh, title, path, crate::units::Unit::Meter)
}

/// Export a crisp vector 1200x900 orthographic + isometric SVG technical blueprint to disk,
/// labeling dimensions and volume with `unit`.
pub fn write_blueprint_svg_with_unit(
    mesh: &PolyMesh,
    title: &str,
    path: &Path,
    unit: crate::units::Unit,
) -> Result<(), String> {
    let svg = render_blueprint_svg_string_with_unit(mesh, title, unit)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut bw = BufWriter::new(f);
    bw.write_all(svg.as_bytes()).map_err(|e| e.to_string())?;
    bw.flush().map_err(|e| e.to_string())
}

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if c & 1 != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = make_crc32_table();

fn crc32(tag: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in tag.iter().chain(data.iter()) {
        crc = CRC32_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}
