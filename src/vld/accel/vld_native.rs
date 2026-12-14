//! Optional C-ABI native accelerator kernels for Virtual Layer Dynamics (`vld.accel.native`).
//!
//! Exposes deterministic, zero-dependency Rust kernels:
//!   1. `vld_lcg_jump_u64`: 128-bit overflow-safe binary monoid affine jump in `O(log n)`.
//!   2. `vld_bilinear_periodic_matvec_f64`: sufficient-statistic Virtual Layer matrix-vector contraction.
//!   3. `vld_rms_norm_f32`: contiguous row-wise FP32 Root-Mean-Square Normalization.
//!   4. `vld_dequant_f8_e4m3_ue8m0_block_f32`: block-scaled OCP `F8_E4M3` + `F8_E8M0` (`UE8M0`) dequantizer.
//!   5. `vld_sinkhorn_birkhoff_f32`: Manifold-Constrained Hyper-Connections (`mHC`) Birkhoff Sinkhorn-Knopp kernel.

use std::slice;

/// Advance `x_{t+1} = (a * x_t + c) mod m` by `steps` coordinates in `O(log steps)` using `u128` arithmetic.
#[no_mangle]
pub extern "C" fn vld_lcg_jump_u64(a: u64, c: u64, modulus: u64, x0: u64, steps: u64) -> u64 {
    if modulus < 2 {
        return 0;
    }
    let m = modulus as u128;
    let mut acc_a: u128 = 1;
    let mut acc_b: u128 = 0;
    let mut cur_a: u128 = (a as u128) % m;
    let mut cur_b: u128 = (c as u128) % m;
    let mut n = steps;
    while n > 0 {
        if (n & 1) == 1 {
            acc_a = (cur_a * acc_a) % m;
            acc_b = (cur_a * acc_b + cur_b) % m;
        }
        cur_b = (cur_a * cur_b + cur_b) % m;
        cur_a = (cur_a * cur_a) % m;
        n >>= 1;
    }
    ((acc_a * ((x0 as u128) % m) + acc_b) % m) as u64
}

/// Evaluate `y_i = (alpha + beta*i)*S0 + (gamma + delta*i)*S1 + sum_{q=0..period-1} orbit[(q - stride*i) mod period] * folded_x[q]`
/// in `O(rows + cols + rows * period)` operations without materializing `rows * cols` matrix elements.
#[no_mangle]
pub unsafe extern "C" fn vld_bilinear_periodic_matvec_f64(
    rows: usize,
    cols: usize,
    alpha: f64,
    beta: f64,
    gamma: f64,
    delta: f64,
    orbit_ptr: *const f64,
    period: usize,
    stride: usize,
    x_ptr: *const f64,
    out_ptr: *mut f64,
) -> i32 {
    if (cols > 0 && x_ptr.is_null()) || (rows > 0 && out_ptr.is_null()) {
        return -1;
    }
    if period > 0 && orbit_ptr.is_null() {
        return -2;
    }
    let x = if cols > 0 { slice::from_raw_parts(x_ptr, cols) } else { &[] };
    let out = if rows > 0 { slice::from_raw_parts_mut(out_ptr, rows) } else { &mut [] };
    let orbit = if period > 0 { slice::from_raw_parts(orbit_ptr, period) } else { &[] };

    let mut s0: f64 = 0.0;
    let mut s1: f64 = 0.0;
    let mut folded = vec![0.0_f64; period];

    for (j, &xj) in x.iter().enumerate() {
        s0 += xj;
        s1 += (j as f64) * xj;
        if period > 0 {
            folded[j % period] += xj;
        }
    }

    for (i, slot) in out.iter_mut().enumerate() {
        let fi = i as f64;
        let mut acc = (alpha + beta * fi) * s0 + (gamma + delta * fi) * s1;
        if period > 0 {
            let p128 = period as u128;
            let shift = (((stride % period) as u128 * (i as u128)) % p128) as usize;
            for q in 0..period {
                let idx = (q + period - shift) % period;
                acc += orbit[idx] * folded[q];
            }
        }
        *slot = acc;
    }
    0
}

/// Evaluate row-wise FP32 RMSNorm: `out[r, c] = x[r, c] * rsqrt(mean_f64(x[r]^2) + eps) * weight[c]`.
#[no_mangle]
pub unsafe extern "C" fn vld_rms_norm_f32(
    rows: usize,
    cols: usize,
    x_ptr: *const f32,
    w_ptr: *const f32,
    eps: f32,
    out_ptr: *mut f32,
) -> i32 {
    if cols == 0 || (rows > 0 && (x_ptr.is_null() || out_ptr.is_null())) || w_ptr.is_null() {
        return -1;
    }
    if !eps.is_finite() || eps < 0.0 {
        return -2;
    }
    let x = if rows > 0 { slice::from_raw_parts(x_ptr, rows * cols) } else { &[] };
    let w = slice::from_raw_parts(w_ptr, cols);
    if w.iter().any(|v| !v.is_finite()) {
        return -2;
    }
    let out = if rows > 0 { slice::from_raw_parts_mut(out_ptr, rows * cols) } else { &mut [] };

    let inv_cols = 1.0_f64 / (cols as f64);
    let eps64 = eps as f64;
    for r in 0..rows {
        let row_in = &x[r * cols..(r + 1) * cols];
        let row_out = &mut out[r * cols..(r + 1) * cols];
        let mut sum_sq: f64 = 0.0;
        for &v in row_in {
            if !v.is_finite() {
                return -2;
            }
            let dv = v as f64;
            sum_sq += dv * dv;
        }
        let scale = 1.0_f64 / (sum_sq * inv_cols + eps64).sqrt();
        for c in 0..cols {
            let y = ((row_in[c] as f64) * scale * (w[c] as f64)) as f32;
            if !y.is_finite() {
                return -2;
            }
            row_out[c] = y;
        }
    }
    0
}

#[inline]
fn decode_f8_e4m3_byte(b: u8) -> Option<f64> {
    let sign = if (b & 0x80) != 0 { -1.0_f64 } else { 1.0_f64 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let man = (b & 0x07) as f64;
    if exp == 15 && (b & 0x07) == 7 {
        return None;
    }
    if exp == 0 {
        Some(sign * man * (2.0_f64).powi(-9))
    } else {
        Some(sign * (1.0_f64 + man * 0.125_f64) * (2.0_f64).powi(exp - 7))
    }
}

#[inline]
fn decode_ue8m0_byte(u: u8) -> Option<f64> {
    if u == 255 {
        return None;
    }
    Some(f64::from_bits(((u as u64) + 896) << 52))
}

/// Dequantize a 2D `F8_E4M3` weight matrix `[rows, cols]` with `F8_E8M0` (`UE8M0`) block scales `[scale_rows, scale_cols]`.
#[no_mangle]
pub unsafe extern "C" fn vld_dequant_f8_e4m3_ue8m0_block_f32(
    rows: usize,
    cols: usize,
    block_r: usize,
    block_c: usize,
    w_ptr: *const u8,
    s_ptr: *const u8,
    scale_cols: usize,
    out_ptr: *mut f32,
) -> i32 {
    if rows == 0 || cols == 0 || block_r == 0 || block_c == 0 || scale_cols == 0 {
        return -1;
    }
    if w_ptr.is_null() || s_ptr.is_null() || out_ptr.is_null() {
        return -1;
    }
    let scale_rows = (rows + block_r - 1) / block_r;
    let req_scale_cols = (cols + block_c - 1) / block_c;
    if scale_cols != req_scale_cols {
        return -1;
    }
    let w = slice::from_raw_parts(w_ptr, rows * cols);
    let s = slice::from_raw_parts(s_ptr, scale_rows * scale_cols);
    let out = slice::from_raw_parts_mut(out_ptr, rows * cols);

    let mut lut_e4m3 = [0.0_f64; 256];
    for idx in 0..256usize {
        if let Some(v) = decode_f8_e4m3_byte(idx as u8) {
            lut_e4m3[idx] = v;
        }
    }

    let mut scales_f64 = vec![0.0_f64; scale_rows * scale_cols];
    for (idx, &sb) in s.iter().enumerate() {
        match decode_ue8m0_byte(sb) {
            Some(sv) => scales_f64[idx] = sv,
            None => return -2,
        }
    }

    for r in 0..rows {
        let br = r / block_r;
        let row_w = &w[r * cols..(r + 1) * cols];
        let row_out = &mut out[r * cols..(r + 1) * cols];
        let row_s = &scales_f64[br * scale_cols..(br + 1) * scale_cols];
        for c in 0..cols {
            let wb = row_w[c];
            if (wb & 0x7F) == 0x7F {
                return -2;
            }
            let val = (lut_e4m3[wb as usize] * row_s[c / block_c]) as f32;
            if !val.is_finite() {
                return -2;
            }
            row_out[c] = val;
        }
    }
    0
}

/// Evaluate DeepSeek-V4.1 Manifold-Constrained Hyper-Connections (`mHC`) Birkhoff Sinkhorn-Knopp projection.
#[no_mangle]
pub unsafe extern "C" fn vld_sinkhorn_birkhoff_f32(
    n_tokens: usize,
    hc: usize,
    sinkhorn_iters: usize,
    eps: f32,
    mixes_ptr: *const f32,
    scale_ptr: *const f32,
    base_ptr: *const f32,
    pre_out_ptr: *mut f32,
    post_out_ptr: *mut f32,
    comb_out_ptr: *mut f32,
) -> i32 {
    if hc == 0 || sinkhorn_iters == 0 {
        return -1;
    }
    if scale_ptr.is_null() || base_ptr.is_null() {
        return -1;
    }
    if n_tokens > 0
        && (mixes_ptr.is_null() || pre_out_ptr.is_null() || post_out_ptr.is_null() || comb_out_ptr.is_null())
    {
        return -1;
    }
    if !eps.is_finite() || eps < 0.0 {
        return -2;
    }
    let mix_hc = (2 + hc) * hc;
    let mixes = if n_tokens > 0 { slice::from_raw_parts(mixes_ptr, n_tokens * mix_hc) } else { &[] };
    let scale = slice::from_raw_parts(scale_ptr, 3);
    let base = slice::from_raw_parts(base_ptr, mix_hc);
    if scale.iter().any(|v| !v.is_finite()) || base.iter().any(|v| !v.is_finite()) {
        return -2;
    }
    let pre_out = if n_tokens > 0 { slice::from_raw_parts_mut(pre_out_ptr, n_tokens * hc) } else { &mut [] };
    let post_out = if n_tokens > 0 { slice::from_raw_parts_mut(post_out_ptr, n_tokens * hc) } else { &mut [] };
    let comb_out = if n_tokens > 0 {
        slice::from_raw_parts_mut(comb_out_ptr, n_tokens * hc * hc)
    } else {
        &mut []
    };

    let s0 = scale[0] as f64;
    let s1 = scale[1] as f64;
    let s2 = scale[2] as f64;
    let eps64 = eps as f64;
    let mut comb = vec![0.0_f64; hc * hc];
    let mut col_sum = vec![0.0_f64; hc];

    for i in 0..n_tokens {
        let m_row = &mixes[i * mix_hc..(i + 1) * mix_hc];
        if m_row.iter().any(|v| !v.is_finite()) {
            return -2;
        }
        for j in 0..hc {
            let z0 = (m_row[j] as f64) * s0 + (base[j] as f64);
            let ez0 = (-z0.abs()).exp();
            let sig0 = if z0 >= 0.0 { 1.0_f64 / (1.0_f64 + ez0) } else { ez0 / (1.0_f64 + ez0) };
            pre_out[i * hc + j] = (sig0 + eps64) as f32;

            let z1 = (m_row[hc + j] as f64) * s1 + (base[hc + j] as f64);
            let ez1 = (-z1.abs()).exp();
            let sig1 = if z1 >= 0.0 { 1.0_f64 / (1.0_f64 + ez1) } else { ez1 / (1.0_f64 + ez1) };
            post_out[i * hc + j] = (2.0_f64 * sig1) as f32;
        }

        for j in 0..hc {
            let mut rmax = f64::NEG_INFINITY;
            for k in 0..hc {
                let idx = 2 * hc + j * hc + k;
                let z = (m_row[idx] as f64) * s2 + (base[idx] as f64);
                comb[j * hc + k] = z;
                if z > rmax {
                    rmax = z;
                }
            }
            let mut rsum = 0.0_f64;
            for k in 0..hc {
                let ev = (comb[j * hc + k] - rmax).exp();
                comb[j * hc + k] = ev;
                rsum += ev;
            }
            for k in 0..hc {
                comb[j * hc + k] = comb[j * hc + k] / rsum + eps64;
            }
        }

        for k in 0..hc {
            let mut csum = 0.0_f64;
            for j in 0..hc {
                csum += comb[j * hc + k];
            }
            col_sum[k] = csum + eps64;
        }
        for j in 0..hc {
            for k in 0..hc {
                comb[j * hc + k] /= col_sum[k];
            }
        }

        for _ in 0..sinkhorn_iters.saturating_sub(1) {
            for j in 0..hc {
                let mut rsum = 0.0_f64;
                for k in 0..hc {
                    rsum += comb[j * hc + k];
                }
                let denom = rsum + eps64;
                for k in 0..hc {
                    comb[j * hc + k] /= denom;
                }
            }
            for k in 0..hc {
                let mut csum = 0.0_f64;
                for j in 0..hc {
                    csum += comb[j * hc + k];
                }
                col_sum[k] = csum + eps64;
            }
            for j in 0..hc {
                for k in 0..hc {
                    comb[j * hc + k] /= col_sum[k];
                }
            }
        }

        for idx in 0..(hc * hc) {
            comb_out[i * hc * hc + idx] = comb[idx] as f32;
        }
    }
    0
}

// ============================================================================
// Phase-0 Zero-Float Q16.16 C-ABI Kernels (0 floating-point types or ops)
// ============================================================================

const Q16_ONE: i64 = 65_536;

#[inline]
fn clamp_i32_from_i128(v: i128) -> i32 {
    if v > i32::MAX as i128 {
        i32::MAX
    } else if v < i32::MIN as i128 {
        i32::MIN
    } else {
        v as i32
    }
}

#[inline]
fn q16_mul_tie_even(a: i32, b: i32) -> i32 {
    let prod = (a as i64) * (b as i64);
    let sign = if prod < 0 { -1i64 } else { 1i64 };
    let mag = prod.unsigned_abs();
    let q = mag >> 16;
    let rem = mag & 0xFFFF;
    let rounded = if rem > 0x8000 || (rem == 0x8000 && (q & 1) == 1) {
        q + 1
    } else {
        q
    };
    clamp_i32_from_i128((rounded as i128) * (sign as i128))
}

#[inline]
fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let shift = (128 - n.leading_zeros() + 1) / 2;
    let mut x = 1u128 << shift;
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

/// Zero-float Q16.16 bilinear-periodic sufficient-statistic matvec (Phase-0 boundary lock).
#[no_mangle]
pub unsafe extern "C" fn vld_bilinear_periodic_matvec_q16(
    rows: usize,
    cols: usize,
    alpha_q16: i32,
    beta_q16: i32,
    gamma_q16: i32,
    delta_q16: i32,
    orbit_q16_ptr: *const i32,
    period: usize,
    stride: usize,
    x_q16_ptr: *const i32,
    out_q16_ptr: *mut i32,
) -> i32 {
    if (cols > 0 && x_q16_ptr.is_null()) || (rows > 0 && out_q16_ptr.is_null()) {
        return -1;
    }
    if period > 0 && orbit_q16_ptr.is_null() {
        return -2;
    }
    let x = if cols > 0 { slice::from_raw_parts(x_q16_ptr, cols) } else { &[] };
    let out = if rows > 0 { slice::from_raw_parts_mut(out_q16_ptr, rows) } else { &mut [] };
    let orbit = if period > 0 { slice::from_raw_parts(orbit_q16_ptr, period) } else { &[] };

    let mut s0: i128 = 0;
    let mut s1: i128 = 0;
    let mut folded = vec![0i128; period];

    for (j, &xj) in x.iter().enumerate() {
        let xj128 = xj as i128;
        s0 += xj128;
        s1 += (j as i128) * xj128;
        if period > 0 {
            folded[j % period] += xj128;
        }
    }

    for (i, slot) in out.iter_mut().enumerate() {
        let ii = i as i128;
        let c0 = (alpha_q16 as i128) + (beta_q16 as i128) * ii;
        let c1 = (gamma_q16 as i128) + (delta_q16 as i128) * ii;
        let mut acc_q32: i128 = c0 * s0 + c1 * s1;
        if period > 0 {
            let p128 = period as u128;
            let shift = (((stride % period) as u128 * (i as u128)) % p128) as usize;
            for q in 0..period {
                let idx = (q + period - shift) % period;
                acc_q32 += (orbit[idx] as i128) * folded[q];
            }
        }
        *slot = clamp_i32_from_i128(acc_q32 >> 16);
    }
    0
}

/// Zero-float Q16.16 row-wise RMSNorm using exact integer Newton-Raphson isqrt_u128.
#[no_mangle]
pub unsafe extern "C" fn vld_rms_norm_q16(
    rows: usize,
    cols: usize,
    x_q16_ptr: *const i32,
    w_q16_ptr: *const i32,
    eps_q16: i32,
    out_q16_ptr: *mut i32,
) -> i32 {
    if cols == 0 || (rows > 0 && (x_q16_ptr.is_null() || out_q16_ptr.is_null())) || w_q16_ptr.is_null() {
        return -1;
    }
    if eps_q16 < 0 {
        return -2;
    }
    let x = if rows > 0 { slice::from_raw_parts(x_q16_ptr, rows * cols) } else { &[] };
    let w = slice::from_raw_parts(w_q16_ptr, cols);
    let out = if rows > 0 { slice::from_raw_parts_mut(out_q16_ptr, rows * cols) } else { &mut [] };

    let eps_q32 = (eps_q16 as u128) << 16;
    for r in 0..rows {
        let row_in = &x[r * cols..(r + 1) * cols];
        let row_out = &mut out[r * cols..(r + 1) * cols];
        let mut sum_sq_q32: u128 = 0;
        for &v in row_in {
            let av = (v as i64).unsigned_abs() as u128;
            sum_sq_q32 += av * av;
        }
        let mean_sq_q32 = sum_sq_q32 / (cols as u128) + eps_q32;
        let rms_q16 = isqrt_u128(mean_sq_q32).max(1);
        for c in 0..cols {
            let numer = (row_in[c] as i128) * (w[c] as i128);
            row_out[c] = clamp_i32_from_i128(numer / (rms_q16 as i128));
        }
    }
    0
}

/// Zero-float OCP `F8_E4M3` + `UE8M0` block dequantizer directly to Q16.16 `i32` (0 FP instructions).
#[no_mangle]
pub unsafe extern "C" fn vld_dequant_f8_e4m3_ue8m0_block_q16(
    rows: usize,
    cols: usize,
    block_r: usize,
    block_c: usize,
    w_ptr: *const u8,
    s_ptr: *const u8,
    scale_cols: usize,
    out_q16_ptr: *mut i32,
) -> i32 {
    if rows == 0 || cols == 0 || block_r == 0 || block_c == 0 || scale_cols == 0 {
        return -1;
    }
    if w_ptr.is_null() || s_ptr.is_null() || out_q16_ptr.is_null() {
        return -1;
    }
    let scale_rows = (rows + block_r - 1) / block_r;
    let req_scale_cols = (cols + block_c - 1) / block_c;
    if scale_cols != req_scale_cols {
        return -1;
    }
    let w = slice::from_raw_parts(w_ptr, rows * cols);
    let s = slice::from_raw_parts(s_ptr, scale_rows * scale_cols);
    let out = slice::from_raw_parts_mut(out_q16_ptr, rows * cols);

    for &sb in s {
        if sb == 255 {
            return -2;
        }
    }

    for r in 0..rows {
        let br = r / block_r;
        let row_w = &w[r * cols..(r + 1) * cols];
        let row_out = &mut out[r * cols..(r + 1) * cols];
        let row_s = &s[br * scale_cols..(br + 1) * scale_cols];
        for c in 0..cols {
            let wb = row_w[c];
            if (wb & 0x7F) == 0x7F {
                return -2;
            }
            let sign: i128 = if (wb & 0x80) != 0 { -1 } else { 1 };
            let exp_e4 = ((wb >> 3) & 0x0F) as i32;
            let man = (wb & 0x07) as i128;
            // Value = sign * mant_int * 2^(total_shift) in Q16.16:
            // E4M3 normal: (8 + man) * 2^(exp_e4 - 10); subnormal: man * 2^(-9)
            // UE8M0 scale: 2^(sb - 127); Q16.16 adds +16 to exponent.
            let (mant_int, base_exp) = if exp_e4 == 0 {
                (man, -9i32)
            } else {
                (8 + man, exp_e4 - 10)
            };
            let sb = row_s[c / block_c] as i32;
            let total_shift = base_exp + (sb - 127) + 16;
            let mag: i128 = if mant_int == 0 {
                0
            } else if total_shift >= 0 {
                if total_shift >= 62 {
                    return -2;
                }
                mant_int << (total_shift as u32)
            } else {
                let rshift = (-total_shift) as u32;
                if rshift >= 64 {
                    0
                } else {
                    mant_int >> rshift
                }
            };
            row_out[c] = clamp_i32_from_i128(sign * mag);
        }
    }
    0
}

#[inline]
fn exp_neg_q16(x_q16: i32) -> i32 {
    // Pure integer approximation of exp(-x) for x >= 0 in Q16.16 using (1 + x + x^2/2)^(-1)
    // Clamped cleanly into [1, Q16_ONE].
    let x = (x_q16.max(0) as i64).min(12 * Q16_ONE);
    let x2_half = (x * x) >> 17;
    let denom = Q16_ONE + x + x2_half;
    let val = (Q16_ONE * Q16_ONE) / denom.max(1);
    val.clamp(1, Q16_ONE) as i32
}

/// Zero-float Q16.16 Birkhoff Sinkhorn-Knopp projection (doubly stochastic matrix in Q16.16).
#[no_mangle]
pub unsafe extern "C" fn vld_sinkhorn_birkhoff_q16(
    n_tokens: usize,
    hc: usize,
    sinkhorn_iters: usize,
    eps_q16: i32,
    mixes_q16_ptr: *const i32,
    scale_q16_ptr: *const i32,
    base_q16_ptr: *const i32,
    pre_out_q16_ptr: *mut i32,
    post_out_q16_ptr: *mut i32,
    comb_out_q16_ptr: *mut i32,
) -> i32 {
    if hc == 0 || sinkhorn_iters == 0 || eps_q16 < 0 {
        return -1;
    }
    if scale_q16_ptr.is_null() || base_q16_ptr.is_null() {
        return -1;
    }
    if n_tokens > 0
        && (mixes_q16_ptr.is_null()
            || pre_out_q16_ptr.is_null()
            || post_out_q16_ptr.is_null()
            || comb_out_q16_ptr.is_null())
    {
        return -1;
    }
    let mix_hc = (2 + hc) * hc;
    let mixes = if n_tokens > 0 { slice::from_raw_parts(mixes_q16_ptr, n_tokens * mix_hc) } else { &[] };
    let scale = slice::from_raw_parts(scale_q16_ptr, 3);
    let base = slice::from_raw_parts(base_q16_ptr, mix_hc);
    let pre_out = if n_tokens > 0 { slice::from_raw_parts_mut(pre_out_q16_ptr, n_tokens * hc) } else { &mut [] };
    let post_out = if n_tokens > 0 { slice::from_raw_parts_mut(post_out_q16_ptr, n_tokens * hc) } else { &mut [] };
    let comb_out = if n_tokens > 0 {
        slice::from_raw_parts_mut(comb_out_q16_ptr, n_tokens * hc * hc)
    } else {
        &mut []
    };

    let eps = (eps_q16 as i64).max(1);
    let mut comb = vec![0i64; hc * hc];
    let mut col_sum = vec![0i64; hc];

    for i in 0..n_tokens {
        let m_row = &mixes[i * mix_hc..(i + 1) * mix_hc];
        for j in 0..hc {
            let z0 = (q16_mul_tie_even(m_row[j], scale[0]) as i64) + (base[j] as i64);
            let ez0 = exp_neg_q16(z0.abs().min(i32::MAX as i64) as i32) as i64;
            let sig0 = if z0 >= 0 {
                (Q16_ONE * Q16_ONE) / (Q16_ONE + ez0)
            } else {
                (ez0 * Q16_ONE) / (Q16_ONE + ez0)
            };
            pre_out[i * hc + j] = clamp_i32_from_i128((sig0 + eps) as i128);

            let z1 = (q16_mul_tie_even(m_row[hc + j], scale[1]) as i64) + (base[hc + j] as i64);
            let ez1 = exp_neg_q16(z1.abs().min(i32::MAX as i64) as i32) as i64;
            let sig1 = if z1 >= 0 {
                (Q16_ONE * Q16_ONE) / (Q16_ONE + ez1)
            } else {
                (ez1 * Q16_ONE) / (Q16_ONE + ez1)
            };
            post_out[i * hc + j] = clamp_i32_from_i128((2 * sig1) as i128);
        }

        for j in 0..hc {
            let mut rmax = i64::MIN;
            for k in 0..hc {
                let idx = 2 * hc + j * hc + k;
                let z = (q16_mul_tie_even(m_row[idx], scale[2]) as i64) + (base[idx] as i64);
                comb[j * hc + k] = z;
                if z > rmax {
                    rmax = z;
                }
            }
            let mut rsum: i64 = 0;
            for k in 0..hc {
                let diff = (rmax - comb[j * hc + k]).clamp(0, i32::MAX as i64) as i32;
                let ev = exp_neg_q16(diff) as i64;
                comb[j * hc + k] = ev;
                rsum += ev;
            }
            let denom = rsum.max(1);
            for k in 0..hc {
                comb[j * hc + k] = (comb[j * hc + k] * Q16_ONE) / denom + eps;
            }
        }

        for _ in 0..sinkhorn_iters {
            for k in 0..hc {
                let mut csum: i64 = 0;
                for j in 0..hc {
                    csum += comb[j * hc + k];
                }
                col_sum[k] = (csum + eps).max(1);
            }
            for j in 0..hc {
                for k in 0..hc {
                    comb[j * hc + k] = (comb[j * hc + k] * Q16_ONE) / col_sum[k];
                }
            }
            for j in 0..hc {
                let mut rsum: i64 = 0;
                for k in 0..hc {
                    rsum += comb[j * hc + k];
                }
                let denom = (rsum + eps).max(1);
                for k in 0..hc {
                    comb[j * hc + k] = (comb[j * hc + k] * Q16_ONE) / denom;
                }
            }
        }

        for idx in 0..(hc * hc) {
            comb_out[i * hc * hc + idx] = clamp_i32_from_i128(comb[idx] as i128);
        }
    }
    0
}

/// B5 Canonical Q16.16 signed multiplication with round-half-to-even + i32 saturation.
/// Bit-identical across Python, C11/AVX2, zero-import WASM, Rust, WGSL, and Verilog-2001.
#[no_mangle]
pub extern "C" fn vld_q16_mul_tie_even(a: i32, b: i32) -> i32 {
    let neg = (a < 0) != (b < 0);
    let ua = (a as i64).unsigned_abs();
    let ub = (b as i64).unsigned_abs();
    let prod = ua * ub;
    let mut q = prod >> 16;
    let rem = prod & 0xFFFF;
    if rem > 0x8000 || (rem == 0x8000 && (q & 1) == 1) {
        q += 1;
    }
    if neg {
        if q >= 0x8000_0000 {
            return i32::MIN;
        }
        -(q as i32)
    } else {
        if q >= 0x7FFF_FFFF {
            return i32::MAX;
        }
        q as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_float_bilinear_periodic_matvec_q16() {
        let x = [65536i32, 65536, 65536, 65536]; // [1, 1, 1, 1] in Q16.16
        let orbit = [65536i32, 0]; // [1, 0]
        let mut out = [0i32; 2];
        let rc = unsafe {
            vld_bilinear_periodic_matvec_q16(
                2, 4, 65536, 0, 0, 0, orbit.as_ptr(), 2, 1, x.as_ptr(), out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        // s0=4, alpha=1 -> 4; orbit contributes 2 -> total 6 in Q16.16
        assert_eq!(out[0], 6 * 65536);
        assert_eq!(out[1], 6 * 65536);
    }

    #[test]
    fn test_zero_float_rms_norm_q16() {
        let x = [65536i32, 65536, 65536, 65536];
        let w = [65536i32, 65536, 65536, 65536];
        let mut out = [0i32; 4];
        let rc = unsafe { vld_rms_norm_q16(1, 4, x.as_ptr(), w.as_ptr(), 0, out.as_mut_ptr()) };
        assert_eq!(rc, 0);
        assert_eq!(out, [65536, 65536, 65536, 65536]);
    }

    #[test]
    fn test_zero_float_dequant_f8_e4m3_ue8m0_block_q16() {
        // E4M3 0x38 = sign 0, exp 7 (2^0), man 0 => +1.0; UE8M0 127 => 2^0 = 1.0 => +65536 in Q16.16
        // E4M3 0xB8 => -1.0 => -65536; E4M3 0x7F => NaN must fail closed (-2)
        let w = [0x38u8, 0xB8u8];
        let s = [127u8];
        let mut out = [0i32; 2];
        let rc = unsafe {
            vld_dequant_f8_e4m3_ue8m0_block_q16(1, 2, 1, 2, w.as_ptr(), s.as_ptr(), 1, out.as_mut_ptr())
        };
        assert_eq!(rc, 0);
        assert_eq!(out, [65536, -65536]);

        let w_nan = [0x7Fu8, 0x38u8];
        let rc_nan = unsafe {
            vld_dequant_f8_e4m3_ue8m0_block_q16(1, 2, 1, 2, w_nan.as_ptr(), s.as_ptr(), 1, out.as_mut_ptr())
        };
        assert_eq!(rc_nan, -2);
    }

    #[test]
    fn test_zero_float_sinkhorn_birkhoff_q16() {
        let hc = 2usize;
        let mixes = [0i32; 8];
        let scale = [65536i32; 3];
        let base = [0i32; 8];
        let mut pre = [0i32; 2];
        let mut post = [0i32; 2];
        let mut comb = [0i32; 4];
        let rc = unsafe {
            vld_sinkhorn_birkhoff_q16(
                1,
                hc,
                4,
                1,
                mixes.as_ptr(),
                scale.as_ptr(),
                base.as_ptr(),
                pre.as_mut_ptr(),
                post.as_mut_ptr(),
                comb.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        // Symmetric zero logits -> uniform doubly-stochastic [0.5, 0.5; 0.5, 0.5] in Q16.16
        for &v in &comb {
            assert!((v - 32768).abs() <= 4, "expected ~32768, got {}", v);
        }
    }
}
