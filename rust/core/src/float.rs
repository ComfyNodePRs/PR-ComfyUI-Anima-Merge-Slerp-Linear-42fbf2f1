//! Element types and exact conversions.
//!
//! Every value is widened to `f64` (lossless for all supported types), the
//! arithmetic is done in `f64`, and the result is rounded **once**, to the
//! nearest value of the target type with ties to even.

use half::{
    f16,
    slice::{HalfBitsSliceExt, HalfFloatSliceExt},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F64,
    F32,
    F16,
    BF16,
    /// 8-bit float, 4 exponent and 3 mantissa bits, no infinity (torch.float8_e4m3fn).
    E4M3,
    /// 8-bit float, 5 exponent and 2 mantissa bits (torch.float8_e5m2).
    E5M2,
}

impl DType {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "f64" => Self::F64,
            "f32" => Self::F32,
            "f16" => Self::F16,
            "bf16" => Self::BF16,
            "e4m3fn" => Self::E4M3,
            "e5m2" => Self::E5M2,
            _ => return None,
        })
    }

    pub const fn size(self) -> usize {
        match self {
            Self::F64 => 8,
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::E4M3 | Self::E5M2 => 1,
        }
    }

    /// Largest finite value.
    pub fn max_finite(self) -> f64 {
        match self {
            Self::F64 => f64::MAX,
            Self::F32 => f32::MAX as f64,
            Self::F16 => 65504.0,
            Self::BF16 => (2.0 - pow2(-7)) * pow2(127),
            Self::E4M3 => 448.0,
            Self::E5M2 => 57344.0,
        }
    }

    /// Magnitudes at or above this do not round to a finite value.
    pub fn overflow_threshold(self) -> f64 {
        match self {
            Self::F64 => f64::INFINITY,
            Self::F32 => (2.0 - pow2(-24)) * pow2(127),
            Self::F16 => 65520.0,
            Self::BF16 => (2.0 - pow2(-8)) * pow2(127),
            Self::E4M3 => 464.0,
            Self::E5M2 => 61440.0,
        }
    }
}

/// 2^e for e in the normal `f64` exponent range.
fn pow2(e: i32) -> f64 {
    f64::from_bits(((1023 + e) as u64) << 52)
}

// ------------------------------------------------------------------ decoding

/// Decode an 8-bit float.
fn decode_fp8(bits: u8, dtype: DType) -> f64 {
    let (mant_bits, bias) = if dtype == DType::E4M3 {
        (3, 7)
    } else {
        (2, 15)
    };
    let sign = if bits & 0x80 != 0 { -1.0 } else { 1.0 };
    let magnitude = bits & 0x7F;
    let exp = (magnitude >> mant_bits) as i32;
    let mant = (magnitude & ((1 << mant_bits) - 1)) as f64;
    match dtype {
        DType::E4M3 if magnitude == 0x7F => return f64::NAN.copysign(sign),
        DType::E5M2 if exp == 31 => {
            return if mant == 0.0 {
                sign * f64::INFINITY
            } else {
                f64::NAN.copysign(sign)
            };
        }
        _ => {}
    }
    let unit = (1 << mant_bits) as f64;
    if exp == 0 {
        sign * (mant / unit) * pow2(1 - bias)
    } else {
        sign * (1.0 + mant / unit) * pow2(exp - bias)
    }
}

/// Widen `out.len()` elements starting at element `start` of `bytes` to `f64`.
///
/// `bytes` must be aligned for `dtype`.
#[inline(always)]
pub fn load(bytes: &[u8], dtype: DType, start: usize, out: &mut [f64]) {
    let n = out.len();
    let raw = &bytes[start * dtype.size()..(start + n) * dtype.size()];
    match dtype {
        DType::F64 => out.copy_from_slice(bytemuck::cast_slice(raw)),
        DType::F32 => {
            for (o, &v) in out.iter_mut().zip(bytemuck::cast_slice::<u8, f32>(raw)) {
                *o = v as f64;
            }
        }
        DType::F16 => {
            let bits: &[u16] = bytemuck::cast_slice(raw);
            bits.reinterpret_cast::<f16>().convert_to_f64_slice(out);
        }
        DType::BF16 => {
            for (o, &v) in out.iter_mut().zip(bytemuck::cast_slice::<u8, u16>(raw)) {
                *o = f32::from_bits((v as u32) << 16) as f64;
            }
        }
        DType::E4M3 | DType::E5M2 => {
            for (o, &v) in out.iter_mut().zip(raw) {
                *o = decode_fp8(v, dtype);
            }
        }
    }
}

// ------------------------------------------------------------------ encoding

/// `f64` to `f32` with round-to-odd. A following nearest-even rounding to a
/// format with at least two fewer mantissa bits is then exact (no double rounding).
///
/// Written without branches so that loops over it vectorise, like the two below.
#[inline(always)]
fn to_odd_f32(v: f64) -> f32 {
    let f = v as f32;
    let back = f as f64;
    let bits = f.to_bits();
    // inexact (and not NaN) with an even last bit: step one unit toward v
    let adjust = (back != v) & !v.is_nan() & (bits & 1 == 0);
    let step = if back.abs() < v.abs() { 1 } else { u32::MAX };
    f32::from_bits(bits.wrapping_add(if adjust { step } else { 0 }))
}

/// Keep finite values finite: anything that would round to infinity becomes the
/// largest finite value. Returns the value and whether that changed its rounding.
#[inline(always)]
fn saturate(v: f64, max: f64, threshold: f64) -> (f64, bool) {
    let a = v.abs();
    let finite = a < f64::INFINITY;
    let beyond = finite & (a > max);
    (
        if beyond { max.copysign(v) } else { v },
        finite & (a >= threshold),
    )
}

#[inline(always)]
fn encode_bf16(v: f64) -> u16 {
    let x = to_odd_f32(v).to_bits();
    let rounded = ((x as u64 + 0x7FFF + ((x >> 16) & 1) as u64) >> 16) as u16;
    let nan = 0x7FC0 | (((v.to_bits() >> 63) as u16) << 15);
    if v.is_nan() {
        nan
    } else {
        rounded
    }
}

/// Elements converted per step where the conversion goes through a small buffer.
const BATCH: usize = 512;

/// Round to an 8-bit float.
fn encode_fp8(v: f64, dtype: DType) -> u8 {
    let (mant_bits, bias) = if dtype == DType::E4M3 {
        (3i32, 7i32)
    } else {
        (2, 15)
    };
    let sign: u8 = if v.is_sign_negative() { 0x80 } else { 0 };
    if v.is_nan() {
        return sign | 0x7F;
    }
    if v.is_infinite() {
        // e4m3fn has no infinity
        return sign | if dtype == DType::E4M3 { 0x7F } else { 0x7C };
    }
    let a = v.abs();
    if a == 0.0 {
        return sign;
    }
    let min_exp = 1 - bias;
    let exp = (((a.to_bits() >> 52) & 0x7FF) as i32 - 1023).max(min_exp);
    let steps = (a / pow2(exp - mant_bits)).round_ties_even() as u32;
    let unit = 1u32 << mant_bits;
    let magnitude = if steps < unit {
        steps // subnormal
    } else {
        // a carry out of the mantissa moves into the exponent by itself
        (((exp + bias) as u32) << mant_bits) + (steps - unit)
    };
    sign | magnitude as u8
}

/// Round `values` to `dtype` and write them to `out` (`values.len() * dtype.size()`
/// bytes, aligned for `dtype`). Returns how many finite values were too large
/// for the type and were clamped to its largest finite value.
///
/// `values` is modified in place (clamping).
#[inline(always)]
pub fn store(out: &mut [u8], dtype: DType, values: &mut [f64]) -> u64 {
    debug_assert_eq!(out.len(), values.len() * dtype.size());
    let mut saturated = 0u64;
    if dtype != DType::F64 {
        let (max, threshold) = (dtype.max_finite(), dtype.overflow_threshold());
        for v in values.iter_mut() {
            let (clamped, hit) = saturate(*v, max, threshold);
            *v = clamped;
            saturated += hit as u64;
        }
    }
    match dtype {
        DType::F64 => out.copy_from_slice(bytemuck::cast_slice(values)),
        DType::F32 => {
            for (o, &v) in bytemuck::cast_slice_mut::<u8, f32>(out)
                .iter_mut()
                .zip(values.iter())
            {
                *o = v as f32;
            }
        }
        DType::F16 => {
            // converting whole slices uses F16C / NEON; one call per value would not
            let bits: &mut [u16] = bytemuck::cast_slice_mut(out);
            let mut narrow = [0.0f32; BATCH];
            for (part, source) in bits.chunks_mut(BATCH).zip(values.chunks(BATCH)) {
                for (n, &v) in narrow.iter_mut().zip(source) {
                    *n = to_odd_f32(v);
                }
                let halves: &mut [f16] = part.reinterpret_cast_mut();
                halves.convert_from_f32_slice(&narrow[..source.len()]);
            }
        }
        DType::BF16 => {
            for (o, &v) in bytemuck::cast_slice_mut::<u8, u16>(out)
                .iter_mut()
                .zip(values.iter())
            {
                *o = encode_bf16(v);
            }
        }
        DType::E4M3 | DType::E5M2 => {
            for (o, &v) in out.iter_mut().zip(values.iter()) {
                *o = encode_fp8(v, dtype);
            }
        }
    }
    saturated
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(bits: u32, dtype: DType) -> f64 {
        let bytes: Vec<u8> = match dtype.size() {
            1 => vec![bits as u8],
            _ => (bits as u16).to_ne_bytes().to_vec(),
        };
        // u16 storage keeps the buffer aligned
        let mut aligned = [0u16; 1];
        let view: &mut [u8] = bytemuck::cast_slice_mut(&mut aligned);
        view[..bytes.len()].copy_from_slice(&bytes);
        let mut out = [0.0];
        load(&view[..dtype.size()], dtype, 0, &mut out);
        out[0]
    }

    fn encode(v: f64, dtype: DType) -> (u32, u64) {
        let mut aligned = [0u16; 1];
        let view: &mut [u8] = bytemuck::cast_slice_mut(&mut aligned);
        let saturated = store(&mut view[..dtype.size()], dtype, &mut [v]);
        let bits = if dtype.size() == 1 {
            view[0] as u32
        } else {
            aligned[0] as u32
        };
        (bits, saturated)
    }

    /// For every finite positive value of a small format: it round-trips, the
    /// exact midpoint to its successor goes to the even one, and the neighbouring
    /// `f64` values on either side of the midpoint go to the nearer one.
    fn exhaustive(dtype: DType) {
        let sign_bit = 1u32 << (dtype.size() * 8 - 1);
        let finite: Vec<u32> = (0..sign_bit)
            .filter(|&b| decode(b, dtype).is_finite())
            .collect();
        for sign in [0, sign_bit] {
            for (i, &bits) in finite.iter().enumerate() {
                let value = decode(bits | sign, dtype);
                assert_eq!(
                    encode(value, dtype),
                    (bits | sign, 0),
                    "{dtype:?} {bits:#x}"
                );
                let Some(&next) = finite.get(i + 1) else {
                    continue;
                };
                let next_value = decode(next | sign, dtype);
                let mid = value / 2.0 + next_value / 2.0;
                let even = if bits & 1 == 0 { bits } else { next };
                assert_eq!(
                    encode(mid, dtype).0,
                    even | sign,
                    "{dtype:?} tie above {bits:#x}"
                );
                let below = f64::from_bits(mid.to_bits() - 1);
                let above = f64::from_bits(mid.to_bits() + 1);
                assert_eq!(
                    encode(below, dtype).0,
                    bits | sign,
                    "{dtype:?} below tie {bits:#x}"
                );
                assert_eq!(
                    encode(above, dtype).0,
                    next | sign,
                    "{dtype:?} above tie {bits:#x}"
                );
            }
        }
    }

    #[test]
    fn exact_rounding_f16() {
        exhaustive(DType::F16);
    }

    #[test]
    fn exact_rounding_bf16() {
        exhaustive(DType::BF16);
    }

    #[test]
    fn exact_rounding_fp8() {
        exhaustive(DType::E4M3);
        exhaustive(DType::E5M2);
    }

    #[test]
    fn overflow_is_clamped_to_the_largest_finite_value() {
        for dtype in [
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::E4M3,
            DType::E5M2,
        ] {
            let max = dtype.max_finite();
            for sign in [1.0, -1.0] {
                let below = f64::from_bits(dtype.overflow_threshold().to_bits() - 1);
                assert_eq!(
                    encode_value(sign * below, dtype),
                    (sign * max, 0),
                    "{dtype:?}"
                );
                assert_eq!(
                    encode_value(sign * dtype.overflow_threshold(), dtype),
                    (sign * max, 1),
                    "{dtype:?}"
                );
                assert_eq!(
                    encode_value(sign * 1e300, dtype),
                    (sign * max, 1),
                    "{dtype:?}"
                );
            }
        }
    }

    fn encode_value(v: f64, dtype: DType) -> (f64, u64) {
        let mut aligned = [0u64; 1];
        let view: &mut [u8] = bytemuck::cast_slice_mut(&mut aligned);
        let saturated = store(&mut view[..dtype.size()], dtype, &mut [v]);
        let mut out = [0.0];
        load(&view[..dtype.size()], dtype, 0, &mut out);
        (out[0], saturated)
    }

    #[test]
    fn non_finite_values_stay_non_finite() {
        for dtype in [
            DType::F64,
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::E4M3,
            DType::E5M2,
        ] {
            assert!(encode_value(f64::NAN, dtype).0.is_nan(), "{dtype:?}");
            let inf = encode_value(f64::INFINITY, dtype).0;
            assert!(!inf.is_finite(), "{dtype:?}");
        }
    }
}
