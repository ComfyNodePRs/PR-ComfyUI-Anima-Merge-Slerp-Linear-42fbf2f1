//! Merge one weight tensor of two models: `out = c1 * a + c2 * b`.
//! [`plan`] chooses the coefficients, [`evaluate`] computes the tensor.
//!
//! Each side is a [`Sum`]: a linear combination of source tensors. A merge of
//! merges is therefore evaluated from the original weights, without rounding any
//! intermediate result.
//!
//! All arithmetic is `f64` on the CPU. Work is split into fixed-size chunks and
//! reductions are summed in a fixed order, so results are bit-identical across
//! thread counts, instruction sets and operating systems.

mod float;

pub use float::{DType, load, store};

use rayon::prelude::*;

/// Elements per parallel work item. Small enough for the scratch buffers (on the
/// stack of the leaf functions) to stay in cache.
const CHUNK: usize = 1 << 12;
/// Independent accumulators, so that reductions vectorise without reordering.
const LANES: usize = 8;

/// Tensors smaller than this are always merged linearly.
pub const MIN_SLERP_ELEMENTS: usize = 64;
/// Above this |cos θ| (nearly parallel or anti-parallel) linear interpolation is used.
pub const DOT_THRESHOLD: f64 = 0.9995;
/// Below this L2 norm a tensor has no meaningful direction.
pub const MIN_NORM: f64 = 1e-6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Linear,
    Slerp,
}

/// How a tensor was actually merged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    CopyModel1,
    CopyModel2,
    Slerp,
    Linear,
    /// Slerp requested, but the tensor is 1-D or tiny.
    LinearSmall,
    /// Slerp requested, but the directions are (anti-)parallel.
    LinearParallel,
    /// Slerp requested, but one tensor is (almost) zero.
    LinearZeroNorm,
    /// Slerp requested, but a source holds NaN or Inf.
    LinearNonFinite,
    /// Slerp requested, but its result does not fit in the target type.
    LinearOverflow,
}

impl Method {
    pub fn name(self) -> &'static str {
        match self {
            Self::CopyModel1 => "copy_model1",
            Self::CopyModel2 => "copy_model2",
            Self::Slerp => "slerp",
            Self::Linear => "linear",
            Self::LinearSmall => "linear_small",
            Self::LinearParallel => "linear_parallel",
            Self::LinearZeroNorm => "linear_zero_norm",
            Self::LinearNonFinite => "linear_non_finite",
            Self::LinearOverflow => "linear_overflow",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NonFinite {
    pub nan: u64,
    pub inf: u64,
}

impl NonFinite {
    fn add(self, other: Self) -> Self {
        Self {
            nan: self.nan + other.nan,
            inf: self.inf + other.inf,
        }
    }

    pub fn any(self) -> bool {
        self.nan + self.inf > 0
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Report {
    pub method: Method,
    pub model1: NonFinite,
    pub model2: NonFinite,
    /// Coefficients that were applied: `out = c1 * a + c2 * b`.
    pub c1: f64,
    pub c2: f64,
}

/// A read-only tensor: raw bytes (aligned for `dtype`) and their element type.
#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    pub bytes: &'a [u8],
    pub dtype: DType,
}

impl Tensor<'_> {
    pub fn len(&self) -> usize {
        self.bytes.len() / self.dtype.size()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    fn check(&self) -> Result<(), String> {
        let size = self.dtype.size();
        if !self.bytes.len().is_multiple_of(size)
            || !(self.bytes.as_ptr() as usize).is_multiple_of(size)
        {
            return Err(format!(
                "buffer of {} bytes is not a valid {:?} tensor",
                self.bytes.len(),
                self.dtype
            ));
        }
        Ok(())
    }
}

/// One term of a [`Sum`].
#[derive(Clone, Copy)]
pub struct Term<'a> {
    pub coef: f64,
    pub tensor: Tensor<'a>,
}

/// `coef_0 * tensor_0 + coef_1 * tensor_1 + ...`, evaluated in `f64`.
/// A single term with coefficient 1.0 is that tensor, unchanged.
#[derive(Clone, Copy)]
pub struct Sum<'a> {
    pub terms: &'a [Term<'a>],
}

impl Sum<'_> {
    /// Number of elements. Valid after `check`.
    pub fn len(&self) -> usize {
        self.terms.first().map_or(0, |t| t.tensor.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn check(&self) -> Result<(), String> {
        if self.terms.is_empty() {
            return Err("a sum needs at least one term".into());
        }
        for term in self.terms {
            term.tensor.check()?;
            if term.tensor.len() != self.len() {
                return Err(format!(
                    "tensor sizes differ: {} and {} elements",
                    self.len(),
                    term.tensor.len()
                ));
            }
            if !term.coef.is_finite() {
                return Err(format!("coefficient is not finite: {}", term.coef));
            }
        }
        Ok(())
    }

    fn is_identity(&self) -> bool {
        self.terms.len() == 1 && self.terms[0].coef == 1.0
    }

    #[inline(always)]
    fn load(&self, start: usize, out: &mut [f64]) {
        let first = &self.terms[0];
        load(first.tensor.bytes, first.tensor.dtype, start, out);
        if first.coef != 1.0 {
            for v in out.iter_mut() {
                *v *= first.coef;
            }
        }
        if self.terms.len() > 1 {
            let mut buf = [0.0f64; CHUNK];
            let buf = &mut buf[..out.len()];
            for term in &self.terms[1..] {
                load(term.tensor.bytes, term.tensor.dtype, start, buf);
                for (v, &x) in out.iter_mut().zip(buf.iter()) {
                    *v += term.coef * x;
                }
            }
        }
    }
}

/// Compile `$body` also for wider x86 vector units and pick one at run time.
/// No fused multiply-add is introduced, so all variants give identical bits.
macro_rules! multiversion {
    (fn $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty $body:block) => {
        fn $name($($arg: $ty),*) -> $ret {
            #[inline(always)]
            fn imp($($arg: $ty),*) -> $ret $body

            // Every variant stays a function of its own. These bodies hold large
            // buffers on the stack; inlined into rayon's recursive splitting they
            // would take that much stack at every level and overflow it.
            #[inline(never)]
            fn baseline($($arg: $ty),*) -> $ret {
                imp($($arg),*)
            }

            #[cfg(target_arch = "x86_64")]
            {
                #[inline(never)]
                #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,f16c")]
                unsafe fn avx512($($arg: $ty),*) -> $ret {
                    imp($($arg),*)
                }
                #[inline(never)]
                #[target_feature(enable = "avx2,f16c")]
                unsafe fn avx2($($arg: $ty),*) -> $ret {
                    imp($($arg),*)
                }
                if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c") {
                    // SAFETY: the required CPU features were just detected
                    return unsafe {
                        if std::arch::is_x86_feature_detected!("avx512f")
                            && std::arch::is_x86_feature_detected!("avx512bw")
                            && std::arch::is_x86_feature_detected!("avx512vl")
                        {
                            avx512($($arg),*)
                        } else {
                            avx2($($arg),*)
                        }
                    };
                }
            }
            baseline($($arg),*)
        }
    };
}

#[derive(Clone, Copy, Default)]
struct Scan {
    non_finite: NonFinite,
    max_abs: f64,
}

impl Scan {
    fn join(self, other: Self) -> Self {
        Self {
            non_finite: self.non_finite.add(other.non_finite),
            max_abs: self.max_abs.max(other.max_abs),
        }
    }
}

/// Independent lanes, so that the loop vectorises.
#[inline(always)]
fn scan_values(values: &[f64]) -> Scan {
    let (mut nan, mut inf, mut max) = ([0u64; LANES], [0u64; LANES], [0.0f64; LANES]);
    let mut add = |l: usize, v: f64| {
        let a = v.abs();
        nan[l] += v.is_nan() as u64;
        inf[l] += (a == f64::INFINITY) as u64;
        let finite = if a < f64::INFINITY { a } else { 0.0 };
        max[l] = if finite > max[l] { finite } else { max[l] };
    };
    let (blocks, rest) = values.as_chunks::<LANES>();
    for block in blocks {
        for (l, &v) in block.iter().enumerate() {
            add(l, v);
        }
    }
    for (l, &v) in rest.iter().enumerate() {
        add(l, v);
    }
    Scan {
        non_finite: NonFinite {
            nan: nan.iter().sum(),
            inf: inf.iter().sum(),
        },
        max_abs: max.into_iter().fold(0.0, f64::max),
    }
}

/// Sums of squares and the dot product of two buffers scaled by `inv_a`, `inv_b`.
/// `x` and `y` are zero beyond `len`.
#[inline(always)]
fn dot_values(x: &[f64; CHUNK], y: &[f64; CHUNK], len: usize, inv_a: f64, inv_b: f64) -> [f64; 3] {
    let (mut aa, mut bb, mut ab) = ([0.0f64; LANES], [0.0f64; LANES], [0.0f64; LANES]);
    // the unused tail of the zero-initialised buffers adds nothing
    for i in (0..len.next_multiple_of(LANES).min(CHUNK)).step_by(LANES) {
        for l in 0..LANES {
            let (p, q) = (x[i + l] * inv_a, y[i + l] * inv_b);
            aa[l] += p * p;
            bb[l] += q * q;
            ab[l] += p * q;
        }
    }
    [aa.iter().sum(), bb.iter().sum(), ab.iter().sum()]
}

multiversion! {
    fn scan_chunk(sum: Sum<'_>, start: usize, len: usize) -> Scan {
        let mut buf = [0.0f64; CHUNK];
        sum.load(start, &mut buf[..len]);
        scan_values(&buf[..len])
    }
}

multiversion! {
    fn dot_chunk(a: Sum<'_>, b: Sum<'_>, start: usize, len: usize, inv_a: f64, inv_b: f64) -> [f64; 3] {
        let (mut x, mut y) = ([0.0f64; CHUNK], [0.0f64; CHUNK]);
        a.load(start, &mut x[..len]);
        b.load(start, &mut y[..len]);
        dot_values(&x, &y, len, inv_a, inv_b)
    }
}

multiversion! {
    fn stats_chunk(a: Sum<'_>, b: Sum<'_>, start: usize, len: usize) -> (Scan, Scan, [f64; 3]) {
        let (mut x, mut y) = ([0.0f64; CHUNK], [0.0f64; CHUNK]);
        a.load(start, &mut x[..len]);
        b.load(start, &mut y[..len]);
        (scan_values(&x[..len]), scan_values(&y[..len]), dot_values(&x, &y, len, 1.0, 1.0))
    }
}

multiversion! {
    fn peak_chunk(a: Sum<'_>, b: Sum<'_>, start: usize, len: usize, c1: f64, c2: f64) -> f64 {
        let (mut x, mut y) = ([0.0f64; CHUNK], [0.0f64; CHUNK]);
        a.load(start, &mut x[..len]);
        b.load(start, &mut y[..len]);
        let mut peak = 0.0f64;
        for i in 0..len {
            let v = (c1 * x[i] + c2 * y[i]).abs();
            if v > peak {
                peak = v;
            }
        }
        peak
    }
}

multiversion! {
    fn sum_chunk(sum: Sum<'_>, start: usize, out: &mut [u8], dtype: DType) -> (Scan, u64) {
        let len = out.len() / dtype.size();
        let mut x = [0.0f64; CHUNK];
        sum.load(start, &mut x[..len]);
        let scan = scan_values(&x[..len]);
        (scan, store(out, dtype, &mut x[..len]))
    }
}

/// `(start, len)` of every chunk of an `n`-element tensor.
fn chunks(n: usize) -> impl IndexedParallelIterator<Item = (usize, usize)> {
    (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map(move |i| (i * CHUNK, CHUNK.min(n - i * CHUNK)))
}

fn scan(sum: Sum<'_>) -> Scan {
    let parts: Vec<Scan> = chunks(sum.len())
        .map(|(s, l)| scan_chunk(sum, s, l))
        .collect();
    parts.into_iter().fold(Scan::default(), Scan::join)
}

/// Number of NaN and Inf elements of a sum.
pub fn count_non_finite(sum: Sum<'_>) -> Result<NonFinite, String> {
    sum.check()?;
    Ok(scan(sum).non_finite)
}

/// Evaluate `sum` into `out`, rounding once to `dtype`. A single source of the
/// same type with coefficient 1.0 is copied bit for bit.
/// Returns the non-finite elements of the sum and the number of clamped values.
pub fn evaluate(out: &mut [u8], dtype: DType, sum: Sum<'_>) -> Result<(NonFinite, u64), String> {
    sum.check()?;
    check_output(out, dtype, sum.len())?;
    if sum.is_identity() && dtype == sum.terms[0].tensor.dtype {
        out.copy_from_slice(sum.terms[0].tensor.bytes);
        return Ok((scan(sum).non_finite, 0));
    }
    let parts: Vec<(Scan, u64)> = out
        .par_chunks_mut(CHUNK * dtype.size())
        .enumerate()
        .map(|(i, part)| sum_chunk(sum, i * CHUNK, part, dtype))
        .collect();
    Ok(parts
        .iter()
        .fold((NonFinite::default(), 0), |(n, s), (scan, sat)| {
            (n.add(scan.non_finite), s + sat)
        }))
}

fn check_output(out: &[u8], dtype: DType, len: usize) -> Result<(), String> {
    if out.len() != len * dtype.size() || !(out.as_ptr() as usize).is_multiple_of(dtype.size()) {
        return Err(format!(
            "output of {} bytes cannot hold {} {:?} elements",
            out.len(),
            len,
            dtype
        ));
    }
    Ok(())
}

/// Power of two close to `x`, used to keep sums of squares in range exactly.
fn scale_of(x: f64) -> f64 {
    if x > 0.0 {
        f64::from_bits(x.to_bits() & 0x7FF0_0000_0000_0000).max(f64::MIN_POSITIVE)
    } else {
        1.0
    }
}

/// What [`plan`] needs to know about the two sides.
struct Stats {
    a: Scan,
    b: Scan,
    /// Scales the sums below were computed with.
    scale: (f64, f64),
    /// `|a/sa|²`, `|b/sb|²`, `(a/sa)·(b/sb)`, if wanted.
    sums: [f64; 3],
}

fn add3(total: [f64; 3], part: [f64; 3]) -> [f64; 3] {
    [total[0] + part[0], total[1] + part[1], total[2] + part[2]]
}

/// Squares of values from any type but f64 stay far inside f64's range, so one
/// pass is enough for those. f64 sources are scanned first and then scaled.
fn stats(a: Sum<'_>, b: Sum<'_>, with_dot: bool) -> Stats {
    let narrow = |sum: Sum<'_>| sum.terms.iter().all(|t| t.tensor.dtype != DType::F64);
    let single_pass = with_dot && narrow(a) && narrow(b);
    if single_pass {
        let parts: Vec<_> = chunks(a.len())
            .map(|(s, l)| stats_chunk(a, b, s, l))
            .collect();
        let start = (Scan::default(), Scan::default(), [0.0; 3]);
        let (a, b, sums) = parts
            .into_iter()
            .fold(start, |t, p| (t.0.join(p.0), t.1.join(p.1), add3(t.2, p.2)));
        return Stats {
            a,
            b,
            scale: (1.0, 1.0),
            sums,
        };
    }
    let (scan_a, scan_b) = (scan(a), scan(b));
    let scale = (scale_of(scan_a.max_abs), scale_of(scan_b.max_abs));
    let mut sums = [0.0; 3];
    if with_dot && !scan_a.non_finite.any() && !scan_b.non_finite.any() {
        let parts: Vec<[f64; 3]> = chunks(a.len())
            .map(|(s, l)| dot_chunk(a, b, s, l, 1.0 / scale.0, 1.0 / scale.1))
            .collect();
        sums = parts.into_iter().fold(sums, add3);
    }
    Stats {
        a: scan_a,
        b: scan_b,
        scale,
        sums,
    }
}

/// Coefficients of the spherical interpolation, or why it cannot be used.
fn slerp_coefficients(found: &Stats, ratio: f64) -> Result<(f64, f64), Method> {
    if found.a.non_finite.any() || found.b.non_finite.any() {
        return Err(Method::LinearNonFinite);
    }
    let (sa, sb) = found.scale;
    let [aa, bb, ab] = found.sums;

    let (na, nb) = (aa.sqrt(), bb.sqrt());
    if sa * na < MIN_NORM || sb * nb < MIN_NORM {
        return Err(Method::LinearZeroNorm);
    }
    // Weights v and -v are different weights: a negative cosine is not sign-flipped.
    let cos = (ab / (na * nb)).clamp(-1.0, 1.0);
    if cos.abs() > DOT_THRESHOLD {
        return Err(Method::LinearParallel);
    }
    let theta = libm::acos(cos);
    let sin = libm::sin(theta);
    // norm(b) / norm(a); working with the quotient cannot overflow where the norms would
    let q = (sb / sa) * (nb / na);
    let c1 = libm::sin(ratio * theta) / sin * (ratio + (1.0 - ratio) * q);
    let c2 = libm::sin((1.0 - ratio) * theta) / sin * (ratio / q + (1.0 - ratio));
    if c1.is_finite() && c2.is_finite() {
        Ok((c1, c2))
    } else {
        Err(Method::LinearOverflow)
    }
}

/// Decide how to merge `a` (model1) and `b` (model2): the merged weight is
/// `c1 * a + c2 * b`, to be computed with [`evaluate`]. Nothing is written here.
///
/// `ratio` is model1's share: 1.0 keeps `a`, 0.0 takes `b`. `slerp_eligible` is
/// false for tensors with fewer than two dimensions. `target` is the type the
/// result is going to be used in.
pub fn plan(
    a: Sum<'_>,
    b: Sum<'_>,
    ratio: f64,
    mode: Mode,
    slerp_eligible: bool,
    target: DType,
) -> Result<Report, String> {
    a.check()?;
    b.check()?;
    if a.len() != b.len() {
        return Err(format!(
            "tensor sizes differ: {} and {} elements",
            a.len(),
            b.len()
        ));
    }
    if !(ratio.is_finite() && (0.0..=1.0).contains(&ratio)) {
        return Err(format!(
            "ratio must be a finite number between 0.0 and 1.0, got {ratio}"
        ));
    }
    let slerp = mode == Mode::Slerp
        && ratio != 0.0
        && ratio != 1.0
        && slerp_eligible
        && a.len() >= MIN_SLERP_ELEMENTS;
    let found = stats(a, b, slerp);
    let (scan_a, scan_b) = (found.a, found.b);
    let report = |method, c1, c2| Report {
        method,
        c1,
        c2,
        model1: scan_a.non_finite,
        model2: scan_b.non_finite,
    };

    // Endpoints are plain copies: a zero coefficient drops the other side.
    if ratio == 1.0 {
        return Ok(report(Method::CopyModel1, 1.0, 0.0));
    }
    if ratio == 0.0 {
        return Ok(report(Method::CopyModel2, 0.0, 1.0));
    }
    let linear = |method| Ok(report(method, ratio, 1.0 - ratio));
    if mode == Mode::Linear {
        return linear(Method::Linear);
    }
    if !slerp {
        return linear(Method::LinearSmall);
    }
    let (s1, s2) = match slerp_coefficients(&found, ratio) {
        Ok(found) => found,
        Err(reason) => return linear(reason),
    };
    // the interpolated norm can push single elements past the type's range
    let limit = target.overflow_threshold();
    let bound = s1 * scan_a.max_abs + s2 * scan_b.max_abs;
    let may_overflow = bound.is_nan() || bound >= limit.min(f64::MAX);
    if may_overflow {
        let peaks: Vec<f64> = chunks(a.len())
            .map(|(s, l)| peak_chunk(a, b, s, l, s1, s2))
            .collect();
        if peaks.into_iter().any(|p| p >= limit) {
            return linear(Method::LinearOverflow);
        }
    }
    Ok(report(Method::Slerp, s1, s2))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn term(v: &[f64], coef: f64) -> Term<'_> {
        Term {
            coef,
            tensor: Tensor {
                bytes: bytemuck::cast_slice(v),
                dtype: DType::F64,
            },
        }
    }

    /// plan + evaluate, the way the nodes use the two.
    fn run(a: &[f64], b: &[f64], ratio: f64, mode: Mode) -> (Vec<f64>, Report) {
        let (x, y) = ([term(a, 1.0)], [term(b, 1.0)]);
        let report = plan(
            Sum { terms: &x },
            Sum { terms: &y },
            ratio,
            mode,
            true,
            DType::F64,
        )
        .unwrap();
        let terms: Vec<_> = [term(a, report.c1), term(b, report.c2)]
            .into_iter()
            .filter(|t| t.coef != 0.0)
            .collect();
        let mut out = vec![0.0f64; a.len()];
        evaluate(
            bytemuck::cast_slice_mut(&mut out),
            DType::F64,
            Sum { terms: &terms },
        )
        .unwrap();
        (out, report)
    }

    fn norm(v: &[f64]) -> f64 {
        v.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    fn wave(n: usize, k: f64) -> Vec<f64> {
        (0..n).map(|i| (i as f64 * k).sin() * 0.02).collect()
    }

    #[test]
    fn slerp_interpolates_the_norm() {
        let (a, b) = (wave(100_003, 0.7), wave(100_003, 1.9));
        let (out, report) = run(&a, &b, 0.3, Mode::Slerp);
        assert_eq!(report.method, Method::Slerp);
        let want = 0.3 * norm(&a) + 0.7 * norm(&b);
        assert!((norm(&out) - want).abs() < 1e-9 * want);
    }

    #[test]
    fn endpoints_are_exact_even_next_to_infinity() {
        let (mut a, b) = (wave(200, 0.7), wave(200, 1.9));
        a[0] = f64::INFINITY;
        a[1] = f64::NAN;
        let (out, report) = run(&a, &b, 0.0, Mode::Slerp);
        assert_eq!(out, b);
        assert_eq!(report.model1, NonFinite { nan: 1, inf: 1 });
    }

    #[test]
    fn extreme_magnitudes_do_not_overflow_the_statistics() {
        let a: Vec<f64> = wave(5000, 0.7).iter().map(|x| x * 1e300).collect();
        let b: Vec<f64> = wave(5000, 1.9).iter().map(|x| x * 1e300).collect();
        let (out, report) = run(&a, &b, 0.5, Mode::Slerp);
        assert_eq!(report.method, Method::Slerp);
        assert!(out.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn results_do_not_depend_on_the_thread_count() {
        let (a, b) = (wave(300_001, 0.7), wave(300_001, 1.9));
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let many = rayon::ThreadPoolBuilder::new()
            .num_threads(7)
            .build()
            .unwrap();
        assert_eq!(
            one.install(|| run(&a, &b, 0.37, Mode::Slerp).0),
            many.install(|| run(&a, &b, 0.37, Mode::Slerp).0)
        );
    }
}
