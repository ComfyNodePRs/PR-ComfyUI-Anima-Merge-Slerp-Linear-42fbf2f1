//! Python bindings. Tensors are passed as buffers over their CPU memory
//! (`tensor.reshape(-1).view(torch.uint8).numpy()`), so nothing is copied.

use anima_merge_core::{DType, Mode, Sum, Tensor, Term, count_non_finite, evaluate, plan};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn dtype(name: &str) -> PyResult<DType> {
    DType::parse(name).ok_or_else(|| PyValueError::new_err(format!("unsupported dtype: {name}")))
}

fn check_contiguous(buffer: &PyBuffer<u8>) -> PyResult<()> {
    if buffer.is_c_contiguous() {
        Ok(())
    } else {
        Err(PyValueError::new_err("buffer must be C-contiguous"))
    }
}

/// SAFETY: the buffer object keeps the memory alive for the duration of the call.
/// Callers must not mutate it from another thread while a function runs.
fn input(buffer: &PyBuffer<u8>) -> PyResult<&[u8]> {
    check_contiguous(buffer)?;
    if buffer.len_bytes() == 0 {
        return Ok(&[]);
    }
    Ok(unsafe { std::slice::from_raw_parts(buffer.buf_ptr() as *const u8, buffer.len_bytes()) })
}

/// Writable view of `buffer` that is guaranteed not to overlap any of `inputs`.
#[allow(clippy::mut_from_ref)]
fn output<'a>(buffer: &'a PyBuffer<u8>, inputs: &[&[u8]]) -> PyResult<&'a mut [u8]> {
    check_contiguous(buffer)?;
    if buffer.readonly() {
        return Err(PyValueError::new_err("output buffer is read-only"));
    }
    if buffer.len_bytes() == 0 {
        return Ok(&mut []);
    }
    let start = buffer.buf_ptr() as usize;
    let end = start + buffer.len_bytes();
    for other in inputs {
        let other_start = other.as_ptr() as usize;
        if start < other_start + other.len() && other_start < end {
            return Err(PyValueError::new_err(
                "output buffer overlaps an input buffer",
            ));
        }
    }
    // SAFETY: writable, contiguous, alive, and disjoint from the inputs
    Ok(unsafe { std::slice::from_raw_parts_mut(start as *mut u8, buffer.len_bytes()) })
}

/// One side of a merge as passed from Python: `[(coefficient, buffer, dtype), ...]`.
type Spec = Vec<(f64, PyBuffer<u8>, String)>;

fn terms(spec: &Spec) -> PyResult<Vec<Term<'_>>> {
    spec.iter()
        .map(|(coef, buffer, name)| {
            Ok(Term {
                coef: *coef,
                tensor: Tensor {
                    bytes: input(buffer)?,
                    dtype: dtype(name)?,
                },
            })
        })
        .collect()
}

fn sources<'a>(terms: &[Term<'a>]) -> Vec<&'a [u8]> {
    terms.iter().map(|t| t.tensor.bytes).collect()
}

/// Choose the coefficients of `c1 * a + c2 * b` (`a` = model1, `b` = model2).
///
/// Returns `(method, c1, c2, nan1, inf1, nan2, inf2)`.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn plan_merge(
    py: Python<'_>,
    a: Spec,
    b: Spec,
    ratio: f64,
    mode: &str,
    slerp_eligible: bool,
    target_dtype: &str,
) -> PyResult<(&'static str, f64, f64, u64, u64, u64, u64)> {
    let mode = match mode {
        "slerp" => Mode::Slerp,
        "linear" => Mode::Linear,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown merge_mode: {other}"
            )));
        }
    };
    let (a, b) = (terms(&a)?, terms(&b)?);
    let target = dtype(target_dtype)?;
    let report = py
        .detach(|| {
            plan(
                Sum { terms: &a },
                Sum { terms: &b },
                ratio,
                mode,
                slerp_eligible,
                target,
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok((
        report.method.name(),
        report.c1,
        report.c2,
        report.model1.nan,
        report.model1.inf,
        report.model2.nan,
        report.model2.inf,
    ))
}

/// Evaluate a linear combination into `out`. Returns `(nan, inf, saturated)`.
#[pyfunction]
fn evaluate_into(
    py: Python<'_>,
    out: PyBuffer<u8>,
    out_dtype: &str,
    sum: Spec,
) -> PyResult<(u64, u64, u64)> {
    let sum = terms(&sum)?;
    let out_dtype = dtype(out_dtype)?;
    let out = output(&out, &sources(&sum))?;
    let (found, saturated) = py
        .detach(|| evaluate(out, out_dtype, Sum { terms: &sum }))
        .map_err(PyValueError::new_err)?;
    Ok((found.nan, found.inf, saturated))
}

/// Returns `(nan, inf)` of a linear combination.
#[pyfunction]
fn non_finite(py: Python<'_>, sum: Spec) -> PyResult<(u64, u64)> {
    let sum = terms(&sum)?;
    let found = py
        .detach(|| count_non_finite(Sum { terms: &sum }))
        .map_err(PyValueError::new_err)?;
    Ok((found.nan, found.inf))
}

#[pymodule(gil_used = false)]
fn _anima_merge_core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add_function(wrap_pyfunction!(plan_merge, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_into, module)?)?;
    module.add_function(wrap_pyfunction!(non_finite, module)?)?;
    Ok(())
}
