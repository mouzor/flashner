//! Thin zero-NumPy PyO3 extension module (`_flash_engine`) backing `src/flashner/`.
//!
//! Releases the Python GIL via `py.allow_threads(...)` across all inference calls and
//! loads zero external ML or array libraries.

use std::path::PathBuf;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

use crate::kernels::KernelKind;
use crate::layers::InferMode;
use crate::{verify_all_kernels_self_test, FlashEngine};

fn parse_label_mask(labels: Option<&Bound<'_, PyAny>>, cfg_labels: &[String]) -> PyResult<u32> {
    let Some(lbls) = labels else {
        return Ok(0x7);
    };
    if lbls.is_none() {
        return Ok(0x7);
    }
    let mut mask = 0u32;
    for item in lbls.try_iter()? {
        let raw = item?.extract::<String>()?;
        let norm = if raw.eq_ignore_ascii_case("PERSON") {
            "PER"
        } else {
            raw.as_str()
        };
        if let Some(pos) = cfg_labels.iter().position(|c| c.eq_ignore_ascii_case(norm)) {
            mask |= 1u32 << pos;
        }
    }
    Ok(mask)
}

#[pyclass(name = "NativeFlashEngine")]
pub struct PyFlashEngine {
    inner: FlashEngine,
}

#[pymethods]
impl PyFlashEngine {
    #[new]
    #[pyo3(signature = (model_path, num_threads = 4))]
    pub fn new(model_path: PathBuf, num_threads: usize) -> PyResult<Self> {
        let resolved = if model_path.is_dir() {
            let p1 = model_path.join("flashner.fln");
            if p1.exists() {
                p1
            } else {
                let mut found = None;
                if let Ok(rd) = std::fs::read_dir(&model_path) {
                    for ent in rd.flatten() {
                        if ent.path().extension().and_then(|s| s.to_str()) == Some("fln") {
                            found = Some(ent.path());
                            break;
                        }
                    }
                }
                found.unwrap_or(p1)
            }
        } else {
            model_path
        };

        let inner = FlashEngine::open(&resolved, num_threads).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[getter]
    pub fn active_kernel(&self) -> &'static str {
        self.inner.active_kernel().name()
    }

    #[getter]
    pub fn num_threads(&self) -> usize {
        self.inner.num_threads()
    }

    #[getter]
    pub fn labels(&self) -> Vec<String> {
        self.inner.labels().to_vec()
    }

    #[getter]
    pub fn file_size_bytes(&self) -> usize {
        self.inner.file_size_bytes()
    }

    pub fn set_kernel(&self, name: &str) -> PyResult<()> {
        let kind = match name.trim().to_ascii_lowercase().as_str() {
            "auto" => KernelKind::Auto,
            "scalar" | "scalar_ref" => KernelKind::ScalarRef,
            "avx2" => KernelKind::Avx2,
            "avx2vnni" | "avxvnni" | "vnni" => KernelKind::Avx2Vnni,
            "avx512vnni" | "avx512" => KernelKind::Avx512Vnni,
            "tmac" | "tmac_lut4" | "lut4" => KernelKind::TmacLut4,
            other => return Err(PyValueError::new_err(format!("Unknown kernel '{other}'"))),
        };
        self.inner.set_kernel(kind).map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (text, labels = None, mode = "pii"))]
    pub fn predict<'py>(
        &self,
        py: Python<'py>,
        text: &str,
        labels: Option<&Bound<'py, PyAny>>,
        mode: &str,
    ) -> PyResult<Bound<'py, PyList>> {
        let mask = parse_label_mask(labels, self.inner.labels())?;
        let imode = InferMode::from_str_opt(Some(mode)).map_err(PyValueError::new_err)?;
        let spans = py.allow_threads(|| self.inner.predict_text(text, mask, imode));

        let label_names = self.inner.labels();
        let out = PyList::empty(py);
        for sp in spans {
            let lname = &label_names[sp.label_id as usize];
            let tup = (sp.start_char, sp.end_char, lname.as_str(), sp.score).into_pyobject(py)?;
            out.append(tup)?;
        }
        Ok(out)
    }

    #[pyo3(signature = (texts, labels = None, mode = "pii"))]
    pub fn predict_texts<'py>(
        &self,
        py: Python<'py>,
        texts: &Bound<'py, PyAny>,
        labels: Option<&Bound<'py, PyAny>>,
        mode: &str,
    ) -> PyResult<Bound<'py, PyList>> {
        let mask = parse_label_mask(labels, self.inner.labels())?;
        let imode = InferMode::from_str_opt(Some(mode)).map_err(PyValueError::new_err)?;

        let hint = texts.len().unwrap_or(0);
        let mut py_strs: Vec<Bound<'py, PyString>> = Vec::with_capacity(hint);
        for item in texts.try_iter()? {
            py_strs.push(item?.downcast_into::<PyString>()?);
        }

        let mut str_refs: Vec<&str> = Vec::with_capacity(py_strs.len());
        for ps in &py_strs {
            str_refs.push(ps.to_str()?);
        }

        let batch_spans = py.allow_threads(|| self.inner.predict_batch(&str_refs, mask, imode));
        let label_names = self.inner.labels();

        let py_labels: Vec<Bound<'py, PyString>> =
            label_names.iter().map(|s| PyString::new(py, s)).collect();

        let outer = PyList::empty(py);
        for doc_spans in batch_spans {
            if doc_spans.is_empty() {
                outer.append(PyList::empty(py))?;
                continue;
            }
            let inner_list = PyList::empty(py);
            for sp in doc_spans {
                let tup = PyTuple::new(
                    py,
                    [
                        sp.start_char.into_pyobject(py)?.into_any(),
                        sp.end_char.into_pyobject(py)?.into_any(),
                        py_labels[sp.label_id as usize].clone().into_any(),
                        sp.score.into_pyobject(py)?.into_any(),
                    ],
                )?;
                inner_list.append(tup)?;
            }
            outer.append(inner_list)?;
        }
        Ok(outer)
    }

    #[pyo3(signature = (text, labels = None, mode = "pii"))]
    pub fn predict_long_text<'py>(
        &self,
        py: Python<'py>,
        text: &str,
        labels: Option<&Bound<'py, PyAny>>,
        mode: &str,
    ) -> PyResult<Bound<'py, PyList>> {
        let mask = parse_label_mask(labels, self.inner.labels())?;
        let imode = InferMode::from_str_opt(Some(mode)).map_err(PyValueError::new_err)?;
        let spans = py.allow_threads(|| self.inner.predict_long_text(text, mask, imode));

        let label_names = self.inner.labels();
        let py_labels: Vec<Bound<'py, PyString>> =
            label_names.iter().map(|s| PyString::new(py, s)).collect();

        let out = PyList::empty(py);
        for sp in spans {
            let tup = PyTuple::new(
                py,
                [
                    sp.start_char.into_pyobject(py)?.into_any(),
                    sp.end_char.into_pyobject(py)?.into_any(),
                    py_labels[sp.label_id as usize].clone().into_any(),
                    sp.score.into_pyobject(py)?.into_any(),
                ],
            )?;
            out.append(tup)?;
        }
        Ok(out)
    }

    /// Return exact chunk potentials (`scout_logit`, `psi_o`, `psi_span_width0`) for parity checks.
    #[pyo3(signature = (texts, mode = "pii"))]
    pub fn debug_potentials<'py>(
        &self,
        py: Python<'py>,
        texts: Vec<String>,
        mode: &str,
    ) -> PyResult<Bound<'py, PyList>> {
        let imode = InferMode::from_str_opt(Some(mode)).map_err(PyValueError::new_err)?;
        let dbg_list = py.allow_threads(|| {
            texts
                .iter()
                .map(|t| self.inner.debug_first_chunk(t, imode))
                .collect::<Vec<_>>()
        });

        let out = PyList::empty(py);
        for d in dbg_list {
            let dict = PyDict::new(py);
            dict.set_item("valid_len", d.valid_len)?;
            dict.set_item("scout_logit", d.scout_logit)?;
            dict.set_item("psi_o", d.psi_o)?;
            let w0: Vec<Vec<f32>> = d
                .psi_span_width0
                .into_iter()
                .map(|arr| vec![arr[0], arr[1], arr[2]])
                .collect();
            let w1: Vec<Vec<f32>> = d
                .psi_span_width1
                .into_iter()
                .map(|arr| vec![arr[0], arr[1], arr[2]])
                .collect();
            dict.set_item("psi_span_width0", w0)?;
            dict.set_item("psi_span_width1", w1)?;
            out.append(dict)?;
        }
        Ok(out)
    }
}

#[pyfunction]
pub fn verify_kernels(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let report = verify_all_kernels_self_test();
    let d = PyDict::new(py);
    d.set_item("passed", report.i32_errors == 0)?;
    d.set_item("i32_errors", report.i32_errors)?;
    d.set_item("tested_shapes", report.tested_shapes)?;
    d.set_item("tested_backends", report.tested_backends)?;
    Ok(d)
}

#[pymodule]
pub fn _flash_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFlashEngine>()?;
    m.add_function(wrap_pyfunction!(verify_kernels, m)?)?;
    Ok(())
}
