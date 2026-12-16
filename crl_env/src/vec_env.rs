//! A batch of envs stepped and observed in one call, to keep Python overhead out of training loops.

use crate::env::{Action, Env};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

#[pyclass(name = "VecEnv", module = "crl_env")]
pub struct PyVecEnv {
    envs: Vec<Env>,
    n_in: usize,
    max_gates: usize,
    gate_cost: f64,
    solve_bonus: f64,
}

/// Rows of u64 padded to the longest one, as little-endian bytes, with each row's length.
fn padded<'py>(py: Python<'py>, rows: impl Iterator<Item = Vec<u64>>) -> (Bound<'py, PyBytes>, Vec<u32>) {
    let rows: Vec<Vec<u64>> = rows.collect();
    let width = rows.iter().map(Vec::len).max().unwrap_or(0).max(1);
    let mut bytes = Vec::with_capacity(rows.len() * width * 8);
    for row in &rows {
        for k in 0..width {
            bytes.extend_from_slice(&row.get(k).copied().unwrap_or(0).to_le_bytes());
        }
    }
    (PyBytes::new(py, &bytes), rows.iter().map(|r| r.len() as u32).collect())
}

impl PyVecEnv {
    fn env(&self, i: usize) -> PyResult<&Env> {
        self.envs.get(i).ok_or_else(|| PyIndexError::new_err(format!("env {i} out of range")))
    }
}

#[pymethods]
impl PyVecEnv {
    /// One env per entry of `targets`.
    #[new]
    #[pyo3(signature = (n_in, targets, max_gates, gate_cost = 0.05, solve_bonus = 1.0))]
    fn new(n_in: usize, targets: Vec<Vec<u64>>, max_gates: usize, gate_cost: f64, solve_bonus: f64) -> PyResult<Self> {
        let envs = targets
            .into_iter()
            .map(|t| Env::new(n_in, t, max_gates, gate_cost, solve_bonus))
            .collect::<Result<Vec<_>, _>>()
            .map_err(PyValueError::new_err)?;
        Ok(PyVecEnv { envs, n_in, max_gates, gate_cost, solve_bonus })
    }

    fn __len__(&self) -> usize {
        self.envs.len()
    }

    /// Replaces env i with a fresh one for new targets.
    fn set(&mut self, i: usize, targets: Vec<u64>) -> PyResult<()> {
        self.env(i)?;
        self.envs[i] = Env::new(self.n_in, targets, self.max_gates, self.gate_cost, self.solve_bonus).map_err(PyValueError::new_err)?;
        Ok(())
    }

    fn reset(&mut self, i: usize) -> PyResult<()> {
        self.env(i)?;
        self.envs[i].reset();
        Ok(())
    }

    /// step_index(actions[i]) on every env. Returns (rewards, done, solved, dead_end), where dead_end
    /// marks an env that is not done but has no legal action left.
    fn step(&mut self, actions: Vec<usize>) -> PyResult<(Vec<f64>, Vec<bool>, Vec<bool>, Vec<bool>)> {
        if actions.len() != self.envs.len() {
            return Err(PyValueError::new_err(format!("{} actions for {} envs", actions.len(), self.envs.len())));
        }
        let n = self.envs.len();
        let (mut rewards, mut done, mut solved, mut dead) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for (env, &k) in self.envs.iter_mut().zip(&actions) {
            let (r, d, s) = env.step_index(k).map_err(PyValueError::new_err)?;
            rewards.push(r);
            done.push(d);
            solved.push(s);
            dead.push(!d && env.legal_with_signals().is_empty());
        }
        Ok((rewards, done, solved, dead))
    }

    /// (signals, signal counts, missing targets, missing counts, candidates, candidate counts, gates used,
    /// target counts). Each table set is a [len(self), width] array of u64 as bytes, padded with 0.
    #[allow(clippy::type_complexity)]
    fn observe<'py>(
        &mut self,
        py: Python<'py>,
    ) -> (Bound<'py, PyBytes>, Vec<u32>, Bound<'py, PyBytes>, Vec<u32>, Bound<'py, PyBytes>, Vec<u32>, Vec<u32>, Vec<u32>) {
        let (sig, sig_len) = padded(py, self.envs.iter().map(|e| e.signals.clone()));
        let (miss, miss_len) = padded(py, self.envs.iter().map(Env::missing));
        let cands: Vec<Vec<u64>> = self.envs.iter_mut().map(|e| e.legal_with_signals().iter().map(|&(_, s)| s).collect()).collect();
        let (cand, cand_len) = padded(py, cands.into_iter());
        let gates = self.envs.iter().map(|e| e.netlist.len() as u32).collect();
        let n_targets = self.envs.iter().map(|e| e.targets.len() as u32).collect();
        (sig, sig_len, miss, miss_len, cand, cand_len, gates, n_targets)
    }

    fn netlist(&self, i: usize) -> PyResult<Vec<Action>> {
        Ok(self.env(i)?.netlist.clone())
    }

    fn targets(&self, i: usize) -> PyResult<Vec<u64>> {
        Ok(self.env(i)?.targets.clone())
    }

    #[getter]
    fn n_in(&self) -> usize {
        self.n_in
    }

    #[getter]
    fn max_gates(&self) -> usize {
        self.max_gates
    }
}
