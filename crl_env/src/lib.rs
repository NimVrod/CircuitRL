pub mod env;
pub mod solver;
pub mod vec_env;

use env::{Action, Env, Gate};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pymethods]
impl Gate {
    fn __index__(&self) -> usize {
        *self as usize
    }
}

#[pyclass(name = "CircuitEnv", module = "crl_env")]
#[derive(Clone)]
struct PyEnv {
    inner: Env,
}

#[pymethods]
impl PyEnv {
    #[new]
    #[pyo3(signature = (n_in, targets, max_gates, gate_cost = 0.05, solve_bonus = 1.0))]
    fn new(n_in: usize, targets: Vec<u64>, max_gates: usize, gate_cost: f64, solve_bonus: f64) -> PyResult<Self> {
        let inner = Env::new(n_in, targets, max_gates, gate_cost, solve_bonus).map_err(PyValueError::new_err)?;
        Ok(PyEnv { inner })
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn legal(&mut self) -> Vec<Action> {
        self.inner.legal()
    }

    /// Truth table each legal action would add, in the same order as legal() and step_index().
    fn legal_signals(&mut self) -> Vec<u64> {
        self.inner.legal_with_signals().iter().map(|&(_, signal)| signal).collect()
    }

    fn num_legal(&mut self) -> usize {
        self.inner.legal_with_signals().len()
    }

    fn step(&mut self, action: Action) -> PyResult<(f64, bool, bool)> {
        self.inner.step(action).map_err(PyValueError::new_err)
    }

    fn step_index(&mut self, k: usize) -> PyResult<(f64, bool, bool)> {
        self.inner.step_index(k).map_err(PyValueError::new_err)
    }

    fn solved(&self) -> bool {
        self.inner.solved()
    }

    fn missing(&self) -> Vec<u64> {
        self.inner.missing()
    }

    fn clone(&self) -> Self {
        Clone::clone(self)
    }

    fn __copy__(&self) -> Self {
        Clone::clone(self)
    }

    fn signals(&self) -> Vec<u64> {
        self.inner.signals.clone()
    }

    fn netlist(&self) -> Vec<Action> {
        self.inner.netlist.clone()
    }

    #[getter]
    fn done(&self) -> bool {
        self.inner.done
    }

    #[getter]
    fn n_in(&self) -> usize {
        self.inner.n_in
    }

    #[getter]
    fn targets(&self) -> Vec<u64> {
        self.inner.targets.clone()
    }

    #[getter]
    fn max_gates(&self) -> usize {
        self.inner.max_gates
    }

    #[getter]
    fn gate_cost(&self) -> f64 {
        self.inner.gate_cost
    }

    #[getter]
    fn solve_bonus(&self) -> f64 {
        self.inner.solve_bonus
    }

    fn __repr__(&self) -> String {
        let e = &self.inner;
        format!("CircuitEnv(n_in={}, targets={:?}, gates={}/{}, done={})", e.n_in, e.targets, e.netlist.len(), e.max_gates, e.done)
    }
}

/// Smallest netlist building every target (exact search), or None if it needs more than max_depth gates.
/// Raises ValueError when the search exceeds max_nodes.
#[pyfunction]
#[pyo3(signature = (n_in, targets, max_depth, max_nodes = 2_000_000_000))]
fn min_netlist(n_in: usize, targets: Vec<u64>, max_depth: usize, max_nodes: u64) -> PyResult<Option<Vec<Action>>> {
    Env::new(n_in, targets.clone(), 0, 0.0, 0.0).map_err(PyValueError::new_err)?;
    solver::min_netlist(n_in, targets, max_depth, max_nodes).map_err(PyValueError::new_err)
}

#[pymodule]
mod _core {
    #[pymodule_export]
    use super::{Gate, PyEnv, min_netlist};
    #[pymodule_export]
    use super::vec_env::PyVecEnv;
}
