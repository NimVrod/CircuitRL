use pyo3::prelude::*;
use rustc_hash::FxHashSet;

#[pyclass(module = "crl_env", eq, eq_int, hash, frozen, from_py_object)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Gate {
    And,
    Or,
    Xor,
    Nand,
    Nor,
    Xnor,
    Not,
}

pub const GATES: [Gate; 7] = [Gate::And, Gate::Or, Gate::Xor, Gate::Nand, Gate::Nor, Gate::Xnor, Gate::Not];

impl Gate {
    pub fn name(self) -> &'static str {
        match self {
            Gate::And => "AndGate",
            Gate::Or => "OrGate",
            Gate::Xor => "XorGate",
            Gate::Nand => "NandGate",
            Gate::Nor => "NorGate",
            Gate::Xnor => "XnorGate",
            Gate::Not => "NotGate",
        }
    }

    pub fn from_name(name: &str) -> Option<Gate> {
        GATES.iter().copied().find(|gate| gate.name() == name)
    }

    pub fn apply(self, a: u64, b: u64, mask: u64) -> u64 {
        match self {
            Gate::And => a & b,
            Gate::Or => a | b,
            Gate::Xor => a ^ b,
            Gate::Nand => !(a & b) & mask,
            Gate::Nor => !(a | b) & mask,
            Gate::Xnor => !(a ^ b) & mask,
            Gate::Not => !a & mask,
        }
    }
}

pub type Action = (Gate, usize, usize);

pub fn mask(n_in: usize) -> u64 {
    let rows = 1u32 << n_in;
    if rows == 64 { u64::MAX } else { (1u64 << rows) - 1 }
}

pub fn input_table(i: usize, n_in: usize) -> u64 {
    (0..1usize << n_in).filter(|row| (row >> i) & 1 == 1).fold(0, |table, row| table | (1u64 << row))
}

#[derive(Clone, Debug)]
pub struct Env {
    pub n_in: usize,
    pub targets: Vec<u64>,
    pub max_gates: usize,
    pub gate_cost: f64,
    pub solve_bonus: f64,
    pub signals: Vec<u64>,
    pub netlist: Vec<Action>,
    pub done: bool,
    mask: u64,
    legal: Option<Vec<(Action, u64)>>,
    seen: FxHashSet<u64>,
}

impl Env {
    pub fn new(n_in: usize, targets: Vec<u64>, max_gates: usize, gate_cost: f64, solve_bonus: f64) -> Result<Env, String> {
        if !(1..=6).contains(&n_in) {
            return Err(format!("n_in must be 1..=6, got {n_in}"));
        }
        let mask = mask(n_in);
        if let Some(target) = targets.iter().find(|&&target| target & !mask != 0) {
            return Err(format!("target {target:#x} has bits outside the {} rows of {n_in} inputs", 1 << n_in));
        }
        let mut env = Env {
            n_in,
            targets,
            max_gates,
            gate_cost,
            solve_bonus,
            signals: Vec::new(),
            netlist: Vec::new(),
            done: false,
            mask,
            legal: None,
            seen: FxHashSet::default(),
        };
        env.reset();
        Ok(env)
    }

    pub fn reset(&mut self) {
        self.signals = (0..self.n_in).map(|i| input_table(i, self.n_in)).collect();
        self.netlist.clear();
        self.legal = None;
        self.done = self.solved();
    }

    pub fn solved(&self) -> bool {
        self.targets.iter().all(|target| self.signals.contains(target))
    }

    pub fn missing(&self) -> Vec<u64> {
        self.targets.iter().copied().filter(|target| !self.signals.contains(target)).collect()
    }

    pub fn legal_with_signals(&mut self) -> &[(Action, u64)] {
        if self.legal.is_none() {
            let s = &self.signals;
            let n = s.len();
            let seen = &mut self.seen;
            seen.clear();
            seen.extend(s.iter().copied());
            seen.insert(0);
            seen.insert(self.mask);
            let mut legal = Vec::new();
            for gate in GATES {
                for i in 0..n {
                    let js = if gate == Gate::Not { i..i + 1 } else { i..n };
                    for j in js {
                        let signal = gate.apply(s[i], s[j], self.mask);
                        if seen.insert(signal) {
                            legal.push(((gate, i, j), signal));
                        }
                    }
                }
            }
            self.legal = Some(legal);
        }
        self.legal.as_deref().unwrap()
    }

    pub fn legal(&mut self) -> Vec<Action> {
        self.legal_with_signals().iter().map(|&(action, _)| action).collect()
    }

    pub fn step(&mut self, action: Action) -> Result<(f64, bool, bool), String> {
        if self.done {
            return Err("the episode has ended".into());
        }
        let (gate, a, b) = action;
        let b = if gate == Gate::Not { a } else { b };
        if a >= self.signals.len() || b >= self.signals.len() {
            return Err("a gate input must be an existing signal".into());
        }
        let signal = gate.apply(self.signals[a], self.signals[b], self.mask);
        let canonical = self
            .legal_with_signals()
            .iter()
            .find(|&&(_, legal_signal)| legal_signal == signal)
            .map(|&(canonical, _)| canonical)
            .ok_or_else(|| format!("invalid action: {signal:#x} is constant, already exists or needs more than one gate"))?;
        Ok(self.push(canonical, signal))
    }

    pub fn step_index(&mut self, k: usize) -> Result<(f64, bool, bool), String> {
        if self.done {
            return Err("the episode has ended".into());
        }
        let legal = self.legal_with_signals();
        let n = legal.len();
        let &(action, signal) = legal.get(k).ok_or_else(|| format!("action index {k} out of range: {n} legal actions"))?;
        Ok(self.push(action, signal))
    }

    fn push(&mut self, action: Action, signal: u64) -> (f64, bool, bool) {
        self.netlist.push(action);
        self.signals.push(signal);
        self.legal = None;
        let solved = self.solved();
        self.done = solved || self.netlist.len() >= self.max_gates;
        let reward = -self.gate_cost + if solved { self.solve_bonus } else { 0.0 };
        (reward, self.done, solved)
    }
}
