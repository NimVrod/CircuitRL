//! Exact minimum-gate search (iterative deepening DFS), used to score agents against the optimum.

use crate::env::{Action, GATES, Gate, input_table, mask};
use rustc_hash::FxHashMap;

struct Search {
    n_in: usize,
    targets: Vec<u64>,
    mask: u64,
    signals: Vec<u64>,
    netlist: Vec<Action>,
    nodes: u64,
    max_nodes: u64,
}

impl Search {
    /// New signals one gate away, in env order, each with whether some realization reads the last signal.
    fn candidates(&self) -> Vec<(Action, u64, bool)> {
        let s = &self.signals;
        let n = s.len();
        let last = n - 1;
        let mut index: FxHashMap<u64, usize> = FxHashMap::default();
        for &signal in s {
            index.insert(signal, usize::MAX);
        }
        index.insert(0, usize::MAX);
        index.insert(self.mask, usize::MAX);
        let mut out: Vec<(Action, u64, bool)> = Vec::new();
        for gate in GATES {
            for i in 0..n {
                let js = if gate == Gate::Not { i..i + 1 } else { i..n };
                for j in js {
                    let signal = gate.apply(s[i], s[j], self.mask);
                    let uses_last = i == last || j == last;
                    match index.get(&signal) {
                        Some(&usize::MAX) => {}
                        Some(&k) => out[k].2 |= uses_last,
                        None => {
                            index.insert(signal, out.len());
                            out.push(((gate, i, j), signal, uses_last));
                        }
                    }
                }
            }
        }
        out
    }

    fn dfs(&mut self, remaining: usize) -> Option<bool> {
        let missing: Vec<u64> = self.targets.iter().copied().filter(|t| !self.signals.contains(t)).collect();
        if missing.is_empty() {
            return Some(true);
        }
        if missing.len() > remaining {
            return Some(false);
        }
        self.nodes += 1;
        if self.nodes > self.max_nodes {
            return None;
        }
        let last = *self.signals.last().unwrap();
        let last_is_gate = self.signals.len() > self.n_in;
        // When every remaining gate must be a missing target, nothing else is worth building.
        let only_targets = missing.len() == remaining;
        for (action, signal, uses_last) in self.candidates() {
            if only_targets && !missing.contains(&signal) {
                continue;
            }
            // Symmetry break: two adjacent independent gates appear in increasing signal order.
            if last_is_gate && !uses_last && signal < last {
                continue;
            }
            self.signals.push(signal);
            self.netlist.push(action);
            let found = self.dfs(remaining - 1);
            if found != Some(false) {
                return found;
            }
            self.signals.pop();
            self.netlist.pop();
        }
        Some(false)
    }
}

/// Smallest netlist that builds every target, or Ok(None) if none has at most `max_depth` gates.
/// Err when the node budget runs out first.
pub fn min_netlist(n_in: usize, targets: Vec<u64>, max_depth: usize, max_nodes: u64) -> Result<Option<Vec<Action>>, String> {
    let mut search = Search {
        n_in,
        targets,
        mask: mask(n_in),
        signals: (0..n_in).map(|i| input_table(i, n_in)).collect(),
        netlist: Vec::new(),
        nodes: 0,
        max_nodes,
    };
    for depth in 0..=max_depth {
        match search.dfs(depth) {
            Some(true) => return Ok(Some(search.netlist)),
            Some(false) => {}
            None => return Err(format!("node budget exhausted at depth {depth}")),
        }
    }
    Ok(None)
}
