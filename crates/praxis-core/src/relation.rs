use ark_bn254::Fr;
use ark_ff::{Field, PrimeField};

use crate::error::{PraxisError, Result};
use crate::params::Params;

/// Sparse linear form over `Fin (N + 1)`, mirroring `Praxis.SparseForm`.
pub type SparseForm<F = Fr> = Vec<(usize, F)>;

/// Dot product of a sparse form with a dense vector `x` of length `N + 1`.
pub fn dot_sparse<F: Field>(form: &[(usize, F)], x: &[F]) -> F {
    let mut acc = F::zero();
    for &(idx, coeff) in form {
        acc += coeff * x[idx];
    }
    acc
}

/// Evaluate coefficient `i` of a sparse form.
pub fn form_coeff<F: Field>(form: &[(usize, F)], i: usize) -> F {
    let mut acc = F::zero();
    for &(idx, coeff) in form {
        if idx == i {
            acc += coeff;
        }
    }
    acc
}

/// A single quadratic gate, mirroring `Praxis.Algebra.Gate` / `Praxis.SparseGate`:
///
/// `∑_{f=0}^{products-1} dot(left[f], x) * dot(right[f], x) = x[0] * dot(linear, x)`
#[derive(Clone, Debug)]
pub struct Gate<F: Field = Fr> {
    pub left: Vec<SparseForm<F>>,
    pub right: Vec<SparseForm<F>>,
    pub linear: SparseForm<F>,
}

impl<F: Field> Gate<F> {
    /// Empty (trivially satisfied `0 = 0`) gate.
    pub fn empty() -> Self {
        Self {
            left: Vec::new(),
            right: Vec::new(),
            linear: Vec::new(),
        }
    }

    /// Number of bilinear product terms (`products`).
    pub fn products(&self) -> usize {
        self.left.len()
    }

    /// Add one bilinear product term `dot(l, x) * dot(r, x)` to the left-hand side.
    pub fn add_product(&mut self, l: SparseForm<F>, r: SparseForm<F>) {
        self.left.push(l);
        self.right.push(r);
    }

    /// Check whether `x` satisfies this gate.
    pub fn eval_residual(&self, x: &[F]) -> F {
        debug_assert_eq!(self.left.len(), self.right.len());
        let mut lhs = F::zero();
        for (l, r) in self.left.iter().zip(self.right.iter()) {
            lhs += dot_sparse(l, x) * dot_sparse(r, x);
        }
        let rhs = x[0] * dot_sparse(&self.linear, x);
        lhs - rhs
    }
}

/// A Praxis NP relation: a system of `gates_max` quadratic gates over `N` Boolean variables
/// (represented as a length `N + 1` vector with `x[0] = 1`).
///
/// Mirrors `Praxis.Relation` and `Praxis.Algebra.Relation`.
#[derive(Clone, Debug)]
pub struct Relation<F: Field = Fr> {
    pub n_vars: usize,
    pub gates: Vec<Gate<F>>,
}

impl<F: PrimeField> Relation<F> {
    /// Pad gates with empty gates up to `params.gates_max` if needed, validating `params`
    /// against the scalar field `F`.
    pub fn pad_to_params(&mut self, params: &Params) -> Result<()> {
        params.validate_for_field::<F>()?;
        if self.n_vars != params.n_vars {
            return Err(PraxisError::InvalidRelationShape(format!(
                "relation n_vars {} != params.n_vars {}",
                self.n_vars, params.n_vars
            )));
        }
        if self.gates.len() > params.gates_max {
            return Err(PraxisError::InvalidRelationShape(format!(
                "relation has {} gates > params.gates_max {}",
                self.gates.len(),
                params.gates_max
            )));
        }
        self.gates.reserve(params.gates_max - self.gates.len());
        while self.gates.len() < params.gates_max {
            self.gates.push(Gate::empty());
        }
        Ok(())
    }

    /// Alias for `pad_to_params` explicitly highlighting field-generic validation.
    pub fn pad_to_params_for_field(&mut self, params: &Params) -> Result<()> {
        self.pad_to_params(params)
    }
}

impl<F: Field> Relation<F> {
    /// Create a relation initialized with `gates_max` empty gates.
    pub fn new(n_vars: usize, gates_max: usize) -> Self {
        Self {
            n_vars,
            gates: vec![Gate::empty(); gates_max],
        }
    }

    /// Check `Praxis.InShape`: exact variable/gate counts and `products <= products_max` per gate.
    pub fn check_in_shape(&self, params: &Params) -> Result<()> {
        params.validate_bounds()?;
        if self.n_vars != params.n_vars {
            return Err(PraxisError::InvalidRelationShape(format!(
                "n_vars {} != params.n_vars {}",
                self.n_vars, params.n_vars
            )));
        }
        if self.gates.len() != params.gates_max {
            return Err(PraxisError::InvalidRelationShape(format!(
                "gates.len() {} != params.gates_max {}",
                self.gates.len(),
                params.gates_max
            )));
        }
        for (t, g) in self.gates.iter().enumerate() {
            if g.left.len() != g.right.len() {
                return Err(PraxisError::InvalidRelationShape(format!(
                    "gate {t} has mismatched left/right product counts"
                )));
            }
            if g.products() > params.products_max {
                return Err(PraxisError::InvalidRelationShape(format!(
                    "gate {t} has {} products > products_max {}",
                    g.products(),
                    params.products_max
                )));
            }
            for form in g
                .left
                .iter()
                .chain(g.right.iter())
                .chain(std::iter::once(&g.linear))
            {
                for &(idx, _) in form {
                    if idx > self.n_vars {
                        return Err(PraxisError::InvalidRelationShape(format!(
                            "gate {t} references wire index {idx} > n_vars {}",
                            self.n_vars
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Check `Praxis.Algebra.Sat` (`IsWitness`):
    /// `x.len() == N + 1`, `x[0] == 1`, `x[1..]` Boolean (`0` or `1`), and all gates satisfied.
    pub fn is_witness(&self, x: &[F]) -> bool {
        if x.len() != self.n_vars + 1 {
            return false;
        }
        if x[0] != F::one() {
            return false;
        }
        for &xi in &x[1..] {
            if xi != F::zero() && xi != F::one() {
                return false;
            }
        }
        self.gates.iter().all(|g| g.eval_residual(x).is_zero())
    }

    /// Construct a valid witness vector `x` from `N` booleans (`x[0] = 1`).
    pub fn witness_from_bits(bits: &[bool]) -> Vec<F> {
        let mut x = Vec::with_capacity(bits.len() + 1);
        x.push(F::one());
        for &b in bits {
            x.push(if b { F::one() } else { F::zero() });
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bn254::Fr;

    #[test]
    fn pad_to_params_rejects_unbounded_gates_max_and_n_vars_cleanly() {
        let base = Params::toy_bn254();
        let mut rel = Relation::<Fr>::new(base.n_vars, 1);

        let mut bad_gates = base.clone();
        bad_gates.gates_max = usize::MAX;
        assert!(matches!(
            rel.pad_to_params(&bad_gates),
            Err(PraxisError::InvalidParams(_))
        ));

        let mut bad_vars = base.clone();
        bad_vars.n_vars = usize::MAX;
        let mut rel_vars = Relation::<Fr>::new(usize::MAX, 1);
        assert!(matches!(
            rel_vars.pad_to_params(&bad_vars),
            Err(PraxisError::InvalidParams(_))
        ));

        let mut bad_d = base;
        bad_d.d_deg = usize::MAX;
        assert!(matches!(
            rel.pad_to_params(&bad_d),
            Err(PraxisError::InvalidParams(_))
        ));
    }
}
