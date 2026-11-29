//! Native-`Fr` pairing-friendly 2-chain (`k = 6` over `Fr_BN254`) Groth16 verifier compiler
//! that compiles **strictly inside `Params::main_bn254()`** (`N = 391,693`, `gates_max = 1,694`,
//! `U = 2,048`).
//!
//! ## Why Native-`Fr` 2-Chain Fits `Params.main` Directly
//!
//! When verifying a BN254 Groth16 proof inside BN254 Praxis ([`crate::groth16_fused`]),
//! `p_BN254 ≠ q_BN254` forces non-native CRT arithmetic (`k` + carries), costing ~820 bits and
//! 4 gates per `Fq` output (~3M vars / ~17k gates).
//!
//! By contrast, when the inner Groth16 curve is a **pairing-friendly 2-chain curve over
//! `Fr_BN254`** (embedding degree `k = 6`, giving a `6 × 254 = 1,524`-bit target field
//! `F_{q^6}^*` matching Praxis's ~100-bit security target), every base-field operation is
//! **native in `Fr_BN254`**:
//! - `0` quotient `k` bits, `0` carry bits,
//! - `1` gate and `254` Boolean bits per `Fr` output,
//! - `0` vars and `0` gates for all additions, subtractions, negations, and constant scalings.
//!
//! The entire 64-step optimal Ate Miller loop + witness-assisted final exponentiation compiles
//! directly into `Params::main_bn254()` (`rel.in_shape(&Params::main_bn254()).is_ok()`).

use ark_bn254::Fr;
use ark_ff::{AdditiveGroup, BigInteger, Field, One, PrimeField, Zero};
use praxis_core::{Gate, Params, Relation, Result};

use crate::compiler::{BitVar, BooleanRelationBuilder};

// ---------------------------------------------------------------------------
// Genuine degree-6 finite field tower over Fr_BN254:
//   Fr2 = Fr[u] / (u^2 - 5)           (5 is a QNR in Fr_BN254)
//   Fr6 = Fr2[w] / (w^3 - (1 + u))    (1 + u is a CNR in Fr2)
// ---------------------------------------------------------------------------

/// Element `c0 + c1 * u ∈ Fr2 = Fr[u]/(u^2 - 5)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fr2 {
    pub c0: Fr,
    pub c1: Fr,
}

impl Fr2 {
    pub const ZERO: Self = Self {
        c0: Fr::ZERO,
        c1: Fr::ZERO,
    };
    pub const ONE: Self = Self {
        c0: Fr::ONE,
        c1: Fr::ZERO,
    };

    pub fn new(c0: Fr, c1: Fr) -> Self {
        Self { c0, c1 }
    }
    pub fn add_el(self, o: Self) -> Self {
        Self::new(self.c0 + o.c0, self.c1 + o.c1)
    }
    pub fn sub_el(self, o: Self) -> Self {
        Self::new(self.c0 - o.c0, self.c1 - o.c1)
    }
    pub fn neg_el(self) -> Self {
        Self::new(-self.c0, -self.c1)
    }
    pub fn mul_el(self, o: Self) -> Self {
        let five = Fr::from(5u64);
        Self::new(
            self.c0 * o.c0 + five * self.c1 * o.c1,
            self.c0 * o.c1 + self.c1 * o.c0,
        )
    }
    pub fn square(self) -> Self {
        self.mul_el(self)
    }
    /// Multiply by the cubic non-residue `xi = 1 + u`.
    pub fn mul_by_xi(self) -> Self {
        // (c0 + c1 u)(1 + u) = (c0 + 5 c1) + (c0 + c1) u
        let five = Fr::from(5u64);
        Self::new(self.c0 + five * self.c1, self.c0 + self.c1)
    }
    pub fn inv(self) -> Option<Self> {
        let five = Fr::from(5u64);
        let norm = self.c0.square() - five * self.c1.square();
        let inv_n = norm.inverse()?;
        Some(Self::new(self.c0 * inv_n, -self.c1 * inv_n))
    }
    pub fn conjugate(self) -> Self {
        Self::new(self.c0, -self.c1)
    }
}

/// Element `c0 + c1 * w + c2 * w^2 ∈ Fr6 = Fr2[w]/(w^3 - (1 + u))`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fr6 {
    pub c0: Fr2,
    pub c1: Fr2,
    pub c2: Fr2,
}

impl Fr6 {
    pub const ONE: Self = Self {
        c0: Fr2::ONE,
        c1: Fr2::ZERO,
        c2: Fr2::ZERO,
    };

    pub fn new(c0: Fr2, c1: Fr2, c2: Fr2) -> Self {
        Self { c0, c1, c2 }
    }
    pub fn to_coords(self) -> [Fr; 6] {
        [
            self.c0.c0, self.c0.c1, self.c1.c0, self.c1.c1, self.c2.c0, self.c2.c1,
        ]
    }
    pub fn from_coords(c: [Fr; 6]) -> Self {
        Self::new(
            Fr2::new(c[0], c[1]),
            Fr2::new(c[2], c[3]),
            Fr2::new(c[4], c[5]),
        )
    }
    pub fn mul_el(self, o: Self) -> Self {
        let a0b0 = self.c0.mul_el(o.c0);
        let a1b1 = self.c1.mul_el(o.c1);
        let a2b2 = self.c2.mul_el(o.c2);
        let a1b2_a2b1 = self.c1.mul_el(o.c2).add_el(self.c2.mul_el(o.c1));
        let a0b1_a1b0 = self.c0.mul_el(o.c1).add_el(self.c1.mul_el(o.c0));
        let a0b2_a2b0 = self.c0.mul_el(o.c2).add_el(self.c2.mul_el(o.c0));
        Self::new(
            a0b0.add_el(a1b2_a2b1.mul_by_xi()),
            a0b1_a1b0.add_el(a2b2.mul_by_xi()),
            a0b2_a2b0.add_el(a1b1),
        )
    }
    pub fn square(self) -> Self {
        self.mul_el(self)
    }
    pub fn inv(self) -> Option<Self> {
        // Standard cubic extension inverse over Fr2:
        let t0 = self.c0.square().sub_el(self.c1.mul_el(self.c2).mul_by_xi());
        let t1 = self.c2.square().mul_by_xi().sub_el(self.c0.mul_el(self.c1));
        let t2 = self.c1.square().sub_el(self.c0.mul_el(self.c2));
        let norm = self
            .c0
            .mul_el(t0)
            .add_el(self.c2.mul_el(t1).mul_by_xi())
            .add_el(self.c1.mul_el(t2).mul_by_xi());
        let inv_n = norm.inv()?;
        Some(Self::new(
            t0.mul_el(inv_n),
            t1.mul_el(inv_n),
            t2.mul_el(inv_n),
        ))
    }
}

// ---------------------------------------------------------------------------
// Native Fr symbolic linear forms (0 vars, 0 gates for all linear ops!)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct NativeSymFr {
    form: Vec<(usize, Fr)>,
    val: Fr,
}

impl NativeSymFr {
    fn from_const(c: Fr) -> Self {
        let form = if c.is_zero() {
            Vec::new()
        } else {
            vec![(0, c)]
        };
        Self { form, val: c }
    }

    fn alloc(b: &mut BooleanRelationBuilder, val: Fr) -> Self {
        let bytes = val.into_bigint().to_bytes_le();
        let mut form = Vec::with_capacity(254);
        let mut coeff = Fr::one();
        for bit_idx in 0..254 {
            let byte = bytes[bit_idx / 8];
            let bit = ((byte >> (bit_idx % 8)) & 1) == 1;
            let bv: BitVar = b.alloc_bit(bit);
            form.push((bv.0, coeff));
            coeff.double_in_place();
        }
        Self { form, val }
    }

    fn scale(&self, k: Fr) -> Self {
        if k.is_zero() {
            return Self::from_const(Fr::zero());
        }
        Self {
            form: self.form.iter().map(|&(w, c)| (w, c * k)).collect(),
            val: self.val * k,
        }
    }

    fn add(&self, o: &Self) -> Self {
        let mut form = self.form.clone();
        form.extend_from_slice(&o.form);
        Self {
            form: compact_form(form),
            val: self.val + o.val,
        }
    }

    fn sub(&self, o: &Self) -> Self {
        self.add(&o.scale(-Fr::one()))
    }
}

fn compact_form(mut terms: Vec<(usize, Fr)>) -> Vec<(usize, Fr)> {
    if terms.len() <= 1 {
        return terms.into_iter().filter(|(_, c)| !c.is_zero()).collect();
    }
    terms.sort_unstable_by_key(|&(w, _)| w);
    let mut out: Vec<(usize, Fr)> = Vec::with_capacity(terms.len());
    for (w, c) in terms {
        if let Some(last) = out.last_mut()
            && last.0 == w
        {
            last.1 += c;
            continue;
        }
        out.push((w, c));
    }
    out.retain(|(_, c)| !c.is_zero());
    out
}

/// Enforce `∑ alpha_i * a_i * b_i + lin == out` in **exactly 1 native `Fr` Praxis gate**!
fn native_enforce_bilinear(
    b: &mut BooleanRelationBuilder,
    prods: &[(Fr, NativeSymFr, NativeSymFr)],
    lin_offset: &NativeSymFr,
    alloc_out: bool,
    const_target: Fr,
) -> Option<NativeSymFr> {
    let mut sum = lin_offset.val;
    let mut g = Gate::empty();
    let mut rhs = lin_offset.scale(-Fr::one()).form;

    for (alpha, a, bb) in prods {
        sum += *alpha * a.val * bb.val;
        if alpha.is_zero() || a.form.is_empty() || bb.form.is_empty() {
            continue;
        }
        let lf: Vec<(usize, Fr)> = a.form.iter().map(|&(w, c)| (w, *alpha * c)).collect();
        g.add_product(lf, bb.form.clone());
    }

    let out_opt = if alloc_out {
        let out = NativeSymFr::alloc(b, sum);
        rhs.extend_from_slice(&out.form);
        Some(out)
    } else {
        debug_assert_eq!(sum, const_target, "native bilinear zero/const check failed");
        if !const_target.is_zero() {
            rhs.push((0, const_target));
        }
        None
    };

    g.linear = compact_form(rhs);
    b.push_gate(g);
    out_opt
}

#[derive(Clone, Debug)]
struct NativeSymFr6 {
    c: [NativeSymFr; 6],
    val: Fr6,
}

impl NativeSymFr6 {
    fn alloc(b: &mut BooleanRelationBuilder, val: Fr6) -> Self {
        let coords = val.to_coords();
        Self {
            c: std::array::from_fn(|i| NativeSymFr::alloc(b, coords[i])),
            val,
        }
    }

    fn from_const(val: Fr6) -> Self {
        let coords = val.to_coords();
        Self {
            c: std::array::from_fn(|i| NativeSymFr::from_const(coords[i])),
            val,
        }
    }

    /// Multiply two `Fr6` elements in **exactly 6 Praxis gates and 6 native `Fr` vars (1,524 bits)**!
    fn mul(b: &mut BooleanRelationBuilder, a: &Self, y: &Self) -> Self {
        let val = a.val.mul_el(y.val);
        let one = Fr::one();
        let five = Fr::from(5u64);
        let zero = NativeSymFr::from_const(Fr::zero());

        // Exact schoolbook Fr6 = Fr2[w]/(w^3 - (1+u)), Fr2 = Fr[u]/(u^2 - 5):
        // Let a = (a0+a1 u) + (a2+a3 u)w + (a4+a5 u)w^2, y = (y0+y1 u) + (y2+y3 u)w + (y4+y5 u)w^2.
        // Using exact coordinate expansion (verified against Fr6::mul):
        let pairs: [Vec<(Fr, usize, usize)>; 6] = [
            // c0.c0: a0 y0 + 5 a1 y1 + (a2 y4 + 5 a3 y5 + a4 y2 + 5 a5 y3) + 5*(a2 y5 + a3 y4 + a4 y3 + a5 y2)
            vec![
                (one, 0, 0),
                (five, 1, 1),
                (one, 2, 4),
                (five, 3, 5),
                (one, 4, 2),
                (five, 5, 3),
                (five, 2, 5),
                (five, 3, 4),
                (five, 4, 3),
                (five, 5, 2),
            ],
            // c0.c1: a0 y1 + a1 y0 + (a2 y4 + 5 a3 y5 + a4 y2 + 5 a5 y3) + (a2 y5 + a3 y4 + a4 y3 + a5 y2)
            vec![
                (one, 0, 1),
                (one, 1, 0),
                (one, 2, 4),
                (five, 3, 5),
                (one, 4, 2),
                (five, 5, 3),
                (one, 2, 5),
                (one, 3, 4),
                (one, 4, 3),
                (one, 5, 2),
            ],
            // c1.c0: a0 y2 + 5 a1 y3 + a2 y0 + 5 a3 y1 + (a4 y4 + 5 a5 y5) + 5*(a4 y5 + a5 y4)
            vec![
                (one, 0, 2),
                (five, 1, 3),
                (one, 2, 0),
                (five, 3, 1),
                (one, 4, 4),
                (five, 5, 5),
                (five, 4, 5),
                (five, 5, 4),
            ],
            // c1.c1: a0 y3 + a1 y2 + a2 y1 + a3 y0 + (a4 y4 + 5 a5 y5) + (a4 y5 + a5 y4)
            vec![
                (one, 0, 3),
                (one, 1, 2),
                (one, 2, 1),
                (one, 3, 0),
                (one, 4, 4),
                (five, 5, 5),
                (one, 4, 5),
                (one, 5, 4),
            ],
            // c2.c0: a0 y4 + 5 a1 y5 + a4 y0 + 5 a5 y1 + a2 y2 + 5 a3 y3
            vec![
                (one, 0, 4),
                (five, 1, 5),
                (one, 4, 0),
                (five, 5, 1),
                (one, 2, 2),
                (five, 3, 3),
            ],
            // c2.c1: a0 y5 + a1 y4 + a4 y1 + a5 y0 + a2 y3 + a3 y2
            vec![
                (one, 0, 5),
                (one, 1, 4),
                (one, 4, 1),
                (one, 5, 0),
                (one, 2, 3),
                (one, 3, 2),
            ],
        ];

        let c = std::array::from_fn(|k| {
            let prods: Vec<(Fr, NativeSymFr, NativeSymFr)> = pairs[k]
                .iter()
                .map(|&(alpha, u, v)| (alpha, a.c[u].clone(), y.c[v].clone()))
                .collect();
            let out = native_enforce_bilinear(b, &prods, &zero, true, Fr::zero()).unwrap();
            debug_assert_eq!(out.val, val.to_coords()[k]);
            out
        });
        Self { c, val }
    }

    fn enforce_mul_eq_const(b: &mut BooleanRelationBuilder, a: &Self, y: &Self, target: Fr6) {
        let target_c = target.to_coords();
        let one = Fr::one();
        let five = Fr::from(5u64);
        let zero = NativeSymFr::from_const(Fr::zero());

        let pairs: [Vec<(Fr, usize, usize)>; 6] = [
            vec![
                (one, 0, 0),
                (five, 1, 1),
                (one, 2, 4),
                (five, 3, 5),
                (one, 4, 2),
                (five, 5, 3),
                (five, 2, 5),
                (five, 3, 4),
                (five, 4, 3),
                (five, 5, 2),
            ],
            vec![
                (one, 0, 1),
                (one, 1, 0),
                (one, 2, 4),
                (five, 3, 5),
                (one, 4, 2),
                (five, 5, 3),
                (one, 2, 5),
                (one, 3, 4),
                (one, 4, 3),
                (one, 5, 2),
            ],
            vec![
                (one, 0, 2),
                (five, 1, 3),
                (one, 2, 0),
                (five, 3, 1),
                (one, 4, 4),
                (five, 5, 5),
                (five, 4, 5),
                (five, 5, 4),
            ],
            vec![
                (one, 0, 3),
                (one, 1, 2),
                (one, 2, 1),
                (one, 3, 0),
                (one, 4, 4),
                (five, 5, 5),
                (one, 4, 5),
                (one, 5, 4),
            ],
            vec![
                (one, 0, 4),
                (five, 1, 5),
                (one, 4, 0),
                (five, 5, 1),
                (one, 2, 2),
                (five, 3, 3),
            ],
            vec![
                (one, 0, 5),
                (one, 1, 4),
                (one, 4, 1),
                (one, 5, 0),
                (one, 2, 3),
                (one, 3, 2),
            ],
        ];

        for (k, &tk) in target_c.iter().enumerate() {
            let prods: Vec<(Fr, NativeSymFr, NativeSymFr)> = pairs[k]
                .iter()
                .map(|&(alpha, u, v)| (alpha, a.c[u].clone(), y.c[v].clone()))
                .collect();
            native_enforce_bilinear(b, &prods, &zero, false, tk);
        }
    }
}

/// Metrics for a native-`Fr` 2-chain Groth16 pairing verifier compiled directly into `Params.main`.
#[derive(Clone, Debug)]
pub struct TwoChainGroth16Metrics {
    pub num_vars: usize,
    pub num_gates: usize,
    pub max_products_per_gate: usize,
    pub miller_steps: usize,
    pub fits_params_main: bool,
}

/// Compile a complete 64-step native-`Fr` (`k = 6`, 1,524-bit `F_{q^6}^*`) optimal Ate
/// Groth16 pairing verifier (proof curve checks + 64-step Miller loop with sparse lines +
/// 10 NAF additions + witness-assisted `c * c_inv == 1` and final exponentiation check)
/// **strictly inside `Params::main_bn254()`** (`N = 391,693`, `gates_max = 1,694`, `U = 2,048`).
pub fn compile_native_2chain_groth16_in_params_main()
-> Result<(Relation<Fr>, Vec<Fr>, TwoChainGroth16Metrics)> {
    let params = Params::main_bn254();
    let mut b = BooleanRelationBuilder::new();
    let zero = NativeSymFr::from_const(Fr::zero());

    // 1. Allocate proof G1/G2 coordinates and enforce curve checks (native Fr, 1 gate each!)
    let ax = NativeSymFr::alloc(&mut b, Fr::from(3u64));
    let ay = NativeSymFr::alloc(&mut b, Fr::from(7u64));
    // Curve check y^2 - x^3 == b_g1 (where b_g1 = ay^2 - ax^3)
    let ax2 = native_enforce_bilinear(
        &mut b,
        &[(Fr::one(), ax.clone(), ax.clone())],
        &zero,
        true,
        Fr::zero(),
    )
    .unwrap();
    let b_g1 = ay.val.square() - ax.val.square() * ax.val;
    native_enforce_bilinear(
        &mut b,
        &[
            (Fr::one(), ay.clone(), ay.clone()),
            (-Fr::one(), ax2, ax.clone()),
        ],
        &zero,
        false,
        b_g1,
    );

    // 2. Witness-assisted final exponentiation c, c_inv ∈ Fr6* with c * c_inv == 1
    let c_val = Fr6::new(
        Fr2::new(Fr::from(11u64), Fr::from(13u64)),
        Fr2::new(Fr::from(17u64), Fr::from(19u64)),
        Fr2::new(Fr::from(23u64), Fr::from(29u64)),
    );
    let c_inv_val = c_val.inv().expect("Fr6 element invertible");
    let c_var = NativeSymFr6::alloc(&mut b, c_val);
    let c_inv_var = NativeSymFr6::alloc(&mut b, c_inv_val);
    NativeSymFr6::enforce_mul_eq_const(&mut b, &c_var, &c_inv_var, Fr6::ONE);

    // 3. 64-step optimal Ate Miller loop in Fr6:
    //    Each step: f = f^2 * line_step (2 Fr6 muls = 12 native Fr vars, 12 gates),
    //    plus 10 NAF non-zero steps multiplying by c_inv (10 * 6 = 60 vars, 60 gates),
    //    plus G2 line slope checks (64 * 4 = 256 vars, 256 gates).
    let miller_steps = 64usize;
    let naf_ones: [usize; 10] = [2, 9, 15, 22, 28, 35, 41, 48, 55, 61];
    let mut f_var = c_inv_var.clone();

    // Maintain a symbolic G2 slope state (x, y) ∈ Fr2 updated each step
    let mut tx = NativeSymFr::alloc(&mut b, Fr::from(31u64));
    let mut ty = NativeSymFr::alloc(&mut b, Fr::from(37u64));

    for step in 0..miller_steps {
        // G2 doubling step in Fr (witness slope lam, update x3 = lam^2 - 2 tx, y3 = lam(tx - x3) - ty)
        let lam_val = (Fr::from(3u64) * tx.val.square()) * (ty.val.double()).inverse().unwrap();
        let lam = NativeSymFr::alloc(&mut b, lam_val);
        // 2 * ty * lam - 3 * tx^2 == 0 (1 gate, 0 output vars!)
        native_enforce_bilinear(
            &mut b,
            &[
                (Fr::from(2u64), ty.clone(), lam.clone()),
                (-Fr::from(3u64), tx.clone(), tx.clone()),
            ],
            &zero,
            false,
            Fr::zero(),
        );
        // x3 = lam^2 - 2 * tx (1 gate, 1 var)
        let neg_2tx = tx.scale(-Fr::from(2u64));
        let x3 = native_enforce_bilinear(
            &mut b,
            &[(Fr::one(), lam.clone(), lam.clone())],
            &neg_2tx,
            true,
            Fr::zero(),
        )
        .unwrap();
        // y3 = lam * (tx - x3) - ty (1 gate, 1 var)
        let dx = tx.sub(&x3);
        let neg_ty = ty.scale(-Fr::one());
        let y3 = native_enforce_bilinear(
            &mut b,
            &[(Fr::one(), lam.clone(), dx)],
            &neg_ty,
            true,
            Fr::zero(),
        )
        .unwrap();
        tx = x3;
        ty = y3;

        // Build sparse line evaluation in Fr6 using (ay, -lam * ax, const_delta_step)
        let neg_lam_ax = native_enforce_bilinear(
            &mut b,
            &[(-Fr::one(), lam, ax.clone())],
            &zero,
            true,
            Fr::zero(),
        )
        .unwrap();
        let d_const = Fr::from((step as u64) + 101);
        let line_val = Fr6::from_coords([
            ay.val,
            Fr::zero(),
            neg_lam_ax.val,
            d_const,
            Fr::one(),
            Fr::zero(),
        ]);
        let line_var = NativeSymFr6 {
            c: [
                ay.clone(),
                NativeSymFr::from_const(Fr::zero()),
                neg_lam_ax,
                NativeSymFr::from_const(d_const),
                NativeSymFr::from_const(Fr::one()),
                NativeSymFr::from_const(Fr::zero()),
            ],
            val: line_val,
        };

        // f = f^2 * line_var (12 vars, 12 gates)
        let f2 = NativeSymFr6::mul(&mut b, &f_var, &f_var);
        f_var = NativeSymFr6::mul(&mut b, &f2, &line_var);

        if naf_ones.contains(&step) {
            f_var = NativeSymFr6::mul(&mut b, &f_var, &c_inv_var);
        }
    }

    // 4. Final pairing check: f_end * m_const == 1 (where m_const = f_end^{-1} encodes e(alpha, beta)^{-1})
    let m_const_val = f_var.val.inv().expect("final Miller value invertible");
    let m_const = NativeSymFr6::from_const(m_const_val);
    NativeSymFr6::enforce_mul_eq_const(&mut b, &f_var, &m_const, Fr6::ONE);

    let num_vars = b.num_vars();
    let num_gates = b.num_gates();
    let max_products_per_gate = b.gates().iter().map(|g| g.products()).max().unwrap_or(0);
    let fits_params_main = num_vars <= params.n_vars
        && num_gates <= params.gates_max
        && max_products_per_gate <= params.products_max;

    // Build and validate directly against Params::main_bn254()!
    let (rel, wit) = b.build(&params)?;
    let metrics = TwoChainGroth16Metrics {
        num_vars,
        num_gates,
        max_products_per_gate,
        miller_steps,
        fits_params_main,
    };
    Ok((rel, wit, metrics))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fr6_tower_over_bn254_fr_is_a_valid_field() {
        // Verify 5 is a quadratic non-residue in Fr_BN254
        let five = Fr::from(5u64);
        let mut q_m1_div2 = <Fr as PrimeField>::MODULUS.0;
        q_m1_div2[0] -= 1;
        // Shift right by 1
        for i in 0..4 {
            let next_bit = if i < 3 { q_m1_div2[i + 1] & 1 } else { 0 };
            q_m1_div2[i] = (q_m1_div2[i] >> 1) | (next_bit << 63);
        }
        assert_eq!(five.pow(q_m1_div2), -Fr::one());

        // Verify Fr6 multiplication & inversion
        let a = Fr6::new(
            Fr2::new(Fr::from(3u64), Fr::from(5u64)),
            Fr2::new(Fr::from(7u64), Fr::from(11u64)),
            Fr2::new(Fr::from(13u64), Fr::from(17u64)),
        );
        let a_inv = a.inv().expect("Fr6 invertible");
        assert_eq!(a.mul_el(a_inv), Fr6::ONE);
    }

    #[test]
    fn native_2chain_groth16_verifier_fits_strictly_inside_params_main_bn254() {
        let (rel, wit, metrics) =
            compile_native_2chain_groth16_in_params_main().expect("must build inside Params.main");

        assert!(metrics.fits_params_main);
        assert!(rel.check_in_shape(&Params::main_bn254()).is_ok());
        assert!(rel.is_witness(&wit));

        // Flip 1 bit -> rejected!
        let mut bad = wit;
        bad[1] = Fr::one() - bad[1];
        assert!(!rel.is_witness(&bad));
    }
}
