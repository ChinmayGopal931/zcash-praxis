use ark_ff::{FftField, PrimeField};

use crate::kummer::HonestWeights;
use crate::params::Params;

/// Leg kinds `E`, `O`, `V`, mirroring `Praxis.LegKind` (`Praxis/Grid.lean`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LegKind {
    E,
    O,
    V,
}

impl LegKind {
    pub const ALL: [LegKind; 3] = [LegKind::E, LegKind::O, LegKind::V];

    /// `LegKind.base` (`E => 0`, `O => 1`, `V => 0`).
    pub const fn base(self) -> usize {
        match self {
            LegKind::E => 0,
            LegKind::O => 1,
            LegKind::V => 0,
        }
    }
}

/// Tie polynomial index `t1`, `t2`, `t3`, mirroring `Praxis.TieIdx` (`Praxis/Grid.lean`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TieIdx {
    T1,
    T2,
    T3,
}

impl TieIdx {
    pub const ALL: [TieIdx; 3] = [TieIdx::T1, TieIdx::T2, TieIdx::T3];
}

/// A leg `(kind, k2)` with `k2 in 0..K2`, mirroring `Praxis.Leg`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Leg {
    pub kind: LegKind,
    pub k2: usize,
}

/// A grid cell `(k1, leg)` with `k1 in 0..K1`, mirroring `Praxis.Cell`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Cell {
    pub k1: usize,
    pub leg: Leg,
}

impl Leg {
    /// `legExp l = l.kind.base + 2 * K1 * l.k2`.
    pub const fn exp(self, params: &Params) -> usize {
        self.kind.base() + 2 * params.k1 * self.k2
    }
}

impl Cell {
    /// `cellExp c = 2 * c.k1 + legExp c.leg`.
    pub const fn exp(self, params: &Params) -> usize {
        2 * self.k1 + self.leg.exp(params)
    }

    /// `IsUCell c`: `c.leg.kind != V`.
    pub const fn is_u_cell(self) -> bool {
        !matches!(self.leg.kind, LegKind::V)
    }

    /// `IsKeyCell c`: `k1 == 0 && kind == E && k2 == 0`.
    pub const fn is_key_cell(self) -> bool {
        self.k1 == 0 && matches!(self.leg.kind, LegKind::E) && self.leg.k2 == 0
    }

    /// `weight v x c = cellWeight (Uw v x) (Vw v x) c`.
    pub fn weight<F: PrimeField + FftField>(
        self,
        params: &Params,
        weights: &HonestWeights<F>,
    ) -> F {
        let e = self.exp(params);
        if matches!(self.leg.kind, LegKind::V) {
            weights.vw(e / 2)
        } else {
            weights.uw(e)
        }
    }
}

/// Canonical list of all `3 * K2` legs, matching `Praxis.legList` (`Praxis/Published.lean`).
pub fn leg_list(params: &Params) -> Vec<Leg> {
    let mut out = Vec::with_capacity(3 * params.k2);
    for kind in LegKind::ALL {
        for k2 in 0..params.k2 {
            out.push(Leg { kind, k2 });
        }
    }
    out
}

/// Canonical list of all `K1 * 3 * K2` cells, matching `Praxis.cellList` (`Praxis/Published.lean`).
pub fn cell_list(params: &Params) -> Vec<Cell> {
    let legs = leg_list(params);
    let mut out = Vec::with_capacity(params.k1 * legs.len());
    for k1 in 0..params.k1 {
        for &leg in &legs {
            out.push(Cell { k1, leg });
        }
    }
    out
}
