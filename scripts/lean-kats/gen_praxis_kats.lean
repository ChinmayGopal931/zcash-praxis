import Praxis.Params
import Praxis.Setting
import Praxis.Kummer
import Praxis.Forms
import Praxis.Grid
import Praxis.Published
import Praxis.Search
import Praxis.Enc
import Praxis.Dec

namespace PraxisKatGen

-- Deterministic ordered JSON AST matching `serde_json::to_string_pretty` byte-for-byte.
inductive JVal where
  | null : JVal
  | bool : Bool → JVal
  | nat : Nat → JVal
  | str : String → JVal
  | arr : List JVal → JVal
  | obj : List (String × JVal) → JVal

private def hexDigitStr (n : Nat) : String :=
  match n % 16 with
  | 0 => "0" | 1 => "1" | 2 => "2" | 3 => "3"
  | 4 => "4" | 5 => "5" | 6 => "6" | 7 => "7"
  | 8 => "8" | 9 => "9" | 10 => "a" | 11 => "b"
  | 12 => "c" | 13 => "d" | 14 => "e" | 15 => "f"
  | _ => "0"

private def byteToHex (b : Nat) : String :=
  hexDigitStr (b / 16) ++ hexDigitStr (b % 16)

private def natToLeHex32 (n : Nat) : String :=
  let rec go (rem cur : Nat) (acc : String) : String :=
    match rem with
    | 0 => acc
    | rem' + 1 => go rem' (cur / 256) (acc ++ byteToHex (cur % 256))
  go 32 n ""

private def bytesToHex (bs : List Nat) : String :=
  bs.foldl (fun acc b => acc ++ byteToHex (b % 256)) ""

private def repeatSpaces (n : Nat) : String :=
  let rec go (k : Nat) (acc : String) : String :=
    match k with
    | 0 => acc
    | k' + 1 => go k' (acc ++ " ")
  go n ""

private def joinSep (sep : String) : List String → String
  | [] => ""
  | [x] => x
  | x :: xs => x ++ sep ++ joinSep sep xs

private def escapeJsonChar (c : Char) : String :=
  match c with
  | '"' => "\\\""
  | '\\' => "\\\\"
  | '\n' => "\\n"
  | '\r' => "\\r"
  | '\t' => "\\t"
  | _ => String.singleton c

private def escapeJsonStr (s : String) : String :=
  s.toList.foldl (fun acc c => acc ++ escapeJsonChar c) ""

partial def renderJsonPretty (indent : Nat) : JVal → String
  | .null => "null"
  | .bool true => "true"
  | .bool false => "false"
  | .nat n => toString n
  | .str s => "\"" ++ escapeJsonStr s ++ "\""
  | .arr [] => "[]"
  | .arr xs =>
    let pad := repeatSpaces (indent + 2)
    let closePad := repeatSpaces indent
    let lines := xs.map (fun x => pad ++ renderJsonPretty (indent + 2) x)
    "[\n" ++ joinSep ",\n" lines ++ "\n" ++ closePad ++ "]"
  | .obj [] => "{}"
  | .obj fs =>
    let pad := repeatSpaces (indent + 2)
    let closePad := repeatSpaces indent
    let lines := fs.map (fun (k, v) =>
      pad ++ "\"" ++ escapeJsonStr k ++ "\": " ++ renderJsonPretty (indent + 2) v)
    "{\n" ++ joinSep ",\n" lines ++ "\n" ++ closePad ++ "}"

-- Fast binary modular exponentiation over Nat
private def natModPow (base exp m : Nat) : Nat :=
  let rec go (b e acc : Nat) (fuel : Nat) : Nat :=
    match fuel with
    | 0 => acc
    | fuel' + 1 =>
      if e == 0 then acc
      else
        let acc' := if e % 2 == 1 then (acc * b) % m else acc
        go ((b * b) % m) (e / 2) acc' fuel'
  if m <= 1 then 0 else go (base % m) exp 1 260

private def mainParams : Praxis.Params := Praxis.Params.main

private def toyBetaNat : Nat :=
  natModPow 5 ((mainParams.q - 1) / 8) mainParams.q

private def toyParams : Praxis.Params :=
  { mainParams with
    N := 4
    gatesMax := 4
    productsMax := 3
    U := 4
    D := 22
    Mq := 2
    Wr := 2
    E1 := 11
    E1p := 2
    n := 8
    m := 4
    c0 := 5
    beta := toyBetaNat
    d := 2
    reserved := 2
    rows := 3
    cols := 2
    K1 := 2
    K2 := 2
    g := 5
    tBound := 30 }

abbrev FqToy := Praxis.Fq toyParams

private def frHex (x : FqToy) : String :=
  natToLeHex32 x.val

private def frListJVal (xs : List FqToy) : JVal :=
  .arr (xs.map (fun x => .str (frHex x)))

private def frArrJVal (xs : Array FqToy) : JVal :=
  frListJVal xs.toList

private def intToFq (z : Int) : FqToy :=
  if z >= 0 then (z.toNat : FqToy)
  else -(((-z).toNat : FqToy))

-- Computable dense polynomial arithmetic over `Array FqToy` (canonical: no trailing zeros)
private def polyTrim (p : Array FqToy) : Array FqToy :=
  let rec go (sz : Nat) : Array FqToy :=
    match sz with
    | 0 => #[]
    | sz' + 1 =>
      if p.getD sz' 0 == 0 then go sz'
      else p.extract 0 (sz' + 1)
  go p.size

private def polyCoeff (p : Array FqToy) (k : Nat) : FqToy :=
  p.getD k 0

private def polyAdd (a b : Array FqToy) : Array FqToy :=
  let len := max a.size b.size
  let raw := (List.range len).toArray.map fun i => polyCoeff a i + polyCoeff b i
  polyTrim raw

private def polySub (a b : Array FqToy) : Array FqToy :=
  let len := max a.size b.size
  let raw := (List.range len).toArray.map fun i => polyCoeff a i - polyCoeff b i
  polyTrim raw

private def polyScale (a : Array FqToy) (s : FqToy) : Array FqToy :=
  if s == 0 then #[] else polyTrim (a.map (· * s))

private def polyMul (a b : Array FqToy) : Array FqToy :=
  if a.isEmpty || b.isEmpty then #[]
  else
    let outLen := a.size + b.size - 1
    let init := Array.replicate outLen (0 : FqToy)
    let filled := (List.range a.size).foldl (fun acc i =>
      let ai := a.getD i 0
      if ai == 0 then acc
      else (List.range b.size).foldl (fun acc2 j =>
        let cur := acc2.getD (i + j) 0
        acc2.set! (i + j) (cur + ai * b.getD j 0)) acc) init
    polyTrim filled

private def polyEval (p : Array FqToy) (x : FqToy) : FqToy :=
  p.foldr (fun c acc => acc * x + c) 0

private def polyFromRoots (roots : List FqToy) : Array FqToy :=
  roots.foldl (fun acc r => polyMul acc #[-r, 1]) #[1]

private def polyDerivative (p : Array FqToy) : Array FqToy :=
  if p.size <= 1 then #[]
  else polyTrim ((List.range (p.size - 1)).toArray.map fun i =>
    ((i + 1 : Nat) : FqToy) * p.getD (i + 1) 0)

-- Exact division of `p` by `(X - r)` using synthetic division
private def polyDivLinear (p : Array FqToy) (r : FqToy) : Array FqToy :=
  if p.size <= 1 then #[]
  else
    let n := p.size
    let rec go (idx : Nat) (carry : FqToy) (revQ : List FqToy) : List FqToy :=
      match idx with
      | 0 => revQ
      | idx' + 1 =>
        let coeff := p.getD idx' 0 + carry * r
        if idx' == 0 then revQ
        else go idx' coeff (coeff :: revQ)
    let lead := p.getD (n - 1) 0
    let qList := go (n - 1) lead [lead]
    polyTrim qList.toArray

private def polyDivMod (a b : Array FqToy) : Array FqToy × Array FqToy :=
  let a' := polyTrim a
  let b' := polyTrim b
  if b'.isEmpty then (#[], a')
  else
    let leadInv := (b'.getD (b'.size - 1) 0)⁻¹
    let rec go (q rem : Array FqToy) (fuel : Nat) : Array FqToy × Array FqToy :=
      match fuel with
      | 0 => (polyTrim q, polyTrim rem)
      | fuel' + 1 =>
        if rem.size < b'.size then (polyTrim q, polyTrim rem)
        else
          let shift := rem.size - b'.size
          let factor := rem.getD (rem.size - 1) 0 * leadInv
          let q' :=
            let base := if q.size <= shift then q ++ Array.replicate (shift + 1 - q.size) 0 else q
            base.set! shift (base.getD shift 0 + factor)
          let subTerm := Array.replicate shift 0 ++ polyScale b' factor
          let rem' := polySub rem subTerm
          go q' rem' fuel'
    go #[] a' (a'.size + 1)

private def linearCombPolys (polys : List (Array FqToy)) (coeffs : List FqToy) : Array FqToy :=
  (polys.zip coeffs).foldl (fun acc (p, c) =>
    if c == 0 then acc else polyAdd acc (polyScale p c)) #[]

private def lagrangeInterp (pts vals : List FqToy) : Array FqToy :=
  let wAll := polyFromRoots pts
  let wDeriv := polyDerivative wAll
  (pts.zip vals).foldl (fun acc (xk, yk) =>
    if yk == 0 then acc
    else
      let qk := polyDivLinear wAll xk
      let invDenom := (polyEval wDeriv xk)⁻¹
      polyAdd acc (polyScale qk (yk * invDenom))) #[]

-- Deterministic RowPoints matching `RowPoints::construct_bn254(&toy)`
private def constructToyRowPoints :
    List FqToy × FqToy × List FqToy × FqToy × List FqToy :=
  let mu : FqToy := (natModPow 5 ((toyParams.q - 1) / toyParams.U) toyParams.q : FqToy)
  let colPt : List FqToy := [1, 2, 3, 4, 5]
  let rho : FqToy := 6
  let usedInit : List FqToy := colPt ++ [rho]
  let muPows : List FqToy := [1, mu, mu * mu, mu * mu * mu]
  let rec findDeltas (cursor : Nat) (used usedCosets deltas : List FqToy) (fuel : Nat) :
      List FqToy :=
    match fuel with
    | 0 => deltas
    | fuel' + 1 =>
      if deltas.length >= toyParams.gatesMax then deltas
      else
        let cand : FqToy := (cursor : FqToy)
        if cand == 0 then findDeltas (cursor + 1) used usedCosets deltas fuel'
        else
          let coset := cand ^ toyParams.U
          let cosetUsed := usedCosets.any (· == coset)
          let pts := muPows.map (cand * ·)
          let clash := pts.any (fun p => used.any (· == p))
          if cosetUsed || clash then
            findDeltas (cursor + 1) used usedCosets deltas fuel'
          else
            findDeltas (cursor + 1) (used ++ pts) (usedCosets ++ [coset]) (deltas ++ [cand]) fuel'
  let delta := findDeltas 7 usedInit [] [] 256
  let gatePts := delta.foldl (fun acc d => acc ++ muPows.map (d * ·)) []
  let allPts := colPt ++ [rho] ++ gatePts
  (colPt, rho, delta, mu, allPts)

-- Params KAT serialization
private def paramsToJVal (name : String) (p : Praxis.Params) : JVal :=
  .obj [
    ("name", .str name),
    ("n_vars", .nat p.N),
    ("gates_max", .nat p.gatesMax),
    ("products_max", .nat p.productsMax),
    ("u", .nat p.U),
    ("d_deg", .nat p.D),
    ("mq", .nat p.Mq),
    ("wr", .nat p.Wr),
    ("e1", .nat p.E1),
    ("e1p", .nat p.E1p),
    ("n", .nat p.n),
    ("m", .nat p.m),
    ("c0", .nat p.c0),
    ("beta_dec", .str (toString p.beta)),
    ("beta_hex", .str (natToLeHex32 p.beta)),
    ("ring_d", .nat p.d),
    ("reserved", .nat p.reserved),
    ("rows", .nat p.rows),
    ("cols", .nat p.cols),
    ("k1", .nat p.K1),
    ("k2", .nat p.K2),
    ("seed_bits", .nat p.seedBits),
    ("message_bits", .nat p.messageBits),
    ("label_bits", .nat p.labelBits),
    ("name_bits", .nat p.nameBits),
    ("g", .nat p.g),
    ("t_bound_dec", .str (toString p.tBound)),
    ("count_g1", .nat (Praxis.countG1 p)),
    ("count_g2", .nat (Praxis.countG2 p)),
    ("valid", .bool true)
  ]

-- Deterministic 4-gate toy relation matching `deterministic_toy_relation`
private structure SparseGate where
  left : List (List (Nat × FqToy))
  right : List (List (Nat × FqToy))
  linear : List (Nat × FqToy)

private def dotSparse (f : List (Nat × FqToy)) (x : List FqToy) : FqToy :=
  f.foldl (fun acc (idx, c) => acc + c * (x[idx]?.getD 0)) 0

private def formCoeff (f : List (Nat × FqToy)) (i : Nat) : FqToy :=
  f.foldl (fun acc (idx, c) => if idx == i then acc + c else acc) 0

private def toyGates : List SparseGate :=
  [
    { left := [[(1, 1)]], right := [[(2, 1)]], linear := [(3, 1)] },
    { left := [[(1, 1), (3, 1)]], right := [[(2, 1)]], linear := [(4, 2)] },
    { left := [[(1, 1)], [(2, 1)]], right := [[(3, 1)], [(4, 1)]], linear := [(1, 2)] },
    { left := [], right := [], linear := [(0, -2), (1, 1), (4, 1)] }
  ]

private def sparseTermJVal (t : Nat × FqToy) : JVal :=
  .obj [("var_idx", .nat t.1), ("coeff", .str (frHex t.2))]

private def sparseFormJVal (f : List (Nat × FqToy)) : JVal :=
  .arr (f.map sparseTermJVal)

private def gateJVal (g : SparseGate) : JVal :=
  .obj [
    ("left", .arr (g.left.map sparseFormJVal)),
    ("right", .arr (g.right.map sparseFormJVal)),
    ("linear", sparseFormJVal g.linear)
  ]

-- Deterministic FormMatrix matching `deterministic_form_matrix`
private def toyFormMatrix : Praxis.FormMatrix toyParams := fun (row, colOpt) =>
  match colOpt with
  | none => fun off => ((3 * row.val + off.val + 1 : Nat) : FqToy)
  | some col => fun off => ((7 * row.val + 5 * col.val + off.val + 2 : Nat) : FqToy)

private def formMatrixJVal (A : Praxis.FormMatrix toyParams) : JVal :=
  let constCol := (List.finRange toyParams.rows).map fun rFin =>
    let rq := A (rFin, none)
    .arr ((List.finRange toyParams.d).map fun oFin =>
      .str (frHex (rq oFin)))
  let mat := (List.finRange toyParams.rows).map fun rFin =>
    .arr ((List.finRange toyParams.cols).map fun cFin =>
      let rq := A (rFin, some cFin)
      .arr ((List.finRange toyParams.d).map fun oFin =>
        .str (frHex (rq oFin))))
  .obj [("const_col", .arr constCol), ("mat", .arr mat)]

-- Kummer rawMul / reduceP / quotP over `Array FqToy` for tie scalars and cross scalars
private def kRawMul (a b : List FqToy) : List FqToy :=
  let n := toyParams.n
  (List.range (2 * n)).map fun k =>
    (List.range n).foldl (fun acc i =>
      if i <= k && k - i < n then
        acc + (a[i]?.getD 0) * (b[k - i]?.getD 0)
      else acc) 0

private def kQuotP (p : List FqToy) : List FqToy :=
  (List.range (toyParams.n - 1)).map fun e => p[e + toyParams.n]?.getD 0

private def kSigmaList (s : Nat) (a : List FqToy) : List FqToy :=
  let beta : FqToy := (toyParams.beta : FqToy)
  (List.range a.length).map fun e => (beta ^ (s * e)) * (a[e]?.getD 0)

private def cellWeightList (uw vw : List FqToy) (cl : Praxis.Cell toyParams) : FqToy :=
  let e := Praxis.cellExp cl
  match cl.2.1 with
  | .V => vw[e / 2]?.getD 0
  | _ => uw[e]?.getD 0

private def listOfFinFun {k : Nat} (f : Fin k → FqToy) : List FqToy :=
  (List.finRange k).map f

private def vecFromList {k : Nat} (xs : List FqToy) : Fin k → FqToy :=
  fun i => xs[i.val]?.getD 0

def buildBundle : JVal :=
  -- 1. Params
  let paramsJVal : List JVal := [
    paramsToJVal "main_bn254" mainParams,
    paramsToJVal "toy_bn254" toyParams
  ]

  -- 2. RowPoints
  let (colPt, rho, delta, mu, allPts) := constructToyRowPoints
  let rowPointsJVal : JVal := .obj [
    ("params_name", .str "toy_bn254"),
    ("col_pt", frListJVal colPt),
    ("rho", .str (frHex rho)),
    ("delta", frListJVal delta),
    ("mu", .str (frHex mu)),
    ("u", .nat toyParams.U),
    ("all_points", frListJVal allPts),
    ("admissible", .bool true)
  ]

  -- 3. QAP
  let witness : List FqToy := [1, 1, 1, 1, 1]
  let badWitness : List FqToy := [1, 1, 1, 0, 1]
  let z0Poly := polyFromRoots (rho :: colPt)
  let gatePts := allPts.drop (toyParams.N + 2)
  let zPoly := polyFromRoots (colPt ++ gatePts)
  let wAll := polyFromRoots allPts
  let wDeriv := polyDerivative wAll
  let basis := allPts.map fun xk =>
    let qk := polyDivLinear wAll xk
    let invD := (polyEval wDeriv xk)⁻¹
    polyScale qk invD
  let rhoIdx := toyParams.N + 1
  let lRhoPoly := basis[rhoIdx]?.getD #[]
  let z0Gate : List (List FqToy) := delta.map fun dt =>
    (List.range toyParams.U).map fun j => polyEval z0Poly (dt * mu ^ j)

  let nCols := toyParams.N + 1
  let aPolys := (List.range nCols).map fun i =>
    let colVals := (List.range nCols).map fun j =>
      if j == 0 then (0 : FqToy)
      else if i == j then 1
      else if i == 0 then -1
      else 0
    let e0i : FqToy := if i == 0 then 1 else 0
    let gateVals := (List.range toyParams.gatesMax).foldl (fun acc t =>
      let g := toyGates[t]?.getD { left := [], right := [], linear := [] }
      let z0Row := z0Gate[t]?.getD []
      acc ++ (List.range toyParams.U).map fun j =>
        let z0d := z0Row[j]?.getD 0
        if j == 0 then z0d * e0i
        else
          let f := j - 1
          if f < g.left.length then z0d * formCoeff (g.left[f]?.getD []) i
          else 0) []
    linearCombPolys basis (colVals ++ [e0i] ++ gateVals)

  let bPolys := (List.range nCols).map fun i =>
    let colVals := (List.range nCols).map fun j => if i == j then (1 : FqToy) else 0
    let e0i : FqToy := if i == 0 then 1 else 0
    let gateVals := (List.range toyParams.gatesMax).foldl (fun acc t =>
      let g := toyGates[t]?.getD { left := [], right := [], linear := [] }
      acc ++ (List.range toyParams.U).map fun j =>
        if j == 0 then -(formCoeff g.linear i)
        else
          let f := j - 1
          if f < g.right.length then formCoeff (g.right[f]?.getD []) i
          else 0) []
    linearCombPolys basis (colVals ++ [e0i] ++ gateVals)

  let rVals := (List.range toyParams.gatesMax).foldl (fun acc t =>
    let g := toyGates[t]?.getD { left := [], right := [], linear := [] }
    acc ++ (List.range toyParams.U).map fun j =>
      if j == 0 then -(witness[0]?.getD 0 * dotSparse g.linear witness)
      else
        let f := j - 1
        if f < g.left.length then
          dotSparse (g.left[f]?.getD []) witness * dotSparse (g.right[f]?.getD []) witness
        else 0) []
  let rPoly := lagrangeInterp gatePts rVals
  let axPoly := linearCombPolys aPolys witness
  let bxPoly := linearCombPolys bPolys witness
  let numO := polySub (polyMul axPoly bxPoly) (polyMul z0Poly rPoly)
  let (hoPoly, _) := polyDivMod numO zPoly
  let zKey := polyMul zPoly #[-rho, 1]
  let numK := polySub numO lRhoPoly
  let (hkPoly, _) := polyDivMod numK zKey

  let tauQap : FqToy := 997
  let aTau := aPolys.map (polyEval · tauQap)
  let bTau := bPolys.map (polyEval · tauQap)
  let z0Tau := polyEval z0Poly tauQap
  let zTau := polyEval zPoly tauQap
  let lRhoTau := polyEval lRhoPoly tauQap
  let axTau := polyEval axPoly tauQap
  let bxTau := polyEval bxPoly tauQap

  let qapJVal : JVal := .obj [
    ("params_name", .str "toy_bn254"),
    ("relation", .obj [
      ("n_vars", .nat toyParams.N),
      ("gates", .arr (toyGates.map gateJVal))
    ]),
    ("witness", frListJVal witness),
    ("bad_witness", frListJVal badWitness),
    ("a_polys", .arr (aPolys.map frArrJVal)),
    ("b_polys", .arr (bPolys.map frArrJVal)),
    ("z0", frArrJVal z0Poly),
    ("z", frArrJVal zPoly),
    ("l_rho", frArrJVal lRhoPoly),
    ("honest_quotient", .obj [
      ("hk", frArrJVal hkPoly),
      ("ho", frArrJVal hoPoly),
      ("r", frArrJVal rPoly)
    ]),
    ("tau", .str (frHex tauQap)),
    ("a_tau", frListJVal aTau),
    ("b_tau", frListJVal bTau),
    ("z0_tau", .str (frHex z0Tau)),
    ("z_tau", .str (frHex zTau)),
    ("l_rho_tau", .str (frHex lRhoTau)),
    ("ax_tau", .str (frHex axTau)),
    ("bx_tau", .str (frHex bxTau))
  ]

  -- 4. Kummer (calling upstream `Praxis.sigma`, `Praxis.kmul`, `Praxis.rqMul`, `Praxis.formVec`, `Praxis.zOf`, `Praxis.lam`, `Praxis.Uw`, `Praxis.Vw`)
  let betaFq : FqToy := (toyParams.beta : FqToy)
  let kAFun : Praxis.KPoly FqToy toyParams.n := fun i => ((i.val + 1 : Nat) : FqToy)
  let kBFun : Praxis.KPoly FqToy toyParams.n := fun i => ((2 * i.val + 3 : Nat) : FqToy)
  let sigmaS := 3
  let sigmaAFun := Praxis.sigma toyParams sigmaS kAFun
  let kmulABFun := Praxis.kmul toyParams kAFun kBFun

  let rqA : Praxis.Rq toyParams := fun i => if i.val == 0 then 5 else 9
  let rqB : Praxis.Rq toyParams := fun i => if i.val == 0 then 11 else 13
  let rqMulAB := Praxis.rqMul rqA rqB

  let vExpandedFun : Fin toyParams.n → Fin (toyParams.N + 1) → FqToy :=
    fun e c => Praxis.formVec toyFormMatrix e c
  let xVec : Fin (toyParams.N + 1) → FqToy := vecFromList witness
  let zFun := Praxis.zOf vExpandedFun xVec
  let uPolyList := (List.range toyParams.n).map (Praxis.Uw vExpandedFun xVec)
  let vPolyList := (List.range toyParams.n).map fun k =>
    if k % 2 == 0 then Praxis.Vw vExpandedFun xVec (k / 2) else (0 : FqToy)
  let wKeyVal := uPolyList[0]?.getD 0
  let lamS : FqToy := 17
  let lamAtSFun := Praxis.lam vExpandedFun lamS

  let zList := listOfFinFun zFun
  let uwEvenList := uPolyList
  let vwCompList := (List.range (toyParams.n / 2)).map fun j => Praxis.Vw vExpandedFun xVec j
  let sigUMp1 := kSigmaList (toyParams.m + 1) uwEvenList
  let sigZMm1 := kSigmaList (toyParams.m - 1) zList
  let sigZM := kSigmaList toyParams.m zList
  let sigZMp1 := kSigmaList (toyParams.m + 1) zList
  let subL (xs ys : List FqToy) : List FqToy := (xs.zip ys).map (fun (a, b) => a - b)
  let t1 := subL (kRawMul uwEvenList sigZM) (kRawMul vPolyList sigZMm1)
  let t2 := subL (kRawMul uwEvenList sigZMp1) (kRawMul sigUMp1 sigZMm1)
  let t3 := subL (kRawMul vPolyList sigZMp1) (kRawMul sigUMp1 sigZM)
  let q1 := kQuotP t1
  let q2 := kQuotP t2
  let q3 := kQuotP t3

  let kummerJVal : JVal := .obj [
    ("params_name", .str "toy_bn254"),
    ("beta", .str (frHex betaFq)),
    ("a", frListJVal (listOfFinFun kAFun)),
    ("b", frListJVal (listOfFinFun kBFun)),
    ("sigma_s", .nat sigmaS),
    ("sigma_a", frListJVal (listOfFinFun sigmaAFun)),
    ("kmul_ab", frListJVal (listOfFinFun kmulABFun)),
    ("rq_a", frListJVal (listOfFinFun rqA)),
    ("rq_b", frListJVal (listOfFinFun rqB)),
    ("rq_mul_ab", frListJVal (listOfFinFun rqMulAB)),
    ("form_matrix", formMatrixJVal toyFormMatrix),
    ("v_expanded", .arr ((List.finRange toyParams.n).map fun e => frListJVal (listOfFinFun (vExpandedFun e)))),
    ("x", frListJVal witness),
    ("z", frListJVal zList),
    ("u_poly", frListJVal uPolyList),
    ("v_poly", frListJVal vPolyList),
    ("w_key", .str (frHex wKeyVal)),
    ("lam_s", .str (frHex lamS)),
    ("lam_at_s", frListJVal (listOfFinFun lamAtSFun)),
    ("tie_poly_scalars", .arr [frListJVal t1, frListJVal t2, frListJVal t3]),
    ("tie_quot_scalars", .arr [frListJVal q1, frListJVal q2, frListJVal q3])
  ]

  -- 5. Enc / Dec (`expGroups`, `KatFormOracle`, `ZeroKdf`)
  let seedBytes : List Nat := (List.range 32).map fun i => (i * 3 + 1) % 256
  let msgBytes : List Nat := "praxis-lean-kat-test-message-32b".toUTF8.data.toList.map (·.toNat)
  let yCoins : List FqToy := (List.range nCols).map fun i => ((10 + i : Nat) : FqToy)
  let searchW0 : Nat := 3
  let searchW : List Nat := [1, 4, 0, 2]
  let tauC : FqToy := 1001
  let om12C : FqToy := 3
  let om22C : FqToy := 5
  let zetaC : FqToy := 7
  let zetaPC : FqToy := 11
  let zeta4C : FqToy := 13
  let piC : FqToy := 17
  let bEC : FqToy := 19
  let bOC : FqToy := 23
  let bVC : FqToy := 29
  let c1C : FqToy := 31
  let c2C : FqToy := 37
  let c3C : FqToy := 41
  let uC : FqToy := 43
  let alphaC : FqToy := 47
  let epsC : FqToy := 53

  -- rField matching `SearchSample.r_int`
  let centerA : Int := ((toyParams.N * (toyParams.g + 1) + 1) / 2 : Nat)
  let sumTail : Int := searchW.foldl (fun acc wi => acc + (2 + (wi : Int))) 0
  let r0Int : Int := centerA + (2 + (searchW0 : Int)) - (sumTail / 2)
  let rInt : List Int := r0Int :: searchW.map (fun wi => 2 + (wi : Int))
  let rField : List FqToy := rInt.map intToFq

  let aTauEnc := aPolys.map (polyEval · tauC)
  let bTauEnc := bPolys.map (polyEval · tauC)
  let z0TauEnc := polyEval z0Poly tauC
  let zTauEnc := polyEval zPoly tauC
  let lRhoTauEnc := polyEval lRhoPoly tauC

  let lamNegU := listOfFinFun (Praxis.lam vExpandedFun (-uC))
  let lamBPrimeU := listOfFinFun (Praxis.lam vExpandedFun (-betaFq * uC))
  let lamBetaM1U := listOfFinFun (Praxis.lam vExpandedFun ((betaFq ^ (toyParams.m - 1)) * uC))
  let epsInv := epsC⁻¹

  let piAt (k1 : Nat) : FqToy :=
    piC * (uC ^ (2 * k1)) * (1 + epsC * (betaFq ^ (2 * k1)))
  let bOfKind : Praxis.LegKind → FqToy
    | .E => bEC
    | .O => bOC
    | .V => bVC
  let legExp (l : Praxis.Leg toyParams) : Nat := l.1.base + 2 * toyParams.K1 * l.2.val
  let legScale (l : Praxis.Leg toyParams) : FqToy := bOfKind l.1 * (uC ^ (legExp l))
  let gammaCell (cl : Praxis.Cell toyParams) : FqToy := piAt cl.1.val * legScale cl.2

  -- G1
  let l1Rows := (List.range toyParams.K1).map fun k1 =>
    let pk1 := piAt k1
    yCoins.map (pk1 * ·)
  let l2Rows := (List.range toyParams.K1).map fun k1 =>
    let pk1 := piAt k1
    (yCoins.zip aTauEnc).map fun (yi, ai) => pk1 * (om12C * yi + om22C * ai)
  let sumList (xs : List FqToy) : FqToy := xs.foldl (· + ·) 0
  let totL1 := l1Rows.map sumList
  let totL2 := l2Rows.map sumList
  let qpVec := (List.range toyParams.E1).map fun s => zetaC * (tauC ^ s)
  let rpVec : List (Option FqToy) := (List.range (toyParams.U * toyParams.E1p)).map fun s =>
    if s % toyParams.U == 0 then none else some (zetaPC * (tauC ^ s))
  let gyVec := yCoins.map (zeta4C * ·)

  -- Legs and cells in canonical `legList` / `cellList` order
  let legs : List (Praxis.Leg toyParams) :=
    [.E, .O, .V].foldl (fun acc kind =>
      acc ++ (List.finRange toyParams.K2).map (fun k2 => (kind, k2))) []
  let cells : List (Praxis.Cell toyParams) :=
    (List.finRange toyParams.K1).foldl (fun acc k1 =>
      acc ++ legs.map (fun l => (k1, l))) []

  let om22Inv := om22C⁻¹
  let om12DivOm22 := om12C * om22Inv
  let zetaInv := zetaC⁻¹
  let zetaPInv := zetaPC⁻¹
  let zeta4Inv := zeta4C⁻¹
  let kummerAtU := (uC ^ toyParams.n) - (toyParams.c0 : FqToy)

  let r1Plain := legs.map fun l =>
    let ls := legScale l
    let xExp := legExp l
    let ux := uC ^ xExp
    let bpUx := (-betaFq * uC) ^ xExp
    (List.range nCols).map fun j =>
      let maskJ := match l.1 with
        | .V => ux * (c3C * (lamBPrimeU[j]?.getD 0) - c1C * (lamBetaM1U[j]?.getD 0))
        | _ =>
          ux * (c1C * (lamNegU[j]?.getD 0) + c2C * (lamBPrimeU[j]?.getD 0)) -
            (epsInv * bpUx) * (c2C * (lamBetaM1U[j]?.getD 0) + c3C * (lamNegU[j]?.getD 0))
      let h1J := ls * ((rField[j]?.getD 0) + (aTauEnc[j]?.getD 0)) + maskJ
      let h2J := ls * ((bTauEnc[j]?.getD 0) - (yCoins[j]?.getD 0))
      h1J - om12DivOm22 * h2J
  let r2Plain := legs.map fun l =>
    let ls := legScale l
    (List.range nCols).map fun j =>
      let h2J := ls * ((bTauEnc[j]?.getD 0) - (yCoins[j]?.getD 0))
      h2J * om22Inv
  let totR1Plain := r1Plain.map sumList
  let totR2Plain := r2Plain.map sumList
  let scPlain := legs.map legScale

  let tauE1 := tauC ^ toyParams.E1
  let tauUE1p := tauC ^ (toyParams.U * toyParams.E1p)
  let qbPlain := cells.map fun cl =>
    let gCl := gammaCell cl
    let isKey := cl.1.val == 0 && cl.2.1 == .E && cl.2.2.val == 0
    let zClTau := if isKey then zTauEnc * (tauC - rho) else zTauEnc
    let qbBase := gCl * zClTau * zetaInv
    (List.range toyParams.Mq).map fun j => qbBase * (tauE1 ^ j)
  let rbPlain := cells.map fun cl =>
    let gCl := gammaCell cl
    let rbBase := gCl * z0TauEnc * zetaPInv
    (List.range toyParams.Wr).map fun j => rbBase * (tauUE1p ^ j)

  let crossVals : List FqToy := [c1C * epsC, c2C * epsC, c3C * epsC, c2C * epsInv, c3C * epsInv]
  let gbPlain := crossVals.map fun cv =>
    let base := piC * cv * zeta4Inv
    (List.range (2 * toyParams.n - 1)).map fun e => base * (uC ^ e)
  let tieCs : List FqToy := [c1C, c2C, c3C]
  let gmPlain := tieCs.map fun tc =>
    let base := piC * tc * kummerAtU * zeta4Inv
    (List.range (toyParams.n - 1)).map fun e => base * (uC ^ e)

  let encodeSector (sc : FqToy) : JVal :=
    let sVec (xs : List FqToy) := frListJVal (xs.map (sc * ·))
    let sMat (ms : List (List FqToy)) := .arr (ms.map sVec)
    .obj [
      ("r1", sMat r1Plain),
      ("r2", sMat r2Plain),
      ("tot_r1", sVec totR1Plain),
      ("tot_r2", sVec totR2Plain),
      ("qb", sMat qbPlain),
      ("rb", sMat rbPlain),
      ("sc", sVec scPlain),
      ("gb", sMat gbPlain),
      ("gm", sMat gmPlain)
    ]

  let kappaVal := (piAt 0 * bEC) * lRhoTauEnc
  let ctGtVal := alphaC * kappaVal

  -- Cross scalars matching `honest_cross_scalars`
  let crossLen := 2 * toyParams.n - 1
  let addShift (dst : Array FqToy) (scale a : FqToy) (k : Nat) : Array FqToy :=
    if scale == 0 then dst
    else
      (List.range toyParams.n).foldl (fun acc d =>
        let e := k + d
        if e < crossLen then
          acc.set! e (acc.getD e 0 + scale * (a ^ d) * (zList[d]?.getD 0))
        else acc) dst
  let initCross := Array.replicate 5 (Array.replicate crossLen (0 : FqToy))
  let crossArrays := cells.foldl (fun acc cl =>
    let wc := cellWeightList uwEvenList vwCompList cl
    if wc == 0 then acc
    else
      let k := Praxis.cellExp cl
      let thetaC := betaFq ^ (2 * cl.1.val)
      let betaLegC := (-betaFq) ^ (legExp cl.2)
      match cl.2.1 with
      | .V =>
        let a0 := addShift (acc.getD 0 #[]) (-(thetaC * wc)) (betaFq ^ (toyParams.m - 1)) k
        let a2 := addShift (acc.getD 2 #[]) (thetaC * wc) (-betaFq) k
        (acc.set! 0 a0).set! 2 a2
      | _ =>
        let a0 := addShift (acc.getD 0 #[]) (thetaC * wc) (-1) k
        let a1 := addShift (acc.getD 1 #[]) (thetaC * wc) (-betaFq) k
        let a3 := addShift (acc.getD 3 #[]) (-(betaLegC * wc)) (betaFq ^ (toyParams.m - 1)) k
        let a4 := addShift (acc.getD 4 #[]) (-(betaLegC * wc)) (-1) k
        ((((acc.set! 0 a0).set! 1 a1).set! 3 a3).set! 4 a4)) initCross
  let crossScalars := crossArrays.toList.map (·.toList)

  -- Decryption evaluations in ExpGroups
  let dotLists (xs ys : List FqToy) : FqToy :=
    (xs.zip ys).foldl (fun acc (a, b) => acc + a * b) 0
  let evalCombExp (secScale : FqToy) : FqToy :=
    let l1X := l1Rows.map (dotLists · witness)
    let l2X := l2Rows.map (dotLists · witness)
    let r1X := r1Plain.map (fun row => secScale * dotLists row witness)
    let r2X := r2Plain.map (fun row => secScale * dotLists row witness)
    let term1 := (List.finRange toyParams.K1).foldl (fun acc k1 =>
      let (accR1, accR2) := (legs.zip (r1X.zip r2X)).foldl (fun (a1, a2) (l, (r1v, r2v)) =>
        let w := cellWeightList uwEvenList vwCompList (k1, l)
        (a1 + w * r1v, a2 + w * r2v)) (0, 0)
      acc + (l1X[k1.val]?.getD 0) * accR1 + (l2X[k1.val]?.getD 0) * accR2) 0
    let term2 := (cells.zip (qbPlain.zip rbPlain)).foldl (fun acc (cl, (qbRow, rbRow)) =>
      let isKey := cl.1.val == 0 && cl.2.1 == .E && cl.2.2.val == 0
      let w := cellWeightList uwEvenList vwCompList cl
      let hPoly := if isKey then hkPoly else hoPoly
      let qSum := (List.range toyParams.Mq).foldl (fun accJ j =>
        let qbVal := secScale * (qbRow[j]?.getD 0)
        let qpSum := (List.range toyParams.E1).foldl (fun accA a =>
          accA + w * polyCoeff hPoly (a + toyParams.E1 * j) * (qpVec[a]?.getD 0)) 0
        accJ + qpSum * qbVal) 0
      let rSum := (List.range toyParams.Wr).foldl (fun accJ j =>
        let rbVal := secScale * (rbRow[j]?.getD 0)
        let rpSum := (List.range (toyParams.U * toyParams.E1p)).foldl (fun accA a =>
          if a % toyParams.U == 0 then accA
          else
            let rpVal := (rpVec[a]?.getD none).getD 0
            accA + w * polyCoeff rPoly (a + toyParams.U * toyParams.E1p * j) * rpVal) 0
        accJ + rpSum * rbVal) 0
      acc + qSum + rSum) 0
    let gyX := dotLists gyVec witness
    let tQuots := [q1, q2, q3]
    let gmSum := (tQuots.zip gmPlain).foldl (fun acc (qRow, gmRow) =>
      acc + secScale * dotLists qRow gmRow) 0
    let gbSum := (crossScalars.zip gbPlain).foldl (fun acc (cRow, gbRow) =>
      acc + secScale * dotLists cRow gbRow) 0
    term1 - term2 - gyX * (gmSum + gbSum)

  let evalPsiExp (secScale : FqToy) : FqToy :=
    let l1X := l1Rows.map (dotLists · witness)
    (List.finRange toyParams.K1).foldl (fun acc k1 =>
      let scSum := (legs.zip scPlain).foldl (fun accL (l, scV) =>
        let w := cellWeightList uwEvenList vwCompList (k1, l)
        accL + w * (secScale * scV)) 0
      acc + (l1X[k1.val]?.getD 0) * scSum) 0

  let lam0Val := evalCombExp 1
  let lam1Val := evalCombExp alphaC
  let psi0Val := evalPsiExp 1
  let psi1Val := evalPsiExp alphaC

  let hInt : Int := (((toyParams.g + 1) / 2 + 1 : Nat) : Int)
  let sum2xM1 : Int := (witness.drop 1).foldl (fun acc xi =>
    acc + (2 * (xi.val : Int) - 1)) 0
  let cxInt : Int := Int.ediv (2 * (centerA + hInt) + sum2xM1 * hInt) 2
  let hPrime := lam1Val - wKeyVal * ctGtVal - intToFq cxInt * psi1Val
  let tBoundInt : Int := (toyParams.tBound : Int)
  let tFoundOpt : Option Int :=
    (List.range (2 * toyParams.tBound + 1)).findSome? fun offset =>
      let cand : Int := (offset : Int) - tBoundInt
      if intToFq cand * psi1Val == hPrime then some cand else none
  let tInt : Int := tFoundOpt.getD 0
  let recKappa := (lam0Val - intToFq (cxInt + tInt) * psi0Val) * wKeyVal⁻¹

  let encDecJVal : JVal := .obj [
    ("params_name", .str "toy_bn254"),
    ("seed_hex", .str (bytesToHex seedBytes)),
    ("msg_hex", .str (bytesToHex msgBytes)),
    ("coins", .obj [
      ("y", frListJVal yCoins),
      ("search_w0", .nat searchW0),
      ("search_w", .arr (searchW.map .nat)),
      ("tau", .str (frHex tauC)),
      ("om12", .str (frHex om12C)),
      ("om22", .str (frHex om22C)),
      ("zeta", .str (frHex zetaC)),
      ("zeta_p", .str (frHex zetaPC)),
      ("zeta4", .str (frHex zeta4C)),
      ("pi", .str (frHex piC)),
      ("b_e", .str (frHex bEC)),
      ("b_o", .str (frHex bOC)),
      ("b_v", .str (frHex bVC)),
      ("c1", .str (frHex c1C)),
      ("c2", .str (frHex c2C)),
      ("c3", .str (frHex c3C)),
      ("u", .str (frHex uC)),
      ("alpha", .str (frHex alphaC)),
      ("eps", .str (frHex epsC))
    ]),
    ("form_matrix", formMatrixJVal toyFormMatrix),
    ("kappa", .str (frHex kappaVal)),
    ("ct_gt", .str (frHex ctGtVal)),
    ("cm_zero_kdf_hex", .str (bytesToHex msgBytes)),
    ("ciphertext_exp", .obj [
      ("l1", .arr (l1Rows.map frListJVal)),
      ("l2", .arr (l2Rows.map frListJVal)),
      ("tot_l1", frListJVal totL1),
      ("tot_l2", frListJVal totL2),
      ("qp", frListJVal qpVec),
      ("rp", .arr (rpVec.map fun opt => match opt with | none => .null | some x => .str (frHex x))),
      ("gy", frListJVal gyVec),
      ("g2_plain", encodeSector 1),
      ("g2_alpha", encodeSector alphaC)
    ]),
    ("dec_trace", .obj [
      ("cross_scalars", .arr (crossScalars.map frListJVal)),
      ("lam0", .str (frHex lam0Val)),
      ("lam1", .str (frHex lam1Val)),
      ("psi0", .str (frHex psi0Val)),
      ("psi1", .str (frHex psi1Val)),
      ("c_x_dec", .str (toString cxInt)),
      ("t_dec", .str (toString tInt)),
      ("recovered_kappa", .str (frHex recKappa))
    ])
  ]

  .obj [
    ("kat_version", .nat 1),
    ("upstream_repo", .str "https://github.com/psivesely/praxis-lean"),
    ("upstream_commit", .str "60d3defeebd77caa0e57babe97991e672b948bb6"),
    ("lean_toolchain", .str "leanprover/lean4:v4.33.1"),
    ("bn254_q_dec", .str (toString mainParams.q)),
    ("params", .arr paramsJVal),
    ("row_points", rowPointsJVal),
    ("qap", qapJVal),
    ("kummer", kummerJVal),
    ("enc_dec", encDecJVal)
  ]

end PraxisKatGen

def main : IO Unit := do
  IO.println (PraxisKatGen.renderJsonPretty 0 PraxisKatGen.buildBundle)
