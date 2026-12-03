use ark_ff::PrimeField;
use ark_serialize::CanonicalSerialize;
use praxis_core::{
    Params, dec::honest_cross_scalars, kummer::HonestWeights, stack::honest_tie_scalars,
};
use rand::{SeedableRng, rngs::StdRng};
use std::time::Instant;

// RAYON_NUM_THREADS=8 cargo test --release -p praxis-core --test decryption_coefficients -- --ignored --nocapture
#[test]
#[ignore = "times dense decryption coefficients at the main curve dimensions"]
fn main_decryption_coefficients() {
    fn run<F: PrimeField>(name: &str, p: Params, expected_hash: &str) {
        let beta = p.beta_field::<F>().unwrap();
        let mut rng = StdRng::seed_from_u64(123456);
        let z = (0..p.n).map(|_| F::rand(&mut rng)).collect();
        let start = Instant::now();
        let weights = HonestWeights::compute_from_z(&p, beta, z);
        let (ties, quotients) = honest_tie_scalars(&p, beta, &weights);
        let cross = honest_cross_scalars(&p, beta, &weights);
        eprintln!("{name} (n={}): {:?}", p.n, start.elapsed());

        // These digests come from the original coefficient-by-coefficient implementation.
        let mut digest = blake3::Hasher::new();
        for poly in [&weights.z, &weights.u_poly, &weights.v_poly]
            .into_iter()
            .chain(&ties)
            .chain(&quotients)
            .chain(&cross)
        {
            poly.serialize_compressed(&mut digest).unwrap();
        }
        assert_eq!(digest.finalize().to_hex().as_str(), expected_hash);
    }

    run::<ark_bn254::Fr>(
        "BN254",
        Params::main_bn254(),
        "1ea53500920ddc02aac7cc3cc3cb1f68cdc58f0b8ca691267c975af582daf927",
    );
    run::<ark_bw6_761::Fr>(
        "BW6-761",
        Params::main_bw6_761(),
        "be91638713171a57d673a19edd0575c1e3ae120f061b0876880123921d1a2c22",
    );
}
