//! Zcash Ironwood (NU6.3) witness encryption integration for `praxis-core`.
//!
//! Bridges Ironwood's Pasta/Pallas shielded pool types (aligned with `zcash/ironwood`)
//! with Praxis witness encryption over BN254 (aligned with `psivesely/praxis-lean`).

pub mod bn254_verifier;
pub mod compiler;
pub mod groth16_bridge;
pub mod ironwood_crypto;
pub mod poseidon_constants;
pub mod types;

pub use bn254_verifier::{
    Bn254G1Var, Bn254G2Var, Groth16RelationSummary, NonNativeFq2Var, NonNativeFqVar,
    compile_groth16_proof_curve_checks,
};
pub use compiler::{BitVar, BooleanRelationBuilder};
pub use groth16_bridge::{
    IronwoodActionBindingCircuit, IronwoodGroth16Package, prove_ironwood_action_groth16,
};
pub use ironwood_crypto::{
    IronwoodActionCoreWitness, derive_nullifier, extract_p, ivk_q, merkle_q, note_q, nullifier_k,
    poseidon_hash_2, poseidon_permute, spend_auth_g, spend_auth_rk, value_commit, value_commit_r,
    value_commit_v,
};
pub use types::{
    IronwoodActionPublic, IronwoodMerklePath, IronwoodNote, MERKLE_DEPTH,
    pallas_base_to_bn254_digest,
};

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bn254::Fr;
    use group::Group;
    use pasta_curves::pallas;
    use praxis_core::{
        Blake3FormOracle, Blake3Kdf, Bn254Groups, Msg, Params, PublicParams, QapData, Relation,
        RowPoints, decrypt, encrypt,
    };
    use rand::{SeedableRng, rngs::StdRng};

    fn sample_ironwood_action_public() -> IronwoodActionPublic {
        let g = pallas::Point::generator();
        IronwoodActionPublic {
            rt: pallas::Base::from(0x1111_2222_3333_4444u64),
            cv_net: g * pallas::Scalar::from(7u64),
            nf_old: pallas::Base::from(0xAAAA_BBBB_CCCC_DDDDu64),
            rk: g * pallas::Scalar::from(13u64),
            cm_x: pallas::Base::from(0x5555_6666_7777_8888u64),
            enable_spends: true,
            enable_outputs: true,
        }
    }

    #[test]
    fn groth16_wrapper_for_ironwood_action_verifies() {
        let mut rng = StdRng::seed_from_u64(0x1204_0001);
        let action_pub = sample_ironwood_action_public();
        let nk = pallas::Base::from(999u64);
        let rho = pallas::Base::from(12345u64);
        let rseed = pallas::Base::from(67890u64);

        let (_pk, pkg) =
            prove_ironwood_action_groth16(action_pub, 50_000_000, &nk, &rho, &rseed, &mut rng)
                .expect("Groth16 proof generation must succeed");
        assert!(pkg.verify().expect("Groth16 verification must run"));

        // Tampering with a public input invalidates the proof
        let mut bad_pkg = pkg;
        bad_pkg.public_inputs[0] += Fr::from(1u64);
        assert!(!bad_pkg.verify().unwrap());
    }

    #[test]
    fn end_to_end_praxis_we_for_ironwood_predicate_on_bn254() {
        // Compile a small Ironwood-bound predicate (checking an 8-bit secret opening whose
        // XOR with the low byte of the IronwoodActionPublic digest equals a target mask,
        // plus an AND-parity check) into a Praxis Relation, and run real BN254 pairing WE!
        let action_pub = sample_ironwood_action_public();
        let action_byte = action_pub.canonical_bytes()[0];
        let secret_opening: u8 = 0b1011_0101;
        let expected_xor: u8 = secret_opening ^ action_byte;

        // Allocate 8 bits for secret_opening and 4 bits for pairwise AND checks (N = 12).
        let mut builder = BooleanRelationBuilder::new();
        let secret_bits = builder.alloc_u64_bits(secret_opening as u64, 8);
        let action_bits = builder.alloc_u64_bits(action_byte as u64, 8);
        let xor_bits = builder.alloc_u64_bits(expected_xor as u64, 8);

        // Pin action_bits and xor_bits to the public Ironwood Action digest byte and target,
        // and enforce secret_bits[i] XOR action_bits[i] == xor_bits[i].
        // Using 24 vars, 24 gates, U = 4, n = 8, ring_d = 2, K1 = 2, K2 = 2, Mq = 4, Wr = 4, g = 5.
        for i in 0..8 {
            builder.enforce_const(action_bits[i], ((action_byte >> i) & 1) == 1);
            builder.enforce_const(xor_bits[i], ((expected_xor >> i) & 1) == 1);
            builder.enforce_xor(secret_bits[i], action_bits[i], xor_bits[i]);
        }

        let params = Params::for_bn254_circuit(24, 24, 4, 8, 2, 2, 2, 4, 4, 5)
            .expect("valid BN254 circuit params");
        let (rel, witness) = builder.build(&params).unwrap();
        assert!(rel.is_witness(&witness));

        let pts = RowPoints::construct_bn254(&params).unwrap();
        let qap = QapData::from_relation(&params, pts, &rel).unwrap();
        let pp = PublicParams::setup(params.clone(), rel, qap).unwrap();

        let mut rng = StdRng::seed_from_u64(0x1204_BEEF);
        let payload: Msg = *b"ironwood-nu6.3-witness-encrypted";
        let ct =
            encrypt::<Bn254Groups, _, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &payload, &mut rng)
                .unwrap();
        assert!(ct.check_counts(&params));

        // Decrypt with valid Ironwood witness on real BN254 pairings
        let decrypted =
            decrypt::<Bn254Groups, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &ct, &witness)
                .unwrap()
                .expect("valid Ironwood witness must decrypt");
        assert_eq!(decrypted, payload);

        // Flip a bit in the secret witness -> rejected
        let mut wrong_bits = vec![false; 24];
        for i in 0..8 {
            wrong_bits[i] = (((secret_opening ^ 1) >> i) & 1) == 1;
            wrong_bits[8 + i] = ((action_byte >> i) & 1) == 1;
            wrong_bits[16 + i] = ((expected_xor >> i) & 1) == 1;
        }
        let wrong_witness = Relation::<Fr>::witness_from_bits(&wrong_bits);
        assert!(
            decrypt::<Bn254Groups, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &ct, &wrong_witness)
                .is_err()
        );
    }
}
