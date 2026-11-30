use std::io::Cursor;

use group::Group;
use pasta_curves::pallas;
use praxis_ironwood::{
    FinalityMode, IronwoodActionPublic, MockRpcState, MockZcashRpcServer, RpcError,
    SecurityProfile, TflBlockFinality, ZcashRpcClient, ZcashRpcConfig, claim_secure_swap,
    create_buyer_payment_proof, create_marketplace_listing, create_secure_swap_offer,
    encrypt_secure_swap, fr_from_hex, sample_merchant_payment,
    verify_finalized_snapshot_header_digest, verify_payment_and_issue_unlock,
};
use rand::{SeedableRng, rngs::StdRng};

fn encode_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[test]
fn happy_path_v5_orchard_and_crosslink_finalized() {
    let (server, fixture) = MockZcashRpcServer::with_sample_ironwood_tx(101, true, false).unwrap();
    let client = ZcashRpcClient::new(server.config()).unwrap();

    let res = client
        .fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::RequireCrosslink)
        .unwrap();
    assert_eq!(res.network, "zcash-mainnet");
    assert!(res.is_crosslink_finalized);
    assert_eq!(res.snapshot.tx_block_height, fixture.tx_height);
    assert_eq!(res.snapshot.block_height, fixture.finalized_height);
    assert_eq!(res.action_publics, vec![fixture.action_public]);
    assert_eq!(res.bundle, fixture.bundle);
    assert_eq!(res.tree_root, fixture.tree_root_fr);
    assert!(res.fat_pointer.is_some());
    assert!(verify_finalized_snapshot_header_digest(&res.snapshot, res.tree_root).unwrap());
}

#[test]
fn happy_path_v6_ironwood_basic_auth_and_chunked_encoding() {
    let (server, fixture) = MockZcashRpcServer::with_sample_ironwood_tx(202, true, true).unwrap();
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        st.required_auth = Some(("zcash_user".into(), "zcash_pass_123".into()));
        st.chunked_encoding = true;
    }

    // Wrong credentials -> AuthFailed(401)
    let bad_client = ZcashRpcClient::new(
        ZcashRpcConfig::new(server.url()).with_auth("zcash_user", "wrong_pass"),
    )
    .unwrap();
    assert!(matches!(
        bad_client.get_blockchain_info(),
        Err(RpcError::AuthFailed(401))
    ));

    // Correct credentials via ZcashRpcConfig::with_auth
    let client = ZcashRpcClient::new(server.config()).unwrap();
    let (snapshot, bundle) = client.fetch_finalized_bundle(&fixture.txid).unwrap();
    assert_eq!(bundle, fixture.bundle);
    assert_eq!(snapshot.block_height, fixture.finalized_height);

    // Also via URL-embedded credentials http://user:pass@host:port
    let url_with_creds = server
        .url()
        .replacen("http://", "http://zcash_user:zcash_pass_123@", 1);
    let url_client = ZcashRpcClient::new(ZcashRpcConfig::new(url_with_creds)).unwrap();
    let info = url_client.get_blockchain_info().unwrap();
    assert_eq!(info.chain, "main");
}

#[test]
fn happy_path_pow_fallback_when_crosslink_unsupported_or_inactive() {
    // 1. Crosslink unsupported (-32601)
    let (server, fixture) = MockZcashRpcServer::with_sample_ironwood_tx(303, false, true).unwrap();
    let client = ZcashRpcClient::new(server.config().with_min_confirmations(6)).unwrap();

    // RequireCrosslink must reject -32601
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::RequireCrosslink),
        Err(RpcError::NotFinalized(_))
    ));

    // Auto falls back cleanly to PoW when confirmations >= min_confirmations
    let res = client
        .fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto)
        .unwrap();
    assert!(!res.is_crosslink_finalized);
    assert_eq!(res.snapshot.tx_block_height, fixture.tx_height);
    assert_eq!(res.snapshot.block_height, fixture.finalized_height);

    // 2. Crosslink present but inactive (get_tfl_final_block_height_and_hash returns null)
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        st.crosslink_enabled = true;
        st.crosslink_inactive = true;
    }
    let res_inactive = client
        .fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto)
        .unwrap();
    assert!(!res_inactive.is_crosslink_finalized);
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::RequireCrosslink),
        Err(RpcError::NotFinalized(_))
    ));
}

#[test]
fn happy_path_zebra_tx_without_blockhash_and_multi_action_validation() {
    let (server, fixture) = MockZcashRpcServer::with_sample_ironwood_tx(404, true, true).unwrap();
    let second_action = fixture.bundle.actions[0].clone();
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        let tx = st
            .txs_by_id
            .get_mut(&fixture.txid.to_ascii_lowercase())
            .unwrap();
        // Omit blockhash (Zebra style) and include two actions
        tx.blockhash = None;
        if let Some(ref mut iw) = tx.ironwood {
            iw.actions.push(second_action);
        }
        // Use verbosity-2 object style in block.tx
        let blk = st
            .blocks_by_hash
            .get_mut(&fixture.tx_block_hash.to_ascii_lowercase())
            .unwrap();
        blk.tx = Some(vec![serde_json::json!({ "txid": fixture.txid })]);
    }

    let client = ZcashRpcClient::new(server.config()).unwrap();
    let res = client
        .fetch_finalized_tx_snapshot_at_action(&fixture.txid, 1, FinalityMode::Auto)
        .unwrap();
    assert_eq!(res.action_index, 1);
    assert_eq!(res.action_publics.len(), 2);

    // Out-of-bounds action_index rejected cleanly
    assert!(matches!(
        client.fetch_finalized_tx_snapshot_at_action(&fixture.txid, 2, FinalityMode::Auto),
        Err(RpcError::Validation(_))
    ));
}

#[test]
fn crosslink_not_finalized_never_downgrades_to_pow() {
    let (server, fixture) = MockZcashRpcServer::with_sample_ironwood_tx(505, true, true).unwrap();
    // Tx block has 100 PoW confirmations, yet Crosslink reports NotYetFinalized / CantBeFinalized / null
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        if let Some(blk) = st
            .blocks_by_hash
            .get_mut(&fixture.tx_block_hash.to_ascii_lowercase())
        {
            blk.confirmations = 100;
        }
        st.crosslink_finality_override = Some(TflBlockFinality::NotYetFinalized);
    }

    let client = ZcashRpcClient::new(server.config().with_min_confirmations(6)).unwrap();
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto),
        Err(RpcError::NotFinalized(_))
    ));

    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        st.crosslink_finality_override = Some(TflBlockFinality::CantBeFinalized);
    }
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto),
        Err(RpcError::NotFinalized(_))
    ));

    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        st.crosslink_finality_override = None;
        st.crosslink_null_status = true;
    }
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto),
        Err(RpcError::NotFinalized(_))
    ));
}

#[test]
fn negative_http_jsonrpc_mempool_and_validation_matrix() {
    let (server, fixture) = MockZcashRpcServer::with_sample_ironwood_tx(606, false, true).unwrap();
    let client = ZcashRpcClient::new(server.config().with_min_confirmations(6)).unwrap();

    // 1. https:// rejected without panic or plaintext connection
    assert!(matches!(
        ZcashRpcClient::new(ZcashRpcConfig::new("https://127.0.0.1:8232")),
        Err(RpcError::UnsupportedScheme(_))
    ));

    // 2. Unknown txid -> JSON-RPC -5
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&"12".repeat(32), FinalityMode::Auto),
        Err(RpcError::JsonRpc { code: -5, .. })
    ));

    // 3. HTTP 500
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        st.force_http_status = Some((500, "internal error".into()));
    }
    assert!(matches!(
        client.get_blockchain_info(),
        Err(RpcError::HttpStatus { status: 500, .. })
    ));

    // 4. Malformed JSON
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        st.force_http_status = None;
        st.force_malformed_json = true;
    }
    assert!(matches!(
        client.get_blockchain_info(),
        Err(RpcError::Json(_))
    ));

    // 5. Low PoW confirmations (2 < 6)
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        st.force_malformed_json = false;
        st.blocks_by_hash
            .get_mut(&fixture.tx_block_hash.to_ascii_lowercase())
            .unwrap()
            .confirmations = 2;
    }
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto),
        Err(RpcError::NotFinalized(_))
    ));

    // 6. Negative confirmations (orphaned block)
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        st.blocks_by_hash
            .get_mut(&fixture.tx_block_hash.to_ascii_lowercase())
            .unwrap()
            .confirmations = -1;
    }
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto),
        Err(RpcError::NotFinalized(_))
    ));

    // Restore block confirmations for remaining tx/bundle checks
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        st.blocks_by_hash
            .get_mut(&fixture.tx_block_hash.to_ascii_lowercase())
            .unwrap()
            .confirmations = 11;
    }

    // 7. Mempool tx (no blockhash, no height)
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        let tx = st
            .txs_by_id
            .get_mut(&fixture.txid.to_ascii_lowercase())
            .unwrap();
        tx.blockhash = None;
        tx.height = None;
        tx.confirmations = Some(0);
    }
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto),
        Err(RpcError::NotFinalized(_))
    ));

    // Restore tx height/blockhash, break block tx list membership
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        let tx = st
            .txs_by_id
            .get_mut(&fixture.txid.to_ascii_lowercase())
            .unwrap();
        tx.blockhash = Some(fixture.tx_block_hash.clone());
        tx.height = Some(fixture.tx_height as i64);
        tx.confirmations = Some(11);
        st.blocks_by_hash
            .get_mut(&fixture.tx_block_hash.to_ascii_lowercase())
            .unwrap()
            .tx = Some(vec![serde_json::Value::String("99".repeat(32))]);
    }
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto),
        Err(RpcError::Validation(_))
    ));

    // Restore tx list, remove both ironwood and orchard bundles
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        st.blocks_by_hash
            .get_mut(&fixture.tx_block_hash.to_ascii_lowercase())
            .unwrap()
            .tx = Some(vec![serde_json::Value::String(fixture.txid.clone())]);
        let tx = st
            .txs_by_id
            .get_mut(&fixture.txid.to_ascii_lowercase())
            .unwrap();
        tx.ironwood = None;
        tx.orchard = None;
    }
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto),
        Err(RpcError::Validation(_))
    ));

    // 8. Non-canonical Pallas Fp in bundle nullifier & finalorchardroot
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        let mut bad_bundle = fixture.bundle.clone();
        bad_bundle.actions[0].nullifier = "ff".repeat(32);
        let tx = st
            .txs_by_id
            .get_mut(&fixture.txid.to_ascii_lowercase())
            .unwrap();
        tx.ironwood = Some(praxis_ironwood::RpcOrchardBundle {
            anchor: Some(bad_bundle.anchor),
            flags: Some(bad_bundle.flags),
            actions: bad_bundle.actions,
            value_balance_zat: Some(0),
        });
    }
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto),
        Err(RpcError::Validation(_))
    ));

    // Restore valid bundle, poison finalorchardroot with non-canonical Fp
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        let tx = st
            .txs_by_id
            .get_mut(&fixture.txid.to_ascii_lowercase())
            .unwrap();
        tx.ironwood = Some(praxis_ironwood::RpcOrchardBundle {
            anchor: Some(fixture.bundle.anchor.clone()),
            flags: Some(fixture.bundle.flags.clone()),
            actions: fixture.bundle.actions.clone(),
            value_balance_zat: Some(0),
        });
        st.blocks_by_hash
            .get_mut(&fixture.finalized_block_hash.to_ascii_lowercase())
            .unwrap()
            .finalorchardroot = Some("ff".repeat(32));
    }
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto),
        Err(RpcError::Validation(_))
    ));
}

#[test]
fn end_to_end_rpc_to_secure_swap_and_marketplace_unlock() {
    let mut rng = StdRng::seed_from_u64(0xCAFE_7788);
    let (server, fixture) = MockZcashRpcServer::with_sample_ironwood_tx(707, true, true).unwrap();
    let client = ZcashRpcClient::new(server.config().with_min_confirmations(6)).unwrap();

    // 1. Fetch FinalizedBlockSnapshot + ZcashRpcOrchardBundle over HTTP/1.1 JSON-RPC 2.0
    let (rpc_snapshot, rpc_bundle) = client.fetch_finalized_bundle(&fixture.txid).unwrap();
    assert_eq!(
        IronwoodActionPublic::from_zcash_rpc_bundle(&rpc_bundle, 0).unwrap(),
        fixture.action_public
    );

    // 2. Run full SecureAtomicSwap claim_secure_swap using RPC-fetched snapshot & bundle
    let offer = create_secure_swap_offer(
        &rpc_snapshot.network,
        fixture.tx_height + 100,
        6,
        true,
        &fixture.witness,
        &mut rng,
    )
    .unwrap();
    let secret_payload = b"M3-RPC-to-SecureAtomicSwap-verified-secret";
    let mut swap_wire = Vec::new();
    encrypt_secure_swap(
        &mut swap_wire,
        &offer,
        SecurityProfile::LaptopDemo,
        "M3 RPC Atomic Swap",
        secret_payload,
        &mut rng,
    )
    .unwrap();

    let claim = claim_secure_swap(
        &mut Cursor::new(&swap_wire),
        &fixture.witness,
        &rpc_bundle,
        &rpc_snapshot,
        &mut rng,
    )
    .expect("RPC snapshot & bundle must satisfy claim_secure_swap");
    assert_eq!(claim.plaintext, secret_payload);
    assert!(claim.finality_groth16.verify().is_ok());

    // 3. Run Marketplace settlement anchored to RPC finalized tip metadata
    let tip = client
        .fetch_finalized_tip_snapshot(FinalityMode::RequireCrosslink)
        .unwrap();
    let g = pallas::Point::generator();
    let merchant_gd = g * pallas::Scalar::from(313u64);
    let merchant_pkd = merchant_gd * pallas::Scalar::from(616u64);
    let mut listing_wire = Vec::new();
    let (manifest, secret) = create_marketplace_listing(
        &mut listing_wire,
        &tip.network,
        &merchant_gd,
        &merchant_pkd,
        50_000_000,
        6,
        false,
        SecurityProfile::LaptopDemo,
        "M3 RPC Marketplace Listing",
        b"marketplace-payload",
        &mut rng,
    )
    .unwrap();

    let (pay_pub, pay_wit) =
        sample_merchant_payment(777, 100_000_000, 75_000_000, merchant_gd, merchant_pkd).unwrap();
    let prev_fr = fr_from_hex(&tip.snapshot.prev_block_hash_hex).unwrap();
    let qc_fr = fr_from_hex(&tip.snapshot.finality_qc_digest_hex).unwrap();
    let (proof, proof_snapshot) = create_buyer_payment_proof(
        &manifest,
        &pay_pub,
        &pay_wit,
        tip.snapshot.block_height - 6,
        tip.snapshot.block_height,
        prev_fr,
        qc_fr,
        &mut rng,
    )
    .unwrap();

    let unlock = verify_payment_and_issue_unlock(&secret, &proof, &proof_snapshot).unwrap();
    assert_eq!(unlock.listing_id_hex, manifest.listing_id_hex);

    // Mismatched header_digest in RPC tip snapshot (different tree_root) is genuinely rejected
    assert!(verify_payment_and_issue_unlock(&secret, &proof, &tip.snapshot).is_err());

    // Verify empty mock state cleanly returns JsonRpc -5 on missing block
    let empty_srv = MockZcashRpcServer::start(MockRpcState::default()).unwrap();
    let empty_client = ZcashRpcClient::new(empty_srv.config()).unwrap();
    assert!(matches!(
        empty_client.get_block(&encode_hex(&[0xaa; 32]), 1),
        Err(RpcError::JsonRpc { code: -5, .. })
    ));
}

#[test]
fn pow_tip_and_block_snapshot_consistency_checks_tx_block_confirmations() {
    let (server, fixture) = MockZcashRpcServer::with_sample_ironwood_tx(909, false, true).unwrap();
    let client = ZcashRpcClient::new(server.config().with_min_confirmations(6)).unwrap();

    // 1. fetch_finalized_tip_snapshot in PoW mode returns blocks - (min_confirmations - 1) = 3_000_055
    let tip = client
        .fetch_finalized_tip_snapshot(FinalityMode::Auto)
        .unwrap();
    assert!(!tip.is_crosslink_finalized);
    assert_eq!(tip.snapshot.block_height, 3_000_055);
    assert_eq!(tip.confirmations, 6);

    // 2. fetch_finalized_block_snapshot on 3_000_055 with tx_block_height=3_000_050 matches tip snapshot
    let blk_snap = client
        .fetch_finalized_block_snapshot("3000055", Some(fixture.tx_height), FinalityMode::Auto)
        .unwrap();
    assert_eq!(blk_snap.snapshot.block_height, 3_000_055);
    assert_eq!(blk_snap.snapshot.tx_block_height, fixture.tx_height);
    assert_eq!(
        blk_snap.snapshot.prev_block_hash_hex,
        tip.snapshot.prev_block_hash_hex
    );
    assert_eq!(
        blk_snap.snapshot.finality_qc_digest_hex,
        tip.snapshot.finality_qc_digest_hex
    );

    // 3. Requesting tip block 3_000_060 (confirmations=1 < 6) fails NotFinalized in PoW mode
    assert!(matches!(
        client.fetch_finalized_block_snapshot(
            &fixture.finalized_height.to_string(),
            Some(fixture.tx_height),
            FinalityMode::Auto
        ),
        Err(RpcError::NotFinalized(_))
    ));

    // 4. Lowering tx_block (3_000_050) confirmations below min_confirmations fails even when
    //    target_block (3_000_055) has confirmations=6 (verifies tx_block is checked, not only target_block).
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        st.blocks_by_hash
            .get_mut(&fixture.tx_block_hash.to_ascii_lowercase())
            .unwrap()
            .confirmations = 3;
    }
    assert!(matches!(
        client.fetch_finalized_block_snapshot(
            "3000055",
            Some(fixture.tx_height),
            FinalityMode::Auto
        ),
        Err(RpcError::NotFinalized(_))
    ));
}

#[test]
fn block_tx_consistency_and_crosslink_height_mismatch_rejected() {
    let (server, fixture) = MockZcashRpcServer::with_sample_ironwood_tx(919, true, true).unwrap();
    let client = ZcashRpcClient::new(server.config()).unwrap();

    // 1. Omitted getblock.tx (`tx: None`) rejected with MalformedResponse
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        st.blocks_by_hash
            .get_mut(&fixture.tx_block_hash.to_ascii_lowercase())
            .unwrap()
            .tx = None;
    }
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto),
        Err(RpcError::MalformedResponse(_))
    ));

    // Restore tx list, poison tx.height != tx_block.height
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        st.blocks_by_hash
            .get_mut(&fixture.tx_block_hash.to_ascii_lowercase())
            .unwrap()
            .tx = Some(vec![serde_json::Value::String(fixture.txid.clone())]);
        st.txs_by_id
            .get_mut(&fixture.txid.to_ascii_lowercase())
            .unwrap()
            .height = Some((fixture.tx_height - 5) as i64);
    }
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto),
        Err(RpcError::Validation(_))
    ));

    // Restore tx.height, poison tx.blockhash != tx_block.hash
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        let tx = st
            .txs_by_id
            .get_mut(&fixture.txid.to_ascii_lowercase())
            .unwrap();
        tx.height = Some(fixture.tx_height as i64);
        tx.blockhash = Some(fixture.finalized_block_hash.clone());
    }
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto),
        Err(RpcError::Validation(_))
    ));

    // Restore tx.blockhash, poison final_block.height < tx_block_height (and != tfl_tip.height)
    {
        let state_arc = server.state();
        let mut st = state_arc.lock().unwrap();
        st.txs_by_id
            .get_mut(&fixture.txid.to_ascii_lowercase())
            .unwrap()
            .blockhash = Some(fixture.tx_block_hash.clone());
        st.blocks_by_hash
            .get_mut(&fixture.finalized_block_hash.to_ascii_lowercase())
            .unwrap()
            .height = Some(fixture.tx_height - 1);
    }
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto),
        Err(RpcError::MalformedResponse(_))
    ));
}

#[test]
fn block_snapshot_require_crosslink_and_client_timeout_enforced() {
    // 1. FinalityMode::RequireCrosslink on fetch_finalized_block_snapshot rejects PoW (-32601)
    let (pow_server, pow_fixture) =
        MockZcashRpcServer::with_sample_ironwood_tx(929, false, true).unwrap();
    let pow_client = ZcashRpcClient::new(pow_server.config().with_min_confirmations(6)).unwrap();
    assert!(matches!(
        pow_client.fetch_finalized_block_snapshot(
            &pow_fixture.finalized_height.to_string(),
            Some(pow_fixture.tx_height),
            FinalityMode::RequireCrosslink,
        ),
        Err(RpcError::NotFinalized(_))
    ));

    // Also rejected when Crosslink TFL is inactive (returns null)
    {
        let st_arc = pow_server.state();
        let mut st = st_arc.lock().unwrap();
        st.crosslink_enabled = true;
        st.crosslink_inactive = true;
    }
    assert!(matches!(
        pow_client.fetch_finalized_block_snapshot(
            &pow_fixture.finalized_height.to_string(),
            Some(pow_fixture.tx_height),
            FinalityMode::RequireCrosslink,
        ),
        Err(RpcError::NotFinalized(_))
    ));

    // 2. FinalityMode::RequireCrosslink on fetch_finalized_block_snapshot succeeds when Crosslink finalized
    let (cl_server, cl_fixture) =
        MockZcashRpcServer::with_sample_ironwood_tx(930, true, true).unwrap();
    let cl_client = ZcashRpcClient::new(cl_server.config()).unwrap();
    let cl_snap = cl_client
        .fetch_finalized_block_snapshot(
            &cl_fixture.finalized_height.to_string(),
            Some(cl_fixture.tx_height),
            FinalityMode::RequireCrosslink,
        )
        .expect("RequireCrosslink must succeed on Crosslink-finalized block");
    assert!(cl_snap.is_crosslink_finalized);
    assert_eq!(cl_snap.snapshot.block_height, cl_fixture.finalized_height);
    assert_eq!(cl_snap.snapshot.tx_block_height, cl_fixture.tx_height);
    assert!(cl_snap.fat_pointer.is_some());

    // 3. ZcashRpcClient::with_timeout(150ms) times out cleanly against a silent TCP listener
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let handle = std::thread::spawn(move || {
        if let Ok((_stream, _)) = listener.accept() {
            let _ = done_rx.recv_timeout(std::time::Duration::from_secs(5));
        }
    });

    let timeout_client = ZcashRpcClient::new(ZcashRpcConfig::new(format!("http://{addr}")))
        .unwrap()
        .with_timeout(std::time::Duration::from_millis(150));
    let t0 = std::time::Instant::now();
    let err = timeout_client.get_blockchain_info().unwrap_err();
    let elapsed = t0.elapsed();
    let _ = done_tx.send(());
    handle.join().unwrap();

    assert!(
        elapsed < std::time::Duration::from_secs(2),
        "expected ~150ms timeout, took {elapsed:?}"
    );
    assert!(
        matches!(
            err,
            RpcError::Io(ref io_err)
                if matches!(
                    io_err.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                )
        ),
        "expected timeout RpcError::Io, got {err:?}"
    );
}
