use super::*;
use std::{env, path::PathBuf};

#[test]
fn tokens_follow_immutable_neighbors_and_question_dates() {
    use crate::engine::{QueryContext, session_date};
    use crate::{Memory, Record};
    use std::cell::Cell;

    let record = |id: &str, key: &str| Record {
        memory: Memory {
            meta: None,
            id: id.into(),
            key: key.into(),
            body: "short text".into(),
            source: "2024-01-01".into(),
        },
        revision: 1,
        supersedes: None,
    };
    let raw = record("v1", "D1:1");
    let neighbor = record("v2", "D1:2");
    let replacement = record("v3", "D1:2");
    let mut ctx = QueryContext::default();
    let prep = Preparer {
        tokenizer: Arc::new(Tokenizer::new(tokenizers::models::bpe::BPE::default())),
        instruction: "judge".into(),
        omission: vec![0],
        suffix: vec![1],
    };
    let cache = TokenCache::default();
    let renders = Cell::new(0);
    let fetch = |_| {
        renders.set(renders.get() + 1);
        "short text"
    };
    let check = |key| {
        prep.prepare(
            &prep.instruction,
            &[],
            &[("a", 0), ("b", 0)],
            fetch,
            Some((&cache, &[key])),
        )
        .unwrap()
    };

    let first = check(DocKey::for_record(&ctx, &raw, &[&neighbor]));
    assert!(Arc::ptr_eq(&first.tails[0], &first.tails[1]));
    check(DocKey::for_record(&ctx, &raw, &[&neighbor]));
    assert_eq!(renders.get(), 1);
    check(DocKey::for_record(&ctx, &raw, &[&replacement]));
    check(DocKey::for_record(&ctx, &raw, &[]));
    ctx.question_date = session_date("2024-02-01");
    check(DocKey::for_record(&ctx, &raw, &[]));
    ctx.session_dates
        .insert("v1".into(), session_date("2024-01-02").unwrap());
    check(DocKey::for_record(&ctx, &raw, &[]));
    assert_eq!(renders.get(), 5);
    let card = record("__derived__/rollup/shared", "card");
    for _ in 0..2 {
        check(DocKey::for_record(&ctx, &card, &[]));
    }
    assert_eq!(renders.get(), 7);
}

#[test]
#[ignore = "requires the pinned Yuanbao tokenizer"]
fn cached_windows_follow_the_subquestion_and_pool_only_its_own_rows() {
    let dir = PathBuf::from(env::var_os("YUANBAO_DIR").unwrap());
    let (prep, _, _) = Preparer::load(&dir, MEMORY_INSTRUCTION).unwrap();
    let key = DocKey {
        id: "immutable".into(),
        day: None,
        asked: None,
        session_context: None,
        adjacent: vec![],
    };
    let keys = [Some(key)];
    let body = format!(
        "Session date / 会话日期: 2025-01-01\nMara: {}sapphire prize{}orchid address {}",
        "杂谈 café🙂 ".repeat(160),
        " 以前别的事情。".repeat(160),
        " 普通日记 ".repeat(80)
    );
    let cache = TokenCache::default();
    let run = |pairs: &[(&str, usize)], keywords: &[String], warm: bool| {
        prep.prepare(
            MEMORY_INSTRUCTION,
            keywords,
            pairs,
            |_| {
                assert!(!warm, "cache miss");
                body.as_str()
            },
            Some((&cache, &keys)),
        )
        .unwrap()
    };
    let pairs = [
        ("sapphire", 0),
        ("orchid", 0),
        ("no lexical matching words", 0),
        ("sapphire orchid", 0),
    ];
    let p = run(&pairs, &[], false);
    assert_eq!(p.extra_owners, [2, 3]);
    let docs = |p: &Prepared| {
        p.tails
            .iter()
            .map(|tail| {
                assert!(tail.ends_with(&prep.suffix));
                prep.tokenizer
                    .decode(&tail[..tail.len() - prep.suffix.len()], false)
                    .unwrap()
            })
            .collect::<Vec<_>>()
    };
    let visible = docs(&p);
    assert!(visible.iter().all(|s| s.contains("Mara:")));
    assert!(visible[0].contains("sapphire") && !visible[0].contains("orchid"));
    assert!(visible[1].contains("orchid") && !visible[1].contains("sapphire"));
    assert!(p.prompts().iter().all(|p| p.len() <= CONTEXT));
    assert_eq!(
        pool(vec![2., 3., -6., -7., 5., 4.], &p.extra_owners),
        [2., 3., 5., 4.]
    );
    let warm = run(&[("Which flower?", 0)], &["orchid".into()], true);
    assert!(warm.extra_owners.is_empty());
    assert!(docs(&warm)[0].contains("orchid"));
    let full = run(&[(&"too long ".repeat(1000), 0)], &[], true);
    assert!(full.extra_owners.is_empty());
    assert_eq!(full.prompts()[0].len(), CONTEXT);
}

#[test]
#[ignore = "requires native Yuanbao GGUF and tokenizer"]
fn native_multi_prefix_matches_separate_submissions() {
    let dir = PathBuf::from(env::var_os("YUANBAO_DIR").unwrap());
    let native = PathBuf::from(env::var_os("MEMORYH_TEST_GGML_DIR").unwrap());
    let mut model =
        Yuanbao::load_backend(&dir, Path::new(""), 2, MEMORY_INSTRUCTION, Some(&native)).unwrap();
    let docs = [
        "Bob moved to Hangzhou.".to_owned(),
        "王琳推荐张医生。".to_owned(),
        "coffee ".repeat(620),
    ];
    let questions = [
        "Where does Bob live?",
        "我姐推荐哪位医生？",
        &"long question ".repeat(600),
    ];
    let pairs: Vec<_> = questions
        .iter()
        .flat_map(|&q| (0..docs.len()).map(move |i| (q, i)))
        .collect();
    let prep = model
        .preparer()
        .prepare(MEMORY_INSTRUCTION, &[], &pairs, |i| docs[i].as_str(), None)
        .unwrap();
    let actual = model.forward(prep).unwrap();
    for (q, scores) in questions.into_iter().zip(actual.chunks_exact(docs.len())) {
        let expected = model
            .score(&docs.iter().map(|d| (q, d.as_str())).collect::<Vec<_>>())
            .unwrap();
        for (a, b) in scores.iter().zip(expected) {
            assert!((a - b).abs() < 0.025, "{a} vs {b}");
        }
    }
}

#[test]
#[ignore = "requires the native ggml-metal and legacy Yuanbao workers"]
fn multi_prefix_ggml_scores_match_sdpa_and_reuse_document_tokens() {
    let dir = PathBuf::from(env::var_os("YUANBAO_DIR").unwrap());
    let legacy = PathBuf::from(env::var_os("MEMORYH_TEST_MPS_DIR").unwrap());
    let native = PathBuf::from(env::var_os("MEMORYH_TEST_GGML_DIR").unwrap());
    let docs = [
        "Bob lives in Hangzhou.".to_owned(),
        "王琳推荐张医生。".to_owned(),
        "coffee ".repeat(620),
    ];
    let questions = [
        "Where does Bob live?",
        "我姐推荐哪位医生？",
        &"long question ".repeat(600),
    ];
    let pairs: Vec<_> = questions
        .iter()
        .flat_map(|q| docs.iter().map(move |d| (*q, d.as_str())))
        .collect();
    let mut model =
        Yuanbao::load_backend(&dir, Path::new(""), 2, MEMORY_INSTRUCTION, Some(&legacy)).unwrap();
    let reference = model.score(&pairs).unwrap();
    model.backend = Backend::Ggml(ggml::Ggml::open(&native).unwrap());
    let scores = model.score(&pairs).unwrap();
    let error = reference
        .iter()
        .zip(scores)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(error < 0.15, "max logit difference {error}");
}

#[test]
#[ignore = "requires the pinned Yuanbao tokenizer"]
fn split_prompt_ids_match_full_bpe_at_document_boundaries_and_truncation() {
    let dir = PathBuf::from(env::var_os("YUANBAO_DIR").expect("YUANBAO_DIR"));
    let mut tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    tokenizer.with_padding(None);
    tokenizer.with_truncation(None).unwrap();
    let suffix = tokenizer.encode(SUFFIX, false).unwrap();
    let cap = CONTEXT - suffix.len();
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length: cap,
            ..Default::default()
        }))
        .unwrap();
    for query in ["Q?".to_owned(), "where ？\n".repeat(400)] {
        let prefix = encode_prefix(&tokenizer, MEMORY_INSTRUCTION, &query).unwrap();
        for doc in [
            "",
            "  ",
            "\n\n test",
            "🙂 café",
            "中文",
            ":...?",
            "<|im_end|>",
            &"word ".repeat(650),
        ] {
            let tail = tokenizer.encode(format!(">: {doc}"), false).unwrap();
            let split: Vec<_> = prefix
                .get_ids()
                .iter()
                .chain(tail.get_ids())
                .copied()
                .take(cap)
                .collect();
            let full = tokenizer.encode(format!("{PREFIX}<Instruct>: {MEMORY_INSTRUCTION}\n\n<Query>: {query}\n\n<Document>: {doc}"), false).unwrap();
            assert_eq!(split, full.get_ids());
        }
    }
}

#[test]
#[ignore = "requires Yuanbao FP16 export and CPU ONNX Runtime"]
fn mixed_length_scores_match_transformers_reference() {
    let dir = PathBuf::from(env::var_os("YUANBAO_DIR").expect("YUANBAO_DIR"));
    let runtime = PathBuf::from(env::var_os("ONNX_RUNTIME_LIB").expect("ONNX_RUNTIME_LIB"));
    let mut model = Yuanbao::load(&dir, &runtime, 2, "为问题寻找能直接回答的记忆原文。").unwrap();
    let records = ["海边讲座在二层。", "观众可以从南门入场，现场供应饮用水。"].map(String::from);
    // Independent official Transformers forward with right padding and the same task instruction.
    let reference = [11.546875_f32, -4.390625];
    let scores = model
        .score(
            &records
                .iter()
                .map(|r| ("海边讲座在哪一层？", r.as_str()))
                .collect::<Vec<_>>(),
        )
        .unwrap();
    assert_eq!(scores.len(), reference.len());
    for (score, expected) in scores.iter().zip(reference) {
        assert!((score - expected).abs() < 0.15, "{score} vs {expected}");
    }
}
