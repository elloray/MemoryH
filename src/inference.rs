use crate::{Error, Mutation, Result, SharedStore};
use ort::session::{
    Session,
    builder::{AutoDevicePolicy, GraphOptimizationLevel},
};
use std::{collections::HashMap, fmt::Display, path::Path};

pub(crate) fn cpu_session(
    model_path: &Path,
    runtime_library: &Path,
    threads: usize,
) -> Result<Session> {
    if threads == 0 {
        return Err(Error::Embedding("thread count must be positive".into()));
    }
    ort::init_from(runtime_library.canonicalize()?)
        .map_err(inference_error)?
        .commit();
    Session::builder()
        .map_err(inference_error)?
        .with_auto_device(AutoDevicePolicy::Default)
        .map_err(inference_error)?
        .with_no_environment_execution_providers()
        .map_err(inference_error)?
        .with_execution_providers([ort::ep::CPU::default().with_arena_allocator(true).build()])
        .map_err(inference_error)?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(inference_error)?
        .with_intra_threads(threads)
        .map_err(inference_error)?
        .with_inter_threads(1)
        .map_err(inference_error)?
        .commit_from_file(model_path)
        .map_err(inference_error)
}

pub(crate) fn inference_error(error: impl Display) -> Error {
    Error::Embedding(error.to_string())
}

#[cfg(feature = "bge")]
pub(crate) fn apply_encoded(
    store: &SharedStore,
    mutations: &[Mutation],
    embed: impl FnOnce(&[&str]) -> Result<Vec<Vec<f32>>>,
) -> Result<u64> {
    let batch = encode_mutations(mutations, embed)?;
    batch.commit(store, mutations, mutations.len().max(1))
}

pub(crate) struct EncodedBatch {
    pub(crate) prepared: Vec<Option<crate::retrieval::PreparedText>>,
    values: Vec<Vec<f32>>,
    positions: Vec<Option<usize>>,
}

impl EncodedBatch {
    pub(crate) fn commit(
        mut self,
        store: &SharedStore,
        mutations: &[Mutation],
        chunk: usize,
    ) -> Result<u64> {
        let vectors: Vec<_> = self
            .positions
            .iter()
            .map(|p| p.map(|i| self.values[i].as_slice()))
            .collect();
        if mutations.is_empty() {
            return store.apply_with_embeddings(&[], &[]);
        }
        let mut revision = 0;
        let mut prepared = self.prepared.drain(..);
        for (batch, rows) in mutations.chunks(chunk).zip(vectors.chunks(chunk)) {
            revision = store.submit_prepared(
                batch,
                Some(rows),
                prepared.by_ref().take(batch.len()).collect(),
            )?;
        }
        Ok(revision)
    }
}

#[cfg(any(feature = "bge", test))]
fn encode_mutations(
    mutations: &[Mutation],
    embed: impl FnOnce(&[&str]) -> Result<Vec<Vec<f32>>>,
) -> Result<EncodedBatch> {
    encode_inputs(
        mutations.iter().map(|m| match m {
            Mutation::Put(m) | Mutation::Replace { memory: m, .. } => Some(m.body.as_str().into()),
            Mutation::Retract { .. } => None,
        }),
        embed,
    )
}

pub(crate) fn encode_inputs<'a>(
    inputs: impl Iterator<Item = Option<std::borrow::Cow<'a, str>>>,
    embed: impl FnOnce(&[&str]) -> Result<Vec<Vec<f32>>>,
) -> Result<EncodedBatch> {
    let mut by_text = HashMap::new();
    let positions = inputs
        .map(|item| {
            item.map(|text| {
                let next = by_text.len();
                *by_text.entry(text).or_insert(next)
            })
        })
        .collect();
    let mut texts = vec![""; by_text.len()];
    for (text, &i) in &by_text {
        texts[i] = text.as_ref();
    }
    let values = embed(&texts)?;
    if values.len() != texts.len() {
        return Err(inference_error("incorrect embedding count"));
    }
    Ok(EncodedBatch {
        values,
        positions,
        prepared: Vec::new(),
    })
}

#[cfg(feature = "qwen")]
pub(crate) fn ingest_encoded(
    store: &SharedStore,
    mutations: &[Mutation],
    mut encode: impl FnMut(&[Mutation]) -> Result<EncodedBatch>,
    notify: impl Fn() + Send,
) -> Result<u64> {
    if mutations.is_empty() {
        return store.apply(&[]);
    }
    const WINDOW: usize = 128;
    std::thread::scope(|scope| {
        let (send, receive) = std::sync::mpsc::sync_channel(0);
        let writer = scope.spawn(move || {
            let frames =
                receive
                    .into_iter()
                    .map(|(batch, encoded): (&[Mutation], EncodedBatch)| {
                        let rows: Vec<_> = encoded
                            .positions
                            .iter()
                            .map(|p| p.map(|i| encoded.values[i].as_slice()))
                            .collect();
                        Ok((
                            crate::format::encode_batch(batch, Some(&rows))?,
                            encoded.prepared,
                        ))
                    });
            store.import_frames(frames, notify)
        });
        let mut result = Ok(());
        for batch in mutations.chunks(WINDOW) {
            match encode(batch) {
                Ok(encoded) => {
                    if send.send((batch, encoded)).is_err() {
                        break;
                    }
                }
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
        }
        drop(send);
        let revision = writer.join().expect("ingest writer panicked")?;
        result.map(|()| revision)
    })
}

#[cfg(all(test, feature = "qwen"))]
mod tests {
    use super::*;
    use crate::{Memory, Options, Store};

    #[test]
    fn bulk_syncs_once_and_notifies_once() {
        let dir = tempfile::tempdir().unwrap();
        let db = Store::open(dir.path(), Options::default())
            .unwrap()
            .into_shared();
        let ops: Vec<_> = (0..300)
            .map(|i| {
                Mutation::Put(Memory {
                    id: i.to_string(),
                    key: i.to_string(),
                    source: String::new(),
                    body: "same".into(),
                })
            })
            .collect();
        let notifications = std::sync::atomic::AtomicUsize::default();
        let rev = ingest_encoded(
            &db,
            &ops,
            |m| encode_mutations(m, |_| Ok(vec![vec![1.]])),
            || {
                notifications.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            },
        )
        .unwrap();
        assert_eq!(
            (rev, db.data_syncs().unwrap(), notifications.into_inner()),
            (3, 1, 1)
        );
    }

    #[test]
    fn bulk_error_leaves_only_the_durable_prefix_in_order() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Store::open(tmp.path(), Options::default())
            .unwrap()
            .into_shared();
        let mut mutations: Vec<_> = (0..600)
            .map(|i| {
                Mutation::Put(Memory {
                    id: i.to_string(),
                    key: i.to_string(),
                    source: String::new(),
                    body: "shared".into(),
                })
            })
            .collect();
        mutations[133] = mutations[0].clone();
        let result = ingest_encoded(
            &store,
            &mutations,
            |m| {
                encode_mutations(m, |rows| {
                    assert_eq!(rows, &["shared"]);
                    Ok(vec![vec![1.]])
                })
            },
            || {},
        );
        assert!(matches!(result, Err(Error::Conflict(_))));
        drop(store);
        let mut store = Store::open(tmp.path(), Options::default()).unwrap();
        assert_eq!(store.revision(), 1);
        assert_eq!(store.visible_keys(1).unwrap().count(), 128);
        assert!(store.get_by_id("127").unwrap().is_some());
        assert!(store.get_by_id("128").unwrap().is_none());
    }
}
