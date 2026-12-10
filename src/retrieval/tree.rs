use std::collections::BTreeMap;

use super::{RetrievalIndex, TreeLayout, dot, normalize};

pub(super) struct Tree {
    branches: Vec<Branch>,
}

struct Branch {
    centroid: Vec<f32>,
    leaves: Vec<Leaf>,
}

pub(super) struct Leaf {
    pub(super) label: String,
    centroid: Vec<f32>,
    pub(super) ids: Vec<String>,
}

impl Tree {
    pub(super) fn build(
        index: &RetrievalIndex,
        layout: &TreeLayout,
        filter: &super::MemoryFilter,
    ) -> Self {
        let vectors: BTreeMap<_, _> = index.vector_entries(filter).collect();
        let groups: Vec<_> = match layout {
            TreeLayout::Semantic => {
                let ids = vectors.keys().copied().collect();
                partition(ids, &vectors)
                    .into_iter()
                    .enumerate()
                    .map(|(branch, ids)| {
                        partition(ids, &vectors)
                            .into_iter()
                            .enumerate()
                            .map(|(leaf, ids)| (format!("{branch}{leaf}"), ids))
                            .collect()
                    })
                    .collect()
            }
            TreeLayout::Prefixes(branches) => branches
                .iter()
                .map(|branch| {
                    branch
                        .iter()
                        .map(|leaf| {
                            let ids = vectors
                                .keys()
                                .copied()
                                .filter(|id| {
                                    let doc = index.document(id).expect("live vector");
                                    let prefix = index
                                        .logical_prefixes
                                        .get(&doc.number)
                                        .map(AsRef::as_ref)
                                        .or_else(|| doc.key.split('.').next());
                                    prefix == Some(leaf.key_prefix.as_str())
                                })
                                .collect();
                            (leaf.label.clone(), ids)
                        })
                        .collect()
                })
                .collect(),
        };
        let branches = groups
            .into_iter()
            .filter_map(|leaves: Vec<(_, Vec<_>)>| {
                let ids: Vec<_> = leaves
                    .iter()
                    .flat_map(|(_, ids)| ids.iter().copied())
                    .collect();
                let branch_centroid = centroid(&ids, &vectors)?;
                let leaves = leaves
                    .into_iter()
                    .filter_map(|(label, ids)| {
                        let centroid = centroid(&ids, &vectors)?;
                        Some(Leaf {
                            label,
                            centroid,
                            ids: ids.into_iter().map(str::to_owned).collect(),
                        })
                    })
                    .collect();
                Some(Branch {
                    centroid: branch_centroid,
                    leaves,
                })
            })
            .collect();
        Self { branches }
    }

    pub(super) fn route<'a>(&'a self, query: &[f32], beam_width: usize) -> Vec<&'a Leaf> {
        let mut frontier: Vec<_> = self
            .branches
            .iter()
            .map(|node| (node, f64::from(dot(query, &node.centroid))))
            .collect();
        frontier.sort_by(|(_, a), (_, b)| b.total_cmp(a));
        frontier.truncate(beam_width);
        let mut candidates: Vec<_> = frontier
            .into_iter()
            .flat_map(|(branch, score)| {
                branch
                    .leaves
                    .iter()
                    .map(move |leaf| (leaf, score + f64::from(dot(query, &leaf.centroid))))
            })
            .collect();
        candidates.sort_by(|(_, a), (_, b)| b.total_cmp(a));
        candidates
            .into_iter()
            .take(beam_width)
            .map(|(leaf, _)| leaf)
            .collect()
    }
}

fn summed(ids: &[&str], vectors: &BTreeMap<&str, std::borrow::Cow<'_, [f32]>>) -> Option<Vec<f32>> {
    let mut sum = vectors[*ids.first()?].to_vec();
    for id in &ids[1..] {
        for (total, value) in sum.iter_mut().zip(vectors[id].iter()) {
            *total += value;
        }
    }
    Some(sum)
}

fn centroid(
    ids: &[&str],
    vectors: &BTreeMap<&str, std::borrow::Cow<'_, [f32]>>,
) -> Option<Vec<f32>> {
    let sum = summed(ids, vectors)?;
    // Opposing vectors can cancel. A zero centroid keeps the branch routable.
    Some(normalize(sum.iter().copied()).unwrap_or(sum))
}

fn partition<'a>(
    mut ids: Vec<&'a str>,
    vectors: &BTreeMap<&str, std::borrow::Cow<'_, [f32]>>,
) -> [Vec<&'a str>; 2] {
    if ids.len() < 2 {
        return [ids, Vec::new()];
    }
    let mut center = summed(&ids, vectors).expect("nonempty partition");
    for value in &mut center {
        *value /= ids.len() as f32;
    }
    let farthest = |axis: &[f32]| {
        ids.iter()
            .copied()
            .min_by(|left, right| {
                dot(&vectors[left], axis)
                    .total_cmp(&dot(&vectors[right], axis))
                    .then_with(|| left.cmp(right))
            })
            .expect("nonempty partition")
    };
    let first = &vectors[farthest(&center)][..];
    let second = &vectors[farthest(first)][..];
    let axis: Vec<_> = second.iter().zip(first).map(|(b, a)| b - a).collect();
    ids.sort_unstable_by(|left, right| {
        dot(&vectors[left], &axis)
            .total_cmp(&dot(&vectors[right], &axis))
            .then_with(|| left.cmp(right))
    });
    let right = ids.split_off(ids.len() / 2);
    [ids, right]
}
