use crate::*;
#[test]
fn cursor_resumes_at_frame_boundary_across_seals_and_callback_failure() {
    let dir = tempfile::tempdir().unwrap();
    let opt = Options {
        segment_bytes: 60,
        ..Options::default()
    };
    let mut db = Store::open(dir.path(), opt.clone()).unwrap();
    let mut cursor = RevisionCursor::default();
    for n in 1..=4 {
        let id = format!("v{n}");
        db.apply(&[Mutation::Put(Memory {
            id: id.clone(),
            key: id,
            body: "payload".repeat(8),
            source: String::new(),
        })])
        .unwrap();
    }
    let mut seen = vec![];
    db.visit_mutations_since(&mut cursor, |rev, _| {
        if rev == 3 {
            return Err(Error::Conflict("retry".into()));
        }
        seen.push(rev);
        Ok(())
    })
    .unwrap_err();
    assert_eq!(cursor.revision(), 2);
    drop(db);
    let db = Store::open(dir.path(), opt).unwrap();
    db.visit_mutations_since(&mut cursor, |rev, ops| {
        assert_eq!(ops.len(), 1);
        seen.push(rev);
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, [1, 2, 3, 4]);
    db.visit_mutations_since(&mut cursor, |_, _| panic!("already processed"))
        .unwrap();
}
