#![cfg(feature = "cuda")]
use tlinalg_gpu::small::*;

fn job(rows: usize, cols: usize, offset: usize) -> Job {
    Job {
        rows,
        cols,
        src: offset,
        q: offset,
        triangular: offset,
    }
}
fn buffers() -> Buffers {
    let alloc = |id| Allocation { id, elements: 100 };
    Buffers {
        src: alloc(1),
        q: alloc(2),
        triangular: alloc(3),
    }
}
fn never(_: Launch) -> Result<(), ()> {
    panic!("unexpected submission")
}

#[test]
fn exact_limits_and_checked_sizes() {
    for (scalar, bytes) in [
        (Scalar::F32, 364),
        (Scalar::F64, 472),
        (Scalar::C32, 472),
        (Scalar::C64, 688),
    ] {
        let jobs = [job(7, 3, 0), job(3, 7, 40)];
        assert_eq!(
            eligibility(&jobs, scalar, bytes).collect::<Vec<_>>(),
            [Ok(bytes); 2]
        );
        assert_eq!(
            eligibility(&jobs, scalar, bytes - 1).next(),
            Some(Err(Rejection::SharedMemory {
                required: bytes as usize,
                limit: bytes - 1
            }))
        );
    }
    assert_eq!(table_words(0), Some(0));
    assert_eq!(table_words(usize::MAX), None);
    qr_batched(&[], Scalar::F32, 0, buffers(), never).unwrap();
}

#[test]
fn mixed_launch_keeps_original_offsets_and_stable_ties() {
    let jobs = [job(7, 3, 0), job(3, 8, 30), job(8, 3, 60)];
    let mut called = false;
    qr_batched(&jobs, Scalar::F64, 496, buffers(), |launch| {
        called = true;
        assert_eq!(launch.blocks, 3);
        assert_eq!(launch.shared_bytes, 496);
        assert_eq!(Some(launch.words().len()), table_words(3));
        assert_eq!(
            launch.words(),
            &[
                3, 30, 496, 0, 0, 7, 3, 0, 0, 0, 0, 0, 30, 3, 8, 30, 30, 0, 0, 0, 60, 8, 3, 60, 60,
                0, 0, 0, 1, 2, 0, 0, 0, 0
            ]
        );
        Ok::<_, ()>(())
    })
    .unwrap();
    assert!(called);
}

#[test]
fn lq_checks_transposed_extents_and_preserves_factor_roles() {
    let mut b = buffers();
    b.q.elements = 24 + 3;
    b.triangular.elements = 9 + 5;
    let jobs = [Job {
        q: 3,
        triangular: 5,
        ..job(3, 8, 7)
    }];
    let result = lq_batched(&jobs, Scalar::C64, 736, b, |l| {
        assert_eq!(l.words(), &[1, 30, 736, 1, 7, 8, 3, 3, 5, 0, 0, 0, 0, 0]);
        Err("driver")
    });
    assert!(matches!(result, Err(BatchError::Enqueue("driver"))));
    b.q.elements -= 1;
    let Err(BatchError::Invalid(errors)) = lq_batched(&jobs, Scalar::C64, 736, b, never) else {
        panic!()
    };
    assert_eq!(errors, [(0, Rejection::Bounds(Operand::Q))]);
}

#[test]
fn rejected_batch_reports_all_indices_without_submission() {
    let jobs = [
        job(7, 3, 0),
        job(1024, 1024, 0),
        job(3, 8, 30),
        job(0, 5, 0),
        job(usize::MAX, 2, 0),
        Job {
            src: usize::MAX,
            ..job(1, 1, 90)
        },
    ];
    let Err(BatchError::Invalid(errors)) = qr_batched(&jobs, Scalar::F64, 49152, buffers(), never)
    else {
        panic!()
    };
    assert_eq!(
        errors,
        [
            (
                1,
                Rejection::SharedMemory {
                    required: 8405248,
                    limit: 49152
                }
            ),
            (3, Rejection::Empty),
            (4, Rejection::Overflow),
            (5, Rejection::Overflow)
        ]
    );
}

#[test]
fn shared_source_is_valid_but_output_overlap_and_allocation_aliases_fail() {
    let jobs = [
        job(2, 2, 0),
        Job {
            src: 0,
            ..job(2, 2, 4)
        },
    ];
    qr_batched(&jobs, Scalar::F32, 512, buffers(), |_| Ok::<_, ()>(())).unwrap();
    let mut b = buffers();
    b.src.id = b.triangular.id;
    assert!(matches!(
        qr_batched(&jobs, Scalar::F32, 512, b, never),
        Err(BatchError::Aliased)
    ));
    let mut overlap = jobs;
    overlap[1].q = 3;
    let Err(BatchError::Invalid(errors)) = qr_batched(&overlap, Scalar::F32, 512, buffers(), never)
    else {
        panic!()
    };
    assert_eq!(
        errors,
        [
            (0, Rejection::Overlap(Operand::Q, 1)),
            (1, Rejection::Overlap(Operand::Q, 0))
        ]
    );
}
