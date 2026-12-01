use super::rocblas::{RocblasFill, RocblasOperation, RocblasPointerMode};

#[test]
fn rocblas_enums_have_the_c_abi_values() {
    // rocblas-types.h: operation none/transpose/conjugate = 111/112/113, fill upper/lower =
    // 121/122, pointer mode host/device = 0/1. A drifted value is a wrong call, not an error.
    assert_eq!(RocblasOperation::N as i32, 111);
    assert_eq!(RocblasOperation::T as i32, 112);
    assert_eq!(RocblasOperation::C as i32, 113);
    assert_eq!(RocblasFill::Upper as i32, 121);
    assert_eq!(RocblasFill::Lower as i32, 122);
    assert_eq!(RocblasPointerMode::Host as i32, 0);
    assert_eq!(RocblasPointerMode::Device as i32, 1);
    for size in [
        std::mem::size_of::<RocblasOperation>(),
        std::mem::size_of::<RocblasFill>(),
        std::mem::size_of::<RocblasPointerMode>(),
    ] {
        assert_eq!(size, std::mem::size_of::<i32>());
    }
}
