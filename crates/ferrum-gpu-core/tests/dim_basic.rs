//! Integration test crate.

use ferrum_gpu_core::{Dim3, Direction};

#[test]
fn dim3_constructor_and_components() {
    let d = Dim3::new(16, 8, 4);
    assert_eq!(d.x, 16);
    assert_eq!(d.y, 8);
    assert_eq!(d.z, 4);
}

#[test]
fn dim3_from_tuple() {
    let d: Dim3 = (32, 1, 1).into();
    assert_eq!(d, Dim3::new(32, 1, 1));
}

#[test]
fn dim3_default_is_unit() {
    let d = Dim3::default();
    assert_eq!(d, Dim3::new(1, 1, 1));
}

#[test]
fn direction_inverse_negates_sign() {
    assert_eq!(Direction::Forward.sign(), 1);
    assert_eq!(Direction::Inverse.sign(), -1);
}

#[test]
fn full_width_dimension_products_never_wrap() {
    let max = u32::MAX;
    let p = Dim3::new(max, max, max);
    assert_eq!(p.product(), (max as u128).pow(3));
    assert_eq!(p.checked_product_u64(), None);
    let p = Dim3::new(max, max, 1);
    assert_eq!(p.checked_product_u64(), Some((max as u64).pow(2)));
    assert_eq!(Dim3::new(max, max, 0).checked_product_u64(), Some(0));
    assert!(!Dim3::new(1, 0, 1).is_nonzero());
    assert!(Dim3::default().is_nonzero());
}
