//! Checked host-side numeric contracts shared by backends.

/// Compute the byte extent of an allocation, refusing both multiplication
/// overflow and byte lengths beyond Rust's addressable slice domain.
/// Zero-sized elements produce a zero byte extent for every element count.
pub const fn checked_allocation_bytes(elements: usize, elem_size: usize) -> Option<usize> {
    match elements.checked_mul(elem_size) {
        Some(bytes) if bytes <= isize::MAX as usize => Some(bytes),
        _ => None,
    }
}
