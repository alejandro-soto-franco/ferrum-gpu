# ferrum-gpu-core

Backend-neutral, no_std + alloc primitives for device-buffer ownership and raw kernel admission. Launch dimensions multiply exactly in u128, and byte extents are checked against the Rust addressable slice limit.

Raw `Backend::launch` is deliberately unsafe. A caller must establish the actual compiled kernel's ABI, memory bounds and access semantics before dispatch. The type-erased argument borrows an actual backend-specific allocation rather than reinterpreting a trait object as a native pointer.

Tarskian is an independent verification-only dependency in the repository's finite launch-width witness; it is not a runtime dependency and does not certify arbitrary GPU kernel behavior.

License: Apache-2.0.
