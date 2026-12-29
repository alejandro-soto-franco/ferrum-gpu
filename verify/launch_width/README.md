# Launch-width witness

The 96-bit maximum product of three u32 launch dimensions fits u128, not u64. The independent Tarskian checked multiplication program replays the two multiplications, with checked 64-bit admission compared against exact widened products. Allocation checks additionally reject byte counts outside the Rust addressable slice domain (isize::MAX).

Run the isolated crate with `cargo run --release --manifest-path verify/launch_width/Cargo.toml`. Tarskian is a verification-only dependency of this witness, not part of the runtime core. The finite witness covers integer widths, not GPU memory accessibility, execution semantics, races, or hardware.
