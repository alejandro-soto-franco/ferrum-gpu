# ferrum-gpu

Typed device/buffer facade for the backend-neutral core and optional CUDA backend. Modules are cached by both identifier and exact artifact content; differing bytes or manifest metadata cannot silently reuse the previous module.

The 0.4 host substrate makes arbitrary raw dispatch an explicit unsafe boundary. The separate cuda-oxide FFT Python bindings keep their existing release cadence.

License: Apache-2.0.
