# ferrum-gpu-cuda

CUDA implementation of ferrum-gpu-core using cudarc-owned byte allocations and typed, borrowed backend handles. Synchronous allocation/copy and raw launch admission check extent, context, coarse manifest argument layout and nonzero dimensions. The public raw launch remains unsafe: the caller must prove true compiled-kernel ABI, in-bounds accesses and race freedom. Manifest checks are necessary, not sufficient, and this release does not claim general GPU execution safety.

License: Apache-2.0.
