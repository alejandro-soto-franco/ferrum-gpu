//! Host-to-device-to-host round-trip on a real GPU. Requires
//! `FERRUM_GPU_HAS_CUDA=1` plus a working NVIDIA driver + CUDA 12.x.

use cudarc::driver::CudaContext;
use ferrum_gpu_core::Backend;
use ferrum_gpu_cuda::Cuda;

fn gpu_available() -> bool {
    std::env::var("FERRUM_GPU_HAS_CUDA")
        .map(|v| v == "1")
        .unwrap_or(false)
}

#[test]
#[ignore = "requires a physical CUDA device"]
fn round_trip_1024_f32() {
    assert!(
        gpu_available(),
        "set FERRUM_GPU_HAS_CUDA=1 for physical replay"
    );
    let ctx = CudaContext::new(0).expect("CUDA context");
    let mut buf = Cuda::alloc_zeros::<f32>(&ctx, 1024).expect("alloc");
    let src: Vec<f32> = (0..1024).map(|i| i as f32 * 0.5).collect();
    Cuda::copy_h2d(&ctx, &mut buf, &src).expect("h2d");
    let mut dst = vec![0.0_f32; 1024];
    Cuda::copy_d2h(&ctx, &buf, &mut dst).expect("d2h");
    assert_eq!(src, dst);
}

#[test]
#[ignore = "requires a physical CUDA device"]
fn fail_closed_allocation_and_copy_contracts() {
    assert!(
        gpu_available(),
        "set FERRUM_GPU_HAS_CUDA=1 for physical replay"
    );
    use ferrum_gpu_cuda::CudaBackendError;
    let ctx = CudaContext::new(0).expect("CUDA context");
    assert!(matches!(
        Cuda::alloc_zeros::<u64>(&ctx, usize::MAX),
        Err(CudaBackendError::SizeOverflow)
    ));
    let mut zero = Cuda::alloc_zeros::<u32>(&ctx, 0).unwrap();
    Cuda::copy_h2d(&ctx, &mut zero, &[]).unwrap();
    Cuda::copy_d2h(&ctx, &zero, &mut []).unwrap();
    assert!(matches!(
        Cuda::copy_h2d(&ctx, &mut zero, &[1]),
        Err(CudaBackendError::CopyBounds)
    ));
    let mut buf = Cuda::alloc_zeros::<u32>(&ctx, 4).unwrap();
    assert!(matches!(
        Cuda::copy_h2d(&ctx, &mut buf, &[0; 5]),
        Err(CudaBackendError::CopyBounds)
    ));
    assert!(matches!(
        Cuda::copy_d2h(&ctx, &buf, &mut [0; 3]),
        Err(CudaBackendError::CopyBounds)
    ));
    Cuda::copy_h2d(&ctx, &mut buf, &[9, 10]).unwrap();
    let mut dst = [99; 5];
    Cuda::copy_d2h(&ctx, &buf, &mut dst).unwrap();
    assert_eq!(dst, [9, 10, 0, 0, 99]);
    let other = CudaContext::new(0).unwrap();
    assert!(matches!(
        Cuda::copy_d2h(&other, &buf, &mut dst),
        Err(CudaBackendError::ContextMismatch)
    ));
}
