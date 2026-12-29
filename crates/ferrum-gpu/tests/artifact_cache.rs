//! Regression for content-bound module caching.
use ferrum_gpu::{Backend, BackendId, Device, Dim3, KernelArtifact, LaunchArgs, TargetInfo};
use std::{
    borrow::Cow,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

struct Mock;
#[derive(Debug)]
struct Err;
impl std::fmt::Display for Err {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("mock")
    }
}
impl std::error::Error for Err {}
impl Backend for Mock {
    type DeviceHandle = Arc<AtomicUsize>;
    type BufferHandle<T: bytemuck::Pod> = std::marker::PhantomData<fn() -> T>;
    type ErasedBufferHandle = ();
    type Stream = ();
    type Module = usize;
    type KernelHandle = ();
    type Error = Err;
    fn id() -> BackendId {
        BackendId::Cuda
    }
    fn alloc_zeros<T: bytemuck::Pod>(
        _: &Self::DeviceHandle,
        _: usize,
    ) -> Result<std::marker::PhantomData<fn() -> T>, Err> {
        Ok(std::marker::PhantomData)
    }
    fn copy_h2d<T: bytemuck::Pod>(
        _: &Self::DeviceHandle,
        _: &mut std::marker::PhantomData<fn() -> T>,
        _: &[T],
    ) -> Result<(), Err> {
        Ok(())
    }
    fn copy_d2h<T: bytemuck::Pod>(
        _: &Self::DeviceHandle,
        _: &std::marker::PhantomData<fn() -> T>,
        _: &mut [T],
    ) -> Result<(), Err> {
        Ok(())
    }
    fn load_module(d: &Self::DeviceHandle, _: &KernelArtifact) -> Result<usize, Err> {
        Ok(d.fetch_add(1, Ordering::SeqCst) + 1)
    }
    fn get_kernel(_: &usize, _: &str) -> Result<(), Err> {
        Ok(())
    }
    unsafe fn launch(
        _: &Self::DeviceHandle,
        _: &(),
        _: &(),
        _: Dim3,
        _: Dim3,
        _: u32,
        _: LaunchArgs<'_, Self>,
    ) -> Result<(), Err> {
        Ok(())
    }
    fn default_stream(_: &Self::DeviceHandle) {}
    fn sync_stream(_: &Self::DeviceHandle, _: &()) -> Result<(), Err> {
        Ok(())
    }
}

#[test]
fn a_module_cache_key_cannot_silently_admit_a_different_artifact() {
    let count = Arc::new(AtomicUsize::new(0));
    let dev = Device::<Mock>::from_handle(count.clone());
    let a = KernelArtifact {
        backend: BackendId::Cuda,
        target: TargetInfo::Cuda {
            sm_major: 7,
            sm_minor: 0,
        },
        blob: Cow::Borrowed(b"first"),
        manifest: vec![],
    };
    let mut b = a.clone();
    b.blob = Cow::Borrowed(b"second");
    assert_eq!(dev.load_or_cache("same", &a).unwrap(), 1);
    assert_eq!(dev.load_or_cache("same", &a).unwrap(), 1);
    assert_eq!(dev.load_or_cache("same", &b).unwrap(), 2);
    assert_eq!(dev.load_or_cache("same", &b).unwrap(), 2);
    assert_eq!(dev.load_or_cache("same", &a).unwrap(), 3);
    assert_eq!(count.load(Ordering::SeqCst), 3);
}
