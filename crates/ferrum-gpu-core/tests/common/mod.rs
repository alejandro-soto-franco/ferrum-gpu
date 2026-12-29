//! Shared test helpers across integration tests.
//!
//! Lives under `tests/common/` per cargo's integration-test sharing
//! convention. Items are `pub` for cross-binary access; the
//! `unreachable_pub` lint fires when a given binary does not import them
//! all, which is normal for this pattern.

#![allow(unreachable_pub, clippy::undocumented_unsafe_blocks)]

use core::marker::PhantomData;
use ferrum_gpu_core::{AnyBufferHandle, Backend, BackendId, Dim3, KernelArtifact, LaunchArgs};

#[derive(Clone)]
pub struct MockDevice;

#[derive(Clone, Default)]
pub struct MockBuf<T>(pub PhantomData<fn() -> T>);
impl<T: 'static> AnyBufferHandle<MockBackend> for MockBuf<T> {
    fn elem_type_id(&self) -> core::any::TypeId {
        core::any::TypeId::of::<T>()
    }
    fn erased_handle(&self) -> &() {
        &()
    }
}

#[derive(Clone)]
pub struct MockStream;

#[derive(Clone)]
pub struct MockModule;

#[derive(Clone)]
pub struct MockKernel;

#[derive(Debug, thiserror::Error)]
#[error("mock error")]
pub struct MockError;

pub struct MockBackend;

impl Backend for MockBackend {
    type DeviceHandle = MockDevice;
    type BufferHandle<T: bytemuck::Pod> = MockBuf<T>;
    type ErasedBufferHandle = ();
    type Stream = MockStream;
    type Module = MockModule;
    type KernelHandle = MockKernel;
    type Error = MockError;

    fn id() -> BackendId {
        BackendId::Cuda
    }
    fn alloc_zeros<T: bytemuck::Pod>(_: &MockDevice, _: usize) -> Result<MockBuf<T>, MockError> {
        Ok(MockBuf(PhantomData))
    }
    fn copy_h2d<T: bytemuck::Pod>(
        _: &MockDevice,
        _: &mut MockBuf<T>,
        _: &[T],
    ) -> Result<(), MockError> {
        Ok(())
    }
    fn copy_d2h<T: bytemuck::Pod>(
        _: &MockDevice,
        _: &MockBuf<T>,
        _: &mut [T],
    ) -> Result<(), MockError> {
        Ok(())
    }
    fn load_module(_: &MockDevice, _: &KernelArtifact) -> Result<MockModule, MockError> {
        Ok(MockModule)
    }
    fn get_kernel(_: &MockModule, _: &str) -> Result<MockKernel, MockError> {
        Ok(MockKernel)
    }
    unsafe fn launch(
        _: &MockDevice,
        _: &MockStream,
        _: &MockKernel,
        _: Dim3,
        _: Dim3,
        _: u32,
        _: LaunchArgs<'_, Self>,
    ) -> Result<(), MockError> {
        Ok(())
    }
    fn default_stream(_: &MockDevice) -> MockStream {
        MockStream
    }
    fn sync_stream(_: &MockDevice, _: &MockStream) -> Result<(), MockError> {
        Ok(())
    }
}
