//! Byte-backed CUDA allocation using cudarc's owned slices and copy tracking.
use std::any::TypeId;
use std::marker::PhantomData;
use std::sync::Arc;

use crate::CudaBackendError;
use bytemuck::Pod;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};

/// Opaque allocation shared by the typed and erased views. Fields are private
/// to the backend, so a downstream safe trait implementation cannot fabricate
/// a device pointer or claim a different context for it.
pub struct CudaAllocation {
    pub(crate) data: Option<CudaSlice<u8>>,
    pub(crate) context: Arc<CudaContext>,
    pub(crate) elem_type: TypeId,
    pub(crate) elem_size: usize,
}

/// Owned device buffer of n elements of T, represented by a CUDA byte slice.
pub struct CudaBuffer<T: Pod> {
    pub(crate) allocation: CudaAllocation,
    len: usize,
    marker: PhantomData<fn() -> T>,
}

pub(crate) fn checked_bytes(n: usize, elem_size: usize) -> Result<usize, CudaBackendError> {
    ferrum_gpu_core::checked_allocation_bytes(n, elem_size).ok_or(CudaBackendError::SizeOverflow)
}

impl<T: Pod> CudaBuffer<T> {
    pub(crate) fn alloc_zeros(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        n: usize,
    ) -> Result<Self, CudaBackendError> {
        let elem_size = std::mem::size_of::<T>();
        let bytes = checked_bytes(n, elem_size)?;
        if !Arc::ptr_eq(ctx, stream.context()) {
            return Err(CudaBackendError::ContextMismatch);
        }
        let data = if bytes == 0 {
            None
        } else {
            let data = stream.alloc_zeros::<u8>(bytes)?;
            stream.synchronize()?;
            Some(data)
        };
        Ok(Self {
            allocation: CudaAllocation {
                data,
                context: ctx.clone(),
                elem_type: TypeId::of::<T>(),
                elem_size,
            },
            len: n,
            marker: PhantomData,
        })
    }

    pub(crate) fn copy_from_host(
        &mut self,
        ctx: &Arc<CudaContext>,
        src: &[T],
    ) -> Result<(), CudaBackendError> {
        if !Arc::ptr_eq(ctx, &self.allocation.context) {
            return Err(CudaBackendError::ContextMismatch);
        }
        if src.len() > self.len {
            return Err(CudaBackendError::CopyBounds);
        }
        if src.is_empty() || self.allocation.elem_size == 0 {
            return Ok(());
        }
        let data = self
            .allocation
            .data
            .as_mut()
            .ok_or(CudaBackendError::CopyBounds)?;
        let stream = data.stream().clone();
        stream.memcpy_htod(bytemuck::cast_slice::<T, u8>(src), data)?;
        stream.synchronize()?;
        Ok(())
    }

    pub(crate) fn copy_to_host(
        &self,
        ctx: &Arc<CudaContext>,
        dst: &mut [T],
    ) -> Result<(), CudaBackendError> {
        if !Arc::ptr_eq(ctx, &self.allocation.context) {
            return Err(CudaBackendError::ContextMismatch);
        }
        if dst.len() < self.len {
            return Err(CudaBackendError::CopyBounds);
        }
        if self.len == 0 || self.allocation.elem_size == 0 {
            return Ok(());
        }
        let data = self
            .allocation
            .data
            .as_ref()
            .ok_or(CudaBackendError::CopyBounds)?;
        let stream = data.stream();
        stream.memcpy_dtoh(
            data,
            bytemuck::cast_slice_mut::<T, u8>(&mut dst[..self.len]),
        )?;
        stream.synchronize()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn allocation_size_is_checked_before_driver_calls() {
        assert_eq!(checked_bytes(0, 4).unwrap(), 0);
        assert_eq!(checked_bytes(3, 4).unwrap(), 12);
        assert_eq!(checked_bytes(usize::MAX, 0).unwrap(), 0);
        assert!(matches!(
            checked_bytes(usize::MAX, 4),
            Err(CudaBackendError::SizeOverflow)
        ));
        assert!(matches!(
            checked_bytes(isize::MAX as usize + 1, 1),
            Err(CudaBackendError::SizeOverflow)
        ));
    }
}
