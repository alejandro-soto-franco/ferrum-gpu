//! CUDA backend over owned cudarc allocations and explicit raw-kernel admission.

use core::any::TypeId;
use std::sync::Arc;

use bytemuck::Pod;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use ferrum_gpu_core::{
    AnyBufferHandle, ArgKind, Backend, BackendCaps, BackendId, Dim3, KernelArtifact, KernelMeta,
    LaunchArg, LaunchArgs, TargetInfo,
};

use crate::{Cuda, CudaAllocation, CudaBackendError, CudaBuffer};

/// Loaded module with the context and manifest of the exact admitted artifact.
pub struct CudaLoadedModule {
    inner: Arc<CudaModule>,
    context: Arc<CudaContext>,
    manifest: Vec<KernelMeta>,
}

/// Raw CUDA kernel plus its declared argument contract. Metadata is not a proof.
#[derive(Clone)]
pub struct CudaKernel {
    inner: CudaFunction,
    context: Arc<CudaContext>,
    meta: KernelMeta,
}

fn artifact_text(artifact: &KernelArtifact) -> Result<&str, CudaBackendError> {
    if artifact.backend != BackendId::Cuda {
        return Err(CudaBackendError::BackendMismatch(artifact.backend));
    }
    if !matches!(artifact.target, TargetInfo::Cuda { .. }) {
        return Err(CudaBackendError::InvalidContract(
            "CUDA artifact has non-CUDA target",
        ));
    }
    let src = core::str::from_utf8(artifact.blob.as_ref())
        .map_err(|_| CudaBackendError::InvalidContract("artifact is not UTF-8 PTX"))?;
    if src.is_empty() || src.as_bytes().contains(&0) {
        return Err(CudaBackendError::InvalidContract(
            "empty PTX or embedded NUL",
        ));
    }
    let mut names = std::collections::HashSet::new();
    for m in &artifact.manifest {
        if m.mangled_name.is_empty()
            || m.mangled_name.as_bytes().contains(&0)
            || !names.insert(m.mangled_name.as_str())
        {
            return Err(CudaBackendError::InvalidContract(
                "invalid or duplicate kernel name",
            ));
        }
        if !matches!(m.required_caps, BackendCaps::Cuda { .. }) {
            return Err(CudaBackendError::InvalidContract(
                "non-CUDA capability in CUDA manifest",
            ));
        }
        if m.recommended_block.is_some_and(|d| !d.is_nonzero()) {
            return Err(CudaBackendError::InvalidContract(
                "zero recommended block dimension",
            ));
        }
    }
    Ok(src)
}

fn check_dimensions(grid: Dim3, block: Dim3) -> Result<(), CudaBackendError> {
    if !grid.is_nonzero()
        || !block.is_nonzero()
        || grid.checked_product_u64().is_none()
        || block.checked_product_u64().is_none()
    {
        return Err(CudaBackendError::InvalidContract(
            "invalid launch dimensions",
        ));
    }
    Ok(())
}

fn scalar_word(bytes: &[u8]) -> Result<u32, CudaBackendError> {
    let bytes: [u8; 4] = bytes
        .try_into()
        .map_err(|_| CudaBackendError::InvalidContract("scalar must have exactly four bytes"))?;
    Ok(u32::from_ne_bytes(bytes))
}

enum Prepared<'a> {
    Buffer(&'a CudaSlice<u8>),
    Word(u32),
}

fn prepare_args<'a>(
    dev: &Arc<CudaContext>,
    meta: &KernelMeta,
    args: LaunchArgs<'a, Cuda>,
) -> Result<Vec<Prepared<'a>>, CudaBackendError> {
    if args.len() != meta.arg_kinds.len() {
        return Err(CudaBackendError::InvalidContract("argument count mismatch"));
    }
    let mut prepared = Vec::with_capacity(args.len());
    for (kind, arg) in meta.arg_kinds.iter().zip(args.iter()) {
        match (kind, arg) {
            (ArgKind::ScalarI32 | ArgKind::ScalarU32, LaunchArg::Scalar(bytes)) => {
                prepared.push(Prepared::Word(scalar_word(bytes)?));
            }
            (ArgKind::BufferF32 | ArgKind::BufferComplex32, LaunchArg::Buffer(b)) => {
                // Capture the actual backend allocation exactly once. A downstream
                // trait implementation cannot cause a host pointer reinterpretation.
                let allocation = b.handle.erased_handle();
                if !Arc::ptr_eq(dev, &allocation.context) {
                    return Err(CudaBackendError::ContextMismatch);
                }
                let compatible = match kind {
                    ArgKind::BufferF32 => allocation.elem_type == TypeId::of::<f32>(),
                    // Complex32 is an interleaved pair of f32. Size is a necessary
                    // condition only; the raw caller supplies the layout proof.
                    ArgKind::BufferComplex32 => allocation.elem_size == 8,
                    _ => false,
                };
                if !compatible {
                    return Err(CudaBackendError::InvalidContract(
                        "buffer element layout mismatch",
                    ));
                }
                let data = allocation
                    .data
                    .as_ref()
                    .ok_or(CudaBackendError::InvalidContract("empty device allocation"))?;
                prepared.push(Prepared::Buffer(data));
            }
            _ => return Err(CudaBackendError::InvalidContract("argument kind mismatch")),
        }
    }
    Ok(prepared)
}

impl Cuda {
    /// Check context, nonzero geometry and the declared argument layout.
    ///
    /// This is admission against manifest metadata only; it does not establish
    /// actual compiled-kernel behavior, memory bounds or race freedom.
    pub fn validate_launch(
        dev: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        kernel: &CudaKernel,
        grid: Dim3,
        block: Dim3,
        args: LaunchArgs<'_, Self>,
    ) -> Result<(), CudaBackendError> {
        if !Arc::ptr_eq(dev, stream.context()) || !Arc::ptr_eq(dev, &kernel.context) {
            return Err(CudaBackendError::ContextMismatch);
        }
        check_dimensions(grid, block)?;
        prepare_args(dev, &kernel.meta, args)?;
        Ok(())
    }
}

impl Backend for Cuda {
    type DeviceHandle = Arc<CudaContext>;
    type BufferHandle<T: Pod> = CudaBuffer<T>;
    type ErasedBufferHandle = CudaAllocation;
    type Stream = Arc<CudaStream>;
    type Module = Arc<CudaLoadedModule>;
    type KernelHandle = CudaKernel;
    type Error = CudaBackendError;

    fn id() -> BackendId {
        BackendId::Cuda
    }

    fn alloc_zeros<T: Pod>(
        dev: &Arc<CudaContext>,
        n: usize,
    ) -> Result<CudaBuffer<T>, CudaBackendError> {
        CudaBuffer::<T>::alloc_zeros(dev, &dev.default_stream(), n)
    }

    fn copy_h2d<T: Pod>(
        dev: &Arc<CudaContext>,
        buf: &mut CudaBuffer<T>,
        src: &[T],
    ) -> Result<(), CudaBackendError> {
        buf.copy_from_host(dev, src)
    }

    fn copy_d2h<T: Pod>(
        dev: &Arc<CudaContext>,
        buf: &CudaBuffer<T>,
        dst: &mut [T],
    ) -> Result<(), CudaBackendError> {
        buf.copy_to_host(dev, dst)
    }

    fn load_module(
        dev: &Arc<CudaContext>,
        artifact: &KernelArtifact,
    ) -> Result<Self::Module, CudaBackendError> {
        let ptx = artifact_text(artifact)?;
        let capability = dev.compute_capability()?;
        let TargetInfo::Cuda { sm_major, sm_minor } = artifact.target else {
            return Err(CudaBackendError::InvalidContract("non-CUDA target"));
        };
        if (i32::from(sm_major), i32::from(sm_minor)) > capability {
            return Err(CudaBackendError::TargetMismatch {
                artifact: format!("sm_{sm_major}{sm_minor}"),
                device: format!("sm_{}{}", capability.0, capability.1),
            });
        }
        let inner = dev.load_module(Ptx::from_src(ptx.to_owned()))?;
        Ok(Arc::new(CudaLoadedModule {
            inner,
            context: dev.clone(),
            manifest: artifact.manifest.clone(),
        }))
    }

    fn get_kernel(module: &Self::Module, name: &str) -> Result<CudaKernel, CudaBackendError> {
        let meta = module
            .manifest
            .iter()
            .find(|m| m.mangled_name == name)
            .ok_or_else(|| CudaBackendError::KernelNotFound(name.into()))?;
        let BackendCaps::Cuda {
            min_sm_major,
            min_sm_minor,
        } = meta.required_caps
        else {
            return Err(CudaBackendError::InvalidContract(
                "non-CUDA kernel capability",
            ));
        };
        let capability = module.context.compute_capability()?;
        if (i32::from(min_sm_major), i32::from(min_sm_minor)) > capability {
            return Err(CudaBackendError::TargetMismatch {
                artifact: format!("sm_{min_sm_major}{min_sm_minor}"),
                device: format!("sm_{}{}", capability.0, capability.1),
            });
        }
        let inner = module
            .inner
            .load_function(name)
            .map_err(|_| CudaBackendError::KernelNotFound(name.into()))?;
        Ok(CudaKernel {
            inner,
            context: module.context.clone(),
            meta: meta.clone(),
        })
    }

    /// Raw launch. Manifest and handle admission check host-side shape only.
    ///
    /// # Safety
    /// See the backend contract: the caller must establish the actual PTX
    /// semantics, memory bounds, argument ABI, and absence of conflicting
    /// accesses. CUDA validation and manifest tags do not prove them.
    unsafe fn launch(
        dev: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        kernel: &CudaKernel,
        grid: Dim3,
        block: Dim3,
        shared_bytes: u32,
        args: LaunchArgs<'_, Self>,
    ) -> Result<(), CudaBackendError> {
        if !Arc::ptr_eq(dev, stream.context()) || !Arc::ptr_eq(dev, &kernel.context) {
            return Err(CudaBackendError::ContextMismatch);
        }
        check_dimensions(grid, block)?;
        let prepared = prepare_args(dev, &kernel.meta, args)?;
        dev.bind_to_thread()?;
        let mut builder = stream.launch_builder(&kernel.inner);
        for arg in &prepared {
            match arg {
                Prepared::Buffer(data) => {
                    builder.arg(*data);
                }
                Prepared::Word(word) => {
                    builder.arg(word);
                }
            }
        }
        let cfg = LaunchConfig {
            grid_dim: (grid.x, grid.y, grid.z),
            block_dim: (block.x, block.y, block.z),
            shared_mem_bytes: shared_bytes,
        };
        // SAFETY: the caller of this unsafe method must establish the true
        // kernel contract. The backend captured valid allocations, checked
        // contexts and coarse manifest layout, and owns aligned scalar words.
        let launch_result = unsafe { builder.launch(cfg) };
        // Complete the launch before returning, including on error when the
        // stream remains healthy. Raw callers must not race other accesses.
        let sync_result = stream.synchronize();
        launch_result?;
        sync_result?;
        Ok(())
    }

    fn default_stream(dev: &Arc<CudaContext>) -> Arc<CudaStream> {
        dev.default_stream()
    }

    fn sync_stream(
        dev: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
    ) -> Result<(), CudaBackendError> {
        if !Arc::ptr_eq(dev, stream.context()) {
            return Err(CudaBackendError::ContextMismatch);
        }
        stream.synchronize()?;
        Ok(())
    }
}

impl<T: Pod> AnyBufferHandle<Cuda> for CudaBuffer<T> {
    fn elem_type_id(&self) -> TypeId {
        TypeId::of::<T>()
    }
    fn erased_handle(&self) -> &CudaAllocation {
        &self.allocation
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::borrow::Cow;
    fn artifact() -> KernelArtifact {
        KernelArtifact {
            backend: BackendId::Cuda,
            target: TargetInfo::Cuda {
                sm_major: 7,
                sm_minor: 0,
            },
            blob: Cow::Borrowed(b".version 7.0"),
            manifest: vec![KernelMeta {
                mangled_name: "f".into(),
                arg_kinds: vec![],
                shared_memory_bytes: 0,
                recommended_block: Some(Dim3::default()),
                required_caps: BackendCaps::Cuda {
                    min_sm_major: 7,
                    min_sm_minor: 0,
                },
            }],
        }
    }

    #[test]
    fn malformed_artifacts_are_rejected_without_a_device() {
        let a = artifact();
        assert!(artifact_text(&a).is_ok());
        let mut x = a.clone();
        x.manifest.push(x.manifest[0].clone());
        assert!(artifact_text(&x).is_err());
        let mut x = a.clone();
        x.target = TargetInfo::Spirv { major: 1, minor: 0 };
        assert!(artifact_text(&x).is_err());
        let mut x = a.clone();
        x.blob = Cow::Borrowed(b"\0bad");
        assert!(artifact_text(&x).is_err());
        let mut x = a;
        x.manifest[0].required_caps = BackendCaps::Spirv { bits: 0 };
        assert!(artifact_text(&x).is_err());
    }

    #[test]
    fn scalar_and_geometry_admit_only_valid_shapes() {
        for n in 0..=9 {
            let s = vec![0u8; n];
            assert_eq!(scalar_word(&s).is_ok(), n == 4);
        }
        assert_eq!(
            scalar_word(&0x89abcdef_u32.to_ne_bytes()).unwrap(),
            0x89abcdef
        );
        assert!(check_dimensions(Dim3::default(), Dim3::default()).is_ok());
        assert!(check_dimensions(Dim3::new(1, 0, 1), Dim3::default()).is_err());
        assert!(
            check_dimensions(Dim3::new(u32::MAX, u32::MAX, u32::MAX), Dim3::default()).is_err()
        );
    }
}
