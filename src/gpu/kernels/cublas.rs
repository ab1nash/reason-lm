//! cuBLASLt for the batched GEMMs. Row-major Y[M, N] = X[M, K] · W[N, K]ᵀ, BF16 in, f32 out.
//! Heuristics are picked at setup and the workspace is preallocated, so `run` can be captured into a graph.
use std::ffi::c_void;
use cuda_core::{CudaStream, DeviceBuffer};
use crate::error::{Error, Result};

type Status = i32;
type LtHandle = *mut c_void;
type MatmulDesc = *mut c_void;
type MatrixLayout = *mut c_void;
type MatmulPreference = *mut c_void;

const CUBLAS_STATUS_SUCCESS: Status = 0;
const CUBLAS_COMPUTE_32F: i32 = 68;
const CUDA_R_32F: i32 = 0;
const CUDA_R_16BF: i32 = 14;
const CUBLAS_OP_N: i32 = 0;
const CUBLAS_OP_T: i32 = 1;
const CUBLASLT_MATMUL_DESC_TRANSA: i32 = 3;
const CUBLASLT_MATMUL_DESC_TRANSB: i32 = 4;
const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: i32 = 1;
const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES: i32 = 5;
const WORKSPACE_BYTES: usize = 32 << 20;
/// Arena matrices start on 128 B; the default heuristic assumes 256 B and may pick a kernel that needs it.
const MIN_ALIGNMENT_BYTES: u32 = 128;

#[repr(C)]
#[derive(Clone, Copy)]
struct MatmulAlgo {
    opaque: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HeuristicResult {
    algo: MatmulAlgo,
    workspace_size: usize,
    state: Status,
    waves_count: f32,
    reserved: [i32; 4],
}

unsafe extern "C" {
    fn cublasLtCreate(handle: *mut LtHandle) -> Status;
    fn cublasLtDestroy(handle: LtHandle) -> Status;
    fn cublasLtMatmulDescCreate(descriptor: *mut MatmulDesc, compute_type: i32, scale_type: i32) -> Status;
    fn cublasLtMatmulDescDestroy(descriptor: MatmulDesc) -> Status;
    fn cublasLtMatmulDescSetAttribute(descriptor: MatmulDesc, attribute: i32, value: *const c_void, value_bytes: usize) -> Status;
    fn cublasLtMatrixLayoutCreate(layout: *mut MatrixLayout, data_type: i32, rows: u64, cols: u64, leading_dim: i64) -> Status;
    fn cublasLtMatrixLayoutDestroy(layout: MatrixLayout) -> Status;
    fn cublasLtMatmulPreferenceCreate(preference: *mut MatmulPreference) -> Status;
    fn cublasLtMatmulPreferenceDestroy(preference: MatmulPreference) -> Status;
    fn cublasLtMatmulPreferenceSetAttribute(preference: MatmulPreference, attribute: i32, value: *const c_void, value_bytes: usize) -> Status;
    fn cublasLtMatmulAlgoGetHeuristic(
        handle: LtHandle, descriptor: MatmulDesc, a_layout: MatrixLayout, b_layout: MatrixLayout, c_layout: MatrixLayout,
        d_layout: MatrixLayout, preference: MatmulPreference, requested: i32, results: *mut HeuristicResult, returned: *mut i32,
    ) -> Status;
    fn cublasLtMatmul(
        handle: LtHandle, descriptor: MatmulDesc, alpha: *const c_void, a: *const c_void, a_layout: MatrixLayout,
        b: *const c_void, b_layout: MatrixLayout, beta: *const c_void, c: *const c_void, c_layout: MatrixLayout,
        d: *mut c_void, d_layout: MatrixLayout, algo: *const MatmulAlgo, workspace: *mut c_void, workspace_bytes: usize,
        stream: *mut c_void,
    ) -> Status;
}

fn check(status: Status, call_name: &str) -> Result<()> {
    if status == CUBLAS_STATUS_SUCCESS { Ok(()) } else { Err(Error::Cublas(format!("{call_name} returned status {status}"))) }
}

/// cuBLASLt handle plus the one workspace every GEMM shares (calls on one stream run in order).
pub struct Cublas {
    handle: LtHandle,
    workspace: DeviceBuffer<u8>,
}

impl Cublas {
    pub fn new(stream: &CudaStream) -> Result<Self> {
        let mut handle = std::ptr::null_mut();
        // SAFETY: out-pointer is a valid local.
        check(unsafe { cublasLtCreate(&mut handle) }, "cublasLtCreate")?;
        Ok(Cublas { handle, workspace: DeviceBuffer::zeroed(stream, WORKSPACE_BYTES)? })
    }
}

impl Drop for Cublas {
    fn drop(&mut self) {
        // SAFETY: created once in `new`; every CublasGemm borrows this handle only during `run`.
        unsafe { cublasLtDestroy(self.handle) };
    }
}

/// One GEMM shape: row-major Y[M, N] = X[M, K] · W[N, K]ᵀ, computed as column-major Yᵀ = W · Xᵀ ("TN").
pub struct CublasGemm {
    descriptor: MatmulDesc,
    weight_layout: MatrixLayout,
    input_layout: MatrixLayout,
    output_layout: MatrixLayout,
    algorithm: MatmulAlgo,
}

impl CublasGemm {
    pub fn new(cublas: &Cublas, token_rows: usize, out_features: usize, in_features: usize) -> Result<Self> {
        let mut descriptor = std::ptr::null_mut();
        let mut weight_layout = std::ptr::null_mut();
        let mut input_layout = std::ptr::null_mut();
        let mut output_layout = std::ptr::null_mut();
        let mut preference = std::ptr::null_mut();
        let (transpose, no_transpose) = (CUBLAS_OP_T, CUBLAS_OP_N);
        let mut heuristic = std::mem::MaybeUninit::<HeuristicResult>::zeroed();
        let mut returned = 0;
        // SAFETY: every out-pointer is a valid local; attribute buffers live through each call; the handle is live.
        unsafe {
            check(cublasLtMatmulDescCreate(&mut descriptor, CUBLAS_COMPUTE_32F, CUDA_R_32F), "MatmulDescCreate")?;
            check(cublasLtMatmulDescSetAttribute(descriptor, CUBLASLT_MATMUL_DESC_TRANSA, (&raw const transpose).cast(), 4), "TRANSA")?;
            check(cublasLtMatmulDescSetAttribute(descriptor, CUBLASLT_MATMUL_DESC_TRANSB, (&raw const no_transpose).cast(), 4), "TRANSB")?;
            // W row-major [N, K] = column-major [K, N], leading dim K. Transposed by TRANSA.
            check(cublasLtMatrixLayoutCreate(&mut weight_layout, CUDA_R_16BF, in_features as u64, out_features as u64, in_features as i64), "layout W")?;
            // X row-major [M, K] = column-major [K, M] = Xᵀ.
            check(cublasLtMatrixLayoutCreate(&mut input_layout, CUDA_R_16BF, in_features as u64, token_rows as u64, in_features as i64), "layout X")?;
            // Yᵀ column-major [N, M] = Y row-major [M, N].
            check(cublasLtMatrixLayoutCreate(&mut output_layout, CUDA_R_32F, out_features as u64, token_rows as u64, out_features as i64), "layout Y")?;
            check(cublasLtMatmulPreferenceCreate(&mut preference), "PreferenceCreate")?;
            let workspace_bytes = WORKSPACE_BYTES as u64;
            let min_alignment = MIN_ALIGNMENT_BYTES;
            check(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, (&raw const workspace_bytes).cast(), 8), "workspace")?;
            for alignment_attribute in CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES..CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES + 4 {
                check(cublasLtMatmulPreferenceSetAttribute(preference, alignment_attribute, (&raw const min_alignment).cast(), 4), "alignment")?;
            }
            check(cublasLtMatmulAlgoGetHeuristic(cublas.handle, descriptor, weight_layout, input_layout, output_layout, output_layout, preference, 1, heuristic.as_mut_ptr(), &mut returned), "AlgoGetHeuristic")?;
            check(cublasLtMatmulPreferenceDestroy(preference), "PreferenceDestroy")?;
        }
        if returned == 0 {
            return Err(Error::Cublas(format!("no algorithm for M {token_rows}, N {out_features}, K {in_features}")));
        }
        // SAFETY: returned == 1, so the heuristic slot was written.
        let algorithm = unsafe { heuristic.assume_init() }.algo;
        Ok(CublasGemm { descriptor, weight_layout, input_layout, output_layout, algorithm })
    }

    /// output = input · Wᵀ + beta · output. beta = 1 accumulates (residual add). Raw device addresses so
    /// weights can live inside the arena.
    ///
    /// # Safety
    /// Addresses point to live device buffers of the shape given to `new` (weight [N, K] BF16, input [M, K] BF16,
    /// output [M, N] f32), each at least 128 B aligned, and stay live until the stream has run the call.
    pub unsafe fn run(&self, cublas: &Cublas, stream: &CudaStream, weight_address: u64, input_address: u64,
                      output_address: u64, beta: f32) -> Result<()> {
        let alpha = 1.0f32;
        let output_pointer = output_address as *mut c_void;
        // SAFETY: caller contract above; workspace is WORKSPACE_BYTES and owned by `cublas`.
        unsafe {
            check(cublasLtMatmul(
                cublas.handle, self.descriptor, (&raw const alpha).cast(), weight_address as *const c_void, self.weight_layout,
                input_address as *const c_void, self.input_layout, (&raw const beta).cast(), output_pointer, self.output_layout,
                output_pointer, self.output_layout, &self.algorithm, cublas.workspace.cu_deviceptr() as *mut c_void, WORKSPACE_BYTES,
                stream.cu_stream() as *mut c_void,
            ), "Matmul")
        }
    }
}

impl Drop for CublasGemm {
    fn drop(&mut self) {
        // SAFETY: each handle was created in `new` and is destroyed once.
        unsafe {
            cublasLtMatrixLayoutDestroy(self.weight_layout);
            cublasLtMatrixLayoutDestroy(self.input_layout);
            cublasLtMatrixLayoutDestroy(self.output_layout);
            cublasLtMatmulDescDestroy(self.descriptor);
        }
    }
}
