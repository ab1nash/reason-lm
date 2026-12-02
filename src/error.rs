// specifying a common error type for the project,
// something we typically do second after setting up the file structure
// keep appending this file after adding new libraries
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("io err: {0}")]
    Io(#[from] std::io::Error),
    #[error("json err: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported data type: {0}")]
    Dtype(String),
    #[error("missing tensor: {0}")]
    Missing(String),
    #[error("bad shape: {0}")]
    Shape(String),
    #[error("bad header: {0}")]
    BadHeader(String),
    #[error("out of bounds: {0}")]
    OutOfBounds(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("bad request: {0}")]
    Request(String),
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    #[error("safetensors: {0}")]
    SafeTensors(#[from] safetensors::SafeTensorError),
    #[cfg(feature = "gpu")]
    #[error("cuda: {0}")]
    Cuda(#[from] cuda_core::DriverError),
    #[cfg(feature = "gpu")]
    #[error("cuda module: {0}")]
    CudaModule(#[from] cuda_host::EmbeddedModuleError),
    #[cfg(feature = "gpu")]
    #[error("cuda graph: {0}")]
    Graph(String),
    #[cfg(feature = "gpu")]
    #[error("cublasLt: {0}")]
    Cublas(String),
}

pub type Result<T> = std::result::Result<T, Error>;
