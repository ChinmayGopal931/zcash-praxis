use thiserror::Error;

/// Errors returned by Praxis parameter validation, QAP setup, encryption, or decryption.
#[derive(Debug, Error)]
pub enum PraxisError {
    #[error("invalid Praxis parameters: {0}")]
    InvalidParams(String),

    #[error("relation does not satisfy InShape: {0}")]
    InvalidRelationShape(String),

    #[error("invalid QAP domain / RowPoints: {0}")]
    InvalidDomain(String),

    #[error("invalid witness: {0}")]
    InvalidWitness(String),

    #[error("encryption failed: {0}")]
    EncryptionError(String),

    #[error("decryption failed: {0}")]
    DecryptionError(String),
}

pub type Result<T> = std::result::Result<T, PraxisError>;
