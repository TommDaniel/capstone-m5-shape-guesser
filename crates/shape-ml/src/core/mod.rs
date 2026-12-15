//! Núcleo matemático da rede neural, escrito à mão (sem frameworks).
//!
//! Cada camada implementa explicitamente o **forward** (cálculo da saída) e o
//! **backward** (regra da cadeia: recebe ∂L/∂saída e devolve ∂L/∂entrada, acumulando
//! os gradientes dos próprios parâmetros).

pub mod adam;
pub mod dense;
pub mod dropout;
pub mod init;
pub mod loss;
pub mod matrix;
pub mod relu;
pub mod sgd;
pub mod softmax;

#[cfg(test)]
pub(crate) mod gradcheck;
