//! Matriz densa em f32, armazenada em ordem *row-major*.
//!
//! É o nosso "tensor" 2D: um mini-batch de entradas tem forma `[batch, features]`.

/// Matriz `rows × cols`; o elemento (r, c) fica em `data[r * cols + c]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Matrix {
    /// Matriz de zeros.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Matrix {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Cria a partir de um vetor já achatado. Entra em pânico se o tamanho não bate.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), rows * cols, "tamanho incompatível com a forma");
        Matrix { rows, cols, data }
    }

    /// Empilha linhas (cada uma com `cols` elementos) numa matriz.
    pub fn from_rows(rows: &[&[f32]], cols: usize) -> Self {
        let mut data = Vec::with_capacity(rows.len() * cols);
        for r in rows {
            assert_eq!(r.len(), cols, "linha com tamanho errado");
            data.extend_from_slice(r);
        }
        Matrix::from_vec(rows.len(), cols, data)
    }

    pub fn get(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.cols + c]
    }

    pub fn set(&mut self, r: usize, c: usize, v: f32) {
        self.data[r * self.cols + c] = v;
    }

    /// Fatia da linha `r`.
    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// Índice do maior valor de cada linha (o "palpite" da rede).
    pub fn argmax_rows(&self) -> Vec<usize> {
        (0..self.rows).map(|r| argmax(self.row(r))).collect()
    }
}

/// Índice do maior elemento (o primeiro, em caso de empate). Vetor vazio → 0.
pub fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basics() {
        let mut m = Matrix::zeros(2, 3);
        m.set(1, 2, 5.0);
        assert_eq!(m.get(1, 2), 5.0);
        assert_eq!(m.row(1), &[0.0, 0.0, 5.0]);
        let r = Matrix::from_rows(&[&[1.0, 9.0], &[3.0, 2.0]], 2);
        assert_eq!(r.argmax_rows(), vec![1, 0]);
        assert_eq!(argmax(&[]), 0);
        assert_eq!(argmax(&[2.0, 2.0]), 0);
    }

    #[test]
    #[should_panic]
    fn from_vec_checks_size() {
        Matrix::from_vec(2, 2, vec![1.0]);
    }

    #[test]
    #[should_panic]
    fn from_rows_checks_size() {
        Matrix::from_rows(&[&[1.0]], 2);
    }
}
