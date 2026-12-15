//! Gerador de números pseudoaleatórios (PRNG) escrito do zero.
//!
//! Usamos o **PCG32** (O'Neill, 2014): pequeno, rápido, com boa qualidade estatística e,
//! principalmente, **determinístico** — a mesma seed sempre produz a mesma sequência, em
//! qualquer máquina. Isso é o que torna o dataset e o treino reprodutíveis sem depender
//! de crates externas como `rand`.

/// Constante multiplicativa padrão do PCG32 (LCG de 64 bits).
const PCG_MULT: u64 = 6_364_136_223_846_793_005;

/// "Embaralha" um `u64` (função de finalização do SplitMix64).
///
/// Útil para **derivar seeds** independentes a partir de uma seed base: `derive_seed(42, 1)`
/// e `derive_seed(42, 2)` produzem fluxos sem correlação visível.
pub fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deriva uma seed para um "fluxo" (ex.: split de treino = 1, validação = 2...).
pub fn derive_seed(seed: u64, stream: u64) -> u64 {
    splitmix64(seed ^ splitmix64(stream.wrapping_add(0xA5A5_A5A5)))
}

/// PRNG PCG32 (XSH-RR): estado de 64 bits, saída de 32 bits.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
    inc: u64,
    /// Segundo valor normal gerado pelo Box-Muller, guardado para a próxima chamada.
    spare_normal: Option<f32>,
}

impl Rng {
    /// Cria um gerador a partir de uma seed.
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng {
            state: 0,
            inc: (splitmix64(seed ^ 0xDA3E_39CB_94B9_5BDB) << 1) | 1,
            spare_normal: None,
        };
        rng.next_u32();
        rng.state = rng.state.wrapping_add(splitmix64(seed));
        rng.next_u32();
        rng
    }

    /// Próximo inteiro de 32 bits.
    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Uniforme em `[0, 1)` (24 bits de mantissa → exatamente representável em f32).
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }

    /// Uniforme em `[lo, hi)`.
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }

    /// Inteiro uniforme em `[0, n)` (n > 0). Usa o método de Lemire (sem viés significativo).
    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0, "below(0) não faz sentido");
        ((self.next_u32() as u64 * n as u64) >> 32) as usize
    }

    /// `true` com probabilidade `p`.
    pub fn chance(&mut self, p: f32) -> bool {
        self.next_f32() < p
    }

    /// Amostra da normal padrão N(0, 1) via transformada de **Box-Muller**:
    /// dados u1, u2 ~ U(0,1), `sqrt(-2 ln u1) * cos(2π u2)` é N(0,1)
    /// (e o seno dá uma segunda amostra independente, que guardamos).
    pub fn normal(&mut self) -> f32 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        // 1 - u ∈ (0, 1] evita ln(0).
        let u1 = 1.0 - self.next_f32();
        let u2 = self.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f32::consts::TAU * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Embaralhamento de Fisher-Yates in-place.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.below(i + 1);
            items.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_sequence() {
        let mut a = Rng::new(7);
        let mut b = Rng::new(7);
        for _ in 0..100 {
            assert_eq!(a.next_u32(), b.next_u32());
        }
        let mut c = Rng::new(8);
        let va: Vec<u32> = (0..8).map(|_| a.next_u32()).collect();
        let vc: Vec<u32> = (0..8).map(|_| c.next_u32()).collect();
        assert_ne!(va, vc);
    }

    #[test]
    fn uniform_and_normal_statistics() {
        let mut rng = Rng::new(1);
        let n = 20_000;
        let mut sum = 0.0f64;
        for _ in 0..n {
            let u = rng.next_f32();
            assert!((0.0..1.0).contains(&u));
            sum += u as f64;
        }
        assert!((sum / n as f64 - 0.5).abs() < 0.01);

        let (mut m, mut m2) = (0.0f64, 0.0f64);
        for _ in 0..n {
            let z = rng.normal() as f64;
            m += z;
            m2 += z * z;
        }
        let mean = m / n as f64;
        let var = m2 / n as f64 - mean * mean;
        assert!(mean.abs() < 0.03, "mean {mean}");
        assert!((var - 1.0).abs() < 0.05, "var {var}");
    }

    #[test]
    fn range_below_chance_shuffle() {
        let mut rng = Rng::new(3);
        for _ in 0..1000 {
            let v = rng.range(-2.0, 5.0);
            assert!((-2.0..5.0).contains(&v));
            assert!(rng.below(7) < 7);
        }
        assert!(!rng.chance(0.0));
        assert!(rng.chance(1.0));
        let mut v: Vec<usize> = (0..50).collect();
        rng.shuffle(&mut v);
        assert_ne!(v, (0..50).collect::<Vec<_>>());
        v.sort();
        assert_eq!(v, (0..50).collect::<Vec<_>>());
    }

    #[test]
    fn derived_seeds_differ() {
        assert_ne!(derive_seed(42, 1), derive_seed(42, 2));
        assert_ne!(derive_seed(42, 1), derive_seed(43, 1));
        assert_eq!(derive_seed(42, 1), derive_seed(42, 1));
    }

    #[test]
    #[should_panic]
    fn below_zero_panics() {
        Rng::new(0).below(0);
    }
}
