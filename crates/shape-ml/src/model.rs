//! O modelo: um MLP (perceptron multicamadas) `784 → 128 → 64 → 3`.
//!
//! ```text
//! entrada 28×28 (784) ─► Dense(784→128) ─► ReLU ─► Dense(128→64) ─► ReLU ─► Dense(64→3) ─► softmax
//! ```
//!
//! O mesmo struct serve para treino (forward com cache + backward) e para inferência
//! (`predict`). Os pesos são salvos/carregados em JSON (`models/model.json`).
//!
//! **Dropout** (opcional, só no treino) entra depois de cada ReLU oculta. Como usamos
//! dropout *invertido*, na inferência ele é a identidade: não há nada a gravar no
//! `model.json`, e arquivos antigos continuam carregando sem mudança.

use serde::{Deserialize, Serialize};

use crate::Shape;
use crate::core::dense::Dense;
use crate::core::dropout::Dropout;
use crate::core::init::Init;
use crate::core::matrix::Matrix;
use crate::core::relu::Relu;
use crate::core::softmax::softmax;
use crate::preprocess::{self, GRID, INPUT_SIZE};
use crate::utils::rng::Rng;

/// Versão do formato do arquivo `model.json`.
pub const FORMAT_VERSION: u32 = 1;
/// Camadas ocultas padrão (escolhidas pela busca de hiperparâmetros, trial 17).
pub const DEFAULT_HIDDEN: [usize; 2] = [256, 64];

/// Erros ao carregar um modelo.
#[derive(Debug)]
pub enum ModelError {
    /// Falha de leitura do arquivo.
    Io(std::io::Error),
    /// JSON inválido ou versão de formato desconhecida.
    Parse(String),
    /// Dimensões/valores inconsistentes (ex.: pesos com tamanho errado).
    Shape(String),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelError::Io(e) => write!(f, "io: {e}"),
            ModelError::Parse(e) => write!(f, "parse: {e}"),
            ModelError::Shape(e) => write!(f, "shape: {e}"),
        }
    }
}

impl std::error::Error for ModelError {}

/// Parâmetros de pré-processamento gravados junto com os pesos (documentação + validação).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreprocessingParams {
    pub grid: usize,
    pub input_size: usize,
    pub margin: f32,
    pub brush_core: f32,
    pub brush_radius: f32,
    pub min_points: usize,
}

impl PreprocessingParams {
    pub fn current() -> Self {
        PreprocessingParams {
            grid: GRID,
            input_size: INPUT_SIZE,
            margin: preprocess::MARGIN,
            brush_core: preprocess::BRUSH_CORE,
            brush_radius: preprocess::BRUSH_RADIUS,
            min_points: preprocess::MIN_POINTS,
        }
    }
}

/// Uma camada densa no arquivo JSON. `weights` é row-major `[input, output]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerFile {
    pub input: usize,
    pub output: usize,
    pub weights: Vec<f32>,
    pub biases: Vec<f32>,
}

/// Estrutura completa de `model.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelFile {
    pub format_version: u32,
    pub classes: Vec<String>,
    pub architecture: String,
    pub layer_sizes: Vec<usize>,
    pub activation: String,
    pub output: String,
    pub parameters: usize,
    pub preprocessing: PreprocessingParams,
    pub layers: Vec<LayerFile>,
}

/// Modelo treinado (pesos carregados de JSON).
#[derive(Debug, Clone)]
pub struct Model {
    layers: Vec<Dense>,
    /// Uma ReLU depois de cada camada, exceto a última (que gera os logits).
    relus: Vec<Relu>,
    /// Um dropout depois de cada ReLU (identidade se `p = 0` ou na inferência).
    dropouts: Vec<Dropout>,
}

impl Model {
    /// Cria um MLP novo, com pesos aleatórios (He) a partir da seed.
    /// `hidden` são os tamanhos das camadas ocultas (ex.: `[128, 64]`).
    pub fn new(hidden: &[usize], seed: u64) -> Model {
        Model::new_with_init(hidden, seed, Init::He)
    }

    /// Como [`Model::new`], escolhendo a inicialização (He ou Xavier — esta só para ablação).
    pub fn new_with_init(hidden: &[usize], seed: u64, init: Init) -> Model {
        let mut rng = Rng::new(seed);
        let sizes = layer_sizes(hidden);
        let layers: Vec<Dense> = sizes
            .windows(2)
            .map(|w| Dense::with_init(w[0], w[1], &mut rng, init))
            .collect();
        Model::from_layers(layers)
    }

    fn from_layers(layers: Vec<Dense>) -> Model {
        let n = layers.len().saturating_sub(1);
        Model {
            layers,
            relus: (0..n).map(|_| Relu::new()).collect(),
            dropouts: (0..n).map(|_| Dropout::new()).collect(),
        }
    }

    /// Tamanhos de todas as camadas, da entrada à saída (ex.: `[784, 128, 64, 3]`).
    pub fn layer_sizes(&self) -> Vec<usize> {
        let mut s = vec![self.layers[0].input];
        s.extend(self.layers.iter().map(|l| l.output));
        s
    }

    /// Descrição legível, ex.: `"MLP 784-128-64-3 (ReLU, softmax)"`.
    pub fn architecture(&self) -> String {
        let sizes: Vec<String> = self.layer_sizes().iter().map(|s| s.to_string()).collect();
        format!("MLP {} (ReLU, softmax)", sizes.join("-"))
    }

    /// Número total de parâmetros treináveis (pesos + biases).
    pub fn parameter_count(&self) -> usize {
        self.layers.iter().map(Dense::parameter_count).sum()
    }

    /// Acesso às camadas (usado pelo otimizador no treino).
    pub fn layers_mut(&mut self) -> &mut [Dense] {
        &mut self.layers
    }

    pub fn layers(&self) -> &[Dense] {
        &self.layers
    }

    /// Forward de inferência em lote: `[batch, 784]` → logits `[batch, 3]`.
    pub fn logits(&self, x: &Matrix) -> Matrix {
        let mut h = x.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h);
            if i + 1 < self.layers.len() {
                h = Relu::forward(&h);
            }
        }
        h
    }

    /// Forward de treino (guarda os caches de cada camada para o backward), sem dropout.
    pub fn forward_train(&mut self, x: &Matrix) -> Matrix {
        self.forward_train_dropout(x, 0.0, &mut Rng::new(0))
    }

    /// Forward de treino com dropout invertido de taxa `p` depois de cada ReLU oculta.
    /// As máscaras vêm de `rng` (determinístico). `p = 0` não consome o PRNG.
    pub fn forward_train_dropout(&mut self, x: &Matrix, p: f32, rng: &mut Rng) -> Matrix {
        let mut h = x.clone();
        let n = self.layers.len();
        for i in 0..n {
            h = self.layers[i].forward_train(&h);
            if i + 1 < n {
                h = self.relus[i].forward_train(&h);
                h = self.dropouts[i].forward_train(&h, p, rng);
            }
        }
        h
    }

    /// Backward: recebe ∂L/∂logits e propaga até a primeira camada, acumulando os
    /// gradientes de todos os pesos (de trás para frente — regra da cadeia).
    pub fn backward(&mut self, dlogits: &Matrix) {
        let n = self.layers.len();
        let mut grad = dlogits.clone();
        for i in (0..n).rev() {
            let need_input = i > 0;
            match self.layers[i].backward(&grad, need_input) {
                Some(dx) => grad = self.relus[i - 1].backward(&self.dropouts[i - 1].backward(&dx)),
                None => break,
            }
        }
    }

    pub fn zero_grad(&mut self) {
        self.layers.iter_mut().for_each(Dense::zero_grad);
    }

    /// Probabilidades (softmax) para várias entradas de uma vez.
    pub fn predict_batch(&self, x: &Matrix) -> Vec<[f32; 3]> {
        let logits = self.logits(x);
        (0..logits.rows)
            .map(|r| {
                let p = softmax(logits.row(r));
                [p[0], p[1], p[2]]
            })
            .collect()
    }

    /// Forward pass: entrada de tamanho `INPUT_SIZE` → probabilidades (softmax) na ordem de `Shape::ALL`.
    ///
    /// Robustez: se a entrada tiver outro tamanho, ela é truncada/completada com zeros
    /// (nunca entra em pânico dentro do servidor).
    pub fn predict(&self, input: &[f32]) -> [f32; 3] {
        let mut x = input.to_vec();
        x.resize(INPUT_SIZE, 0.0);
        self.predict_batch(&Matrix::from_vec(1, INPUT_SIZE, x))[0]
    }

    /// Converte para a estrutura serializável.
    pub fn to_file(&self) -> ModelFile {
        ModelFile {
            format_version: FORMAT_VERSION,
            classes: Shape::ALL.iter().map(|s| s.as_str().to_string()).collect(),
            architecture: self.architecture(),
            layer_sizes: self.layer_sizes(),
            activation: "relu".into(),
            output: "softmax".into(),
            parameters: self.parameter_count(),
            preprocessing: PreprocessingParams::current(),
            layers: self
                .layers
                .iter()
                .map(|l| LayerFile {
                    input: l.input,
                    output: l.output,
                    weights: l.weights.clone(),
                    biases: l.biases.clone(),
                })
                .collect(),
        }
    }

    /// Serializa em JSON (compacto: são ~110 mil números).
    pub fn to_json(&self) -> String {
        serde_json::to_string(&self.to_file()).expect("serializar modelo")
    }

    /// Salva em disco.
    pub fn save(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()> {
        std::fs::write(path, self.to_json())
    }

    /// Carrega de JSON, validando versão, classes e todas as dimensões.
    pub fn from_json(json: &str) -> Result<Model, ModelError> {
        let file: ModelFile = serde_json::from_str(json).map_err(|e| ModelError::Parse(e.to_string()))?;
        Model::from_file(file)
    }

    /// Valida e constrói a partir de um `ModelFile`.
    pub fn from_file(file: ModelFile) -> Result<Model, ModelError> {
        if file.format_version != FORMAT_VERSION {
            return Err(ModelError::Parse(format!(
                "format_version {} não suportada (esperado {FORMAT_VERSION})",
                file.format_version
            )));
        }
        let expected: Vec<&str> = Shape::ALL.iter().map(|s| s.as_str()).collect();
        if file.classes != expected {
            return Err(ModelError::Shape(format!("classes {:?} ≠ {expected:?}", file.classes)));
        }
        if file.preprocessing.grid != GRID || file.preprocessing.input_size != INPUT_SIZE {
            return Err(ModelError::Shape(format!(
                "modelo treinado para grade {}, mas GRID = {GRID}",
                file.preprocessing.grid
            )));
        }
        if file.layers.is_empty() {
            return Err(ModelError::Shape("nenhuma camada".into()));
        }
        let mut prev = INPUT_SIZE;
        let mut layers = Vec::with_capacity(file.layers.len());
        for (i, l) in file.layers.into_iter().enumerate() {
            if l.input != prev {
                return Err(ModelError::Shape(format!("camada {i}: entrada {} ≠ {prev}", l.input)));
            }
            if l.output == 0 {
                return Err(ModelError::Shape(format!("camada {i}: saída 0")));
            }
            if l.weights.len() != l.input * l.output || l.biases.len() != l.output {
                return Err(ModelError::Shape(format!(
                    "camada {i}: esperado {}×{} pesos e {} biases, veio {} e {}",
                    l.input,
                    l.output,
                    l.output,
                    l.weights.len(),
                    l.biases.len()
                )));
            }
            if !l.weights.iter().chain(&l.biases).all(|v| v.is_finite()) {
                return Err(ModelError::Shape(format!("camada {i}: valor não finito")));
            }
            prev = l.output;
            layers.push(Dense::from_params(l.input, l.output, l.weights, l.biases));
        }
        if prev != Shape::ALL.len() {
            return Err(ModelError::Shape(format!("saída {prev} ≠ 3 classes")));
        }
        let model = Model::from_layers(layers);
        if file.layer_sizes != model.layer_sizes() {
            return Err(ModelError::Shape(format!(
                "layer_sizes {:?} não confere com as camadas {:?}",
                file.layer_sizes,
                model.layer_sizes()
            )));
        }
        Ok(model)
    }

    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Model, ModelError> {
        let json = std::fs::read_to_string(path).map_err(ModelError::Io)?;
        Model::from_json(&json)
    }
}

/// `[784, hidden..., 3]`.
pub fn layer_sizes(hidden: &[usize]) -> Vec<usize> {
    let mut s = vec![INPUT_SIZE];
    s.extend_from_slice(hidden);
    s.push(Shape::ALL.len());
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::loss::softmax_cross_entropy;

    fn tiny() -> Model {
        Model::new(&[4], 1)
    }

    #[test]
    fn architecture_and_parameter_count() {
        assert_eq!(DEFAULT_HIDDEN, [256, 64]);
        let m = Model::new(&[128, 64], 42);
        assert_eq!(m.layer_sizes(), vec![784, 128, 64, 3]);
        assert_eq!(m.architecture(), "MLP 784-128-64-3 (ReLU, softmax)");
        // 784·128+128 + 128·64+64 + 64·3+3
        assert_eq!(m.parameter_count(), 100_480 + 8_256 + 195);
        assert_eq!(m.layers().len(), 3);
    }

    #[test]
    fn predict_is_a_distribution_and_tolerates_bad_length() {
        let m = tiny();
        let p = m.predict(&vec![0.5; INPUT_SIZE]);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        let q = m.predict(&[1.0; 3]);
        assert!((q.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        let long = m.predict(&vec![0.0; INPUT_SIZE + 10]);
        assert_eq!(long, m.predict(&vec![0.0; INPUT_SIZE]));
    }

    #[test]
    fn json_round_trip() {
        let m = tiny();
        let json = m.to_json();
        let back = Model::from_json(&json).unwrap();
        let x = vec![0.3; INPUT_SIZE];
        assert_eq!(m.predict(&x), back.predict(&x));
        assert_eq!(back.to_json(), json);
        let dir = std::env::temp_dir().join(format!("shape_ml_model_{}.json", std::process::id()));
        m.save(&dir).unwrap();
        assert_eq!(Model::load(&dir).unwrap().to_json(), json);
        std::fs::remove_file(&dir).ok();
    }

    fn expect_shape_err(mutate: impl Fn(&mut ModelFile)) {
        let mut f = tiny().to_file();
        mutate(&mut f);
        let json = serde_json::to_string(&f).unwrap();
        match Model::from_json(&json) {
            Err(ModelError::Shape(msg)) => assert!(!msg.is_empty()),
            other => panic!("esperava ModelError::Shape, veio {other:?}"),
        }
    }

    #[test]
    fn invalid_dimensions_are_rejected() {
        expect_shape_err(|f| f.layers[0].weights.pop().map(|_| ()).unwrap());
        expect_shape_err(|f| f.layers[1].biases.push(0.0));
        expect_shape_err(|f| f.layers[0].input = 100);
        expect_shape_err(|f| {
            f.layers[1].output = 4;
            f.layers[1].weights = vec![0.0; 16];
            f.layers[1].biases = vec![0.0; 4];
        });
        expect_shape_err(|f| f.layers.clear());
        expect_shape_err(|f| f.classes.reverse());
        expect_shape_err(|f| f.preprocessing.grid = 32);
        expect_shape_err(|f| f.layer_sizes = vec![784, 5, 3]);
        expect_shape_err(|f| {
            f.layers[0].output = 0;
            f.layers[0].weights.clear();
            f.layers[0].biases.clear();
        });
    }

    #[test]
    fn non_finite_and_parse_errors() {
        // NaN não existe em JSON; use um valor que vira inf ao ler f32.
        let json = tiny().to_json().replacen("\"biases\":[", "\"biases\":[1e300,", 1);
        assert!(matches!(
            Model::from_json(&json),
            Err(ModelError::Shape(_)) | Err(ModelError::Parse(_))
        ));
        let mut f = tiny().to_file();
        f.layers[0].biases[0] = f32::INFINITY;
        assert!(matches!(Model::from_file(f), Err(ModelError::Shape(_))));

        assert!(matches!(Model::from_json("{"), Err(ModelError::Parse(_))));
        let mut f = tiny().to_file();
        f.format_version = 99;
        assert!(matches!(Model::from_file(f), Err(ModelError::Parse(_))));
        assert!(matches!(Model::load("/nao/existe.json"), Err(ModelError::Io(_))));
        for e in [
            ModelError::Io(std::io::Error::other("x")),
            ModelError::Parse("p".into()),
            ModelError::Shape("s".into()),
        ] {
            assert!(!e.to_string().is_empty());
        }
    }

    /// Checagem numérica do gradiente do modelo inteiro (Dense+ReLU+Dense+softmax-CE).
    #[test]
    fn full_model_gradient_check() {
        let mut m = Model::new(&[5], 3);
        let mut rng = Rng::new(9);
        let x = Matrix::from_vec(
            2,
            INPUT_SIZE,
            (0..2 * INPUT_SIZE)
                .map(|_| if rng.chance(0.05) { rng.next_f32() } else { 0.0 })
                .collect(),
        );
        let t = [0usize, 2];
        m.zero_grad();
        let logits = m.forward_train(&x);
        let (_, g) = softmax_cross_entropy(&logits, &t);
        m.backward(&g);
        // Confere alguns pesos da última camada e biases da primeira.
        let analytic_last = m.layers()[1].grad_weights.clone();
        let analytic_b0 = m.layers()[0].grad_biases.clone();
        let h = 1e-2f32;
        for k in [0usize, 3, 7, 14] {
            let mut p = m.clone();
            p.layers_mut()[1].weights[k] += h;
            let lp = softmax_cross_entropy(&p.logits(&x), &t).0;
            p.layers_mut()[1].weights[k] -= 2.0 * h;
            let lm = softmax_cross_entropy(&p.logits(&x), &t).0;
            let num = (lp - lm) / (2.0 * h);
            assert!((num - analytic_last[k]).abs() < 2e-3, "{num} vs {}", analytic_last[k]);
        }
        for (k, &analytic) in analytic_b0.iter().enumerate() {
            let mut p = m.clone();
            p.layers_mut()[0].biases[k] += h;
            let lp = softmax_cross_entropy(&p.logits(&x), &t).0;
            p.layers_mut()[0].biases[k] -= 2.0 * h;
            let lm = softmax_cross_entropy(&p.logits(&x), &t).0;
            let num = (lp - lm) / (2.0 * h);
            assert!((num - analytic).abs() < 2e-3, "{num} vs {analytic}");
        }
    }

    /// Gradcheck do modelo inteiro **com dropout** e máscara fixa: o gradiente analítico
    /// (backward pela máscara) confere com diferenças finitas da rede mascarada.
    #[test]
    fn dropout_gradient_check_with_fixed_mask() {
        let mut m = Model::new(&[6], 4);
        let mut rng = Rng::new(2);
        let x = Matrix::from_vec(
            2,
            INPUT_SIZE,
            (0..2 * INPUT_SIZE)
                .map(|_| if rng.chance(0.05) { rng.next_f32() } else { 0.0 })
                .collect(),
        );
        let t = [1usize, 2];
        m.zero_grad();
        let logits = m.forward_train_dropout(&x, 0.5, &mut Rng::new(3));
        let mask = m.dropouts[0].mask().to_vec();
        assert_eq!(mask.len(), 12);
        assert!(mask.contains(&0.0) && mask.contains(&2.0));
        let (_, g) = softmax_cross_entropy(&logits, &t);
        m.backward(&g);
        // Perda da rede com a mesma máscara fixa (forward manual).
        let masked_loss = |p: &Model| -> f32 {
            let h = Relu::forward(&p.layers()[0].forward(&x));
            let h = p.dropouts[0].forward_with_mask(&h);
            softmax_cross_entropy(&p.layers()[1].forward(&h), &t).0
        };
        assert!((masked_loss(&m) - softmax_cross_entropy(&logits, &t).0).abs() < 1e-6);
        let h = 1e-2f32;
        let analytic = m.layers()[1].grad_weights.clone();
        for (k, &a) in analytic.iter().enumerate() {
            let mut p = m.clone();
            p.layers_mut()[1].weights[k] += h;
            let lp = masked_loss(&p);
            p.layers_mut()[1].weights[k] -= 2.0 * h;
            let num = (lp - masked_loss(&p)) / (2.0 * h);
            assert!((num - a).abs() < 2e-3, "{num} vs {a}");
            // Unidade oculta descartada ⇒ nenhum gradiente nos pesos que saem dela.
            if mask[k / 3] == 0.0 && mask[6 + k / 3] == 0.0 {
                assert_eq!(a, 0.0);
            }
        }
        for (k, &a) in m.layers()[0].grad_biases.clone().iter().enumerate() {
            let mut p = m.clone();
            p.layers_mut()[0].biases[k] += h;
            let lp = masked_loss(&p);
            p.layers_mut()[0].biases[k] -= 2.0 * h;
            let num = (lp - masked_loss(&p)) / (2.0 * h);
            assert!((num - a).abs() < 2e-3, "{num} vs {a}");
        }
        // Inferência ignora o dropout: logits() == forward sem máscara.
        assert_eq!(m.logits(&x).data, Model::new(&[6], 4).logits(&x).data);
    }

    #[test]
    fn xavier_model_differs_from_he_but_same_shape() {
        let a = Model::new(&[8], 1);
        let b = Model::new_with_init(&[8], 1, Init::Xavier);
        assert_eq!(a.layer_sizes(), b.layer_sizes());
        assert_ne!(a.layers()[0].weights, b.layers()[0].weights);
        assert_eq!(Model::new_with_init(&[8], 1, Init::He).to_json(), a.to_json());
    }
}
