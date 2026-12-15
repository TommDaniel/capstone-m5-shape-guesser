# Capstone M5 — Hand Drawing Shape Guesser

## Contexto
Criar uma app web com dois canvas: à esquerda a imagem da câmera (webcam) e à direita uma lousa branca. Via câmera, a pessoa desenha com os dedos (pinça) riscando na lousa. Em tempo real, um modelo treinado do zero tenta adivinhar o desenho antes de terminar — apenas formas básicas: quadrado, triângulo e círculo — e mostra o palpite continuamente.

## Objetivo
Entregar um sistema utilizável que una tracking de mão, UI interativa e classificador from-scratch com inferência em tempo real.

## O que você deve fazer
- App web com dois canvas (webcam | lousa).
- Desenho por pinça (polegar + indicador) na lousa.
- Treinar do zero um classificador de círculo / quadrado / triângulo.
- Inferir em tempo real sobre o desenho parcial.
- Exibir o palpite (e, idealmente, as probabilidades) na UI.
- Documentar dataset, treino, arquitetura e limitações.

## Entrega
- App funcional + README
- Modelo + evidência de treino
- Dataset (ou gerador) com train / validation / test
- Documentação do fluxo webcam → lousa → preprocess → predict

## Critérios de aceitação
- Dois canvas + desenho por mão + palpite em tempo real
- Modelo from-scratch (sem framework de ML no núcleo)
- Três classes; chute com desenho incompleto (ou limitações honestas)
- Treino reproduzível com métricas

## Stack escolhida
- **Núcleo de ML:** Rust puro (crate `shape-ml`), sem frameworks de ML.
- **Backend:** Laravel for Rust (`laravel-rust` 0.3, Axum + Tokio).
- **Frontend:** React + TypeScript + Tailwind via Inertia (Vite Plus).
- **Qualidade:** cobertura ≥ 90%, E2E com Playwright.
