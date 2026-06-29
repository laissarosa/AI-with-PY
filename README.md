# Sistema de Análise de Crédito

Projeto desenvolvido para o curso **Introdução à Inteligência Artificial com Python**, ministrado durante a **SEMEAR 2026 – UFV Campus Rio Paranaíba**.

O objetivo deste projeto é demonstrar, de forma simples e prática, como uma rede neural pode ser implementada **do zero utilizando apenas NumPy**, sem o uso de bibliotecas de aprendizado de máquina como TensorFlow, PyTorch ou Scikit-learn.

## Objetivo

O modelo aprende a prever a probabilidade de aprovação de crédito a partir de três características do cliente:

- Renda mensal (em milhares de reais)
- Número de dívidas ativas
- Score de crédito (0 a 10)

Após o treinamento, o usuário pode inserir novos dados e obter uma estimativa da probabilidade de aprovação do crédito.

## Tecnologias utilizadas

- Python 3
- NumPy

## Estrutura da rede neural

Arquitetura da rede:

- Camada de entrada: 3 atributos
- Camada oculta: 4 neurônios
- Camada de saída: 1 neurônio
- Função de ativação: Sigmoid
- Função de perda: Erro Quadrático Médio (MSE)
- Treinamento: Backpropagation implementado manualmente

## O que o projeto demonstra

- Preparação e normalização dos dados
- Implementação da função Sigmoid
- Forward Pass
- Backpropagation
- Atualização dos pesos por Gradiente Descendente
- Avaliação da acurácia
- Predição para novos exemplos

## Como executar

Clone o repositório:

```bash
git clone https://github.com/laissarosa/AI-with-PY.git
```

Acesse a pasta:

```bash
cd AI-with-PY
```

Instale a dependência:

```bash
pip install numpy
```

Execute o projeto:

```bash
python sistema_credito.py
```

## Exemplo de execução

```
Renda mensal (em mil R$): 8
Número de dívidas ativas: 1
Score de crédito (0 a 10): 8

Probabilidade de aprovação: 97.6%
Crédito APROVADO!
```

## Observação

Este projeto possui finalidade exclusivamente educacional. Os dados utilizados foram construídos para fins de demonstração e não representam um modelo real de análise de crédito.

# Credit Analysis System

This project was developed for the **Introduction to Artificial Intelligence with Python** course taught during **SEMEAR 2026 at UFV Rio Paranaíba Campus**.

Its purpose is to demonstrate how a simple neural network can be implemented **from scratch using only NumPy**, without relying on machine learning frameworks such as TensorFlow, PyTorch, or Scikit-learn.

## Goal

The model predicts the probability of credit approval based on three customer features:

- Monthly income (thousands of Brazilian Reais)
- Number of active debts
- Credit score (0–10)

After training, the program allows users to enter new data and receive an estimated probability of credit approval.

## Technologies

- Python 3
- NumPy

## Neural Network Architecture

The network consists of:

- Input layer: 3 features
- Hidden layer: 4 neurons
- Output layer: 1 neuron
- Activation function: Sigmoid
- Loss function: Mean Squared Error (MSE)
- Training algorithm: Manual Backpropagation

## What this project demonstrates

- Data preprocessing and normalization
- Sigmoid activation function
- Forward propagation
- Backpropagation
- Gradient Descent weight updates
- Model evaluation
- Prediction on unseen data

## Running the project

Clone the repository:

```bash
git clone https://github.com/laissarosa/AI-with-PY.git
```

Enter the project folder:

```bash
cd AI-with-PY
```

Install the dependency:

```bash
pip install numpy
```

Run the project:

```bash
python credit_analysis.py
```

## Example

```
Monthly income (thousand BRL): 8
Number of active debts: 1
Credit score (0–10): 8

Approval probability: 97.6%
Credit APPROVED!
```

## Disclaimer

This project is intended for educational purposes only. The dataset was manually created for teaching demonstrations and should not be interpreted as a real-world credit scoring model.
