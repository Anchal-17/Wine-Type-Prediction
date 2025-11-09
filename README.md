# 🍷  Wine-Type-Prediction using Neural Network
  📘 Project Overview

This project aims to classify red wine and white wine based on their chemical properties using a Deep Learning model built with Keras (TensorFlow backend). The model takes physicochemical attributes (like alcohol, acidity, density, etc.) from the Wine Quality Dataset and predicts whether the wine is Red or White.

📂 Dataset

The project uses two CSV files:

redwinequality.csv

whitewinequality.csv

Both datasets are combined into one DataFrame with an additional column:

type = 1 → Red Wine

type = 0 → White Wine

📊 Source: UCI Machine Learning Repository – Wine Quality Dataset

⚙️ Features Used Feature Description fixed acidity Tartaric acid content volatile acidity Acetic acid content citric acid Citric acid content residual sugar Amount of sugar after fermentation chlorides Salt content free sulfur dioxide SO₂ not bound to other molecules total sulfur dioxide Total amount of SO₂ density Density of the wine pH Acidity/alkalinity level sulphates Wine preservative content alcohol Alcohol percentage quality Quality score (0–10) 🧠 Model Architecture

A simple feed-forward Neural Network built using Keras.Sequential:

Layer Type Activation Neurons 1 Dense (Input Layer) ReLU 12 2 Dense (Hidden Layer) ReLU 9 3 Dense (Output Layer) Sigmoid 1

Loss Function: Binary Crossentropy Optimizer: Adam Metric: Accuracy

🧩 Evaluation Metrics

After training, the model is evaluated using:

Accuracy

Precision

Recall

F1-Score

Confusion Matrix (visualized using Seaborn heatmap)
