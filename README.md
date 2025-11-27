# Fake News Detection with BiLSTM + LIME Explainability

A deep learning approach to detect fake news using Bidirectional LSTM with LIME (Local Interpretable Model-agnostic Explanations) for model interpretability.

## Features

- **BiLSTM Model**: Bidirectional LSTM for text classification
- **LIME Explainability**: Token-level explanations for predictions
- **Visualizations**: Word clouds, heatmaps, and importance plots
- **Model Persistence**: Train once, load and reuse

## Dataset

This project uses the [WELFake Dataset](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification) containing ~72,000 news articles labeled as real or fake.

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/ullas-n-arc/fake-news-detection-lstm.git
cd fake-news-detection-lstm
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Download `WELFake_Dataset.csv` from [Kaggle](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification) and place it in the `data/` folder.

### 4. Run the notebook

```bash
jupyter notebook LSTM_Explainability.ipynb
```

Run all cells. The model will train on first execution (~5 epochs) and save to `models/`. Subsequent runs will load the saved model automatically.

## Project Structure

```
├── data/
│   └── WELFake_Dataset.csv    # Dataset (download separately)
├── models/
│   └── lstm_text_clf/         # Saved model artifacts
├── LSTM_Explainability.ipynb  # Main notebook
├── requirements.txt
└── README.md
```

## Model Architecture

- Embedding Layer (128 dims)
- Bidirectional LSTM (128 units) → Dropout
- Bidirectional LSTM (64 units) → Dropout
- Dense (64 units, ReLU) → Dropout
- Output (Sigmoid)

## LIME Explainability

LIME explains individual predictions by showing which words contribute to the fake/real classification:

- 🔴 **Red tokens**: Push toward FAKE
- 🟢 **Green tokens**: Push toward REAL

## Results

The model achieves ~95%+ accuracy on the test set with ROC-AUC > 0.98.

## License

MIT License - feel free to use and modify.

## Acknowledgments

- [WELFake Dataset](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification)
- [LIME Library](https://github.com/marcotcr/lime)
