# Medical Misinformation Detection

A PyTorch and Streamlit application that classifies medical statements as **credible**, **misleading**, or **false**. The system supports CNN and bidirectional RNN models plus a BioBERT transformer and can generate a Groq-powered explanation.

## Features

- Text classification with separate CNN and RNN models
- **BioBERT** transformer fine-tuning and inference
- Averaged ensemble confidence scores across available CNN, RNN, and BioBERT models
- Streamlit classifier interface
- Training-report page with metrics and visualizations
- Medical-content filtering and dataset-labeling utilities
- Optional AI-generated explanations for classification results
- Kaggle and public-data collection support

## Screenshots and Results

### CNN Training Curves

![CNN training history](models/cnn_training_history.png)

### RNN Training Curves

![RNN training history](models/rnn_training_history.png)

### CNN Confusion Matrix

![CNN confusion matrix](models/cnn_confusion_matrix.png)

### RNN Confusion Matrix

![RNN confusion matrix](models/rnn_confusion_matrix.png)

## Model Performance

The included model artifacts report the following test metrics:

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | AUC (Macro) |
|---|---:|---:|---:|---:|---:|
| CNN | 87.12% | 88.80% | 82.82% | 85.41% | 94.86% |
| RNN | 61.51% | 20.50% | 33.33% | 25.39% | 61.22% |

The app uses both models and averages their class probabilities for the final prediction.

## BioBERT Transformer

BioBERT support is implemented with `dmis-lab/biobert-v1.1`. The training pipeline:

- Loads the processed three-class medical dataset
- Performs a 70/15/15 train/validation/test split
- Fine-tunes BioBERT with Hugging Face Transformers
- Saves the tokenizer and trained model to `models/biobert_final/`
- Writes metrics to `models/biobert_metrics.json`
- Generates training-history and confusion-matrix images

BioBERT has not been trained in the repository, so no BioBERT accuracy or screenshot is reported yet.

## Project Structure

```text
medical-misinformation-detection/
├── streamlit_app.py              # Streamlit interface
├── train_kaggle_rnn_cnn.py       # Model architectures and training pipeline
├── train_biobert.py              # BioBERT fine-tuning pipeline
├── process_and_label_data.py     # Dataset collection, filtering, and labeling
├── data_downloader.py            # External dataset downloader
├── api_keys.py                   # Local API key configuration
├── data/
│   └── processed/
│       └── medical_dataset.csv   # Processed labeled dataset
├── models/
│   ├── cnn_final.pt
│   ├── rnn_final.pt
│   ├── vocabulary.json
│   ├── metrics_summary.json
│   └── *.png                     # Training and evaluation charts
└── utils/
    ├── gemini_integration.py     # Groq API integration
    └── medical_content_filter.py # Medical-text filtering
```

## Requirements

- Python 3.10 or later
- PyTorch
- Streamlit
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Requests
- Beautiful Soup
- Hugging Face Transformers
- Accelerate

Install the main packages with:

```powershell
pip install -r requirements.txt
```

## Configuration

To enable optional AI explanations, set a Groq API key in `api_keys.py`:

```python
GROQ_API_KEY = "your_groq_api_key"
```

Do not commit real API keys to source control. Keep keys in a local environment or an ignored configuration file.

## Run the Application

From the project directory:

```powershell
python -m streamlit run streamlit_app.py
```

The app will open in your browser. It requires:

- `cnn_final.pt`
- `rnn_final.pt`
- `vocabulary.json`
- `metrics_summary.json`

## Train the Models

The training script uses `data/processed/medical_dataset.csv` by default. Run:

```powershell
python train_kaggle_rnn_cnn.py
```

The script trains both models, applies early stopping, and saves artifacts in `models/`:

- `cnn_final.pt`
- `rnn_final.pt`
- `vocabulary.json`
- `metrics_summary.json`
- CNN and RNN training-history plots
- CNN and RNN confusion matrices

For a full data refresh:

```powershell
python data_downloader.py
python process_and_label_data.py
python train_kaggle_rnn_cnn.py
```

## Train BioBERT

BioBERT training is available as a separate command and requires the dependencies in `requirements.txt`:

```powershell
python train_biobert.py
```

Useful options:

```powershell
python train_biobert.py --epochs 3 --batch-size 16 --max-length 256 --learning-rate 2e-5
python train_biobert.py --max-samples 10000
python train_biobert.py --model-name dmis-lab/biobert-v1.1 --output-dir models/biobert_final
```

## Labels

| Label | Meaning |
|---|---|
| `credible` | Supported or medically credible information |
| `misleading` | Partly accurate, oversimplified, or contextually incomplete |
| `false` | Incorrect or medically unsupported information |

## Safety Notice

This project is a research and educational classifier, not a medical diagnosis tool. Predictions can be wrong and should not replace advice from a qualified healthcare professional.
