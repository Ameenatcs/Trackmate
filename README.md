# Trackmate EUR Pallet Image Classification

A computer-vision prototype for classifying pallet images as EUR or non-EUR using pretrained convolutional neural networks.

This academic–industry project was developed in collaboration with Trackmate as part of the M.Sc. Artificial Intelligence programme at Jönköping University, Sweden.

## Problem

EUR pallets follow standardised design and dimensional requirements. Distinguishing EUR pallets from non-EUR pallets through images can support pallet handling, inspection, sorting, and logistics workflows.

This project investigates whether pretrained image-classification architectures can distinguish the two pallet categories from a relatively small image dataset.

## Classes

The model predicts one of two classes:

- `eur`
- `not_eur`

## Dataset

The main experiment uses 200 pallet images divided into training and validation subsets:

- 160 training images
- 40 validation images

The notebook also explores cropped, resized, and augmented dataset variants. The image dataset is not included in the public repository.

## Data Preparation

The notebook includes:

- Image resizing to 224 × 224 pixels
- Training and validation splitting
- Image rescaling
- Data augmentation
- Prefetching with `tf.data.AUTOTUNE`
- Class-weight calculation for imbalanced classes

## Models

Three pretrained ImageNet architectures are investigated:

- ResNet50
- EfficientNetB0
- MobileNetV2

The experiments use transfer learning by loading pretrained ImageNet weights and replacing the original classification head with a binary classification layer.

The MobileNetV2 experiment also includes a fine-tuning stage in which pretrained layers are unfrozen and trained using a lower learning rate.

## Recorded Evaluation

The notebook contains multiple experiments with different preprocessing and training configurations.

The main validation evaluations recorded approximately:

| Model | Validation accuracy | Validation samples |
|---|---:|---:|
| ResNet50 | 75.0% | 40 |
| EfficientNetB0 | 66.7% | 39 |
| MobileNetV2 | 69.2% | 39 |

These results should be interpreted cautiously because the validation sets are small and the model experiments do not all use identical preprocessing and training configurations.

Some earlier ResNet experiments produced higher validation accuracy on specific dataset variants, but those subsets were also small and are not treated as independent test results.

## Notebook Workflow

The notebook covers:

1. Loading and preprocessing image datasets
2. Creating training and validation splits
3. Applying image augmentation and prefetching
4. Training a ResNet50 model
5. Evaluating predictions with a classification report and confusion matrix
6. Training and evaluating EfficientNetB0
7. Training and fine-tuning MobileNetV2
8. Generating a prediction for an uploaded pallet image

## Project Structure

```text
Trackmate-EUR-Pallet-Classification/
├── eur_pallet_classification_models.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## Technology Stack

- Python
- TensorFlow
- Keras
- ResNet50
- EfficientNetB0
- MobileNetV2
- scikit-learn
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook

## Run Locally

Clone the repository:

```bash
git clone https://github.com/Ameenatcs/Trackmate-EUR-Pallet-Classification.git
cd Trackmate-EUR-Pallet-Classification
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Place the pallet images in a local dataset directory with this structure:

```text
dataset/
├── eur/
└── not_eur/
```

Update the notebook’s `dataset_path` variable:

```python
dataset_path = "dataset"
```

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open `eur_pallet_classification_models.ipynb` and run the required experiment cells.

## Current Limitations

- The dataset is small and is not included publicly.
- The validation set contains only approximately 40 images.
- There is no separate independent test set.
- The three model experiments are not fully standardised for direct comparison.
- Some notebook paths refer to Google Drive and must be changed before local execution.
- Results may vary because random seeds are not consistently fixed.
- The models have not been validated in a production pallet-handling environment.

## Future Improvements

- Collect a larger and more diverse pallet-image dataset
- Create separate training, validation, and independent test sets
- Standardise preprocessing and evaluation across all models
- Use fixed random seeds for reproducibility
- Add precision, recall, F1-score, and ROC-AUC comparisons
- Analyse model errors and difficult pallet conditions
- Add explainability visualisations such as Grad-CAM
- Export the best model through a prediction API
- Evaluate performance with real operational images
