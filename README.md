# Explainable Chest X-Ray Classification Using Deep Learning

An explainable deep learning project for classifying chest X-ray images into Normal, Bacterial Pneumonia, and Viral Pneumonia categories using Convolutional Neural Networks (CNNs), ResNet18, and Grad-CAM.

## Project Overview

Pneumonia classification from chest X-ray images is a challenging image classification task, particularly because bacterial and viral pneumonia can exhibit similar visual patterns.

This project explores multiple deep learning architectures and compares their classification performance. Grad-CAM (Gradient-weighted Class Activation Mapping) is also used to visualise image regions that influence model predictions.

## Objectives

- Develop deep learning models for three-class chest X-ray classification.
- Compare baseline CNN, improved CNN, and ResNet18-based architectures.
- Investigate class weighting to address class imbalance.
- Evaluate models using accuracy, precision, recall, F1-score, and confusion matrices.
- Apply Grad-CAM to interpret model predictions.

## Models Implemented

Four models were developed and evaluated:

1. **Baseline CNN** - Initial convolutional neural network used as a performance benchmark.
2. **Improved CNN** - Enhanced CNN architecture trained for improved classification performance.
3. **ResNet18** - Residual neural network used for transfer-learning-based classification.
4. **Viral-Weighted ResNet18** - ResNet18 with increased weight for the Viral class to improve its detection recall.

## Dataset

The project uses a labelled chest X-ray image dataset containing three classes:

- Normal
- Bacterial Pneumonia
- Viral Pneumonia

The dataset contains 4,672 labelled images:

| Class | Number of Images |
|---|---:|
| Normal | 1,227 |
| Bacterial | 2,238 |
| Viral | 1,207 |
| **Total** | **4,672** |

A stratified 80:20 training-validation split was used, resulting in 3,737 training images and 935 validation images.

**Note:** The dataset itself is not included in this repository. Refer to the original dataset source and its licence before downloading or using it.

## Model Performance

| Model | Validation Accuracy |
|---|---:|
| Baseline CNN | 80.75% |
| Improved CNN | 80.21% |
| ResNet18 | 81.93% |
| Viral-Weighted ResNet18 | **82.35%** |

The Viral-Weighted ResNet18 achieved the highest validation accuracy.

### Viral Class Recall Improvement

Increasing the Viral class weight by a factor of 1.5 improved Viral Pneumonia recall:

| Model | Viral Recall |
|---|---:|
| ResNet18 | 59.34% |
| Viral-Weighted ResNet18 | **68.05%** |

This represents an improvement of approximately 8.71 percentage points.

### Performance Visualisations

![Model Performance Comparison](results/graphs/01_model_performance_comparison.png)

![Class-wise Recall Comparison](results/graphs/02_classwise_recall_comparison.png)

![Class-wise F1 Comparison](results/graphs/03_classwise_f1_comparison.png)

## Explainable AI: Grad-CAM

Grad-CAM was used to generate visual explanations of model predictions by highlighting image regions that contribute to the model's output.

The repository includes matched visualisation examples from the original ResNet18 and Viral-Weighted ResNet18 models.

### Original ResNet18

![Original ResNet18 Grad-CAM](visualizations/gradcam/original_resnet18/img_545247465513232343_gradcam.png)

### Viral-Weighted ResNet18

![Viral-Weighted ResNet18 Grad-CAM](visualizations/gradcam/viral_weighted_resnet18/img_545247465513232343_gradcam.png)

These heatmaps provide qualitative insight into model attention. They should not be interpreted as clinically verified disease localisation.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pillow
- Grad-CAM

## Repository Structure

```text
explainable-chest-xray-classification/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── da2_baseline.py
│   ├── train_improved.py
│   ├── train_resnet18.py
│   ├── train_viral_weighted.py
│   ├── evaluate_best_model.py
│   ├── generate_gradcam.py
│   └── verify_checkpoint.py
├── results/
│   ├── metrics/
│   └── graphs/
├── visualizations/
│   └── gradcam/
│       ├── original_resnet18/
│       └── viral_weighted_resnet18/
├── experiments/
└── docs/
```

## Setup and Installation

Clone the repository:

```bash
git clone https://github.com/Dharunprakash-05/explainable-chest-xray-classification.git
cd explainable-chest-xray-classification
```

Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Download and organise the dataset separately according to the paths expected by the relevant training scripts.

**Note:** The repository contains source code and selected experimental results. Dataset files and trained model checkpoints are not included.

## Limitations

- Evaluation was performed using a validation split rather than an independent external test dataset.
- No patient-level split or external clinical validation was performed.
- Bacterial and viral pneumonia can have visually similar appearances.
- Grad-CAM visualisations are qualitative and do not establish clinical interpretability or diagnostic reliability.

This project is an academic machine learning experiment and is not intended for medical diagnosis.

## Future Improvements

- Evaluate on independent and externally sourced datasets.
- Investigate patient-level data splitting.
- Explore additional architectures and hyperparameter optimisation.
- Improve performance on visually similar pneumonia categories.
- Investigate further explainability methods.

## Contributors

- **Dharun Prakash** - 24BLC1077
- **Jashwant M** - 24BLC1030
- **Rayhaan Ahamed Syed** - 24BLC1075

## Acknowledgements

Developed as part of the BECE309L Artificial Intelligence and Machine Learning coursework at Vellore Institute of Technology.

