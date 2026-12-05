# Explainable Chest X-Ray Classification Using Deep Learning

An explainable deep learning project exploring the classification of chest X-ray images into Normal, Bacterial Pneumonia, and Viral Pneumonia categories using Convolutional Neural Networks (CNNs), ResNet18, and Grad-CAM.

## Project Overview

Pneumonia classification from chest X-ray images is a challenging image classification task, particularly because bacterial and viral pneumonia can exhibit similar visual patterns.

This project investigates multiple deep learning architectures, compares their classification performance, and applies Grad-CAM to visualise image regions influencing model predictions.

## Models Implemented

Four models were developed and evaluated:

1. **Baseline CNN** – Initial convolutional neural network used as a performance benchmark.
2. **Improved CNN** – Enhanced CNN architecture designed to improve classification performance.
3. **ResNet18** – Residual neural network used for image classification.
4. **Viral-Weighted ResNet18** – ResNet18 with increased weight for the Viral class to improve its detection recall.

## Dataset

The dataset contains 4,672 labelled chest X-ray images across three classes.

| Class | Number of Images |
|---|---:|
| Normal | 1,227 |
| Bacterial Pneumonia | 2,238 |
| Viral Pneumonia | 1,207 |
| **Total** | **4,672** |

A stratified 80:20 training-validation split was used:

- Training images: 3,737
- Validation images: 935

The dataset is not included in this repository.

## Model Performance

| Model | Validation Accuracy |
|---|---:|
| Baseline CNN | 80.75% |
| Improved CNN | 80.21% |
| ResNet18 | 81.93% |
| Viral-Weighted ResNet18 | **82.35%** |

The Viral-Weighted ResNet18 achieved the highest validation accuracy.

### Improvement in Viral Pneumonia Recall

Class weighting was applied to address the lower recall for Viral Pneumonia.

| Model | Viral Recall |
|---|---:|
| ResNet18 | 59.34% |
| Viral-Weighted ResNet18 | **68.05%** |

This represents an improvement of 8.71 percentage points.

### Performance Visualisations

**Class-wise Recall Comparison**

![Class-wise Recall Comparison](results/graphs/02_classwise_recall_comparison.png)

**Class-wise F1 Comparison**

![Class-wise F1 Comparison](results/graphs/03_classwise_f1_comparison.png)

## Explainable AI: Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) was used to generate visual explanations of model predictions by highlighting image regions that contribute to the model's output.

The following examples compare the original ResNet18 and Viral-Weighted ResNet18 using the same chest X-ray image.

### Original ResNet18

![Original ResNet18 Grad-CAM](visualizations/gradcam/original_resnet18/img_2036291659445026042_gradcam.png)

### Viral-Weighted ResNet18

![Viral-Weighted ResNet18 Grad-CAM](visualizations/gradcam/viral_weighted_resnet18/img_2036291659445026042_gradcam.png)

These visualisations provide qualitative insight into model attention. They should not be interpreted as clinically verified disease localisation.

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

The required Python libraries are listed in `requirements.txt`.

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

- **Dharun Prakash**
- **Jashwant M**
- **Rayhaan Ahamed Syed**

## Acknowledgements

Developed as part of the BECE309L Artificial Intelligence and Machine Learning coursework at Vellore Institute of Technology.
