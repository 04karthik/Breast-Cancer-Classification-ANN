# Breast Cancer Classification Using Artificial Neural Networks (ANN)

## Overview
This supervised binary classification project uses an Artificial Neural Network to classify cell-nucleus measurements as malignant (0) or benign (1). It demonstrates dataset exploration, data preprocessing, ANN development, training, evaluation and visualization.

## Dataset and methodology
- Dataset: Scikit-learn Breast Cancer Wisconsin Diagnostic (569 samples, 30 features).
- Labels: 212 malignant and 357 benign samples.
- Split: stratified 80% training pool (455), 20% held-out testing (114), random_state=42.
- StandardScaler was fitted to the training pool and reused for the test set.
- ANN: 30 input features → Dense(16, ReLU) → Dense(8, ReLU) → Dense(1, Sigmoid); 641 trainable parameters.
- Optimizer: Adam; loss: binary crossentropy; metric: accuracy.
- Training: 30 epochs, batch size 16, validation split 0.2 (364 training and 91 validation samples).
- Classification threshold: 0.5.

## Actual results
Results are from the supplied, executed Colab notebook; the model was not retrained for this submission.

| Metric | Result |
|---|---:|
| Final training accuracy | 98.90% |
| Final validation accuracy | 98.90% |
| Test accuracy | 94.74% |
| Test loss | 0.101717 |
| Correct test predictions | 108 / 114 |
| Precision (Benign) | 0.9853 |
| Recall (Benign) | 0.9306 |
| F1-score (Benign) | 0.9571 |
| Recall (Malignant) | 0.9762 |

### Confusion matrix

| Actual / predicted | Malignant | Benign |
|---|---:|---:|
| Malignant | 41 | 1 |
| Benign | 5 | 67 |

### Training performance
![Training and validation accuracy across 30 epochs](06_Training_Performance.png)

## Submission files
| File | Purpose |
|---|---|
| [01_Breast_Cancer_ANN.ipynb](01_Breast_Cancer_ANN.ipynb) | Original executed notebook with full source and saved outputs |
| [02_Dataset_Exploration.txt](02_Dataset_Exploration.txt) | Dataset preview, shape, feature names, classes and statistics |
| [03_Model_Architecture.txt](03_Model_Architecture.txt) | Detailed ANN architecture and model summary |
| [04_Training_Testing_Accuracy.txt](04_Training_Testing_Accuracy.txt) | Training log and evaluation results |
| [05_Classification_Report.txt](05_Classification_Report.txt) | Confusion matrix, classification report and metrics |
| [06_Training_Performance.png](06_Training_Performance.png) | Original training and validation accuracy graph |
| README.md | Brief project explanation and results |

## How to run
Open the notebook in Google Colab and run all cells in order. Libraries: TensorFlow, NumPy, Pandas, Matplotlib, Scikit-learn and Seaborn (used for the confusion matrix heatmap). Install Seaborn separately if it is missing. Rerunning may yield slightly different metrics because a neural-network random seed was not fixed.

## Conclusion
The ANN correctly classified 108 of the 114 unseen test samples, achieving 94.74% test accuracy. It correctly identified 41 of 42 malignant test samples. The model demonstrates the educational classification workflow, but the missed malignant case illustrates why accuracy alone is insufficient. The internal validation subset was included in the scaler fit; for stricter validation, split it before fitting the scaler. The model has not been clinically validated and is not intended for medical diagnosis.
