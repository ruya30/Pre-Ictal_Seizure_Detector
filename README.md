## EEG-Based Epileptic State Detection

This project implements an interpretable machine learning pipeline for automatic detection and classification of epileptic brain states from EEG signals.

### What it does
Classifies EEG segments into three epileptic states:
- Preictal (before seizure)
- Ictal (during seizure)  
- Interictal (between seizures)

### Datasets
- NDSC (New Delhi Sleep Center) - 150 labeled .mat files, 200 Hz, 3 classes
- Bonn University EEG Dataset - 300 .txt files, 173.6 Hz, Sets N/F/S

### Pipeline
- Preprocessing: EEMD + TFPF filtering, sliding window segmentation (256 samples, 50% overlap)
- Feature extraction: Spike/sharp wave energy (PLF), Permutation Entropy, 
  Higuchi Fractal Dimension, Dynamic Feature Increment (5 features total)
- Classification: KNN, SVM, RF, DT, XGB with 10-fold cross-validation
- Explainability: SHAP feature importance analysis
- Validation: Cross-dataset generalization (BONN↔NDSC)

### Key Results
- 98.4% accuracy on interictal vs ictal classification (XGB)
- 94.0% accuracy on preictal vs ictal classification (XGB)
- Cross-dataset accuracy: ~71-73%

### Tech Stack
Python · scikit-learn · XGBoost · PyEMD · SciPy · SHAP · Google Colab
