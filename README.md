# HieraPatch

HieraPatch is a two-stage framework for industrial anomaly detection and hierarchical defect classification on the MVTec AD dataset.

## 1. Overview

HieraPatch consists of two stages:

- **Stage 1: Anomaly Detection and Feature Extraction.** A SimpleNet-based anomaly detection model identifies anomalous regions and extracts anomalous patch features.
- **Stage 2: Hierarchical Defect Classification.** A hierarchical classification network utilizes anomalous patch features to recognize defect types, incorporating feature augmentation, class balancing, and hard sample mining to improve classification performance.

## 2. Requirements

The implementation is based on Python and PyTorch. The main dependencies include:

- Python 3.8
- PyTorch
- torchvision
- NumPy
- SciPy
- scikit-learn
- Pillow
- Matplotlib
- Seaborn
- tqdm
- TensorBoard

A CUDA-enabled GPU is recommended for model training.

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## 3. Dataset

Experiments are conducted on the **MVTec AD** dataset, which contains 15 industrial object and texture categories.

**Official dataset download:**

https://www.mvtec.com/research-teaching/datasets/mvtec-ad

Download and extract the dataset into the following directory:

```text
HieraPatch/
└── data/
    └── MVTecAD/
        ├── bottle/
        ├── cable/
        ├── capsule/
        ├── ...
        ├── tile/
        ├── wood/
        └── zipper/
```

Each category contains `train`, `test`, and `ground_truth` directories.

## 4. Usage

### Configuration

The default dataset path and GPU device are configured in `run_experiment.py`:

```python
data_dir = "./data/MVTecAD"
device = get_safe_device('cuda:0')
```

Modify these settings if your dataset location or GPU configuration is different.

### Run Experiments

Run the training and evaluation pipeline:

```bash
python run_experiment.py
```

The framework supports training and evaluation for individual MVTec AD categories as well as experiments across all 15 categories.

The pipeline includes:

1. Stage 1 anomaly detection training.
2. Anomalous patch feature extraction.
3. Stage 2 hierarchical defect classification training.
4. Performance evaluation and result reporting.

## 5. Evaluation Metrics

The framework is evaluated using the following metrics:

**Stage 1 — Anomaly Detection**
- Image-level AUROC (I-AUROC)
- Pixel-level AUROC (P-AUROC)
- Area Under the Per-Region Overlap Curve (AUPRO)

**Stage 2 — Defect Classification**
- Accuracy
- Macro-F1
- Precision
- Recall

Results from multi-category experiments are saved to:

```text
./models/experiment_results.json
```

## 6. Project Structure

```text
HieraPatch/
├── run_experiment.py          # Main training and evaluation
├── two_stage.py               # Two-stage model and hierarchical classification
├── simplenet.py               
├── common.py                  
├── metrics.py                 
├── utils.py                   
├── mvtec_hierarchy_builder.py 
├── datasets/
│   ├── __init__.py
│   └── mvtecall.py            
├── .gitignore
└── README.md
```

## 7. Acknowledgments

The anomaly detection stage builds upon SimpleNet. We acknowledge the original authors for their contributions to industrial anomaly detection.
