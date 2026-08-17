# Evaluating the Robustness of Few-Shot Learning in Medical Image Classification

**Author:** Shinny  
**Status:** Research prototype — not a medical device or diagnostic system

## 3. Project Overview

This project evaluates how pretrained CNN, Vision Transformer (ViT), biomedical contrastive and chest-X-ray-specific representations behave when only a small number of labelled images are available. Frozen embeddings are adapted using prototype classification and a class-weighted logistic probe under 1-shot, 5-shot and 10-shot conditions. The evaluation considers performance degradation, support-set instability, class imbalance, image perturbation and confidence calibration.

## 4. Research Aim

To evaluate the robustness and confidence reliability of few-shot chest X-ray classification models under controlled low-label conditions.

## 5. Research Objectives

- Build a reproducible binary few-shot classification protocol.
- Compare ImageNet DenseNet-121, ViT-B/16, BiomedCLIP and TorchXRayVision DenseNet-121 representations.
- Implement prototype-based classification as the primary few-shot method.
- Compare prototype classification with a balanced logistic probe at 1, 5 and 10 shots per class.
- Test repeated support sampling, support imbalance and controlled image perturbations.
- Evaluate calibration using reliability analysis, ECE, Brier score and confidence–correctness measures.
- Report research limitations without making clinical diagnostic claims.

## 6. Dataset Name

**Dataset:** [`keremberke/chest-xray-classification`](https://huggingface.co/datasets/keremberke/chest-xray-classification) (`full` configuration)

| Split | Images |
|---|---:|
| Train | 4,077 |
| Validation | 1,165 |
| Test | 582 |

The dataset contains two labels: `NORMAL` and `PNEUMONIA`. It is distributed under the CC BY 4.0 licence. The implemented experiment is binary and does not use NIH ChestX-ray14 disease classes.

```python
from datasets import load_dataset

ds = load_dataset("keremberke/chest-xray-classification", "full")
```

## 7. Technologies Used

- Python and Jupyter Notebook/Google Colab
- PyTorch and torchvision
- [TorchXRayVision 1.5.2](https://proceedings.mlr.press/v172/cohen22a.html)
- Hugging Face Datasets
- OpenCLIP and BiomedCLIP
- scikit-learn
- NumPy and pandas
- Matplotlib and Seaborn
- Git and GitHub

## 8. Data Preprocessing

- Detected the label column and class order programmatically.
- Audited possible duplicate or overlapping studies using filename-derived groups and SHA-256 image fingerprints.
- Used model-specific preprocessing for ImageNet, BiomedCLIP and TorchXRayVision encoders.
- Converted images to the required one- or three-channel input and resized them to the encoder's expected resolution.
- Extracted frozen embeddings in inference mode and applied L2 normalisation.
- Sampled balanced support sets without replacement for the primary experiments.
- Created a 3:1 majority-to-minority support condition for imbalance testing.
- Applied deterministic contrast reduction, brightness reduction, Gaussian blur and Gaussian noise to perturbed test images only.

## 9. Evaluation Metrics

Performance was measured using accuracy, balanced accuracy, precision, sensitivity, specificity, macro-F1, weighted-F1, AUROC, precision–recall AUC and Matthews correlation coefficient. Robustness was assessed using mean performance, standard deviation, 95% confidence intervals and performance loss across shot and stress conditions. Confidence reliability was assessed using reliability curves, expected calibration error (ECE), Brier score, mean confidence and the confidence–correctness gap. Validation-only [temperature scaling](https://proceedings.mlr.press/v70/guo17a.html) was compared with raw probabilities.

## 10. Experimental Results

The table reports balanced-clean, temperature-scaled means over 20 repeated support-set episodes. ECE and Brier score are shown for the 10-shot condition.

| Encoder | Method | 1-shot Macro-F1 | 5-shot Macro-F1 | 10-shot Macro-F1 | 10-shot ECE | 10-shot Brier |
|---|---|---:|---:|---:|---:|---:|
| BiomedCLIP | Prototype | 0.8173 | 0.8944 | 0.9007 | 0.2939 | 0.1639 |
| TorchXRayVision DenseNet-121 | Prototype | 0.7609 | 0.8676 | 0.8828 | 0.2920 | 0.1740 |
| ViT-B/16 ImageNet | Prototype | 0.7533 | 0.8562 | 0.8628 | 0.2243 | 0.1383 |
| DenseNet-121 ImageNet | Prototype | 0.7038 | 0.8345 | 0.8531 | 0.2867 | 0.2004 |
| BiomedCLIP | Logistic probe | 0.5475 | 0.8942 | **0.9094** | 0.1225 | **0.0906** |
| TorchXRayVision DenseNet-121 | Logistic probe | 0.5486 | 0.8660 | 0.8710 | 0.1105 | 0.1002 |
| ViT-B/16 ImageNet | Logistic probe | 0.5424 | 0.8449 | 0.8661 | **0.0852** | 0.0959 |
| DenseNet-121 ImageNet | Logistic probe | 0.5278 | 0.8397 | 0.8624 | 0.1153 | 0.1083 |

## 11. Performance

- **Best 1-shot result:** BiomedCLIP prototype, macro-F1 = **0.8173**.
- **Best 10-shot result:** BiomedCLIP logistic probe, macro-F1 = **0.9094**.
- **Smallest prototype degradation from 10-shot to 1-shot:** BiomedCLIP, **0.0833**.
- **Best 10-shot prototype calibration:** ViT-B/16, ECE = **0.2243** and Brier score = **0.1383**.
- **Best 10-shot logistic-probe ECE:** ViT-B/16, **0.0852**.
- Temperature scaling reduced aggregate ECE from **0.2671 to 0.2193** and Brier score from **0.2127 to 0.1721**.
- TorchXRayVision improved on the architecture-matched ImageNet DenseNet under clean prototype conditions but showed a larger 10-shot perturbation loss.
- No conservative 95% confidence-interval lower bound exceeded 0.90; therefore, the results do not establish a guaranteed F1 score above 0.90.

## 12. Prototype

The artefact is a reproducible experimental pipeline rather than a deployed application:

```text
Load dataset → audit data → preprocess images → extract embeddings
→ sample K-shot support sets → fit prototype/logistic classifier
→ apply stress conditions → calibrate confidence → evaluate and export results
```

The [Prototypical Network approach](https://papers.nips.cc/paper/6996-prototypical-networks-for-few-shot-learning) calculates one centroid per class from the labelled support embeddings and classifies test images using relative squared Euclidean distance. The encoders remain frozen; therefore, this is a ProtoNet-style classifier rather than an episodically meta-trained encoder. Outputs include episode-level CSV files, aggregate result tables, robustness plots, reliability diagrams and reproducible configuration files.

> **Research-use disclaimer:** This prototype has not undergone external clinical validation or radiologist adjudication. Its predictions and confidence scores must not be used for diagnosis, triage or patient-care decisions.
