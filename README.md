# Is it Melanoma? Imbalance-Aware Transfer Learning and Grad-CAM Analysis on HAM10000

**CM4126 Computer Vision coursework**, Oliwier Jasnoch (2306032)

This project classifies dermoscopic images as **melanoma (MEL)** or **melanocytic naevus (NV)** using the HAM10000 dataset, and compares the results with the MICCAI 2025 paper *Selective Alignment Transfer for Domain Adaptation in Skin Lesion Analysis* (Sultana et al., 2025).

## Contents
| File | Description |
|---|---|
| `FINAL_CM4126__OJ__2306032.ipynb` | The full report and code: paper review, data exploration, baseline CNN, transfer learning and improvements, Grad-CAM, comparison with the paper, and conclusion. All outputs are included. |

## Summary of results (test set, 1,806 images)
| Model | AUROC (95% CI) | Sensitivity | Specificity |
|---|---|---|---|
| Baseline CNN (from scratch) | 0.906 (0.888–0.922) | 0.399 | 0.970 |
| EfficientNet-B2, fine-tuned | 0.925 (0.908–0.941) | 0.605 | 0.967 |
| **Final: EfficientNet-B2 + class-weighted loss + tuned threshold + TTA** | **0.936 (0.923–0.949)** | **0.810** | **0.865** |

The final model improves AUROC by +0.030 over the baseline (paired bootstrap p < 0.001) and doubles melanoma sensitivity (from about 4 in 10 to 8 in 10).

## What the notebook does
1. **Research and data exploration:**
   - a critical review of the reference paper;
   - a lesion-level stratified 60/20/20 split, so no lesion appears in more than one subset;
   - class-distribution and clinical-metadata analysis;
   - image-quality assessment (sharpness, contrast, hair, vignetting, duplicates);
   - standardisation and image enhancement (Shades-of-Grey colour constancy, DullRazor-style hair removal, CLAHE).
2. **Baseline:** a VGG-style CNN with batch normalisation, global average pooling, dropout, augmentation, AdamW and a cosine schedule.
3. **Improvement:**
   - transfer learning with **ResNet-50** and **EfficientNet-B2**, both frozen and fine-tuned;
   - class-balanced sampling and a class-weighted loss;
   - image-enhancement experiments;
   - **DCGAN** synthetic melanomas;
   - selection of the final model on validation data only, threshold moving and test-time augmentation.
4. **Evaluation:** AUROC, PR-AUC, sensitivity, specificity, balanced accuracy and F1, with bootstrap 95% confidence intervals and a paired bootstrap test against the baseline.
5. **Explainability:** Grad-CAM implemented from scratch, plus a quantitative "CAM energy inside the lesion" localisation score.

## How to reproduce
1. **Get the data:** download HAM10000 from the ISIC Archive (collection 212, https://api.isic-archive.com/collections/212/) as a zip file (`ISIC-images.zip`) and upload it to the root of your Google Drive (*My Drive*). The images are **not** included in this repository.
2. Open the notebook in **Google Colab** and choose *Runtime → Change runtime type → T4 GPU*.
3. Choose *Runtime → Run all*, and allow Google Drive access when asked. The notebook unzips the data, then saves checkpoints and results to `My Drive/CM4126_HAM10000/`. If the session disconnects, running all cells again skips the experiments that have already finished.
4. A full run takes about 2.5–3 hours on a T4.

Every random process is seeded, cuDNN is set to deterministic mode, and the data split is saved to `dataset.csv`. Bit-identical results are only guaranteed on the same GPU type and library versions (tested with Python 3.13, PyTorch 2.14, torchvision 0.29, Tesla T4).

## Data and licences
* **HAM10000:** Tschandl, P., Rosendahl, C. and Kittler, H. (2018) *Scientific Data*, 5, 180161. Licensed **CC BY-NC 4.0**, obtained from the ISIC Archive.
* **Pretrained weights:** torchvision `ResNet50_Weights.IMAGENET1K_V2` and `EfficientNet_B2_Weights.IMAGENET1K_V1`.

