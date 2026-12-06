# Mars Terrain Segmentation from Scratch

Homework 2 of the *Artificial Neural Networks and Deep Learning* course (Politecnico di Milano, 2024–2025). The task
is to label every pixel of 64×128 grayscale images of the Martian surface as one of five classes: background, soil,
bedrock, sand or big rock. **Pretrained models were not allowed**, so every network is trained from scratch.

**Final score: 0.688 mean IoU** on the hidden Kaggle test set, with an HRNet-OCR model. The background class is
excluded from the metric.

<p align="center">
  <img src="images/predictions.png" alt="Mars terrain images, ground-truth masks and predicted masks" width="720"/>
  <br/><em>Validation images (left), ground truth (middle) and predictions of our U-Net with deep supervision (right).
  Colours: soil, bedrock, sand, big rock; black is background.</em>
</p>

## The difficulties

- **Planted outliers.** The training set contains duplicated images and pictures of aliens with fake masks. We found
  and removed them, as well as statistical outliers on mean and variance.
- **Severe class imbalance.** Big rocks cover only **0.12%** of the pixels, against 33% for soil. A model trained
  naively ignores the rare classes.
- **Small images, no pretraining.** The network has to learn good features from a limited dataset, without
  ImageNet weights.

## What we did

**Data** ([`1_data_cleaning.ipynb`](notebooks/1_data_cleaning.ipynb)):
- removal of duplicates, alien images and statistical outliers;
- optional *mask refinement*: small mislabelled regions are cleaned with morphological operations;
- augmentation with flips, rotations, and brightness and contrast changes.

**Models.**
- [`2_unet_baseline.ipynb`](notebooks/2_unet_baseline.ipynb): first U-Net pipeline, built from the course's starter
  notebook on the cleaned data, with dilated convolutions, attention, auxiliary outputs and a class-weighted combined
  loss.
- [`3_unet_deep_supervision.ipynb`](notebooks/3_unet_deep_supervision.ipynb): a custom U-Net with dilated
  convolutions, attention, squeeze-and-excitation blocks, adaptive feature fusion and **deep supervision** (auxiliary
  outputs at several decoder levels).
- [`4_hrnet_ocr.ipynb`](notebooks/4_hrnet_ocr.ipynb): the final **HRNet-OCR**. It keeps high-resolution feature maps
  throughout and fuses several scales. Object-Contextual Representations then refine each pixel using the context of
  the regions around it.

**Loss.** The final loss combines three terms, weighted 0.3, 0.2 and 0.5:
- class-weighted sparse cross-entropy, with zero weight on background and the highest weight on big rocks;
- Dice loss;
- focal loss.

**Training.**
- AdamW (learning rate 10⁻³) with ReduceLROnPlateau and early stopping, up to 1,000 epochs.
- L2 weight decay of 5·10⁻⁴ and dropout.
- Exponential Moving Average of the weights (decay 0.998) and Stochastic Weight Averaging for fine-tuning.
- Test-time augmentation (averaging predictions over flipped copies) brought small and irregular gains.

## Results

| Model | Kaggle test mIoU |
|---|---|
| U-Net, combined loss (cross-entropy, Dice, IoU) | 0.55 |
| Custom U-Net (dilated convolutions, attention, squeeze-and-excitation), about 400k parameters | 0.63 |
| **HRNet-OCR**, final loss and EMA | **0.688** |

Bigger U-Nets (dual U-Net, deeper U-Net) did not do better. The 400k-parameter U-Net reached 0.63, a strong result
for its size. Details and every experiment are in the [report](report/AN2DL_HW2_Report.pdf).

## Running the notebooks

The notebooks ran on Google Colab with a GPU (TensorFlow / Keras). The dataset (`mars_for_students.npz`) belongs to
the course and is not included.

## Team: *Les Potos Sans Synapses*

| Member | Main contributions |
|---|---|
| Noé Debrois ([NoeDebrois](https://github.com/NoeDebrois)) | Data cleaning, initial U-Net, mask refinement, test-time augmentation, combined loss (cross-entropy, Dice, IoU) |
| Samuele Caccavelli ([Samuele-Caccavelli](https://github.com/Samuele-Caccavelli)) | Data polishing experiments, loss, U-Net architecture, regularisation |
| Kalana Kalpitha Kalupahana ([kala1221](https://github.com/kala1221)) | Dual U-Net, deep supervision, Optuna |
| Anan Wang ([Zanarkands](https://github.com/Zanarkands)) | HRNet-OCR, loss weights, training strategy, EMA and SWA |

## Reference

Y. Yuan, X. Chen, X. Chen, J. Wang. *Segmentation Transformer: Object-Contextual Representations for Semantic
Segmentation*, 2021.
