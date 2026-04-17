# Research Projects

This repository contains selected research work. These projects focus on deep learning or computer vision, and include both published and unpublished work.

---

Paper 1 —

Title: Modified PolypSegNet for Polyp-Segmentation of Colonoscopy Images
Status: Published

Overview:
This project addresses the challenge of accurate and automated polyp segmentation in colonoscopy images to aid in early colorectal cancer detection. The approach enhances the existing PolypSegNet architecture by integrating a Squeeze-and-Excitation module to improve feature discrimination and reduce model complexity, aiming to provide a more robust and efficient tool for gastrointestinal disease diagnosis.

My Contribution:

- Implemented the full end-to-end workflow including image preprocessing, data augmentation, and model training using TensorFlow.
- Engineered modifications to the baseline PolypSegNet architecture by substituting depth-dilated inception modules with Squeeze-and-Excitation blocks and replacing the deep reconstruction module with a Feature Pyramid Network (FPN).
- Conducted extensive benchmarking against established architectures (e.g., U-Net)

Key Results:

- Achieved 83.15% validation accuracy and 45.12% validation loss, outperforming standard segmentation baselines like U-Net under identical training conditions.
- Improved model robustness in capturing fine-grained details and boundary delineation for varying polyp shapes and sizes.
- Demonstrated enhanced efficiency suitable for real-time clinical applications while maintaining competitive segmentation performance.

---

Paper 2 —

Title: SUIM-SE: An Improved Underwater Semantic Segmentation Model using Squeeze and Excitation Network.
Status: Unpublished Manuscript

Overview:
This project addresses the unique challenges of multiclass semantic segmentation in underwater imagery, such as color distortion, low visibility, and noise. Compared to my earlier work, this research focuses on balancing computational efficiency with high segmentation accuracy across eight distinct object categories (e.g., human divers, reefs, shipwrecks) for visually-guided autonomous underwater vehicles (AUVs).

My Contribution:

- Designed and implemented the SUIM-SE model, a fully-convolutional encoder-decoder architecture built upon the SUIM-Net framework.
- Improved the feature extraction pipeline by integrating custom-designed Squeeze-and-Excitation (SE) blocks and the Mish activation function within Residual Shortcut Blocks (RSB).
- Executed the complete training and evaluation pipeline on the SUIM dataset, including rigorous benchmarking against state-of-the-art models (U-Net, Attention U-Net, SUIM-Net, FCN8-VGG16).
- Analyzed performance metrics (F-score, mIoU) to validate the model's superiority in handling challenging underwater object categories like "Robots (RO)" and "Shipwrecks (WR)."

Key Results:

- Achieved an average F-score of 88.4% and mean IoU of 85.64% , significantly outperforming all benchmarked models under identical training conditions.
- Improved detection accuracy for the challenging "Robots/Instruments" category to 79.5% F-score, a notable increase over baseline methods.
- Demonstrated superior computational efficiency with 7.5 million parameters, reducing model complexity compared to the original SUIM-Net while maintaining state-of-the-art segmentation quality.

---
