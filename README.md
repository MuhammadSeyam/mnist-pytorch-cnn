# MNIST Digit Classification with PyTorch CNN

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)

This repository provides a clean, end-to-end implementation of a Convolutional Neural Network (CNN) pipeline built in PyTorch to classify handwritten digits from the MNIST dataset. The code is structured for readability and practical application, making it an excellent reference for grasping core deep learning and computer vision mechanics.

##  Project Overview

The project demonstrates the complete lifecycle of a computer vision task:
1. **Data Ingestion & Preprocessing:** Downloading the MNIST dataset and converting images to PyTorch tensors.
2. **Batching:** Setting up efficient `DataLoader` instances with multi-processing (`num_workers=4`).
3. **Model Architecture:** Defining a custom, multi-layer Convolutional Neural Network (`CustomCNN`).
4. **Training & Optimization:** Utilizing the Adam optimizer with weight decay (L2 regularization) and Cross-Entropy Loss over 8 epochs.
5. **Evaluation:** Testing the model against unseen data to measure generalization and accuracy.

---

##  The Dataset

![MNIST Dataset Samples](https://upload.wikimedia.org/wikipedia/commons/2/27/MnistExamples.png)
*Sample images from the MNIST dataset.*

The **MNIST database** (Modified National Institute of Standards and Technology database) is a large database of handwritten digits that is commonly used for training various image processing systems. 
* **Training Set:** 60,000 images
* **Testing Set:** 10,000 images
* **Format:** 28x28 pixel grayscale images

---

##  Model Architecture

The `CustomCNN` is designed to extract spatial hierarchies of features from the 28x28 input images. 

![CNN Architecture](https://upload.wikimedia.org/wikipedia/commons/6/63/Typical_cnn.png)
*A conceptual representation of a Convolutional Neural Network.*

### Layer Breakdown:
* **Conv Block 1:** * `Conv2d` (1 input channel $\rightarrow$ 16 output channels, 3x3 kernel, padding 1)
  * ReLU Activation
  * `MaxPool2d` (2x2)
* **Conv Block 2:**
  * `Conv2d` (16 input channels $\rightarrow$ 32 output channels, 3x3 kernel, padding 1)
  * ReLU Activation
  * `MaxPool2d` (2x2)
* **Flattening & Dropout:** Flattens the 32x7x7 tensor and applies a dropout rate of 0.4 to prevent overfitting.
* **Fully Connected Layers:**
  * `Linear` (1568 $\rightarrow$ 128) + ReLU
  * `Linear` (128 $\rightarrow$ 10) (Output layer for the 10 digit classes)

---

##  Performance & Results

The model was trained for **8 epochs** using the `cuda` device (GPU acceleration) when available, achieving exceptional performance with rapid convergence.

* **Optimizer:** Adam (Learning Rate: 0.001, Weight Decay: 0.0001)
* **Loss Function:** Cross-Entropy Loss
* **Batch Size:** 500

### Final Metrics:
* **Final Training Accuracy:** ~98.27%
* **Final Test Accuracy:** ~98.84%
* **Final Test Loss:** ~3.49

The high accuracy on the test set alongside the dropout implementation indicates that the model generalizes well without overfitting to the training data.

---

##  Usage & Setup

### Prerequisites
Ensure you have Python 3.x installed along with the required libraries.
```bash
pip install torch torchvision