# Sparse Autoencoder for Feature Representation (CIFAR-10)

## Overview

This project implements a **Sparse Autoencoder using PyTorch** to learn compressed feature representations from the **CIFAR-10 image dataset**.

Autoencoders are neural networks designed to learn efficient encodings of input data. A **Sparse Autoencoder** adds a sparsity constraint that forces the network to activate only a small number of neurons for each input, helping the model learn meaningful and interpretable features.

In this project, the autoencoder is trained to reconstruct CIFAR-10 images while learning compact representations of the input data.

---

## Objectives

* Understand the working principle of **Autoencoders**
* Study the concept of **Sparsity Constraints in Neural Networks**
* Modify a sparse autoencoder implementation to work with the **CIFAR-10 dataset**
* Train the model using **PyTorch**
* Visualize **reconstructed images**
* Analyze how sparsity influences feature learning

---

## Dataset

The model is trained on the **CIFAR-10 dataset**, which contains:

* 60,000 color images
* Image size: **32 × 32 × 3**
* 10 object classes:

  * Airplane
  * Automobile
  * Bird
  * Cat
  * Deer
  * Dog
  * Frog
  * Horse
  * Ship
  * Truck

Dataset split:

* **50,000 training images**
* **10,000 test images**

---

## Preprocessing Steps

The following preprocessing steps were applied to the dataset:

1. Convert images to **tensor format**
2. Normalize pixel values
3. Flatten images from:

```
32 × 32 × 3 → 3072 dimensional vector
```

This vector representation is used as input to the autoencoder.

---

## Model Architecture

The Sparse Autoencoder consists of two main components:

### Encoder

Compresses the input image into a smaller latent representation.

```
3072 → 1024 → 256 → 64
```

### Decoder

Reconstructs the original image from the compressed representation.

```
64 → 256 → 1024 → 3072
```

The final output is reshaped back into a **32 × 32 × 3 image**.

---

## Sparsity Constraint

To enforce sparsity, a **KL-Divergence penalty** is added to the loss function.

Total Loss:

```
Total Loss = Reconstruction Loss + Sparsity Penalty
```

Where:

* **Reconstruction Loss**: Mean Squared Error (MSE)
* **Sparsity Penalty**: KL Divergence

This encourages the network to activate **only a few neurons**, resulting in more meaningful feature representations.

---

## Training Details

Hyperparameters used:

* Optimizer: **Adam**
* Learning Rate: **0.001**
* Batch Size: **128**
* Epochs: **20**
* Sparsity parameter (ρ): **0.05**

During training, the loss decreased from:

```
Epoch 1  : 0.240
Epoch 20 : 0.168
```

This indicates that the model successfully learned to reconstruct images.

---

## Results

The trained autoencoder was evaluated on the **CIFAR-10 test dataset**.

The model reconstructs images with slight blurring due to dimensionality compression:

```
Original Image → Encoder → Latent Representation → Decoder → Reconstructed Image
```

Visualization compares original and reconstructed images to evaluate performance.

---

## Feature Visualization

Weights from the encoder layer were visualized to observe **learned feature detectors**.

The network learns patterns such as:

* Edges
* Color contrasts
* Textures
* Shapes

This demonstrates how sparse autoencoders can learn useful visual features automatically.

---

## How to Run the Project

### 1. Clone the Repository

```
git clone https://github.com/Abhishek84094/Implementation-of-Sparse-encoder-in-deep-learning-.git

cd sparse-autoencoder-cifar10
```

### 2. Install Dependencies

```
pip install torch torchvision matplotlib
```

### 3. Run the Training Script

```
python sae.py
```

The script will:

* Load CIFAR-10
* Train the sparse autoencoder
* Display reconstruction results

---

## Technologies Used

* Python
* PyTorch
* Torchvision
* Matplotlib
* NumPy

---

## Learning Outcomes

Through this project, we learned:

* How **autoencoders perform unsupervised representation learning**
* The importance of **sparsity constraints**
* How neural networks learn **visual features**
* How to train and evaluate models using **PyTorch**

---

## Future Improvements

Possible improvements include:

* Training deeper autoencoder architectures
* Using **Convolutional Autoencoders**
* Experimenting with different sparsity values
* Applying the learned features to classification tasks

---

## Author

Abhishek Kumar
MSC-AIML – Machine Learning / Deep Learning Lab
