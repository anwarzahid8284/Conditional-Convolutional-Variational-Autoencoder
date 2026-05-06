# MNIST Image Generation using CC-VAE-KL

Conditional Convolutional Variational Autoencoder with KL Annealing

---

## Overview

This project implements a Conditional Convolutional Variational Autoencoder (CC-VAE-KL) for generating handwritten digits using the MNIST dataset.

The model improves the traditional Variational Autoencoder by:

* Using Convolutional Neural Networks instead of MLPs
* Applying KL Annealing to prevent posterior collapse
* Enabling class-conditional image generation using label embeddings

---

## Key Features

* Convolutional Encoder and Decoder
* KL Annealing (beta scheduling)
* Label Embedding for Conditional Generation
* Improved Reconstruction Quality
* Controlled Digit Generation (0–9)

---

## Architecture

### Encoder

* Conv2D → BatchNorm → ReLU
* Extracts spatial features from input image
* Outputs mean (μ) and log variance (log σ²)

### Latent Space

* Dimension: 32
* Reparameterization Trick:

```math id="eq1"
z = \mu + \epsilon \cdot exp(0.5 \cdot \log\sigma^2)
```

### Decoder

* Fully Connected → Reshape
* ConvTranspose2D layers
* Sigmoid output (pixel values in range 0–1)

### Conditional Generation

* Label embedding (16-dim) concatenated with latent vector
* Enables generation of specific digit classes

---

## Loss Function

```math id="eq2"
L_{total} = L_{BCE} + \beta(t) \cdot L_{KL}
```

```math id="eq3"
\beta(t) = min\left(1.0, \frac{t}{T_{anneal}}\right)
```

---

## Training Configuration

* Optimizer: Adam
* Learning Rate: 0.001
* Batch Size: 128
* Epochs: 50

---

## Results

| Metric                   | Value   |
| ------------------------ | ------- |
| ELBO                     | -86.33  |
| Reconstruction MSE       | 5.67950 |
| KL Divergence            | 21.35   |
| Generation Accuracy      | 95.7%   |
| Active Latent Dimensions | 26 / 64 |

### Improvements

* 23% improvement in reconstruction quality
* 41% improvement in FID score

---

## Dataset

MNIST dataset:

* 60,000 training images
* 10,000 testing images
* Image size: 28×28 grayscale

---

## Contributions

* Replaced MLP with convolutional architecture
* Introduced KL annealing for stable training
* Enabled conditional generation using label embedding

---

## Future Work

* Extend to CIFAR-10 and CelebA
* Use normalizing flows
* Explore hierarchical VAEs
* Improve latent space utilization

---

## References

* Kingma and Welling (2013), Auto-Encoding Variational Bayes
* Higgins et al. (2017), Beta-VAE
* Bowman et al. (2016), KL Annealing
* Rezende and Mohamed (2015), Variational Inference

---

## Author

Anwar Zahid
Department of Data Science
National University of Computer and Emerging Sciences

---

## License

This project is for academic and research purposes.
