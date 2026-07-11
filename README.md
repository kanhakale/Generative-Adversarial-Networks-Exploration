# Generative Adversarial Networks — DCGAN & StyleGAN3

An end-to-end exploration of adversarial generative modelling, from implementing a DCGAN from scratch on MNIST to latent space manipulation and domain fine-tuning with NVIDIA's StyleGAN3.

---

## Overview

This project covers two distinct but related generative modelling implementations:

1. **DCGAN** — A from-scratch implementation of the Deep Convolutional GAN architecture (Radford et al., 2015) trained on MNIST handwritten digits, following the original paper's architectural constraints for stable adversarial training.

2. **StyleGAN3** — Applied exploration of NVIDIA's state-of-the-art image generator, covering image generation, latent space interpolation, style mixing across W-space, and fine-tuning on a custom anime face dataset.

Together these trace a progression from understanding adversarial training fundamentals to working with and adapting a production-grade generative model.

---

## Part 1 — DCGAN on MNIST

### Architecture

**Discriminator**
- Strided convolutions for downsampling (no pooling layers)
- LeakyReLU activations (alpha=0.2) on all layers
- BatchNorm on all layers except the first convolutional layer
- Sigmoid output producing a real/fake probability

**Generator**
- Transposed convolutions for upsampling (no pooling layers)
- ReLU activations on all layers except the output
- Tanh activation at the output layer
- BatchNorm on all layers except the output layer
- Progressively upsamples from a random noise vector z to a full image

**Weight Initialization**
All weights initialized from N(0, 0.02) as specified in the original paper.

### Why These Choices?

GANs are notoriously unstable to train. The DCGAN paper identified several design decisions that significantly improve stability:

- **Strided convolutions over pooling** — lets the network learn its own spatial downsampling
- **BatchNorm** — stabilizes gradient flow through both networks during adversarial training
- **LeakyReLU in Discriminator** — prevents dead neurons when the Discriminator receives gradients from the Generator
- **ReLU + Tanh in Generator** — Tanh bounds output to [-1, 1], matching normalized input data

### Dataset
MNIST — 70,000 grayscale 28x28 images of handwritten digits (0-9).

---

## Part 2 — StyleGAN3 Exploration & Fine-Tuning

### Deliverables

**Image Generation**
Loads a pretrained StyleGAN3 network and generates images from a set of random seeds. Each image is annotated with its seed number via PIL, enabling fully reproducible generation.

**Latent Space Interpolation**
Generates smooth visual transitions between two images by interpolating between their W-space latent vectors using `torch.lerp`. A sequence of 10 equally spaced intermediate vectors is rendered as a single matplotlib figure showing the gradual morph between images.

**Style Mixing**
Performs style mixing using source seeds (rows) and style seeds (columns). Latent vectors are mapped into W-space and specific generator layers from the style seed replace corresponding layers in the source seed. Early layers control coarse structure (pose, face shape); later layers control fine detail (texture, color). Results are visualized as a grid.

**Fine-Tuning on Anime Faces**
Complete pipeline to prepare the Anime Faces dataset and fine-tune the pretrained StyleGAN3 model, shifting its output distribution from photorealistic human faces to anime-style illustrations while retaining learned facial structure.

### Key Concepts

**Latent Space** — A learned map where every point corresponds to a generated image. Nearby points produce visually similar images. StyleGAN3 organizes this space semantically during training.

**W-Space** — An intermediate representation between raw noise Z and the generator. StyleGAN maps Z through a learned mapping network into W before generation. W-space is more disentangled than Z-space, meaning individual directions correspond more cleanly to individual visual attributes. This makes it the natural space for interpolation and style mixing.

**Style Mixing** — Replacing W vectors at specific generator layers combines the coarse structure of one image with the fine-grained style of another, exploiting StyleGAN's layer-wise style injection via Adaptive Instance Normalization (AdaIN).

**Fine-Tuning** — Starting from pretrained weights rather than random initialization. The model retains its learned representation of facial structure while adapting to the target domain, requiring far fewer steps than training from scratch.

**StyleGAN3's Core Improvement** — Earlier versions suffered from texture sticking during interpolation, where fine details remained fixed in screen space rather than moving naturally with the face. StyleGAN3 fixes this via alias-free signal processing throughout the network.

---

## Project Structure

```
gan-exploration/
├── dcgan/
│   ├── models/
│   │   ├── generator.py
│   │   └── discriminator.py
│   ├── utils/
│   │   ├── weights_init.py
│   │   └── visualize.py
│   └── train.py
├── stylegan3/
│   ├── generate.py
│   ├── interpolate.py
│   ├── style_mixing.py
│   └── finetune/
│       ├── prepare_dataset.py
│       └── finetune.py
├── outputs/
│   ├── dcgan/
│   ├── generated/
│   ├── interpolation/
│   ├── style_mixing/
│   └── finetuned/
└── requirements.txt
```

---

## Requirements

```
torch
torchvision
numpy
matplotlib
Pillow
```

For StyleGAN3:
```bash
git clone https://github.com/NVlabs/stylegan3.git
pip install -r stylegan3/requirements.txt
```

Install core dependencies:
```bash
pip install torch torchvision numpy matplotlib Pillow
```

---

## References

- Radford, A., Metz, L., & Chintala, S. (2015). *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks*. arXiv:1511.06434.
- Karras, T., et al. (2021). *Alias-Free Generative Adversarial Networks (StyleGAN3)*. NeurIPS 2021. arXiv:2106.12423.
- Karras, T., et al. (2019). *A Style-Based Generator Architecture for Generative Adversarial Networks*. CVPR 2019.