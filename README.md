# OpenCL Computing Projects

A collection of parallel computing projects developed using C++ and OpenCL.

This repository includes experiments in GPU computing, parallel numerical algorithms, image processing, and performance evaluation.

## Projects

### 1. Vector Operations

Implementation and performance evaluation of basic vector arithmetic operations using OpenCL.

Operations include:

- Vector addition
- Vector subtraction
- Vector multiplication
- Vector division

The project compares CPU-based sequential execution with GPU-based parallel execution and investigates the effect of workload size and thread configuration on performance.

### 2. Parallel Image Processing

Implementation and evaluation of image processing algorithms using OpenCL on a GPU.

Implemented operations include:

- RGB to grayscale conversion
- Uniform quantization
- Image blurring
- CPU and GPU implementation comparison

The project also explores GPU device information and work-group configuration.

### 3. Gaussian Elimination

An OpenCL-based implementation of Gaussian elimination for solving systems of linear equations.

The project investigates GPU parallelization and performance optimization for numerical computation.

## Hardware and Software

- C++
- OpenCL
- GPU Computing
- Parallel Programming
- OpenCV (for image processing, where applicable)
- Intel Iris Xe Graphics (used in the documented experiments)

## Repository Structure

```text
opencl-computing-projects/
├── vector-operations/
├── image-processing/
├── gaussian-elimination/
├── docs/
│   └── reports/
└── README.md
```

## Experimental Evaluation

The projects include CPU and GPU implementations where applicable.

Performance depends on input size, GPU architecture, memory transfer overhead, and work-group configuration.

Experimental reports and output images are provided where available.

## Author

Shaya Barfi

Computer Engineering Student  
Razi University
