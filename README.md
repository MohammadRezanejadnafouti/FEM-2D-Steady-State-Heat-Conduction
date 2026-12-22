# FEM-2D-Steady-State-Heat-Conduction
Python implementation of the finite element method (FEM) for 2D steady-state heat conduction using Q1 and Q2 quadrilateral elements, Gauss quadrature, and mixed Dirichlet–Neumann boundary conditions, based on Fish and Belytschko (2007), Example 8.3.
# 2D Steady-State Heat Conduction Using FEM

## Overview

This repository provides a modular Python implementation of
the finite element method (FEM) for two-dimensional steady-state
heat conduction in a trapezoidal domain.

The implementation is based on Example 8.3 presented by
Fish and Belytschko (2007).

## Numerical Features

- Four-node bilinear quadrilateral elements (Q1)
- Nine-node biquadratic quadrilateral elements (Q2)
- Two-dimensional mesh generation
- Isoparametric shape functions
- Shape function gradients and Jacobian evaluation
- Gaussian quadrature
- Global stiffness matrix and load vector assembly
- Dirichlet and Neumann boundary conditions
- Numerical solution of the linear system
- Nodal temperature visualization

## Default Model Configuration

- Domain length: 2 m
- Number of elements: 16
- Element type: Q1
- Gauss points: 2 per integration direction
- Thermal conductivity: 5
- Heat source: 6
- Dirichlet boundaries: West and South
- Neumann boundaries: North and East

## Requirements

- Python
- NumPy
- Matplotlib

## How to Run

Keep all Python modules in the same directory.

```bash
pip install numpy matplotlib
python fem_2d_steady_heat_conduction.py
```

## Reference

Fish, J., & Belytschko, T. (2007).
*A First Course in Finite Elements*. John Wiley & Sons.
Chapter 8, Example 8.3, Figures 8.9–8.10.

DOI: https://doi.org/10.1002/9780470510858

## Author

Mohammad Rezanejadnafouti  
Department of Civil Engineering  
Case Western Reserve University  
Email: mxr861@case.edu
