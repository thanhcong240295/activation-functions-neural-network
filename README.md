# Activation Functions

Implementation and visualization of common activation functions used in neural networks, including their derivatives for backpropagation.

## Activation Functions

### 1. Sigmoid

**Function:**
$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

**Derivative:**
$$\sigma'(x) = \sigma(x) \cdot (1 - \sigma(x))$$

**Properties:**
- Output range: $(0, 1)$
- Smooth gradient
- Used in binary classification
- Suffers from vanishing gradient problem

### 2. Tanh (Hyperbolic Tangent)

**Function:**
$$\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$$

**Derivative:**
$$\tanh'(x) = 1 - \tanh^2(x)$$

**Properties:**
- Output range: $(-1, 1)$
- Zero-centered (better than sigmoid)
- Smooth gradient
- Also suffers from vanishing gradient problem

### 3. ReLU (Rectified Linear Unit)

**Function:**
$$\text{ReLU}(x) = \max(0, x) = \begin{cases} x & \text{if } x > 0 \\ 0 & \text{if } x \leq 0 \end{cases}$$

**Derivative:**
$$\text{ReLU}'(x) = \begin{cases} 1 & \text{if } x > 0 \\ 0 & \text{if } x \leq 0 \end{cases}$$

**Properties:**
- Output range: $[0, \infty)$
- Computationally efficient
- No vanishing gradient for positive values
- Can suffer from "dying ReLU" problem
- Most popular activation in deep learning

### 4. Softmax

**Function:**
$$\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_{j=1}^{n} e^{x_j}}$$

**Derivative (simplified element-wise):**
$$\text{softmax}'(x_i) = \text{softmax}(x_i) \cdot (1 - \text{softmax}(x_i))$$

**Note:** The full Jacobian matrix is:
$$\frac{\partial \text{softmax}(x_i)}{\partial x_j} = \begin{cases} \text{softmax}(x_i)(1 - \text{softmax}(x_i)) & \text{if } i = j \\ -\text{softmax}(x_i) \cdot \text{softmax}(x_j) & \text{if } i \neq j \end{cases}$$

**Properties:**
- Output range: $(0, 1)$ with $\sum_{i} \text{softmax}(x_i) = 1$
- Converts logits to probability distribution
- Used in multi-class classification
- Always used in the output layer

## Usage

```bash
python main.py
```

This will:
1. Display activation function outputs for sample inputs
2. Display derivative outputs for sample inputs
3. Generate visualization plot saved as `activation_functions.png`

## Example Output

```
Activation Functions Demo

Input: [-2. -1.  0.  1.  2.]

Sigmoid: [0.11920292 0.26894142 0.5        0.73105858 0.88079708]
Sigmoid Derivative: [0.10499359 0.19661193 0.25       0.19661193 0.10499359]

Tanh: [-0.96402758 -0.76159416  0.          0.76159416  0.96402758]
Tanh Derivative: [0.07065082 0.41997434 1.         0.41997434 0.07065082]

ReLU: [0. 0. 0. 1. 2.]
ReLU Derivative: [0 0 0 1 1]

Softmax: [0.01165623 0.03168492 0.08612854 0.23412166 0.63640865]
Softmax Derivative: [0.01151984 0.03067561 0.07866818 0.1792164  0.23128874]
```

## Visualization

The generated plot shows 8 panels:
- **Row 1:** Sigmoid, Sigmoid Derivative, Tanh, Tanh Derivative
- **Row 2:** ReLU, ReLU Derivative, Softmax, Softmax Derivative

Each function is plotted with its characteristic curve shape and derivative behavior.

## Mathematical Properties Comparison

| Function | Range | Zero-Centered | Computational Cost | Gradient Issues |
|----------|-------|---------------|-------------------|-----------------|
| Sigmoid | (0, 1) | No | Medium | Vanishing gradient |
| Tanh | (-1, 1) | Yes | Medium | Vanishing gradient |
| ReLU | [0, ∞) | No | Low | Dying ReLU |
| Softmax | (0, 1) | No | High | Stable |

## Common Use Cases

- **Sigmoid:** Binary classification (output layer), gate mechanisms (LSTM, GRU)
- **Tanh:** Hidden layers in shallow networks, RNNs
- **ReLU:** Hidden layers in deep networks (most common)
- **Softmax:** Multi-class classification (output layer)

## Dependencies

- NumPy: Numerical computations
- Matplotlib: Visualization

```bash
pip install numpy matplotlib
```

## References

- [Activation Functions in Neural Networks](https://en.wikipedia.org/wiki/Activation_function)
- [Understanding Activation Functions](https://ml-cheatsheet.readthedocs.io/en/latest/activation_functions.html)
- [Deep Learning Book - Chapter 6](https://www.deeplearningbook.org/)
