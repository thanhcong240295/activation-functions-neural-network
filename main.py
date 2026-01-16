import numpy as np
import matplotlib.pyplot as plt


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)


def tanh(x):
    return np.tanh(x)


def tanh_derivative(x):
    return 1 - np.tanh(x) ** 2


def relu(x):
    return np.maximum(0, x)


def relu_derivative(x):
    return np.where(x > 0, 1, 0)


def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / exp_x.sum(axis=0)


def softmax_derivative(x):
    s = softmax(x)
    return s * (1 - s)


def plot_activation_functions():
    x = np.linspace(-10, 10, 100)
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 10))
    
    axes[0, 0].plot(x, sigmoid(x), 'b-', linewidth=2)
    axes[0, 0].set_title('Sigmoid', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('x')
    axes[0, 0].set_ylabel('sigmoid(x)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axhline(y=0, color='k', linewidth=0.5)
    axes[0, 0].axvline(x=0, color='k', linewidth=0.5)
    
    axes[0, 1].plot(x, sigmoid_derivative(x), 'b--', linewidth=2)
    axes[0, 1].set_title('Sigmoid Derivative', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('x')
    axes[0, 1].set_ylabel("sigmoid'(x)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].axhline(y=0, color='k', linewidth=0.5)
    axes[0, 1].axvline(x=0, color='k', linewidth=0.5)
    
    axes[0, 2].plot(x, tanh(x), 'r-', linewidth=2)
    axes[0, 2].set_title('Tanh', fontsize=14, fontweight='bold')
    axes[0, 2].set_xlabel('x')
    axes[0, 2].set_ylabel('tanh(x)')
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].axhline(y=0, color='k', linewidth=0.5)
    axes[0, 2].axvline(x=0, color='k', linewidth=0.5)
    
    axes[0, 3].plot(x, tanh_derivative(x), 'r--', linewidth=2)
    axes[0, 3].set_title('Tanh Derivative', fontsize=14, fontweight='bold')
    axes[0, 3].set_xlabel('x')
    axes[0, 3].set_ylabel("tanh'(x)")
    axes[0, 3].grid(True, alpha=0.3)
    axes[0, 3].axhline(y=0, color='k', linewidth=0.5)
    axes[0, 3].axvline(x=0, color='k', linewidth=0.5)
    
    axes[1, 0].plot(x, relu(x), 'g-', linewidth=2)
    axes[1, 0].set_title('ReLU', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('x')
    axes[1, 0].set_ylabel('relu(x)')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].axhline(y=0, color='k', linewidth=0.5)
    axes[1, 0].axvline(x=0, color='k', linewidth=0.5)
    
    axes[1, 1].plot(x, relu_derivative(x), 'g--', linewidth=2)
    axes[1, 1].set_title('ReLU Derivative', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('x')
    axes[1, 1].set_ylabel("relu'(x)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axhline(y=0, color='k', linewidth=0.5)
    axes[1, 1].axvline(x=0, color='k', linewidth=0.5)
    
    x_softmax = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_softmax = softmax(x_softmax)
    axes[1, 2].bar(range(len(x_softmax)), y_softmax, color='purple', alpha=0.7)
    axes[1, 2].set_title('Softmax', fontsize=14, fontweight='bold')
    axes[1, 2].set_xlabel('Index')
    axes[1, 2].set_ylabel('Probability')
    axes[1, 2].grid(True, alpha=0.3, axis='y')
    axes[1, 2].set_xticks(range(len(x_softmax)))
    
    y_softmax_deriv = softmax_derivative(x_softmax)
    axes[1, 3].bar(range(len(x_softmax)), y_softmax_deriv, color='purple', alpha=0.7, linestyle='--', edgecolor='purple', linewidth=2)
    axes[1, 3].set_title('Softmax Derivative', fontsize=14, fontweight='bold')
    axes[1, 3].set_xlabel('Index')
    axes[1, 3].set_ylabel("softmax'(x)")
    axes[1, 3].grid(True, alpha=0.3, axis='y')
    axes[1, 3].set_xticks(range(len(x_softmax)))
    
    plt.tight_layout()
    plt.savefig('activation_functions.png', dpi=150, bbox_inches='tight')
    print("Activation functions plot saved to: activation_functions.png")


def main():
    print("Activation Functions Demo\n")
    
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    
    print(f"Input: {x}\n")
    print(f"Sigmoid: {sigmoid(x)}")
    print(f"Sigmoid Derivative: {sigmoid_derivative(x)}\n")
    print(f"Tanh: {tanh(x)}")
    print(f"Tanh Derivative: {tanh_derivative(x)}\n")
    print(f"ReLU: {relu(x)}")
    print(f"ReLU Derivative: {relu_derivative(x)}\n")
    print(f"Softmax: {softmax(x)}")
    print(f"Softmax Derivative: {softmax_derivative(x)}\n")
    
    plot_activation_functions()


if __name__ == "__main__":
    main()
