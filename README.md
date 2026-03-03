# MNIST Digit Classification

A feedforward neural network built from scratch in PyTorch to classify handwritten digits (0-9). This is the step up from sklearn to deep learning -- same pipeline discipline, but now with manual control over architecture, training loops, and gradient computation.

---

## Architecture

```
Input (28x28 image)
    |
  Flatten (784)
    |
  Linear(784, 128) -> ReLU
    |
  Linear(128, 64)  -> ReLU
    |
  Linear(64, 10)   -> Softmax
    |
  Output (digit 0-9)
```

Total parameters: **109,386**

Three fully connected layers. No convolutions -- this is intentional. The point was to see how far a plain feedforward network gets on pixel data before reaching for CNNs.

---

## Results

| Epoch | Training Loss | Training Accuracy |
|-------|---------------|-------------------|
| 1 | 0.0757 | 97.54% |
| 2 | 0.0680 | 97.81% |
| 3 | 0.0617 | 97.95% |
| 4 | 0.0542 | 98.21% |
| 5 | 0.0523 | 98.22% |

**Test accuracy: 98.50%** (59,100 / 60,000 correct)

98.5% with zero convolutions, zero data augmentation, zero regularization. Just three linear layers and ReLU.

---

## Pipeline

```
load_data() --> create_data_loaders() --> NeuralNetwork --> train_model() --> evaluate_model()
                                                                                    |
                                                                             save_model() [.pth]
                                                                                    |
                                                                load_model() --> predict()
```

Same primitive-based structure as the iris classifier, but adapted for PyTorch's dataloader/training loop paradigm.

---

## Design Decisions

**Why a feedforward network, not a CNN.** CNNs are the standard for image classification, but starting with a fully connected network establishes a baseline. It answers the question: how much spatial structure do you actually need to exploit for this dataset? Turns out, 98.5% accuracy says you can get remarkably far without it.

**Why CrossEntropyLoss.** Multi-class classification with 10 mutually exclusive classes. CrossEntropy combines LogSoftmax and NLLLoss in one step, which is numerically more stable than computing softmax separately then taking the log.

**Why Adam optimizer (lr=0.001).** Adam adapts learning rates per-parameter using first and second moment estimates. For a small network on a well-behaved dataset, it converges fast without manual learning rate scheduling. The 0.001 default is a reasonable starting point that rarely needs tuning for problems at this scale.

**Why batch size 64.** Balances gradient noise (too small = noisy updates, too large = poor generalization). 64 gives 938 batches per epoch on 60,000 training samples -- enough gradient updates per epoch for stable convergence.

**Normalization: transforms.Normalize((0.5,), (0.5,)).** Rescales pixel values from [0, 1] to [-1, 1]. Centering inputs around zero helps gradient flow through the network -- neurons in the middle of their activation range produce stronger gradients than those at the extremes.

**ReLU over sigmoid/tanh.** ReLU does not saturate for positive inputs, which means no vanishing gradients during backpropagation. It is also computationally cheaper -- a simple threshold vs exponential functions.

**5 epochs.** Training accuracy plateaus at ~98.2% by epoch 4. Epoch 5 shows marginal improvement (0.01%), indicating convergence. More epochs would risk overfitting without adding a regularizer.

---

## Project Structure

```
mnist_classification/
    mnist_classification.ipynb   # Full pipeline with training loop
    models/
        mnist_model.pth          # Trained weights (440 KB)
    data/
        MNIST/                   # Auto-downloaded dataset
    README.md
```

---

## Usage

**Train:**

```python
train_dataset, test_dataset = load_data()
train_loader, test_loader = create_data_loaders(train_dataset, test_dataset)
model = NeuralNetwork().to(device)
model = train_model(model, train_loader, epochs=5)
save_model(model)
```

**Predict:**

```python
model = load_model()
image, label = test_dataset[422]
predicted_class, confidence = predict(model, image)
# Output: Predicted digit: 2, Confidence: 0.9998
```

---

## Dependencies

- Python 3.x
- PyTorch
- torchvision
- numpy
- matplotlib

---

## What This Demonstrates

- Manual training loop with forward pass, backpropagation, and parameter updates
- Proper train/eval mode switching to handle batch normalization and dropout correctly
- Model serialization via state_dict (saves weights only, not architecture -- portable and lightweight)
- Batch processing with DataLoader for memory-efficient training on 60,000 images
- Baseline establishment before reaching for more complex architectures

---

