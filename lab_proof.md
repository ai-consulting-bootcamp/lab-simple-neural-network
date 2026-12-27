# Lab Proof – Simple Neural Network

**Author:** Isata Dionne Koroma

## 1. Objective

Build, train and evaluate a simple neural network
for image classification and use a pretrained
transformer for audio intent classification.

## 2. Part 1 – Image Classification

Dataset: CIFAR-10, filtered for cats and dogs.

- Training dataset: 10,000 images
- Test dataset: 2,000 images
- Image dimensions: 32 x 32 x 3
- Flattened input: 3,072 features
- Pixel normalization: 0 to 1
- Optimizer: Adam
- Loss: Binary cross-entropy

### Execution

Activate the neural-network Conda environment
and run:

    python dog_cat_classifier.py

### Experimental Results

| Experiment | Validation Accuracy |
|---|---:|
| Baseline | 56.80% |
| Fewer epochs | 55.25% |
| Larger batch | 59.60% |
| More neurons | 59.80% |

The configuration with more neurons was selected
based on validation accuracy.

### Final Selected Model

- Test accuracy: 61.20%
- Test loss: 0.6552
- Correct test predictions: 1,224 out of 2,000

The baseline model was successfully saved and
reloaded, with matching evaluation accuracy.

### Evidence

- [Python implementation](dog_cat_classifier.py)
- [Sample images](sample_images.png)
- [Baseline training history](training_history.png)
- [Baseline predictions](sample_predictions.png)
- [Experiment results](experiment_results.csv)
- [Saved models](saved_models/)
- [Image requirements](requirements-image.txt)

## 3. Part 2 – Audio Classification

Dataset: PolyAI/MInDS-14, en-AU.

- Available recordings: 654
- Sampling rate: 16,000 Hz
- Intent categories: 14
- Model: Pretrained Wav2Vec2
- Runtime: ONNX Runtime 1.18.1
- Device: CPU

A quantized ONNX version of the original model
was used for compatibility with the Intel MacBook.

### Execution

Select the audio-classification Jupyter kernel
and execute the notebook cells in order.

### Results

First sample:

- Actual intent: pay_bill
- Predicted intent: pay_bill
- Confidence: 97.92%
- Correct prediction: True

Multiple sample evaluation:

- Evaluated samples: 6
- Correct predictions: 5
- Incorrect predictions: 1
- Sample accuracy: 83.33%

Sample 500 was incorrectly classified as app_error
instead of latest_transactions.

### Evidence

- [Audio notebook](transformer_audio.ipynb)
- [Audio results](audio_classification_results.csv)
- [Audio requirements](requirements-audio.txt)

## 4. Technical Challenges and Solutions

The Intel-based MacBook required compatible
versions of several Python libraries.

Challenges included:

- TensorFlow installation restrictions
- Keras model serialization errors
- PyTorch version availability
- LLVMlite compilation failure
- NumPy and PyArrow compatibility conflicts

Solutions included separate Conda environments,
Python 3.11, pinned package versions and the use
of a quantized ONNX transformer model.

## 5. Limitations

Flattening images reduces the explicit spatial
structure available to a dense neural network.

The image test set was evaluated during development,
which limits its use as a completely untouched
final benchmark.

The audio evaluation included only six samples
from the training split. It does not establish
generalization to unseen recordings.

Confidence scores are not guarantees of correctness.

## 6. Reusable Learning

Use separate environments when libraries have
conflicting dependencies.

Verify imports before running a model.

Change one hyperparameter at a time and select
models using validation performance.

Record actual results, limitations and failed
predictions rather than reporting accuracy alone.

## 7. Reflection

[Answers to the six reflection questions](reflection.md)
