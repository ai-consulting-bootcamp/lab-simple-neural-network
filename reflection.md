# Lab Reflection – Simple Neural Network

Author: Isata Dionne Koroma

## 1. Neural Network Basics

A neural network consists of an input layer, hidden
layers, an output layer, weights, biases and
activation functions.

In my image classification model, the input contained
3,072 pixel values. The hidden layers used ReLU
activation, while the output layer used sigmoid
activation to distinguish cats from dogs.

## 2. Training Process

During training, the neural network makes predictions,
calculates the loss and adjusts its weights through
backpropagation and optimization.

I used the Adam optimizer and binary cross-entropy.
The model gradually learned patterns from the
training images.

## 3. Hyperparameters

I experimented with the number of epochs, batch size
and number of neurons.

Increasing the number of neurons produced the best
validation accuracy of 59.80% among my experiments.

The selected model achieved a final test accuracy
of 61.20%.

This showed me that hyperparameter selection can
influence model performance, although more
experiments would be necessary to confirm the effect.

## 4. Pretrained Models

Pretrained models already contain learned patterns.
They can reduce training time, computational costs
and the amount of training data required.

For audio classification, I used a pretrained
Wav2Vec2 transformer without training it from scratch.

Training from scratch may be appropriate when
existing models are unsuitable for a specialized
task and sufficient data and computing resources
are available.

## 5. Different Data Types

Images are represented by pixel values, while audio
is represented by sequences of waveform samples.

My image classifier used flattened RGB images.
The audio classifier processed waveforms at 16 kHz.

Both models learn numerical patterns, but their
architectures and preprocessing requirements differ.

## 6. Model Understanding

Image models learn statistical patterns associated
with colors, shapes, textures and other visual features.

Audio transformers learn acoustic and temporal
patterns associated with speech and customer intents.

My audio model correctly classified five out of
six selected recordings, achieving a sample accuracy
of 83.33%.

These models do not understand information in the
same way humans do. They identify learned patterns
and generate predictions based on their training.

# Part 2 – Step 4: Understanding How Models Learn

## 1. Teaching Models to See (Images)

The neural network learned to distinguish dogs from
cats by comparing its predictions with the actual
labels and adjusting its weights through backpropagation.

It may have learned patterns related to colors,
textures, shapes and combinations of pixel values.
The model's learned features were not directly visualized.

Flattening converted each 32 x 32 RGB image into
a vector of 3,072 numerical values.

This allowed a dense neural network to process
the images. However, the model no longer had an
explicit two-dimensional spatial structure.
It became harder to learn relationships between
neighboring pixels and local visual features.

## 2. Teaching Models to Understand (Audio)

Unlike images, audio consists of waveform samples
that change over time.

The pretrained transformer learned acoustic
representations, speech patterns and temporal
relationships. These representations support
the classification of spoken customer intents.

Using a pretrained model reduced the computational
resources, training time and data requirements.

This was particularly important because my
Intel-based MacBook had hardware and software
compatibility limitations.

## 3. Transfer Learning

Transfer learning allows knowledge acquired during
one training task to support a related task.

A pretrained speech model can reuse learned acoustic
representations and adapt them to intent classification
through fine-tuning.

This is similar to humans applying previously
acquired knowledge to new situations.

However, the selected Wav2Vec2 model was already
fine-tuned for MInDS-14. Therefore, my evaluation
does not demonstrate generalization to an entirely
independent dataset.

## 4. Model Architecture

The image classifier used dense layers because
it was designed as a simple neural network for
fixed-size numerical input.

The audio classifier used a Wav2Vec2 architecture
with convolutional feature extraction and transformer
layers to process sequential audio information.

Transformers use attention mechanisms to capture
relationships between different positions within
a sequence.

Convolutional layers use shared filters to detect
local patterns, such as edges and textures in images.

Transformer layers use attention to capture
contextual relationships, including dependencies
between more distant positions.

Different architectures are suitable for different
data structures and classification tasks.
