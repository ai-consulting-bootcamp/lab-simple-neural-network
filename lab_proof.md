# Lab Proof: Build a Simple Neural Network (Extra)

**Author:** Armand de Beer · **Date:** 4 Dec 2026 · **Notebook:** [`nn_lab.ipynb`](./nn_lab.ipynb) · **Saved model:** [`saved_models/`](./saved_models/)

## 1. Goal and artifacts
- **Part 1:** build, train, evaluate, save and reload a dense neural network that tells cats from dogs (CIFAR-10, classes 3 and 5), with a test accuracy above 60%.
- **Part 2:** use a pre-trained transformer on real audio (PolyAI MINDS-14, bank customer calls) and compare its output with the truth.
- **Artifacts:** `nn_lab.ipynb` (all code and outputs), `saved_models/cat_dog_model.keras`, `saved_models/cat_dog.weights.h5`.

## 2. Workflow
1. Environment: conda env `nn_lab` on Python 3.12, with TensorFlow 2.22.0 on CPU (GPU: []).
2. Data: filtered CIFAR-10 to cats and dogs, giving train (10000, 32, 32, 3) and test (2000, 32, 32, 3), balanced 5000/5000. Pixels were scaled to 0–1 and each image flattened to 3072 values.
3. Model: Dense(128, relu), then Dense(64, relu), then Dense(1, sigmoid), for 401,665 parameters (393,344 + 8,256 + 65). Optimizer adam, loss binary_crossentropy.
4. Training: 10 epochs, batch size 32, validation split 0.2.
5. Evaluation on 2,000 unseen test images.
6. Export: saved as `.keras` and `.weights.h5`, then reloaded and re-evaluated.
7. Experiments: a `run_experiment` helper (seed 42) compared six settings.
8. Part 2: loaded MINDS-14 (en-US) and transcribed sample calls with Whisper Tiny, comparing the result with the real transcript and intent.

## 3. One run with evidence
**Part 1, baseline model.**
- Training ended at train accuracy 0.615 and validation accuracy 0.59; epoch 1 was at 0.548 and 0.549.
- Test accuracy **0.612** with test loss 0.66, which **passes the 60% target**.
- The reloaded model scored 0.612 again (`Same accuracy: True`), proving the export works.

**Experiments (Step 7):**

| Experiment | Train acc | Val acc | Test acc | Time |
|---|---|---|---|---|
| baseline | 0.613 | 0.578 | 0.581 | 3.6 s |
| deeper [256, 128, 64] | 0.624 | 0.588 | 0.599 | 6.4 s |
| high_lr 0.01 | 0.601 | 0.576 | 0.592 | 3.5 s |
| big_batch 128 | 0.613 | 0.600 | 0.614 | 2.0 s |
| tanh | 0.591 | 0.558 | 0.575 | 3.6 s |
| more_epochs 20 | 0.648 | 0.604 | **0.619** | 7.6 s |

**Part 2, input and output.** Dataset `PolyAI/minds14`: 563 recordings and 14 intents.

| Sample | True intent | Real transcript | Whisper Tiny output |
|---|---|---|---|
| 0 | joint_account | I would like to set up a joint account with my partner | I would like to set up a joint account with my partner. How do I proceed with doing that? |
| 100 | pay_bill | hi I have a bill to pay | I have a bill to pay. |
| 200 | app_error | I'm hoping you can help me I can't access my account it just says that the app is being serviced | Hi, I'm hoping you can help me. I can't access my account. It just says that the app is being serviced. |

All three transcripts carry the words that identify the intent. Whisper even heard *more* of the call than the dataset's transcript, as in sample 0.

## 4. Final output
- A cat-vs-dog classifier with **61.2% test accuracy**, saved and reloadable.
- The best setting found was 20 epochs (61.9% test), and batch 128 was the fastest stable one (61.4% in 2.0 s).
- A working pre-trained speech pipeline on real bank calls.

## 5. Failures and limitations
- **Flattening loses spatial information.** A dense network sees 3072 unrelated numbers and doesn't know which pixels are neighbours, so accuracy stays around 60%. A CNN would do far better.
- **Random variance.** The baseline scored 0.612 in the first run but 0.581 in the experiment run: same settings, different random starting weights.
- **Overfitting.** With 20 epochs, train accuracy (0.648) pulls ahead of validation accuracy (0.604).
- **Python 3.14 is not supported by TensorFlow.** Fixed by making the conda env `nn_lab` on Python 3.12.
- **The `datasets` library wanted torchcodec to decode audio.** Fixed with `Audio(decode=False)` and loading the bytes with `librosa` at 16 kHz.
- **Disk space and download hangs.** The suggested MINDS-14 intent classifier (`anton-l/xtreme_s_xlsr_300m_minds14`) is 1.26 GB, but the Mac had only about 300 MB free, and Hugging Face downloads hung at 0 bytes. I freed caches and switched to **Whisper Tiny (151 MB)**, downloaded straight into `whisper-tiny/`, which is git-ignored because it's too big for GitHub.
- **Substitution.** Whisper does speech-to-text, not direct intent classification. The intent is read from the transcript rather than predicted as a label. That intent classifier was also fine-tuned on MINDS-14 itself, so its accuracy here would have been inflated anyway.

## 6. Reusable rule
Check disk space and model size **before** pulling a pre-trained model, and pick the smallest model that answers the question. If a Hugging Face download sits at 0 bytes, set `HF_HUB_DISABLE_XET=1` and restart the kernel, or download the files directly into a local folder and point the pipeline at it.

## 7. Reflection (Part 2, Step 4)
**1. Teaching models to see.**
- The network learned by adjusting 401,665 weights to reduce its error over 10 passes through the data.
- With flattened pixels, it mostly picks up overall colour and brightness patterns and rough textures, not real shapes like ears or snouts.
- Flattening works because every pixel is still a number the network can weight. But it throws away which pixels sit next to each other, and that's exactly where edges and shapes live.

**2. Teaching models to understand audio.**
- Audio is a sequence over time: 16,000 values per second, of varying length. An image, by contrast, is a fixed 2D grid.
- Meaning in audio depends on order and context.
- Whisper was trained on about 680,000 hours of speech, so it learned how sounds map to words across accents, noise and phone audio.
- We use pre-trained models because training that from scratch would take huge data, compute and money. Downloading 151 MB takes seconds.

**3. Transfer learning.**
- Whisper never trained on these bank calls, yet it transcribes them almost perfectly.
- What transferred is general knowledge of speech sounds, vocabulary and grammar, which applies to any English call.
- It's like a person who learned English in general and then understands a bank call they've never heard before.

**4. Model architecture.**
- The image model is a plain stack of dense layers on a fixed-size input.
- The audio model is a transformer encoder-decoder built for sequences.
- Transformers use attention, so each moment of audio or each word can look at every other one. That captures context over long sequences.
- Convolutional layers slide small filters over neighbouring pixels to find local patterns like edges. Transformer layers instead compare every position with every other position.
