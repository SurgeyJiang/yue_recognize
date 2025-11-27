# Cantonese ASR with Whisper

A Python implementation for Cantonese Automatic Speech Recognition (ASR) using the Whisper model fine-tuned for Cantonese.

## Features

- **Cantonese Speech Recognition**: Fine-tuned Whisper model specifically for Cantonese language
- **Dataset Support**: Compatible with Mozilla Common Voice Cantonese dataset
- **Performance Metrics**: Calculates Word Error Rate (WER) and Character Error Rate (CER)
- **Batch Processing**: Supports both small-scale testing and full dataset evaluation
- **Multiple Backends**: Uses torchaudio and librosa for audio loading with fallback support

## Requirements

```bash
pip install torch torchaudio transformers datasets librosa numpy pandas