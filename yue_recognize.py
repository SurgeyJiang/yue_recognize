import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import torchaudio
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from datasets import load_dataset
import numpy as np
import librosa

# Load dataset
dataset = load_dataset('csv',
                       data_files={
                           'train': '/backup2/project/yue_data/cv-corpus-23.0-2025-09-05/yue/train.tsv',
                           'validation': '/backup2/project/yue_data/cv-corpus-23.0-2025-09-05/yue/dev.tsv',
                           'test': '/backup2/project/yue_data/cv-corpus-23.0-2025-09-05/yue/test.tsv'
                       },
                       delimiter='\t')

print("Dataset loaded")
print(dataset["train"][0])

# Load Whisper-small-cantonese model and processor
print("Loading Whisper-small-cantonese model...")
processor = WhisperProcessor.from_pretrained("alvanlii/whisper-small-cantonese")
model = WhisperForConditionalGeneration.from_pretrained("alvanlii/whisper-small-cantonese")

# Move model to GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
print(f"Model loaded on {device}")

# Define data directory
data_dir = "/backup2/project/yue_data/cv-corpus-23.0-2025-09-05/yue"


def load_audio_file(file_path, target_sr=16000):
    """Load audio file"""
    try:
        # Try using torchaudio
        waveform, sample_rate = torchaudio.load(file_path)

        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # Resample to target sample rate
        if sample_rate != target_sr:
            resampler = torchaudio.transforms.Resample(sample_rate, target_sr)
            waveform = resampler(waveform)

        return waveform.squeeze().numpy(), target_sr
    except Exception as e:
        print(f"torchaudio loading failed: {e}, trying librosa")
        try:
            # If torchaudio fails, use librosa
            waveform, sample_rate = librosa.load(file_path, sr=target_sr)
            return waveform, sample_rate
        except Exception as e2:
            print(f"librosa loading also failed: {e2}")
            return None, None


def transcribe_audio(audio_array, sample_rate=16000):
    """Transcribe audio using Whisper"""
    try:
        # Process audio input
        input_features = processor(
            audio_array,
            sampling_rate=sample_rate,
            return_tensors="pt"
        ).input_features.to(device)

        # Generate transcription
        with torch.no_grad():
            predicted_ids = model.generate(input_features)

        # Decode transcription result
        transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

        return transcription
    except Exception as e:
        print(f"Transcription failed: {e}")
        return None


# Test a few samples
print("\nStarting speech recognition test...")
print("=" * 50)

# Test first 5 samples
for i in range(min(5, len(dataset["train"]))):
    try:
        sample = dataset["train"][i]

        # Build complete audio file path
        audio_path = os.path.join(data_dir, "clips", sample["path"])

        print(f"\nSample {i + 1}:")
        print(f"Audio file: {audio_path}")

        # Check if file exists
        if not os.path.exists(audio_path):
            print(f"File does not exist: {audio_path}")
            continue

        # Load audio
        audio_array, sample_rate = load_audio_file(audio_path)

        if audio_array is None:
            print("Audio loading failed")
            continue

        print(f"Audio duration: {len(audio_array) / sample_rate:.2f} seconds")

        # Get ground truth text (if exists)
        ground_truth = sample.get("sentence", "N/A")
        print(f"Ground truth: {ground_truth}")

        # Perform speech recognition
        transcription = transcribe_audio(audio_array, sample_rate)

        if transcription is None:
            print("Recognition failed")
            continue

        print(f"Recognition result: {transcription}")

        # Calculate character accuracy (if ground truth is available)
        if ground_truth != "N/A":
            # Simple character-level comparison
            gt_chars = set(ground_truth.replace(" ", ""))
            pred_chars = set(transcription.replace(" ", ""))
            common_chars = gt_chars.intersection(pred_chars)
            char_accuracy = len(common_chars) / len(gt_chars) if gt_chars else 0
            print(f"Character accuracy: {char_accuracy:.2%}")

        print("-" * 30)

    except Exception as e:
        print(f"Error processing sample {i + 1}: {e}")
        continue


# Batch test function
def batch_transcribe(dataset_split, num_samples=10):
    """Batch transcribe multiple samples"""
    results = []

    for i in range(min(num_samples, len(dataset_split))):
        try:
            sample = dataset_split[i]

            # Build complete audio file path
            audio_path = os.path.join(data_dir, "clips", sample["path"])

            # Check if file exists
            if not os.path.exists(audio_path):
                print(f"File does not exist: {audio_path}")
                continue

            # Load audio
            audio_array, sample_rate = load_audio_file(audio_path)

            if audio_array is None:
                print(f"Sample {i} audio loading failed")
                continue

            transcription = transcribe_audio(audio_array, sample_rate)

            if transcription is None:
                print(f"Sample {i} recognition failed")
                continue

            result = {
                "index": i,
                "file": sample["path"],
                "duration": len(audio_array) / sample_rate,
                "ground_truth": sample.get("sentence", "N/A"),
                "prediction": transcription
            }
            results.append(result)

        except Exception as e:
            print(f"Sample {i} processing failed: {e}")
            continue

    return results


# Perform batch test
print("\nPerforming batch recognition test...")
batch_results = batch_transcribe(dataset["train"], num_samples=10)

# Print batch results
print("\nBatch recognition results:")
print("=" * 50)
for result in batch_results:
    print(f"\nSample {result['index']}:")
    print(f"Duration: {result['duration']:.2f}s")
    print(f"Ground truth: {result['ground_truth']}")
    print(f"Recognition: {result['prediction']}")


# Calculate performance metrics (optional)
def calculate_wer(ground_truth, prediction):
    """Calculate Word Error Rate (simplified version)"""
    # Here you can use more accurate WER calculation libraries like jiwer
    gt_words = ground_truth.split()
    pred_words = prediction.split()

    # Simple word matching (in practice should use dynamic programming for edit distance)
    correct = sum(1 for gt, pred in zip(gt_words, pred_words) if gt == pred)
    total = max(len(gt_words), len(pred_words))

    return 1 - (correct / total) if total > 0 else 1.0


print("\nPerformance statistics:")
print("=" * 30)
if 'batch_results' in locals() and batch_results:
    valid_results = [r for r in batch_results if r["ground_truth"] != "N/A"]
    if valid_results:
        total_wer = 0
        for result in valid_results:
            wer = calculate_wer(result["ground_truth"], result["prediction"])
            total_wer += wer

        avg_wer = total_wer / len(valid_results)
        print(f"Average Word Error Rate (WER): {avg_wer:.2%}")
        print(f"Successfully processed samples: {len(valid_results)}/{len(batch_results)}")
    else:
        print("No valid samples available for evaluation")
else:
    print("Batch recognition produced no results")


# Test entire test set
def test_entire_test_set():
    """Test the entire test set"""
    print("\nStarting entire test set evaluation...")
    print("=" * 60)

    test_results = []
    total_samples = len(dataset["test"])

    for i in range(total_samples):
        try:
            if i % 100 == 0:  # Print progress every 100 samples
                print(f"Processing progress: {i}/{total_samples} ({i / total_samples * 100:.1f}%)")

            sample = dataset["test"][i]

            # Build complete audio file path
            audio_path = os.path.join(data_dir, "clips", sample["path"])

            # Check if file exists
            if not os.path.exists(audio_path):
                print(f"File does not exist: {audio_path}")
                continue

            # Load audio
            audio_array, sample_rate = load_audio_file(audio_path)

            if audio_array is None:
                print(f"Sample {i} audio loading failed")
                continue

            # Perform speech recognition
            transcription = transcribe_audio(audio_array, sample_rate)

            if transcription is None:
                print(f"Sample {i} recognition failed")
                continue

            # Save result
            result = {
                "index": i,
                "file": sample["path"],
                "duration": len(audio_array) / sample_rate,
                "ground_truth": sample.get("sentence", "N/A"),
                "prediction": transcription
            }
            test_results.append(result)

        except Exception as e:
            print(f"Sample {i} processing failed: {e}")
            continue

    return test_results


# Calculate more accurate Word Error Rate (WER)
def calculate_wer(ground_truth, prediction):
    """Calculate Word Error Rate - using edit distance"""
    # Split sentences into words
    gt_words = ground_truth.split()
    pred_words = prediction.split()

    # Calculate edit distance
    n, m = len(gt_words), len(pred_words)

    # Create edit distance matrix
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    # Initialize matrix
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    # Fill matrix
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if gt_words[i - 1] == pred_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(
                    dp[i - 1][j] + 1,  # deletion
                    dp[i][j - 1] + 1,  # insertion
                    dp[i - 1][j - 1] + 1  # substitution
                )

    # Calculate WER
    wer = dp[n][m] / max(n, 1)  # prevent division by zero
    return wer


# Calculate Character Error Rate (CER)
def calculate_cer(ground_truth, prediction):
    """Calculate Character Error Rate"""
    gt_chars = list(ground_truth.replace(" ", ""))
    pred_chars = list(prediction.replace(" ", ""))

    n, m = len(gt_chars), len(pred_chars)

    # Create edit distance matrix
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    # Initialize matrix
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    # Fill matrix
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if gt_chars[i - 1] == pred_chars[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(
                    dp[i - 1][j] + 1,  # deletion
                    dp[i][j - 1] + 1,  # insertion
                    dp[i - 1][j - 1] + 1  # substitution
                )

    # Calculate CER
    cer = dp[n][m] / max(n, 1)  # prevent division by zero
    return cer


# Test entire test set
print(f"Test set size: {len(dataset['test'])} samples")
test_results = test_entire_test_set()

# Calculate overall performance metrics
print("\n" + "=" * 60)
print("Test Set Overall Performance Statistics:")
print("=" * 60)

if test_results:
    valid_results = [r for r in test_results if r["ground_truth"] != "N/A"]

    print(f"Total samples: {len(dataset['test'])}")
    print(f"Successfully processed samples: {len(test_results)}")
    print(f"Valid samples: {len(valid_results)}")

    if valid_results:
        # Calculate average metrics
        total_wer = 0
        total_cer = 0
        total_duration = 0

        # Save some samples for error analysis
        high_wer_samples = []  # High error rate samples
        perfect_matches = []  # Perfect match samples

        for result in valid_results:
            wer = calculate_wer(result["ground_truth"], result["prediction"])
            cer = calculate_cer(result["ground_truth"], result["prediction"])

            total_wer += wer
            total_cer += cer
            total_duration += result["duration"]

            # Collect high error rate samples for analysis
            if wer > 0.7:  # WER greater than 70%
                high_wer_samples.append(result)
            elif wer == 0:  # Perfect match
                perfect_matches.append(result)

        avg_wer = total_wer / len(valid_results)
        avg_cer = total_cer / len(valid_results)
        avg_duration = total_duration / len(valid_results)

        print(f"Average Word Error Rate (WER): {avg_wer:.2%}")
        print(f"Average Character Error Rate (CER): {avg_cer:.2%}")
        print(f"Average audio duration: {avg_duration:.2f} seconds")
        print(f"Total audio duration: {total_duration:.2f} seconds")
        print(f"Perfect match samples: {len(perfect_matches)}")
        print(f"High error rate samples (WER>70%): {len(high_wer_samples)}")

        # Display some high error rate samples for analysis
        if high_wer_samples:
            print("\nHigh error rate sample examples (first 5):")
            print("-" * 50)
            for i, sample in enumerate(high_wer_samples[:5]):
                wer = calculate_wer(sample["ground_truth"], sample["prediction"])
                print(f"Sample {sample['index']}:")
                print(f"  Ground truth: {sample['ground_truth']}")
                print(f"  Prediction: {sample['prediction']}")
                print(f"  WER: {wer:.2%}")
                print()

        # Display some perfect match samples
        if perfect_matches:
            print(f"\nPerfect match sample examples (first 5):")
            print("-" * 50)
            for i, sample in enumerate(perfect_matches[:5]):
                print(f"Sample {sample['index']}: {sample['ground_truth']}")

        # Save detailed results to file
        output_file = "test_set_results.txt"
        with open(output_file, "w", encoding="utf-8") as f:
            f.write("Test Set Recognition Results Details\n")
            f.write("=" * 50 + "\n")
            f.write(f"Total samples: {len(dataset['test'])}\n")
            f.write(f"Successfully processed samples: {len(test_results)}\n")
            f.write(f"Valid samples: {len(valid_results)}\n")
            f.write(f"Average WER: {avg_wer:.2%}\n")
            f.write(f"Average CER: {avg_cer:.2%}\n")
            f.write(f"Average audio duration: {avg_duration:.2f} seconds\n\n")

            f.write("Detailed results:\n")
            f.write("-" * 50 + "\n")
            for result in test_results:
                f.write(f"Sample {result['index']}:\n")
                f.write(f"  File: {result['file']}\n")
                f.write(f"  Duration: {result['duration']:.2f}s\n")
                f.write(f"  Ground truth: {result['ground_truth']}\n")
                f.write(f"  Prediction: {result['prediction']}\n")

                if result["ground_truth"] != "N/A":
                    wer = calculate_wer(result["ground_truth"], result["prediction"])
                    cer = calculate_cer(result["ground_truth"], result["prediction"])
                    f.write(f"  WER: {wer:.2%}, CER: {cer:.2%}\n")
                f.write("\n")

        print(f"\nDetailed results saved to: {output_file}")

    else:
        print("No valid samples available for evaluation")
else:
    print("Test set processing produced no results")

# Optional: Save results to CSV file
if test_results:
    import pandas as pd

    # Convert to DataFrame
    df_results = pd.DataFrame(test_results)

    # Calculate WER and CER
    df_results["WER"] = df_results.apply(
        lambda row: calculate_wer(row["ground_truth"], row["prediction"]) if row["ground_truth"] != "N/A" else None,
        axis=1
    )
    df_results["CER"] = df_results.apply(
        lambda row: calculate_cer(row["ground_truth"], row["prediction"]) if row["ground_truth"] != "N/A" else None,
        axis=1
    )

    # Save to CSV
    csv_file = "test_set_results.csv"
    df_results.to_csv(csv_file, index=False, encoding="utf-8-sig")
    print(f"CSV format results saved to: {csv_file}")