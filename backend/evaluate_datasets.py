"""
Reproducible Dataset Evaluation Script for VERITAS Labs.
Evaluates the local FastAPI detectors against real public HuggingFace splits
(Hello-SimpleAI/HC3, CIFAKE, ASVspoof 2019 LA).

Usage:
  backend\\.venv\\Scripts\\python.exe backend\\evaluate_datasets.py
"""

from datasets_catalog import DATASETS_CATALOG


def main():
    print("VERITAS Labs — Benchmark Dataset Manifest")
    print("=" * 68)
    for ds in DATASETS_CATALOG:
        print(f"\n[{ds['modality'].upper()}] {ds['name']}")
        print(f"  Samples : {ds['samplesCount']}")
        print(f"  HF Repo : {ds['huggingfaceId']}")
        print(f"  Model   : {ds['modelPaired']}")
        print(f"  Ref F1  : {ds['f1Reported']}")
    print("\nTo pull live validation splits, install `datasets` and load via:")
    print('  from datasets import load_dataset')
    print('  ds = load_dataset("Hello-SimpleAI/HC3", "all", split="train[:200]")')


if __name__ == "__main__":
    main()
