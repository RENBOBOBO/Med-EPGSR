#!/usr/bin/env python3
"""Generate random sample weights with the same distribution as EPGSR weights.
Used for the Random Reweighting ablation experiment."""
import argparse
import torch
import numpy as np

def main():
    parser = argparse.ArgumentParser(description="Randomize EPGSR weights for ablation")
    parser.add_argument("--input-weights", required=True, help="EPGSR weights .pt file")
    parser.add_argument("--output-weights", required=True, help="Randomized weights output")
    args = parser.parse_args()

    weights = torch.load(args.input_weights, map_location="cpu")
    if isinstance(weights, torch.Tensor):
        weights = weights.numpy()
    else:
        weights = np.array(weights)

    # Shuffle: keep same distribution, randomize which sample gets which weight
    np.random.seed(42)
    shuffled = np.random.permutation(weights).astype(np.float32)
    torch.save(torch.tensor(shuffled), args.output_weights)
    print(f"Randomized weights saved to {args.output_weights}")

if __name__ == "__main__":
    main()
