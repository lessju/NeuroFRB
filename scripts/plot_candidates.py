#!/usr/bin/env python3
"""
Plot FRB candidate .cand files from your SDG pipeline.
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd


def read_cand_file(path):
    """Read Heimdall-style .cand file into a pandas DataFrame."""
    cols = ['snr', 'sample_number', 'time_s', 'boxcar_log2', 'dm_idx', 'dm',
            'members', 'first_sample', 'last_sample']
    df = pd.read_csv(path, sep='\t', header=None, names=cols, comment='#')
    return df


def plot_candidates(df, figsize=(15, 12), savefig=None):
    """Generate diagnostic plots for candidate statistics."""
    fig, axes = plt.subplots(2, 3, figsize=figsize)

    # 1. SNR histogram
    axes[0, 0].hist(df.snr, bins=50, log=True, alpha=0.7, edgecolor='black')
    axes[0, 0].set_xlabel('SNR')
    axes[0, 0].set_ylabel('Count (log)')
    axes[0, 0].set_title(f'SNR Distribution (N={len(df):,} candidates)')
    axes[0, 0].axvline(df.snr.median(), color='red', ls='--', label=f'Median: {df.snr.median():.1f}')
    axes[0, 0].legend()

    # 2. DM histogram
    axes[0, 1].hist(df.dm, bins=50, log=True, alpha=0.7, edgecolor='black')
    axes[0, 1].set_xlabel('DM (pc/cm³)')
    axes[0, 1].set_ylabel('Count (log)')
    axes[0, 1].set_title('DM Distribution')

    # 3. Members histogram
    axes[0, 2].hist(df.members, bins=20, log=True, alpha=0.7, edgecolor='black')
    axes[0, 2].set_xlabel('Members')
    axes[0, 2].set_ylabel('Count (log)')
    axes[0, 2].set_title('Cluster Size Distribution')

    # 4. SNR vs DM scatter
    scatter = axes[1, 0].scatter(df.dm, df.snr, c=df.members, s=1, cmap='viridis', alpha=0.6)
    axes[1, 0].set_xlabel('DM (pc/cm³)')
    axes[1, 0].set_ylabel('SNR')
    axes[1, 0].set_title('SNR vs DM (colored by members)')
    plt.colorbar(scatter, ax=axes[1, 0], label='Members')

    # 5. SNR vs sample number
    axes[1, 1].scatter(df.sample_number, df.snr, c=df.dm_idx, s=1, cmap='plasma', alpha=0.6)
    axes[1, 1].set_xlabel('Sample Number')
    axes[1, 1].set_ylabel('SNR')
    axes[1, 1].set_title('SNR vs Time (colored by DM index)')
    plt.colorbar(scatter, ax=axes[1, 1], label='DM Index')

    # 6. Duration vs SNR
    df['duration'] = df.last_sample - df.first_sample
    axes[1, 2].scatter(df.snr, df.duration, c=df.members, s=10, alpha=0.7, cmap='coolwarm')
    axes[1, 2].set_xlabel('SNR')
    axes[1, 2].set_ylabel('Duration (samples)')
    axes[1, 2].set_title('Duration vs SNR')
    plt.colorbar(scatter, ax=axes[1, 2], label='Members')

    plt.tight_layout()

    if savefig:
        plt.savefig(savefig, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {savefig}")

    plt.show()

    # Print summary statistics
    print("\n=== Candidate Summary ===")
    print(f"Total candidates: {len(df):,}")
    print(f"SNR: {df.snr.min():.1f} - {df.snr.max():.1f} (median {df.snr.median():.1f})")
    print(f"DM: {df.dm.min():.1f} - {df.dm.max():.1f}")
    print(f"Members: {df.members.min()} - {df.members.max()} (median {df.members.median():.0f})")
    print(f"Duration: {df.duration.min()} - {df.duration.max()} samples (median {df.duration.median():.0f})")
    print(f"Peak density: {len(df) / (df.sample_number.max() - df.sample_number.min() + 1):.1f} per sample")

    # Top 10 candidates
    print("\n=== Top 10 by SNR ===")
    top10 = df.nlargest(10, 'snr')[['snr', 'dm', 'members', 'duration', 'sample_number']]
    print(top10.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Plot FRB candidate .cand files")
    parser.add_argument("--cand_file", default='results/filterbank_run/output_cand_dm_1000', help="Input .cand file path")
    parser.add_argument("--savefig", "-s", help="Save plot to this file")
    args = parser.parse_args()

    df = read_cand_file(args.cand_file)
    if len(df) == 0:
        print("No candidates found in file.")
        return

    plot_candidates(df, savefig=args.savefig)


if __name__ == "__main__":
    main()