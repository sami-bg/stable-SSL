#!/usr/bin/env python
"""Benchmark script comparing RoundRobin vs MultiViewTransform data loading approaches.

This script compares two approaches:
1. Round-robin: Uses RoundRobinMultiViewTransform with RepeatedRandomSampler (loads same image multiple times)
2. MultiViewTransform: Loads each image once, applies multiple transforms (more memory efficient)

The script automatically tests multiple batch sizes and shows performance metrics.

Usage:
    python benchmarks/data_loader/benchmark_data_loading.py
    python benchmarks/data_loader/benchmark_data_loading.py --batch-sizes 256 1024
    python benchmarks/data_loader/benchmark_data_loading.py --dataset synthetic --device cpu
    python benchmarks/data_loader/benchmark_data_loading.py --dataset clane9/imagenet-100
"""

import time
import sys
from pathlib import Path
import argparse
import torch
import torch.utils.data
import numpy as np
from collections import defaultdict
import gc

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import stable_pretraining as spt
import stable_pretraining.data.pipeline as T
from stable_pretraining.data import transforms
from stable_pretraining.data.loader import PlanLoader
from stable_pretraining.data.sampler import RepeatedRandomSampler
from benchmarks.bench_helpers import (
    batch_image_counts,
    build_data,
    transfer_batch_tensors,
)
from benchmarks.utils import get_data_dir


def create_augmentation_pipeline():
    """Create a standard augmentation pipeline for benchmarking."""
    return transforms.Compose(
        transforms.RGB(),
        transforms.RandomResizedCrop((224, 224), scale=(0.08, 1.0)),
        transforms.ColorJitter(
            brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8
        ),
        transforms.RandomGrayscale(p=0.2),
        transforms.PILGaussianBlur(p=1.0),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToImage(**spt.data.static.ImageNet),
    )


def create_multiview_transform(n_views=2):
    """Create MultiViewTransform with n_views."""
    transform_list = [create_augmentation_pipeline() for _ in range(n_views)]
    return transforms.MultiViewTransform(transform_list)


def create_roundrobin_transform(n_views=2):
    """Create RoundRobinMultiViewTransform with n_views."""
    transform_list = [create_augmentation_pipeline() for _ in range(n_views)]
    return transforms.RoundRobinMultiViewTransform(transform_list)


def create_plan_augmentation_pipeline():
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    return T.Compose(
        T.RandomResizedCrop((224, 224), scale=(0.08, 1.0)),
        T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
        T.Grayscale(p=0.2),
        T.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0), p=1.0),
        T.Flip(p=0.5),
        T.Normalize(mean=mean, std=std),
    )


def create_plan_multiview_transform(n_views=2):
    branches = [create_plan_augmentation_pipeline() for _ in range(n_views)]
    return T.MultiView(branches)


class _MapDataset(torch.utils.data.Dataset):
    """Apply a torchvision-style transform to any map-style backend."""

    def __init__(self, dataset, transform=None):
        self._dataset = dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, idx: int):
        row = self._dataset[idx]
        sample = dict(row) if not isinstance(row, dict) else row
        if self.transform is not None:
            return self.transform(sample)
        return sample


def resolve_training_dataset(dataset_name: str, *, synthetic_size: int = 4096):
    """Return a map-style dataset for benchmarking (no download when ``synthetic``)."""
    if dataset_name == "synthetic":
        root = get_data_dir("benchmark_synthetic") / f"n{synthetic_size}"
        return build_data(root, synthetic_size).plain
    data_dir = get_data_dir("imagenet100")
    return spt.data.HFDataset(
        dataset_name,
        split="train",
        cache_dir=str(data_dir),
    )


def torch_training_dataset(dataset_name: str, transform, *, synthetic_size: int = 4096):
    if dataset_name == "synthetic":
        backend = resolve_training_dataset(dataset_name, synthetic_size=synthetic_size)
        return _MapDataset(backend, transform)
    data_dir = get_data_dir("imagenet100")
    return spt.data.HFDataset(
        dataset_name,
        split="train",
        cache_dir=str(data_dir),
        transform=transform,
    )


def benchmark_planloader_multiview_approach(
    dataset_name="synthetic",
    batch_size=64,
    n_views=2,
    num_workers=4,
    num_iterations=50,
    device="cuda",
    verbose=True,
    *,
    synthetic_size: int = 4096,
):
    if verbose:
        print("\n" + "=" * 60)
        print(f"PlanLoader + MultiView - Batch Size: {batch_size}")
        print("  - Fused decode + augmentation in PlanLoader")
        print(f"  - Applies {n_views} transforms per unique image")
        print("=" * 60)

    backend = resolve_training_dataset(dataset_name, synthetic_size=synthetic_size)
    loader = PlanLoader.from_dataset(
        backend,
        batch_size,
        transforms=create_plan_multiview_transform(n_views),
        workers=num_workers,
        shuffle=True,
        device=device,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )
    return benchmark_dataloader(
        loader, num_iterations, device, n_views, verbose=verbose
    )


def benchmark_multiview_approach(
    dataset_name="synthetic",
    batch_size=64,
    n_views=2,
    num_workers=4,
    num_iterations=50,
    device="cuda",
    verbose=True,
):
    """Benchmark the MultiViewTransform approach (used in benchmarks)."""
    if verbose:
        print("\n" + "=" * 60)
        print(f"MultiViewTransform - Batch Size: {batch_size}")
        print("  - Loads each image ONCE")
        print(f"  - Applies {n_views} transforms to create views")
        print("=" * 60)

    dataset = torch_training_dataset(dataset_name, create_multiview_transform(n_views))

    # Standard DataLoader with shuffle
    dataloader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=True,
        persistent_workers=num_workers > 0,
        shuffle=True,
        pin_memory=True,
    )

    return benchmark_dataloader(
        dataloader, num_iterations, device, n_views, verbose=verbose
    )


def benchmark_roundrobin_approach(
    dataset_name="synthetic",
    batch_size=64,
    n_views=2,
    num_workers=4,
    num_iterations=50,
    device="cuda",
    verbose=True,
):
    """Benchmark the RoundRobin approach with RepeatedRandomSampler."""
    if verbose:
        print("\n" + "=" * 60)
        print(f"RoundRobin - Batch Size: {batch_size}")
        print("  - Uses RepeatedRandomSampler to repeat indices")
        print("  - RoundRobinMultiViewTransform cycles through transforms")
        print("=" * 60)

    dataset = torch_training_dataset(dataset_name, create_roundrobin_transform(n_views))

    # Use RepeatedRandomSampler
    sampler = RepeatedRandomSampler(dataset, n_views=n_views)

    # DataLoader with custom sampler
    # Note: batch_size here is total augmented samples
    dataloader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=batch_size * n_views,
        sampler=sampler,
        num_workers=num_workers,
        drop_last=True,
        persistent_workers=num_workers > 0,
        pin_memory=True,
    )

    return benchmark_dataloader(
        dataloader, num_iterations, device, n_views, batch_size, verbose=verbose
    )


def benchmark_dataloader(
    dataloader,
    num_iterations,
    device,
    expected_views,
    unique_batch_size=None,
    verbose=True,
):
    """Common benchmarking logic for all dataloaders.

    Args:
        dataloader: The dataloader to benchmark
        num_iterations: Number of batches to test
        device: Device to test on (cuda/cpu)
        expected_views: Number of views expected (for MultiView approach)
        unique_batch_size: Actual number of unique images (for RepeatedSampler approaches)
        verbose: Whether to print progress
    """
    # Warmup
    if verbose:
        print("  Warming up...")
    dataloader_iter = iter(dataloader)
    for _ in range(min(5, num_iterations // 2)):
        batch = next(dataloader_iter)
        if device == "cuda":
            transfer_batch_tensors(batch, device, expected_views)
            torch.cuda.synchronize()

    # Reset iterator for actual benchmark
    dataloader_iter = iter(dataloader)

    # Metrics storage
    metrics = defaultdict(list)

    # Benchmark loop
    if verbose:
        print(f"  Running {num_iterations} iterations...")
    torch.cuda.synchronize() if device == "cuda" else None

    total_start = time.perf_counter()

    for i in range(num_iterations):
        # Time data loading
        iter_start = time.perf_counter()
        batch = next(dataloader_iter)
        load_time = time.perf_counter() - iter_start

        # Time GPU transfer
        transfer_start = time.perf_counter()
        if device == "cuda":
            transfer_batch_tensors(batch, device, expected_views)
            torch.cuda.synchronize()
        batch_size, total_samples = batch_image_counts(
            batch, expected_views, unique_batch_size=unique_batch_size
        )

        transfer_time = time.perf_counter() - transfer_start

        # Store metrics
        metrics["load_time"].append(load_time)
        metrics["transfer_time"].append(transfer_time)
        metrics["batch_size"].append(batch_size)
        metrics["total_samples"].append(total_samples)

        # Progress
        if verbose and (i + 1) % max(1, num_iterations // 5) == 0:
            print(f"    Iteration {i + 1}/{num_iterations}")

    total_time = time.perf_counter() - total_start

    # Calculate statistics
    results = {
        "total_time": total_time,
        "avg_load_time": np.mean(metrics["load_time"]),
        "std_load_time": np.std(metrics["load_time"]),
        "avg_transfer_time": np.mean(metrics["transfer_time"]),
        "std_transfer_time": np.std(metrics["transfer_time"]),
        "unique_images_per_second": np.sum(metrics["batch_size"]) / total_time,
        "avg_total_time": np.mean(metrics["load_time"])
        + np.mean(metrics["transfer_time"]),
    }

    # Print results
    if verbose:
        print("\n  Results:")
        print(
            f"    Load time: {results['avg_load_time'] * 1000:.2f}ms ± {results['std_load_time'] * 1000:.2f}ms"
        )
        print(
            f"    Transfer time: {results['avg_transfer_time'] * 1000:.2f}ms ± {results['std_transfer_time'] * 1000:.2f}ms"
        )
        print(f"    Total time per batch: {results['avg_total_time'] * 1000:.2f}ms")
        print(
            f"    Throughput: {results['unique_images_per_second']:.1f} unique images/s"
        )

    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark data loading approaches")
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[256, 1024],
        help="List of batch sizes to test (e.g., 256 1024)",
    )
    parser.add_argument(
        "--n-views", type=int, default=2, help="Number of augmented views per image"
    )
    parser.add_argument(
        "--num-workers", type=int, default=8, help="Number of data loading workers"
    )
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=20,
        help="Number of iterations to benchmark per batch size",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to benchmark on",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="synthetic",
        help=(
            "Training data source: 'synthetic' (default, no download) or a "
            "HuggingFace dataset id such as clane9/imagenet-100"
        ),
    )
    parser.add_argument(
        "--synthetic-size",
        type=int,
        default=4096,
        help="Number of JPEG rows when --dataset synthetic",
    )
    parser.add_argument(
        "--skip-planloader",
        action="store_true",
        help="Skip the PlanLoader + stable_datasets arm",
    )
    parser.add_argument(
        "--verbose", action="store_true", default=True, help="Print detailed progress"
    )

    args = parser.parse_args()

    # Check CUDA availability
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        args.device = "cpu"

    print("\n" + "=" * 70)
    print("DATA LOADING BENCHMARK: RoundRobin vs MultiView vs PlanLoader")
    print("=" * 70)
    print("Configuration:")
    print(f"  Dataset: {args.dataset}")
    print(f"  Batch sizes to test: {args.batch_sizes}")
    print(f"  Views per image: {args.n_views}")
    print(f"  Workers: {args.num_workers}")
    print(f"  Iterations per test: {args.num_iterations}")
    print(f"  Device: {args.device}")
    print("=" * 70)

    multiview_results = []
    roundrobin_results = []
    planloader_results = []

    # Test each batch size
    for batch_size in args.batch_sizes:
        print(f"\n{'=' * 70}")
        print(f"TESTING BATCH SIZE: {batch_size}")
        print(f"{'=' * 70}")

        # Clean up between runs
        gc.collect()
        torch.cuda.empty_cache() if args.device == "cuda" else None

        # Benchmark MultiViewTransform
        common = dict(
            dataset_name=args.dataset,
            batch_size=batch_size,
            n_views=args.n_views,
            num_workers=args.num_workers,
            num_iterations=args.num_iterations,
            device=args.device,
            verbose=args.verbose,
        )
        mv_result = benchmark_multiview_approach(**common)
        multiview_results.append(mv_result)

        gc.collect()
        torch.cuda.empty_cache() if args.device == "cuda" else None

        rr_result = benchmark_roundrobin_approach(**common)
        roundrobin_results.append(rr_result)

        if not args.skip_planloader:
            gc.collect()
            torch.cuda.empty_cache() if args.device == "cuda" else None
            pl_result = benchmark_planloader_multiview_approach(
                **common, synthetic_size=args.synthetic_size
            )
            planloader_results.append(pl_result)

    # Summary comparison
    print("\n" + "=" * 70)
    print("SUMMARY RESULTS")
    print("=" * 70)
    print(
        f"{'Batch':<10} {'Approach':<20} {'Load (ms)':<20} {'Transfer (ms)':<20} {'Throughput (img/s)':<20}"
    )
    print("-" * 80)

    for i, batch_size in enumerate(args.batch_sizes):
        # MultiView results
        mv = multiview_results[i]
        print(
            f"{batch_size:<10} {'MultiViewTransform':<20} "
            f"{mv['avg_load_time'] * 1000:>8.2f} ± {mv['std_load_time'] * 1000:>4.2f}    "
            f"{mv['avg_transfer_time'] * 1000:>8.2f} ± {mv['std_transfer_time'] * 1000:>4.2f}    "
            f"{mv['unique_images_per_second']:>10.1f}"
        )

        # RoundRobin results
        rr = roundrobin_results[i]
        print(
            f"{batch_size:<10} {'RoundRobin':<20} "
            f"{rr['avg_load_time'] * 1000:>8.2f} ± {rr['std_load_time'] * 1000:>4.2f}    "
            f"{rr['avg_transfer_time'] * 1000:>8.2f} ± {rr['std_transfer_time'] * 1000:>4.2f}    "
            f"{rr['unique_images_per_second']:>10.1f}"
        )

        if planloader_results:
            pl = planloader_results[i]
            print(
                f"{batch_size:<10} {'PlanLoader':<20} "
                f"{pl['avg_load_time'] * 1000:>8.2f} ± {pl['std_load_time'] * 1000:>4.2f}    "
                f"{pl['avg_transfer_time'] * 1000:>8.2f} ± {pl['std_transfer_time'] * 1000:>4.2f}    "
                f"{pl['unique_images_per_second']:>10.1f}"
            )
        speedup = mv["unique_images_per_second"] / rr["unique_images_per_second"]
        winner = "MultiView" if speedup > 1 else "RoundRobin"
        print(
            f"{'':10} {f'→ {winner} is {abs(speedup - 1) * 100:.1f}% faster vs RoundRobin':<20}"
        )
        print("-" * 80)

    print("\n" + "=" * 70)
    rows = [
        ("MultiViewTransform", multiview_results),
        ("RoundRobin", roundrobin_results),
    ]
    if planloader_results:
        rows.append(("PlanLoader", planloader_results))
    best_name, best_avg = None, -1.0
    for name, res in rows:
        avg = float(np.mean([r["unique_images_per_second"] for r in res]))
        print(f"  {name} average throughput: {avg:.1f} unique images/s")
        if avg > best_avg:
            best_avg, best_name = avg, name
    print(f"Fastest arm on average: {best_name}")
    print("=" * 70)


if __name__ == "__main__":
    main()
