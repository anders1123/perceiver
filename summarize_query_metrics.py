"""Summarize per-sample Perceiver query metrics by task and forward step."""

import argparse
import csv
from pathlib import Path

import torch


TASKS = ('BLCA_survival', 'CRC_subtyping', 'CRC_survival')
BLOCK1_TASKS = ('CRC_subtyping', 'CRC_survival')
LAYERS_PER_BLOCK = 7
SCOPES = ('all', 'without_cls')
TOP_K = (1, 3, 5)


def load_queries(path, expected_steps):
    """Read one sample as [step, query, feature]."""
    states = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(states, (list, tuple)) or len(states) != expected_steps:
        raise ValueError(f'{path}: expected a sequence of {expected_steps} query tensors')
    first = states[0]
    if (
        not isinstance(first, torch.Tensor)
        or first.ndim != 3
        or first.shape[0] != 1
        or first.shape[1] < 3
        or first.shape[2] < 1
    ):
        raise ValueError(f'{path}: expected tensors shaped [1, at least 3 queries, features]')
    if any(
        not isinstance(x, torch.Tensor) or x.shape != first.shape or not x.is_floating_point()
        for x in states
    ):
        raise ValueError(f'{path}: query tensors must have the same shape and be floating point')
    q = torch.cat(states).to(torch.float64)
    if not torch.isfinite(q).all():
        raise ValueError(f'{path}: query tensors contain NaN or infinity')
    return q


def divide_or_zero(numerator, denominator):
    return torch.where(denominator > 0, numerator / denominator, 0.0)


def cosine_metrics(q, pairs, prefix):
    unit = divide_or_zero(q, torch.linalg.vector_norm(q, dim=-1, keepdim=True))
    cosine = (unit @ unit.transpose(-2, -1))[:, pairs[0], pairs[1]].clamp(-1, 1)
    median, p90, p99 = torch.quantile(cosine, q.new_tensor([0.5, 0.9, 0.99]), dim=-1)
    return {
        f'{prefix}mean': cosine.mean(dim=-1),
        f'{prefix}std': cosine.std(dim=-1, unbiased=False),
        f'{prefix}median': median,
        f'{prefix}p90': p90,
        f'{prefix}p99': p99,
        f'{prefix}abs_mean': cosine.abs().mean(dim=-1),
    }


def spectral_metrics(q, max_rank, prefix=''):
    # The Gram matrix is small because there are far fewer queries than features.
    gram = q @ q.transpose(-2, -1)
    energy = torch.linalg.eigvalsh(gram).flip(-1)[..., :max_rank].clamp_min_(0)
    singular = energy.sqrt()
    total = energy.sum(dim=-1)
    p = divide_or_zero(singular, singular.sum(dim=-1, keepdim=True))
    entropy = -torch.special.xlogy(p, p).sum(dim=-1)
    effective_rank = torch.where(total > 0, entropy.exp(), 0.0)
    metrics = {
        f'{prefix}effective_rank': effective_rank,
        f'{prefix}normalized_effective_rank': effective_rank / max_rank,
        f'{prefix}stable_rank': divide_or_zero(total, energy[:, 0]),
    }
    for k in TOP_K:
        metrics[f'{prefix}top{k}_energy_ratio'] = divide_or_zero(energy[:, :k].sum(-1), total)
    return metrics


def compute_metrics(q):
    """Return one tensor of per-step values per metric, for one sample."""
    _, n, d = q.shape
    pairs = torch.triu_indices(n, n, offset=1)
    shared = q.mean(dim=-2)
    # Subtract a reference first so identical rows center exactly to zero.
    shifted = q - q[:, :1]
    centered = shifted - shifted.mean(dim=-2, keepdim=True)
    shared_energy = shared.square().sum(dim=-1)
    distinct_energy = centered.square().sum(dim=-1).mean(dim=-1)
    common_ratio = divide_or_zero(shared_energy, shared_energy + distinct_energy)
    # Direct distances are useful for small query sets. For the original PRISM
    # encoder, matrix multiplication keeps the 513-query calculation practical.
    distance_mode = 'use_mm_for_euclid_dist' if n > 32 else 'donot_use_mm_for_euclid_dist'
    distance = torch.cdist(centered, centered, compute_mode=distance_mode)
    distance = distance[:, pairs[0], pairs[1]]
    metrics = {
        **cosine_metrics(q, pairs, 'cosine_'),
        **cosine_metrics(centered, pairs, 'centered_cosine_'),
        **spectral_metrics(q, min(n, d)),
        **spectral_metrics(centered, min(n - 1, d), 'centered_'),
        'query_norm_mean': torch.linalg.vector_norm(q, dim=-1).mean(dim=-1),
        'shared_norm': shared_energy.sqrt(),
        'distinct_rms_norm': distinct_energy.sqrt(),
        'shared_energy': shared_energy,
        'distinct_energy': distinct_energy,
        'common_energy_ratio': common_ratio,
        'variance': distinct_energy / d,
        'pairwise_distance_mean': distance.mean(dim=-1),
        'pairwise_distance_rms': (2 * n / (n - 1) * distinct_energy).sqrt(),
        'pairwise_distance_min': distance.min(dim=-1).values,
        'pairwise_distance_std': distance.std(dim=-1, unbiased=False),
    }
    # Each change compares a residual update with the immediately preceding step.
    cosine_mean = metrics['cosine_mean']
    retention = torch.where(
        distinct_energy[:-1] > 0, distinct_energy[1:] / distinct_energy[:-1], torch.nan
    )
    undefined = q.new_tensor([torch.nan])
    metrics['delta_cosine_mean'] = torch.cat((undefined, cosine_mean.diff()))
    metrics['delta_common_energy_ratio'] = torch.cat((undefined, common_ratio.diff()))
    metrics['distinct_energy_retention'] = torch.cat((undefined, retention))
    return metrics


def metric_matrix(q, *, dtype=None):
    if q.shape[1] <= 32:
        metrics = compute_metrics(q.to(dtype=dtype) if dtype is not None else q)
        return tuple(metrics), torch.stack(tuple(metrics.values()), dim=-1)

    # Keep one step of overlap so adjacent-step metrics cross chunk boundaries.
    chunks = []
    for start in range(0, q.shape[0], 8):
        chunk = q[max(0, start - 1):start + 8]
        metrics = compute_metrics(chunk.to(dtype=dtype) if dtype is not None else chunk)
        values = torch.stack(tuple(metrics.values()), dim=-1)
        chunks.append(values[1:] if start else values)
    return tuple(metrics), torch.cat(chunks)


def summarize_task(directory, task, blocks):
    paths = sorted(
        (p for p in directory.glob('*.pt') if p.stem.isascii() and p.stem.isdecimal() and not p.is_symlink()),
        key=lambda p: int(p.stem),
    )
    if not paths:
        raise ValueError(f'{directory}: no numbered .pt files found')
    sums = {}
    counts = {}
    expected_shape = None
    for path in paths:
        q = load_queries(path, 1 + 2 * blocks * LAYERS_PER_BLOCK)
        if expected_shape is None:
            expected_shape = q.shape
        if q.shape != expected_shape:
            raise ValueError(f'{path}: expected {expected_shape}, got {q.shape}')
        for scope, queries in zip(SCOPES, (q, q[:, 1:])):
            metrics, values = metric_matrix(queries)
            valid = torch.isfinite(values)
            if scope not in sums:
                sums[scope] = torch.zeros_like(values)
                counts[scope] = torch.zeros_like(valid, dtype=torch.int64)
            sums[scope] += torch.where(valid, values, 0.0)
            counts[scope] += valid

    print(f'{directory.name}: {len(paths)} samples, {expected_shape[1]} queries per step', flush=True)
    for scope in SCOPES:
        averages = (sums[scope] / counts[scope]).tolist()
        n_queries = expected_shape[1] - (scope == 'without_cls')
        for step, values in enumerate(averages):
            if step == 0:
                block, layer, stage = '', '', 'initial'
            else:
                block_index, within_block = divmod(step - 1, 2 * LAYERS_PER_BLOCK)
                layer_index, update = divmod(within_block, 2)
                block, layer = block_index + 1, layer_index + 1
                attention = 'cross_attention' if layer == 1 else 'self_attention'
                stage = 'ffn_residual' if update else f'{attention}_residual'
            yield {
                'task': task,
                'query_scope': scope,
                'step': step,
                'block': block,
                'layer_in_block': layer,
                'stage': stage,
                'n_samples': len(paths),
                'n_queries': n_queries,
                'n_features': expected_shape[2],
                **{key: '' if value != value else value for key, value in zip(metrics, values)},
            }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outputs-dir', type=Path, default=Path(__file__).resolve().parent / 'outputs')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--blocks', type=int, choices=(1, 8), default=8)
    mode.add_argument('--prism', action='store_true', help='Summarize original PRISM captures')
    parser.add_argument('--output', type=Path, help='Override the default summary CSV path')
    args = parser.parse_args()
    single_block = args.blocks == 1
    tasks = ('PRISM',) if args.prism else BLOCK1_TASKS if single_block else TASKS
    suffix = '_block1' if single_block else ''
    filename = 'summary_prism.csv' if args.prism else 'summary_1block.csv' if single_block else 'summary.csv'
    output = args.output or args.outputs_dir / filename

    torch.set_num_threads(4 if args.prism else 1)
    rows = [
        row for task in tasks
        for row in summarize_task(args.outputs_dir / f'{task}{suffix}', task, args.blocks)
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} rows to {output}')


if __name__ == '__main__':
    main()
