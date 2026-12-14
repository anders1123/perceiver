import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from functools import partial
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

if __package__:
    from .configuring_prism import PerceiverConfig
    from .run_subtyping import (
        DEFAULT_DATASET, SlideClassifier, iter_feature_files, print_run_config, read_fold,
        resolve_dataset_paths,
    )
    from .survival_yjx.loss import discrete_time_survival_loss
    from .survival_yjx.metric import risk_from_logits
    from .training import add_stopping_arguments, run_experiment, train_epochs, validate_stopping_arguments
else:
    from configuring_prism import PerceiverConfig
    from run_subtyping import (
        DEFAULT_DATASET, SlideClassifier, iter_feature_files, print_run_config, read_fold,
        resolve_dataset_paths,
    )
    from survival_yjx.loss import discrete_time_survival_loss
    from survival_yjx.metric import risk_from_logits
    from training import add_stopping_arguments, run_experiment, train_epochs, validate_stopping_arguments


ROOT = Path(__file__).resolve().parent
LOG_METRICS = {'cindex': 'c_index'}
SUMMARY_METRICS = {'c_index': 'C-index'}


class PatientDataset(Dataset):
    def __init__(self, patients, dim):
        self.patients = patients
        self.dim = dim

    def __len__(self):
        return len(self.patients)

    def __getitem__(self, index):
        paths, time, event, time_bin = self.patients[index]
        return torch.cat([self.load_slide(path) for path in paths]), time, event, time_bin

    def load_slide(self, path):
        # Local CTransPath files contain NumPy arrays. Load only trusted feature files.
        data = torch.load(path, map_location='cpu', weights_only=False)
        if isinstance(data, dict):
            data = data.get('features', data.get('image'))
        features = torch.as_tensor(data)
        if features.ndim != 2 or features.shape[1] != self.dim or len(features) == 0:
            raise ValueError(f'{path}: expected non-empty [tiles, {self.dim}], got {features.shape}')
        return features.float()


def collate_patients(batch):
    features, times, events, time_bins = zip(*batch)
    tiles = pad_sequence(features, batch_first=True)
    lengths = torch.tensor([len(patient) for patient in features])
    mask = torch.arange(tiles.shape[1]) < lengths[:, None]
    return tiles, mask, torch.tensor(times, dtype=torch.float64), torch.tensor(events), torch.tensor(time_bins)


def load_patients(csv_path, features_root, extractor, time_column, censorship_column):
    with csv_path.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or [])
        slide_column = 'slide_id' if 'slide_id' in columns else 'slide'
        required = {'case_id', slide_column, time_column, censorship_column}
        if missing := required - columns:
            raise ValueError(f'{csv_path}: missing columns {", ".join(sorted(missing))}')
        rows = [
            tuple((row[key] or '').strip() for key in ('case_id', slide_column, time_column, censorship_column))
            for row in reader
        ]

    paths = {}
    for path in iter_feature_files(features_root, extractor):
        slide = path.stem.removesuffix('.svs')
        if slide in paths:
            raise ValueError(f'Duplicate feature files for {slide}: {paths[slide]} and {path}')
        paths[slide] = path

    cases = defaultdict(list)
    targets = {}
    seen_slides = set()
    missing_slides = []
    for case, slide, raw_time, raw_censorship in rows:
        if not raw_censorship:
            continue
        slide = slide.removesuffix('.svs')
        if not case or not slide:
            raise ValueError(f'{csv_path}: case_id and {slide_column} must be filled in')
        if slide in seen_slides:
            raise ValueError(f'{csv_path}: duplicate slide_id {slide}')
        seen_slides.add(slide)
        time, censorship = float(raw_time), float(raw_censorship)
        if not math.isfinite(time) or time < 0 or censorship not in (0, 1):
            raise ValueError(f'{csv_path}: invalid survival time or censorship for case {case}')
        target = time, 1 - int(censorship)
        if targets.setdefault(case, target) != target:
            raise ValueError(f'{csv_path}: conflicting survival targets for case {case}')
        if slide not in paths:
            missing_slides.append(slide)
            continue
        cases[case].append(paths[slide])
    if missing_slides:
        print(f'Skipped {len(missing_slides)} slide(s) without {extractor} features under '
              f'{features_root}: {", ".join(missing_slides[:5])}', file=sys.stderr)
    return {case: (paths, *targets[case]) for case, paths in cases.items()}


def split_patients(patients, val_fraction, test_fraction, seed):
    by_event = defaultdict(list)
    for case in sorted(patients):
        by_event[patients[case][2]].append(case)

    rng = random.Random(seed)
    train, val, test = [], [], []
    for group in by_event.values():
        rng.shuffle(group)
        if len(group) < 3:
            train.extend(group)
            continue
        n_val = min(len(group) - 2, max(1, round(len(group) * val_fraction)))
        n_test = min(len(group) - n_val - 1, max(1, round(len(group) * test_fraction)))
        val.extend(group[:n_val])
        test.extend(group[n_val:n_val + n_test])
        train.extend(group[n_val + n_test:])
    if not all((train, val, test)):
        raise ValueError('Too few patients with features to create train, validation and test splits')
    return train, val, test


def load_fold(path, patients):
    train_ids, val_ids, test_ids = read_fold(path, include_test=True)
    has_test = bool(test_ids)
    if missing := set(train_ids + val_ids + test_ids) - patients.keys():
        print(f'{path}: skipped {len(missing)} patients without survival labels or features', file=sys.stderr)
        train_ids = [case for case in train_ids if case in patients]
        val_ids = [case for case in val_ids if case in patients]
        test_ids = [case for case in test_ids if case in patients]
    if not train_ids or not val_ids:
        raise ValueError(f'{path}: train and val must both contain patients with survival labels and features')
    if has_test and not test_ids:
        raise ValueError(f'{path}: test must contain patients with survival labels and features')
    return train_ids, val_ids, test_ids


def fit_time_bins(patients, train_ids, num_bins):
    event_times = [patients[case][1] for case in train_ids if patients[case][2]]
    if len(event_times) < num_bins:
        raise ValueError(f'Need at least {num_bins} training patients with events for time binning')
    edges = np.quantile(event_times, np.linspace(0, 1, num_bins + 1))
    if (np.diff(edges) <= 0).any():
        raise ValueError('Repeated training time quantiles. Use fewer bins with --num-bins.')
    # Only interior cut points are needed. The first and last bins cover unseen extremes.
    return edges[1:-1].tolist()


def concordance_index(times, events, risks):
    # An event can be compared with later observations and with censoring at the same time.
    comparable = events[:, None].bool() & (
        (times[:, None] < times) | ((times[:, None] == times) & ~events.bool())
    )
    differences = (risks[:, None] - risks)[comparable]
    if not differences.numel():
        return float('nan')
    ties = differences.abs() <= 1e-8
    return ((differences > 1e-8).sum() + 0.5 * ties.sum()).item() / differences.numel()


def run_epoch(model, loader, device, description, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = count = 0
    risks, times, events = [], [], []
    with torch.set_grad_enabled(training), tqdm(loader, desc=description, dynamic_ncols=True) as bar:
        for tiles, mask, time, event, time_bin in bar:
            tiles, mask, event, time_bin = (
                tensor.to(device, non_blocking=True) for tensor in (tiles, mask, event, time_bin)
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(tiles, mask)
            loss = discrete_time_survival_loss(logits, event, time_bin, reduction='mean')
            batch_loss = loss.item()
            if not math.isfinite(batch_loss):
                raise FloatingPointError(f'{description}: non-finite loss ({batch_loss})')
            if training:
                loss.backward()
                optimizer.step()
            risks.append(risk_from_logits(logits.detach()).cpu())
            times.append(time)
            events.append(event.cpu())
            count += len(event)
            loss_sum += batch_loss * len(event)
            bar.set_postfix(loss=f'{loss_sum / count:.4f}', refresh=False)
    c_index = concordance_index(torch.cat(times), torch.cat(events), torch.cat(risks))
    return loss_sum / count, {'c_index': c_index}


def main():
    parser = argparse.ArgumentParser(
        description='Train and test a Prism Perceiver for patient-level survival prediction.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--config', type=Path)
    parser.add_argument('--dataset', default=DEFAULT_DATASET, help='Dataset directory name.')
    parser.add_argument('--csv', type=Path,
                        help='CSV with case_id, slide or slide_id, and survival targets.')
    parser.add_argument('--features-root', type=Path,
                        help='Root containing features/<extractor>/*.pt files.')
    parser.add_argument('--extractor', help='Feature directory name. Defaults to ctranspath, or virchow with --output prism.')
    parser.add_argument('--time-column', default='survival_days')
    parser.add_argument('--censorship-column', default='censorship', help='1 = censored, 0 = event.')
    parser.add_argument('--num-bins', type=int, default=4)
    parser.add_argument('--split-mode', choices=('holdout', '5foldcv'), default='holdout',
                        help='Use the random holdout or the five predefined dataset folds.')
    parser.add_argument('--val-fraction', type=float, default=0.15)
    parser.add_argument('--test-fraction', type=float, default=0.15)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--mean-pool', action=argparse.BooleanOptionalAction,
                        help='Average all output latents. Defaults to off for training or the saved mode for evaluation.')
    parser.add_argument('--epochs', type=int, default=50)
    add_stopping_arguments(parser)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-2)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path,
                        help='Run name or checkpoint path. Use prism to train with a frozen PRISM encoder.')
    parser.add_argument('--eval-only', '--eval_only', action='store_true',
                        help='Evaluate the saved test sets, or validation sets for folds without a test set.')
    parser.add_argument('--fold', type=int, choices=range(1, 6),
                        help='Train or evaluate only this fold with --split-mode 5foldcv.')
    args = parser.parse_args()
    data_dir = resolve_dataset_paths(parser, args, 'survival_labels.csv', 'survival_best_share_noresi.pt')
    args.config = args.config or ROOT / ('config.json' if args.pretrained_prism else 'config_survival.json')
    validate_stopping_arguments(parser, args)
    if args.num_bins < 2:
        parser.error('--num-bins must be at least 2')
    five_fold = args.split_mode == '5foldcv'
    if args.fold is not None and not five_fold:
        parser.error('--fold requires --split-mode 5foldcv')
    if not five_fold and not (
        0 < args.val_fraction and 0 < args.test_fraction and args.val_fraction + args.test_fraction < 1
    ):
        parser.error('Validation and test fractions must be positive and sum to less than 1')

    try:
        patients = load_patients(
            args.csv, args.features_root, args.extractor, args.time_column, args.censorship_column
        )
        config_dict = None if args.eval_only else json.loads(args.config.read_text())['perceiver_config']
        if five_fold:
            fold_numbers = [args.fold] if args.fold is not None else range(1, 6)
            folds = [(fold, load_fold(data_dir / f'survival_splits_{fold - 1}.csv', patients))
                     for fold in fold_numbers]
        else:
            split = None if args.eval_only else split_patients(
                patients, args.val_fraction, args.test_fraction, args.seed,
            )
            folds = [(None, split)]
        run_experiment(args, folds, partial(run_split, args, patients, config_dict),
                       LOG_METRICS, SUMMARY_METRICS)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


def run_split(args, patients, config_dict, output, split, log_path, fold):
    five_fold = args.split_mode == '5foldcv'
    has_test = not five_fold or bool(split[2])
    eval_stage, eval_key = ('Test', 'test_ids') if has_test else ('Val', 'val_ids')
    if args.eval_only:
        checkpoint = torch.load(output, map_location='cpu', weights_only=True)
        config_dict = checkpoint['perceiver_config']
        cut_points, eval_ids = checkpoint['cut_points'], checkpoint[eval_key]
        default_mean_pool = checkpoint.get('mean_pool', False)
        if missing := set(eval_ids) - patients.keys():
            raise ValueError(f'{output}: missing {len(missing)} {eval_stage.lower()} patients, e.g. {min(missing)}')
        if five_fold and set(eval_ids) != set(split[2] if has_test else split[1]):
            raise ValueError(f'{output}: saved {eval_stage.lower()} IDs do not match the fold CSV')
    else:
        train_ids, val_ids, test_ids = split
        eval_ids = test_ids if has_test else val_ids
        cut_points = fit_time_bins(patients, train_ids, args.num_bins)
        default_mean_pool = False

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    config = PerceiverConfig(**config_dict)
    mean_pool = default_mean_pool if args.mean_pool is None else args.mean_pool
    model = SlideClassifier(config, len(cut_points) + 1, mean_pool=mean_pool,
                            pretrained_prism=args.pretrained_prism and not args.eval_only).to(device)
    run_settings = dict(mean_pool=mean_pool, time_column=args.time_column,
                        censorship_column=args.censorship_column, num_bins=len(cut_points) + 1, cut_points=cut_points)
    loader_options = dict(
        batch_size=args.batch_size, collate_fn=collate_patients,
        num_workers=args.num_workers, pin_memory=device.type == 'cuda',
    )

    def make_loader(case_ids, training=False):
        rows = [
            (*patients[case], int(np.searchsorted(cut_points, patients[case][1], side='right')))
            for case in case_ids
        ]
        dataset = PatientDataset(rows, config.context_dim)
        return DataLoader(dataset, shuffle=training, **loader_options)

    eval_loader = make_loader(eval_ids)
    if not args.eval_only:
        params = model.head.parameters() if args.pretrained_prism else model.parameters()
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
        print_run_config('Train', config, args, optimizer=type(optimizer).__name__, **run_settings)
        train_loader = make_loader(train_ids, training=True)
        val_loader = make_loader(val_ids) if has_test else eval_loader

        output.parent.mkdir(parents=True, exist_ok=True)
        # collect similarity between latent queries and input tokens
        # qsim_path = log_path.with_name(f'{output.stem}_qsim.csv')
        # qsim_path.write_text('')
        # print(f'Training query similarity: {qsim_path}')
        # latent_dir = Path(mkdtemp(prefix=f'{output.stem}_latents_', dir=output.parent))
        # latents = model.encoder.perceiver.latents
        # torch.save(latents.detach().cpu(), latent_dir / 'epoch_000.pt')
        # print(f'Latent query snapshots: {latent_dir}')
        counts = f'{len(train_ids)} train / {len(val_ids)} val'
        if has_test:
            counts += f' / {len(test_ids)} test'
        print(f'{counts} patients | {device}')
        loaders = {'Train': train_loader, 'Val': val_loader}
        if has_test:
            loaders['Test'] = eval_loader
        return train_epochs(
            args, model, optimizer, device, loaders, run_epoch,
            output=output, log_path=log_path, fold=fold, log_metrics=LOG_METRICS, primary_metric='c_index',
            metric_names={'c_index': 'Metric'},
            checkpoint_metadata={
                'perceiver_config': config_dict, 'cut_points': cut_points, 'val_ids': val_ids,
                'test_ids': test_ids, 'mean_pool': mean_pool,
            },
        )

    model.load_state_dict(checkpoint['model'])
    print_run_config(eval_stage, config, args, checkpoint=output, checkpoint_epoch=checkpoint['epoch'], **run_settings)
    eval_loss, metrics = run_epoch(model, eval_loader, device, eval_stage)
    c_index = metrics['c_index']
    print(
        f"Best epoch: {checkpoint['epoch']} | {eval_stage} loss: {eval_loss:.4f} | "
        f'{eval_stage} C-index: {c_index:.4f} | checkpoint: {output}'
    )
    return eval_loss, metrics


if __name__ == '__main__':
    main()
