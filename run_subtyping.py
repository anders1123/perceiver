import argparse
import csv
import json
import math
import os
import random
import sys
from collections import defaultdict
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

if __package__:
    from .configuring_prism import PerceiverConfig
    from .perceiver import PerceiverResampler
    from .training import add_stopping_arguments, run_experiment, train_epochs, validate_stopping_arguments
else:
    from configuring_prism import PerceiverConfig
    from perceiver import PerceiverResampler
    from training import add_stopping_arguments, run_experiment, train_epochs, validate_stopping_arguments


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = 'TCGA-BLCA-20X'
LOG_METRICS = {'acc': 'acc', 'auc': 'auc', 'weightedacc': 'weighted_acc', 'prauc': 'pr_auc'}
SUMMARY_METRICS = {
    'pr_auc': 'PR-AUC',
    'acc': 'Acc',
    'weighted_acc': 'Weighted Acc (balanced)',
    'auc': 'ROC-AUC',
}


def resolve_dataset_paths(parser, args, csv_name, checkpoint_name):
    args.pretrained_prism = args.output in (Path('prism'), Path('prism.pt'))
    if args.extractor is None:
        args.extractor = 'virchow' if args.pretrained_prism else 'ctranspath'
    if not args.dataset.strip() or args.dataset == '..' or Path(args.dataset).name != args.dataset:
        parser.error('--dataset must be a non-empty directory name')
    if not args.extractor.strip() or args.extractor == '..' or Path(args.extractor).name != args.extractor:
        parser.error('--extractor must be a non-empty directory name')
    feature_dir = ROOT / 'data' / args.extractor / args.dataset
    metadata_dir = feature_dir
    if args.dataset in ('BRACS-20X-3class', 'BRACS-20X-7class'):
        feature_dir = feature_dir.with_name('BRACS-20X')
        metadata_dir = feature_dir / args.dataset.removeprefix('BRACS-20X-')
    legacy_dirs = (ROOT / 'data' / args.dataset, ROOT / 'TCGA' / args.dataset)
    args.features_root = args.features_root or next(
        (path for path in (feature_dir, *legacy_dirs) if path.is_dir()), feature_dir,
    )
    metadata_dirs = (metadata_dir, ROOT / 'data' / 'ctranspath' / args.dataset, *legacy_dirs)
    args.csv = args.csv or next(
        (path / csv_name for path in metadata_dirs if (path / csv_name).is_file()),
        metadata_dir / csv_name,
    )
    task, default_name = checkpoint_name.split('_', 1)
    split_patterns = [f'{task}_splits_[0-4].csv']
    if task == 'subtyping' and args.dataset == DEFAULT_DATASET:
        split_patterns.append('survival_splits_[0-4].csv')
    split_dir = next(
        (path for pattern in split_patterns for path in metadata_dirs if any(path.glob(pattern))),
        args.csv.parent,
    )
    mode = '5fold' if args.split_mode == '5foldcv' else 'holdout'
    task_prefix = f'{task}_'
    mode_prefix = f'{task_prefix}{mode}_'
    feature_prefix = f'{args.extractor}_'
    prefix = feature_prefix + mode_prefix
    if args.output is None or args.output.parent == Path('.'):
        name = (args.output.name if args.output is not None else default_name).removesuffix('.pt')
        run_name = name if name.startswith(prefix) else prefix + name.removeprefix(mode_prefix)
        filename = f'{run_name}_fold1.pt' if mode == 'holdout' else f'{run_name}.pt'
        args.output = ROOT / 'checkpoints' / args.dataset / filename
    else:
        if not args.output.name.startswith(feature_prefix):
            name = task_prefix + args.output.name.removeprefix(task_prefix)
            args.output = args.output.with_name(feature_prefix + name)
        run_name = args.output.stem
        if not run_name.startswith(prefix):
            run_name = prefix + run_name.removeprefix(feature_prefix).removeprefix(task_prefix)
    args.log_dir = ROOT / 'outputs' / args.dataset / run_name
    return split_dir


class SlideDataset(Dataset):
    def __init__(self, slides, dim):
        self.slides = slides
        self.dim = dim

    def __len__(self):
        return len(self.slides)

    def __getitem__(self, index):
        path, label = self.slides[index]
        # Local CTransPath files contain NumPy arrays. Load only trusted feature files.
        data = torch.load(path, map_location='cpu', weights_only=False)
        features = torch.as_tensor(data['features'] if isinstance(data, dict) else data)
        if features.ndim != 2 or features.shape[1] != self.dim or len(features) == 0:
            raise ValueError(f'{path}: expected non-empty [tiles, {self.dim}], got {features.shape}')
        return features.float(), label, path.stem.removesuffix('.svs')


def collate_slides(batch):
    features, labels, slide_ids = zip(*batch)
    tiles = pad_sequence(features, batch_first=True)
    lengths = torch.tensor([len(slide) for slide in features])
    mask = torch.arange(tiles.shape[1]) < lengths[:, None]
    return tiles, mask, torch.tensor(labels), slide_ids


def iter_feature_files(features_root, extractor):
    visited = set()
    for directory, subdirs, _ in os.walk(features_root, followlinks=True):
        directory = Path(directory)
        target = directory.resolve()
        if target in visited:
            subdirs.clear()
            continue
        visited.add(target)
        yield from (directory / 'features' / extractor).glob('*.pt')


def load_slides(csv_path, features_root, extractor, label_column, *, by_patient=False):
    with csv_path.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or [])
        slide_column = 'slide_id' if 'slide_id' in columns else 'slide'
        case_column = 'patient_id' if by_patient and 'patient_id' in columns else 'case_id'
        required = {case_column, slide_column, label_column}
        if missing := required - columns:
            raise ValueError(f'{csv_path}: missing columns {", ".join(sorted(missing))}')
        rows = [
            tuple((row[key] or '').strip() for key in (case_column, slide_column, label_column))
            for row in reader
        ]

    if any(not all(row) for row in rows):
        raise ValueError(f'{csv_path}: {case_column}, {slide_column} and {label_column} must all be filled in')
    classes = sorted({label for _, _, label in rows})
    if len(classes) < 2:
        raise ValueError(
            f'{csv_path}: {label_column} has fewer than two classes ({classes}). '
            'Provide subtype labels using --label-column or --csv.'
        )

    paths = {}
    for path in iter_feature_files(features_root, extractor):
        slide = path.stem.removesuffix('.svs')
        if slide in paths:
            raise ValueError(f'Duplicate feature files for {slide}: {paths[slide]} and {path}')
        paths[slide] = path

    cases = defaultdict(list)
    case_labels = {}
    seen_slides = set()
    missing_slides = []
    for case, slide, label in rows:
        slide = slide.removesuffix('.svs')
        if slide in seen_slides:
            raise ValueError(f'{csv_path}: duplicate slide_id {slide}')
        seen_slides.add(slide)
        if case_labels.setdefault(case, label) != label:
            raise ValueError(f'{csv_path}: conflicting labels for case {case}')
        if slide not in paths:
            missing_slides.append(slide)
            continue
        cases[case].append(paths[slide])
    if missing_slides:
        print(f'Skipped {len(missing_slides)} slide(s) without {extractor} features under '
              f'{features_root}: {", ".join(missing_slides[:5])}', file=sys.stderr)

    return cases, case_labels, classes


def split_cases(cases, case_labels, classes, val_fraction, test_fraction, seed):
    by_class = defaultdict(list)
    for case in sorted(cases):
        by_class[case_labels[case]].append(case)

    rng = random.Random(seed)
    train, val, test = [], [], []
    for label in classes:
        group = by_class[label]
        if len(group) < 3:
            raise ValueError(f'Class {label!r} needs at least three cases with features for splitting')
        rng.shuffle(group)
        n_val = min(len(group) - 2, max(1, round(len(group) * val_fraction)))
        n_test = min(len(group) - n_val - 1, max(1, round(len(group) * test_fraction)))
        val.extend(group[:n_val])
        test.extend(group[n_val:n_val + n_test])
        train.extend(group[n_val + n_test:])
    return train, val, test


def read_fold(path, *, include_test=False):
    with path.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        if not {'train', 'val'}.issubset(fields):
            raise ValueError(f'{path}: expected train and val columns')
        columns = ('train', 'val', 'test') if include_test and 'test' in fields else ('train', 'val')
        groups = {column: [] for column in columns}
        for row in reader:
            for column, ids in groups.items():
                if case := (row[column] or '').strip():
                    ids.append(case)

    all_ids = [case for ids in groups.values() for case in ids]
    if any(not ids for ids in groups.values()):
        raise ValueError(f'{path}: {", ".join(columns)} must each contain patients')
    if len(set(all_ids)) != len(all_ids):
        raise ValueError(f'{path}: duplicate patient IDs within or across {", ".join(columns)}')
    train_ids, val_ids = groups['train'], groups['val']
    if include_test:
        return train_ids, val_ids, groups.get('test', [])
    return train_ids, val_ids


def load_subtyping_fold(path, cases):
    train_ids, val_ids, test_ids = read_fold(path, include_test=True)
    has_test = bool(test_ids)
    if missing := set(train_ids + val_ids + test_ids) - cases.keys():
        print(f'{path}: skipped {len(missing)} patients without labeled subtype features', file=sys.stderr)
        train_ids = [case for case in train_ids if case in cases]
        val_ids = [case for case in val_ids if case in cases]
        test_ids = [case for case in test_ids if case in cases]
    if not train_ids or not val_ids:
        raise ValueError(f'{path}: train and val must both contain patients with labeled subtype features')
    if has_test and not test_ids:
        raise ValueError(f'{path}: test must contain patients with labeled subtype features')
    return train_ids, val_ids, test_ids


class SlideClassifier(nn.Module):
    def __init__(self, config, num_classes, *, mean_pool=False, pretrained_prism=False):
        super().__init__()
        self.encoder = PerceiverResampler(config, return_attn=False, mean_pool=mean_pool)
        self.head = nn.Linear(config.latent_dim, num_classes)
        self.pretrained_prism = pretrained_prism
        if pretrained_prism:
            prefix = 'image_resampler.'
            with safe_open(ROOT / 'model.safetensors', framework='pt') as weights:
                state = {key.removeprefix(prefix): weights.get_tensor(key)
                         for key in weights.keys() if key.startswith(prefix)}
                for alias, source in (weights.metadata() or {}).items():
                    if alias.startswith(prefix) and source.startswith(prefix):
                        state[alias.removeprefix(prefix)] = state[source.removeprefix(prefix)]
                self.encoder.load_state_dict(state)
            self.encoder.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        if self.pretrained_prism:
            self.encoder.eval()
        return self

    def forward(self, tiles, mask):
        return self.head(self.encoder(tiles, tile_mask=mask)['image_embedding'])


def binary_aucs(scores, positives):
    scores, order = scores.sort(descending=True)
    true_positives = positives[order].cumsum(0)
    # Each group of tied scores contributes a single point on the curve.
    thresholds = torch.cat((torch.where(scores[:-1] != scores[1:])[0], order.new_tensor([len(order) - 1])))
    precision = true_positives[thresholds].double() / (thresholds + 1)
    recall = true_positives[thresholds].double() / true_positives[-1]
    pr_auc = torch.trapezoid(
        torch.cat((precision.new_ones(1), precision)), torch.cat((recall.new_zeros(1), recall))
    ).item()
    false_positives = thresholds + 1 - true_positives[thresholds]
    fpr = false_positives.double() / false_positives[-1]
    zero = recall.new_zeros(1)
    roc_auc = torch.trapezoid(torch.cat((zero, recall)), torch.cat((zero, fpr))).item()
    return roc_auc, pr_auc


def run_epoch(model, loader, device, description, optimizer=None, positive_index=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = count = 0
    epoch_logits, epoch_labels = [], []
    with torch.set_grad_enabled(training), tqdm(loader, desc=description, dynamic_ncols=True) as bar:
        for tiles, mask, labels, slide_ids in bar:
            tiles, mask, labels = (
                tensor.to(device, non_blocking=True) for tensor in (tiles, mask, labels)
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(tiles, mask)
            loss = nn.functional.cross_entropy(logits, labels)
            batch_loss = loss.item()
            if not math.isfinite(batch_loss):
                raise FloatingPointError(f'{description}: non-finite loss ({batch_loss})')
            if training:
                loss.backward()
                optimizer.step()
            epoch_logits.append(logits.detach().float().cpu())
            epoch_labels.append(labels.cpu())
            count += len(labels)
            loss_sum += batch_loss * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            bar.set_postfix(loss=f'{loss_sum / count:.4f}', acc=f'{correct / count:.2%}', refresh=False)
    mean_loss = loss_sum / count
    logits, labels = torch.cat(epoch_logits), torch.cat(epoch_labels)
    scores = logits.softmax(dim=1)
    indices = range(scores.shape[1]) if positive_index is None else (positive_index,)
    aucs, pr_aucs = zip(*(binary_aucs(scores[:, i], labels == i) for i in indices))
    predictions = logits.argmax(dim=1)
    support = labels.bincount(minlength=scores.shape[1])
    predicted = predictions.bincount(minlength=scores.shape[1])
    true_positives = labels[predictions == labels].bincount(minlength=scores.shape[1])
    present = support > 0
    recall = true_positives[present] / support[present]
    f1 = 2 * true_positives / (support + predicted).clamp_min(1)
    return mean_loss, {
        'acc': correct / count,
        'weighted_acc': recall.mean().item(),
        'auc': sum(aucs) / len(aucs),
        'pr_auc': sum(pr_aucs) / len(pr_aucs),
        'weighted_f1': (f1 * support).sum().item() / count,
    }




def print_run_config(stage, config, args, **settings):
    payload = {'perceiver_config': config.to_diff_dict(), 'hyperparameters': {**vars(args), **settings}}
    print(f'{stage} configuration\n{json.dumps(payload, indent=2, default=str)}', flush=True)


def print_evaluation(split, epoch, loss, metrics, checkpoint_path):
    print(
        f'Best epoch: {epoch} | {split} loss: {loss:.4f} | '
        f"Acc: {metrics['acc']:.2%} | "
        f"Weighted Acc (balanced): {metrics['weighted_acc']:.2%} | "
        f"ROC-AUC: {metrics['auc']:.4f} | PR-AUC: {metrics['pr_auc']:.4f} | "
        f"Weighted F1: {metrics['weighted_f1']:.4f} | "
        f'checkpoint: {checkpoint_path}'
    )


def main():
    parser = argparse.ArgumentParser(
        description='Train a Prism Perceiver for WSI subtyping.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--config', type=Path)
    parser.add_argument('--dataset', default=DEFAULT_DATASET, help='Dataset directory name.')
    parser.add_argument('--csv', type=Path,
                        help='CSV with case_id, slide or slide_id, and subtype labels.')
    parser.add_argument('--features-root', type=Path,
                        help='Root containing features/<extractor>/*.pt files.')
    parser.add_argument('--extractor', help='Feature directory name. Defaults to ctranspath, or virchow with --output prism.')
    parser.add_argument('--label-column', default='label', help='CSV column with subtype labels.')
    parser.add_argument('--positive-label', help='Positive class for PR-AUC. Defaults to the last '
                        'class in sorted order for binary labels, or macro PR-AUC for multiclass.')
    parser.add_argument('--split-mode', choices=('holdout', '5foldcv'), default='holdout',
                        help='Use the random holdout or the five predefined dataset folds.')
    parser.add_argument('--val-fraction', type=float, default=0.15, help='Fraction of cases for validation.')
    parser.add_argument('--test-fraction', type=float, default=0.15, help='Fraction of cases for testing.')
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
                        help='Evaluate saved test sets, or saved validation sets for folds without a test set.')
    parser.add_argument('--fold', type=int, choices=range(1, 6),
                        help='Train or evaluate only this fold with --split-mode 5foldcv.')
    args = parser.parse_args()
    data_dir = resolve_dataset_paths(parser, args, 'subtyping_labels.csv', 'subtyping_best_share.pt')
    default_config = args.config is None and not args.pretrained_prism
    args.config = args.config or ROOT / ('config.json' if args.pretrained_prism else 'config_subtyping.json')
    validate_stopping_arguments(parser, args)
    five_fold = args.split_mode == '5foldcv'
    if args.fold is not None and not five_fold:
        parser.error('--fold requires --split-mode 5foldcv')
    if not five_fold and not (
        0 < args.val_fraction and 0 < args.test_fraction and args.val_fraction + args.test_fraction < 1
    ):
        parser.error('Validation and test fractions must be positive and sum to less than 1')

    try:
        cases, case_labels, classes = load_slides(
            args.csv, args.features_root, args.extractor, args.label_column, by_patient=five_fold,
        )
        config_dict = None if args.eval_only else json.loads(args.config.read_text())['perceiver_config']
        if default_config and not args.eval_only and args.extractor == 'virchow2':
            config_dict['context_dim'] = 2560
        if five_fold:
            fold_numbers = [args.fold] if args.fold is not None else range(1, 6)
            split_prefix = 'subtyping_splits'
            if args.dataset == DEFAULT_DATASET and not any(data_dir.glob('subtyping_splits_[0-4].csv')):
                # BLCA shares its folds between subtyping and survival.
                split_prefix = 'survival_splits'
            folds = [(fold, load_subtyping_fold(data_dir / f'{split_prefix}_{fold - 1}.csv', cases))
                     for fold in fold_numbers]
        else:
            split = None if args.eval_only else split_cases(
                cases, case_labels, classes, args.val_fraction, args.test_fraction, args.seed,
            )
            folds = [(None, split)]
        run_experiment(args, folds, partial(run_split, args, cases, case_labels, classes, config_dict),
                       LOG_METRICS, SUMMARY_METRICS)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


def run_split(args, cases, case_labels, classes, config_dict, output, split, log_path, fold):
    five_fold = args.split_mode == '5foldcv'
    has_test = not five_fold or bool(split[2])
    eval_stage, eval_key = ('Test', 'test_ids') if has_test else ('Val', 'val_ids')
    checkpoint = torch.load(output, map_location='cpu', weights_only=True) if args.eval_only else None
    if checkpoint is not None:
        if not (eval_ids := checkpoint.get(eval_key)):
            if not has_test:
                raise ValueError(f'{output}: checkpoint has no validation patient IDs')
            raise ValueError('Checkpoint has no held-out test case IDs. Retrain with a test split before evaluation.')
        if checkpoint['classes'] != classes:
            raise ValueError('Checkpoint classes do not match the CSV classes')
        config_dict = checkpoint['perceiver_config']
        if missing := set(eval_ids) - cases.keys():
            raise ValueError(f'Missing {len(missing)} {eval_stage.lower()} cases from checkpoint, e.g. {min(missing)}')
        if five_fold and set(eval_ids) != set(split[2] if has_test else split[1]):
            raise ValueError(f'{output}: saved {eval_stage.lower()} IDs do not match the fold CSV after filtering')
    else:
        train_ids, val_ids, test_ids = split
        eval_ids = test_ids if has_test else val_ids

    positive_label = args.positive_label
    if positive_label is None:
        if checkpoint is not None:
            positive_label = checkpoint['positive_label']
        elif len(classes) == 2:
            positive_label = classes[-1]
    if positive_label is not None and positive_label not in classes:
        raise ValueError(f'--positive-label must be one of {classes}')
    positive_index = None if positive_label is None else classes.index(positive_label)

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    config = PerceiverConfig(**config_dict)
    default_mean_pool = checkpoint.get('mean_pool', False) if checkpoint is not None else False
    mean_pool = default_mean_pool if args.mean_pool is None else args.mean_pool
    model = SlideClassifier(config, len(classes), mean_pool=mean_pool,
                            pretrained_prism=args.pretrained_prism and not args.eval_only).to(device)
    run_settings = dict(mean_pool=mean_pool, label_column=args.label_column,
                        positive_label=positive_label, classes=classes)
    class_indices = {label: index for index, label in enumerate(classes)}
    loader_options = dict(
        batch_size=args.batch_size, collate_fn=collate_slides,
        num_workers=args.num_workers, pin_memory=device.type == 'cuda',
    )

    def make_loader(case_ids, training=False):
        slides = [
            (path, class_indices[case_labels[case]]) for case in case_ids for path in cases[case]
        ]
        dataset = SlideDataset(slides, config.context_dim)
        return DataLoader(dataset, shuffle=training, **loader_options)

    eval_loader = make_loader(eval_ids)
    if checkpoint is None:
        params = model.head.parameters() if args.pretrained_prism else model.parameters()
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
        print_run_config('Train', config, args, checkpoint=output, optimizer=type(optimizer).__name__, **run_settings)
        train_loader = make_loader(train_ids, training=True)
        val_loader = make_loader(val_ids) if has_test else eval_loader

        output.parent.mkdir(parents=True, exist_ok=True)
        # qsim_path = log_path.with_name(f'{output.stem}_qsim.csv')
        # qsim_path.write_text('')
        # print(f'Training query similarity: {qsim_path}')
        case_counts = f'{len(train_ids)} train / {len(val_ids)} val'
        slide_counts = f'{len(train_loader.dataset)} train / {len(val_loader.dataset)} val'
        if has_test:
            case_counts += f' / {len(test_ids)} test'
            slide_counts += f' / {len(eval_loader.dataset)} test'
        print(f'{case_counts} cases | {slide_counts} slides | classes: {classes} | {device}')
        print(f'PR-AUC: {positive_label or "macro one-vs-rest"}')
        loaders = {'Train': train_loader, 'Val': val_loader}
        if has_test:
            loaders['Test'] = eval_loader
        return train_epochs(
            args, model, optimizer, device, loaders, partial(run_epoch, positive_index=positive_index),
            output=output, log_path=log_path, fold=fold, log_metrics=LOG_METRICS, primary_metric='weighted_acc',
            metric_names=SUMMARY_METRICS,
            checkpoint_metadata={
                'classes': classes, 'perceiver_config': config_dict, 'positive_label': positive_label,
                'val_ids': val_ids, 'test_ids': test_ids, 'mean_pool': mean_pool,
            },
        )

    model.load_state_dict(checkpoint['model'])
    print_run_config(eval_stage, config, args, checkpoint=output, checkpoint_epoch=checkpoint['epoch'], **run_settings)
    eval_loss, eval_metrics = run_epoch(model, eval_loader, device, eval_stage, positive_index=positive_index)
    print_evaluation(eval_stage, checkpoint['epoch'], eval_loss, eval_metrics, output)
    return eval_loss, eval_metrics


if __name__ == '__main__':
    main()
