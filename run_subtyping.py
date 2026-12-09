import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import mkdtemp

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

if __package__:
    from .configuring_prism import PerceiverConfig
    from .perceiver import PerceiverResampler
else:
    from configuring_prism import PerceiverConfig
    from perceiver import PerceiverResampler


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = 'TCGA-BLCA-20X'


def resolve_dataset_paths(parser, args, csv_name, checkpoint_name):
    if not args.dataset or args.dataset == '..' or Path(args.dataset).name != args.dataset:
        parser.error('--dataset must be a directory name')
    output_dir = ROOT / 'TCGA' / args.dataset
    data_dir = ROOT / 'data' / args.dataset
    if not data_dir.is_dir():
        data_dir = output_dir
    args.csv = args.csv or data_dir / csv_name
    args.features_root = args.features_root or data_dir
    args.output = args.output or output_dir / checkpoint_name
    return data_dir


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
        return features.float(), label


def collate_slides(batch):
    features, labels = zip(*batch)
    tiles = pad_sequence(features, batch_first=True)
    lengths = torch.tensor([len(slide) for slide in features])
    mask = torch.arange(tiles.shape[1]) < lengths[:, None]
    return tiles, mask, torch.tensor(labels)


def load_slides(csv_path, features_root, extractor, label_column):
    with csv_path.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or [])
        slide_column = 'slide_id' if 'slide_id' in columns else 'slide'
        required = {'case_id', slide_column, label_column}
        if missing := required - columns:
            raise ValueError(f'{csv_path}: missing columns {", ".join(sorted(missing))}')
        rows = [
            tuple((row[key] or '').strip() for key in ('case_id', slide_column, label_column))
            for row in reader
        ]

    if any(not all(row) for row in rows):
        raise ValueError(f'{csv_path}: case_id, {slide_column} and {label_column} must all be filled in')
    classes = sorted({label for _, _, label in rows})
    if len(classes) < 2:
        raise ValueError(
            f'{csv_path}: {label_column} has fewer than two classes ({classes}). '
            'Provide subtype labels using --label-column or --csv.'
        )

    paths = {}
    for path in features_root.rglob(f'features/{extractor}/*.pt'):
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


class SlideClassifier(nn.Module):
    def __init__(self, config, num_classes, *, mean_pool=False):
        super().__init__()
        self.encoder = PerceiverResampler(config, return_attn=False, mean_pool=mean_pool)
        self.head = nn.Linear(config.latent_dim, num_classes)

    def forward(self, tiles, mask):
        return self.head(self.encoder(tiles, tile_mask=mask)['image_embedding'])


def binary_pr_auc(scores, positives):
    scores, order = scores.sort(descending=True)
    true_positives = positives[order].cumsum(0)
    # Each group of tied scores contributes a single point on the curve.
    thresholds = torch.cat((torch.where(scores[:-1] != scores[1:])[0], order.new_tensor([len(order) - 1])))
    precision = true_positives[thresholds].double() / (thresholds + 1)
    recall = true_positives[thresholds].double() / true_positives[-1]
    return torch.trapezoid(
        torch.cat((precision.new_ones(1), precision)), torch.cat((recall.new_zeros(1), recall))
    ).item()


def run_epoch(model, loader, device, description, optimizer=None, positive_index=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = count = 0
    eval_logits, eval_labels = [], []
    with torch.set_grad_enabled(training), tqdm(loader, desc=description, dynamic_ncols=True) as bar:
        for tiles, mask, labels in bar:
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
            else:
                eval_logits.append(logits.float().cpu())
                eval_labels.append(labels.cpu())
            count += len(labels)
            loss_sum += batch_loss * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            bar.set_postfix(loss=f'{loss_sum / count:.4f}', acc=f'{correct / count:.2%}', refresh=False)
    mean_loss = loss_sum / count
    if training:
        return mean_loss, None
    logits, labels = torch.cat(eval_logits), torch.cat(eval_labels)
    scores = logits.softmax(dim=1)
    indices = range(scores.shape[1]) if positive_index is None else (positive_index,)
    pr_auc = sum(binary_pr_auc(scores[:, i], labels == i) for i in indices) / len(indices)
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
        'pr_auc': pr_auc,
        'weighted_f1': (f1 * support).sum().item() / count,
    }


def print_run_config(stage, config, args, **settings):
    if stage == 'Train':
        run_args = vars(args)
    else:
        run_args = {
            key: getattr(args, key) for key in (
                'csv', 'features_root', 'extractor', 'batch_size', 'num_workers', 'seed', 'device',
            )
        }
    payload = {'perceiver_config': config.to_diff_dict(), 'hyperparameters': {**run_args, **settings}}
    print(f'{stage} configuration\n{json.dumps(payload, indent=2, default=str)}', flush=True)


def print_evaluation(split, epoch, loss, metrics, checkpoint_path):
    print(
        f'Best epoch: {epoch} | {split} loss: {loss:.4f} | '
        f"Acc: {metrics['acc']:.2%} | "
        f"Weighted Acc (balanced): {metrics['weighted_acc']:.2%} | "
        f"PR-AUC: {metrics['pr_auc']:.4f} | Weighted F1: {metrics['weighted_f1']:.4f} | "
        f'checkpoint: {checkpoint_path}'
    )


def main():
    parser = argparse.ArgumentParser(
        description='Train a Prism Perceiver for WSI subtyping.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--config', type=Path, default=ROOT / 'config_subtyping.json')
    parser.add_argument('--dataset', default=DEFAULT_DATASET, help='Dataset directory name.')
    parser.add_argument('--csv', type=Path,
                        help='CSV with case_id, slide or slide_id, and subtype labels.')
    parser.add_argument('--features-root', type=Path,
                        help='Root containing features/<extractor>/*.pt files.')
    parser.add_argument('--extractor', default='ctranspath')
    parser.add_argument('--label-column', default='label', help='CSV column with subtype labels.')
    parser.add_argument('--positive-label', help='Positive class for PR-AUC. Defaults to the last '
                        'class in sorted order for binary labels, or macro PR-AUC for multiclass.')
    parser.add_argument('--val-fraction', type=float, default=0.15, help='Fraction of cases for validation.')
    parser.add_argument('--test-fraction', type=float, default=0.15, help='Fraction of cases for testing.')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--mean-pool', action=argparse.BooleanOptionalAction,
                        help='Average all output latents. Defaults to off for training or the saved mode for evaluation.')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=30, help='Epochs without lower validation loss.')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-2)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, help='Override the checkpoint path under TCGA/<dataset>.')
    parser.add_argument('--eval-only', action='store_true', help='Load --output and evaluate its test cases.')
    args = parser.parse_args()
    resolve_dataset_paths(parser, args, 'papillary_non_papillary_subtype.csv', 'subtyping_best_share.pt')
    if min(args.epochs, args.batch_size, args.patience) < 1:
        parser.error('--epochs, --batch-size and --patience must be positive')
    if args.num_workers < 0:
        parser.error('--num-workers must be nonnegative')
    if not (0 < args.val_fraction and 0 < args.test_fraction and args.val_fraction + args.test_fraction < 1):
        parser.error('Validation and test fractions must be positive and sum to less than 1')

    try:
        checkpoint = torch.load(args.output, map_location='cpu', weights_only=True) if args.eval_only else None
        if checkpoint is not None and not checkpoint.get('test_ids'):
            raise ValueError('Checkpoint has no held-out test case IDs. Retrain with a test split before evaluation.')
        cases, case_labels, classes = load_slides(args.csv, args.features_root, args.extractor, args.label_column)
        if checkpoint is not None:
            if checkpoint['classes'] != classes:
                raise ValueError('Checkpoint classes do not match the CSV classes')
            config_dict = checkpoint['perceiver_config']
            test_ids = checkpoint['test_ids']
            if missing := set(test_ids) - cases.keys():
                raise ValueError(f'Missing {len(missing)} test cases from checkpoint, e.g. {min(missing)}')
        else:
            config_dict = json.loads(args.config.read_text())['perceiver_config']
            train_ids, val_ids, test_ids = split_cases(
                cases, case_labels, classes, args.val_fraction, args.test_fraction, args.seed
            )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    positive_label = args.positive_label
    if positive_label is None:
        if checkpoint is not None:
            positive_label = checkpoint['positive_label']
        elif len(classes) == 2:
            positive_label = classes[-1]
    if positive_label is not None and positive_label not in classes:
        parser.error(f'--positive-label must be one of {classes}')
    positive_index = None if positive_label is None else classes.index(positive_label)

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    config = PerceiverConfig(**config_dict)
    default_mean_pool = checkpoint.get('mean_pool', False) if checkpoint is not None else False
    mean_pool = default_mean_pool if args.mean_pool is None else args.mean_pool
    model = SlideClassifier(config, len(classes), mean_pool=mean_pool).to(device)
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

    test_loader = make_loader(test_ids)
    if checkpoint is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        print_run_config('Train', config, args, optimizer=type(optimizer).__name__, **run_settings)
        train_loader = make_loader(train_ids, training=True)
        val_loader = make_loader(val_ids)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        latent_dir = Path(mkdtemp(prefix=f'{args.output.stem}_latents_', dir=args.output.parent))
        latents = model.encoder.perceiver.latents
        torch.save(latents.detach().cpu(), latent_dir / 'epoch_000.pt')
        print(f'Latent query snapshots: {latent_dir}')
        print(
            f'{len(train_ids)} train / {len(val_ids)} val / {len(test_ids)} test cases | '
            f'{len(train_loader.dataset)} train / {len(val_loader.dataset)} val / '
            f'{len(test_loader.dataset)} test slides | classes: {classes} | {device}'
        )
        print(f'PR-AUC: {positive_label or "macro one-vs-rest"}')
        best_loss, stale_epochs = float('inf'), 0
        for epoch in range(1, args.epochs + 1):
            prefix = f'{epoch:02d}/{args.epochs:02d}'
            run_epoch(model, train_loader, device, f'{prefix} Train', optimizer)
            torch.save(latents.detach().cpu(), latent_dir / f'epoch_{epoch:03d}.pt')
            val_loss, val_metrics = run_epoch(
                model, val_loader, device, f'{prefix} Val', positive_index=positive_index
            )
            print(f"{prefix} Val PR-AUC: {val_metrics['pr_auc']:.4f}")
            if val_loss < best_loss:
                best_loss, stale_epochs = val_loss, 0
                best_epoch, best_metrics = epoch, val_metrics
                print(f'Best model saved at epoch {epoch}.')
                torch.save(
                    {
                        'model': model.state_dict(), 'classes': classes, 'perceiver_config': config_dict,
                        'epoch': epoch, 'val_loss': val_loss, 'positive_label': positive_label,
                        'test_ids': test_ids, 'mean_pool': mean_pool,
                        **{f'val_{metric}': value for metric, value in val_metrics.items()},
                    },
                    args.output,
                )
            else:
                stale_epochs += 1
                if stale_epochs >= args.patience:
                    print(f'Early stopping at epoch {epoch}.')
                    break
        print_evaluation('Val', best_epoch, best_loss, best_metrics, args.output)
        checkpoint = torch.load(args.output, map_location='cpu', weights_only=True)

    model.load_state_dict(checkpoint['model'])
    print_run_config('Test', config, args, checkpoint=args.output, checkpoint_epoch=checkpoint['epoch'], **run_settings)
    test_loss, test_metrics = run_epoch(model, test_loader, device, 'Test', positive_index=positive_index)
    print_evaluation('Test', checkpoint['epoch'], test_loss, test_metrics, args.output)


if __name__ == '__main__':
    main()
