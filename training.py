import csv
import math
from statistics import mean, pstdev

import torch


def add_stopping_arguments(parser):
    parser.add_argument('--min-epochs', type=int, default=15,
                        help='First epoch eligible for both checkpoint criteria.')
    parser.add_argument('--early-stopping', action='store_true',
                        help='Enable early stopping on the validation metric.')
    parser.add_argument('--patience', type=int, default=30,
                        help='Eligible epochs without improvement in the validation metric.')


def validate_stopping_arguments(parser, args):
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.min_epochs < 0:
        parser.error('Use positive --epochs, --batch-size and --patience, and non-negative --min-epochs')
    if not args.eval_only and args.epochs < args.min_epochs:
        parser.error('--epochs must be at least --min-epochs so an epoch can qualify for checkpoint selection')


def prepare_training_log(args, log_metrics, has_test):
    if args.eval_only:
        return None
    directory = args.log_dir
    if args.fold is not None:
        directory /= f'fold{args.fold}'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'training_log.csv'
    fields = ['fold', 'epoch']
    for name in ('loss', *log_metrics):
        fields.extend((f'train_{name}', f'val_{name}'))
    fields.append('lr')
    if has_test:
        fields.extend(f'test_{name}' for name in ('loss', *log_metrics))
    with path.open('w', newline='') as file:
        csv.writer(file).writerow(fields)
    print(f'Training log: {path}', flush=True)
    return path


def best_loss_path(output):
    return output.with_name(f'{output.stem}_best_loss{output.suffix}')


def format_metrics(metrics, metric_names):
    return ' | '.join(f'{label}: {metrics[name]:.4f}' for name, label in metric_names.items())


def summarize_fold(best, fold, metric_names):
    metric_epoch, (metric_loss, metric_scores), _ = best['Metric']
    loss_epoch, (loss, loss_scores), _ = best['Loss']
    label = 'Holdout' if fold is None else f'Fold {fold}'
    print(
        f'\n========== {label} Summary ==========\n\n'
        f'Best Metric Epoch: {metric_epoch}\n'
        f'Best Val {format_metrics(metric_scores, metric_names)}\n'
        f'Corresponding Val Loss: {metric_loss:.4f}\n\n'
        f'Best Loss Epoch:   {loss_epoch}\n'
        f'Best Val Loss:     {loss:.4f}\n'
        f'Corresponding Val {format_metrics(loss_scores, metric_names)}\n',
        flush=True,
    )


def print_cv_summary(scores, metric_names):
    for stage, criterion in scores[0]:
        losses, metrics = zip(*(fold[stage, criterion] for fold in scores))
        summaries = []
        for name, label in metric_names.items():
            values = [fold_metrics[name] for fold_metrics in metrics]
            metric_std = pstdev(values) if all(map(math.isfinite, values)) else math.nan
            summaries.append(f'{label}: mean {mean(values):.4f} | std {metric_std:.4f}')
        summaries.append(f'Loss: mean {mean(losses):.4f} | std {pstdev(losses):.4f}')
        print(
            f'5-fold {stage} | Best {criterion} | ' + ' | '.join(summaries)
        )


def run_experiment(args, folds, run_split, log_metrics, metric_names):
    five_fold = args.split_mode == '5foldcv'
    test_modes = {bool(split[2]) for _, split in folds} if five_fold else {True}
    if len(test_modes) > 1:
        raise ValueError('All selected folds must use the same train/val or train/val/test format')
    has_test = True in test_modes
    log_path = prepare_training_log(args, log_metrics, has_test)
    scores = []
    for fold, split in folds:
        output = args.output
        if fold is not None:
            output = output.with_name(f'{output.stem}_fold{fold}{output.suffix}')
            print(f'Fold {fold}/5 | checkpoint: {output}', flush=True)
        if args.eval_only:
            if args.extractor == 'ctranspath' and not output.is_file():
                legacy_output = output.with_name(output.name.removeprefix('ctranspath_'))
                if legacy_output.is_file():
                    output = legacy_output
            stage = 'test' if has_test else 'validation'
            fold_scores = {(stage, 'Metric'): run_split(output, split, log_path, fold)}
            loss_path = best_loss_path(output)
            if loss_path.is_file():
                fold_scores[stage, 'Loss'] = run_split(loss_path, split, log_path, fold)
        else:
            fold_scores = run_split(output, split, log_path, fold)
        scores.append(fold_scores)
    if five_fold and args.fold is None:
        if len({frozenset(fold_scores) for fold_scores in scores}) > 1:
            print('Five-fold Best Loss summary is unavailable because some folds have no Best Loss checkpoint.')
            for fold_scores in scores:
                fold_scores.pop(('test' if has_test else 'validation', 'Loss'), None)
        print_cv_summary(scores, metric_names)


def train_epochs(args, model, optimizer, device, loaders, run_epoch, *, output, log_path, fold,
                 log_metrics, primary_metric, metric_names, checkpoint_metadata):
    best = {}
    best_metric, best_loss = -math.inf, math.inf
    stale_epochs = 0
    with log_path.open('a', newline='') as file:
        writer = csv.writer(file)
        for epoch in range(1, args.epochs + 1):
            prefix = f'{epoch:02d}/{args.epochs:02d}'
            results = {}
            for stage, loader in loaders.items():
                loss, metrics = run_epoch(
                    model, loader, device, f'{prefix} {stage}', optimizer if stage == 'Train' else None
                )
                results[stage] = loss, metrics
                values = ' | '.join(f'{name}: {value:.4f}' for name, value in metrics.items())
                print(f'{prefix} {stage} loss: {loss:.4f} | {values}', flush=True)

            train_loss, train_metrics = results['Train']
            val_loss, val_metrics = results['Val']
            row = [fold if fold is not None else 1, epoch, train_loss, val_loss]
            for name in log_metrics.values():
                row.extend((train_metrics[name], val_metrics[name]))
            row.append(optimizer.param_groups[0]['lr'])
            test_score = None
            if 'Test' in results:
                test_loss, test_metrics = results['Test']
                row.extend((test_loss, *(test_metrics[name] for name in log_metrics.values())))
                test_score = (test_loss, test_metrics)
            writer.writerow(row)
            file.flush()

            val_metric = val_metrics[primary_metric]
            eligible = epoch >= args.min_epochs
            metric_improved = eligible and math.isfinite(val_metric) and val_metric > best_metric
            loss_improved = eligible and val_loss < best_loss
            if metric_improved or loss_improved:
                checkpoint = dict(
                    checkpoint_metadata, model=model.state_dict(), epoch=epoch, val_loss=val_loss,
                    **{f'val_{name}': value for name, value in val_metrics.items()},
                )
                record = (epoch, (val_loss, val_metrics), test_score)
                if metric_improved:
                    torch.save(checkpoint, output)
                    best['Metric'] = record
                    best_metric = val_metric
                if loss_improved:
                    torch.save(checkpoint, best_loss_path(output))
                    best['Loss'] = record
                    best_loss = val_loss
            if args.early_stopping and eligible and 'Metric' in best:
                stale_epochs = 0 if metric_improved else stale_epochs + 1
                if stale_epochs >= args.patience:
                    print(f'Early stopping at epoch {epoch}.', flush=True)
                    break
    if 'Metric' not in best:
        raise ValueError(f'{output}: no eligible epoch has a defined validation {primary_metric}')
    summarize_fold(best, fold, metric_names)
    scores = {}
    for criterion in ('Metric', 'Loss'):
        epoch, val_score, test_score = best[criterion]
        scores['validation', criterion] = val_score
        if test_score is not None:
            test_loss, test_metrics = test_score
            print(
                f'Best {criterion} Epoch {epoch} | Test Loss: {test_loss:.4f} | '
                f'Test {format_metrics(test_metrics, metric_names)}',
                flush=True,
            )
            scores['test', criterion] = test_score
    return scores
