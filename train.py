#!/usr/bin/env python3
"""Local GPU entry point; --prepare-only and --help work without ML dependencies."""
import argparse
from pathlib import Path
from prepare_data import download_from_hf, prepare_dataset

BACKBONE_CHOICES = ('small', 'base', 'large', 'timesformer', 'vivit')  # keys of videomae_local.training.BACKBONES


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, help='Folder with the Diving48 JSONs and archive (default ../Dataset)')
    p.add_argument('--work-dir', type=Path, default=Path('./runs/diving48_v8_small'))
    p.add_argument('--videos-dir', type=Path, help='Already extracted Diving48 videos; skips tar extraction')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--backbone', choices=BACKBONE_CHOICES, default='small',
                   help='small=videomae-small-finetuned-kinetics, base=videomae-base, large=videomae-large, '
                        'timesformer=facebook/timesformer-base-finetuned-k400 (8 frames/clip), '
                        'vivit=google/vivit-b-16x2-kinetics400 (32 frames/clip)')
    p.add_argument('--num-clips', type=int, default=4, help='Clips per video (16 frames VideoMAE, 8 TimeSformer, 32 ViViT; clip2 notebooks: 2)')
    p.add_argument('--model', choices=['both', 'baseline', 'proposed'], default='both')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, help='Divisor of 48; otherwise choose by backbone and GPU memory')
    p.add_argument('--eval-batch-size', type=int)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--learning-rate', type=float, default=2e-5)
    p.add_argument('--precision', choices=['fp16', 'bf16', 'fp32'], default='fp16')
    p.add_argument('--patience', type=int, default=3)
    hf = p.add_argument_group('Hugging Face dataset (instead of --data-dir); private repo: export HF_TOKEN=hf_...')
    hf.add_argument('--hf-repo', help='Dataset repo id, e.g. username/diving48')
    hf.add_argument('--hf-revision', help='Branch, tag or commit (default main)')
    hf.add_argument('--hf-subfolder', default='', help='Folder in the repo holding the files')
    hf.add_argument('--hf-videos', default='Diving48_rgb.tar.gz', help='.tar.gz archive or folder of videos in the repo')
    hf.add_argument('--hf-download-dir', type=Path, help='Default <work-dir>/hf_download')
    args = p.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.num_workers < 0 or args.learning_rate <= 0:
        p.error('epochs/patience/lr must be positive; num-workers must be nonnegative')
    if args.num_clips < 1:
        p.error('--num-clips must be positive')
    if args.batch_size is not None and (args.batch_size < 1 or 48 % args.batch_size):
        p.error('--batch-size must be a positive divisor of 48')
    if args.eval_batch_size is not None and args.eval_batch_size < 1:
        p.error('--eval-batch-size must be positive')
    if args.hf_repo and args.data_dir:
        p.error('use either --data-dir or --hf-repo, not both')
    args.work_dir = args.work_dir.resolve()
    return args


def main():
    args = parse_args()
    if not args.prepare_only:
        from videomae_local.training import check_gpu, run
        check_gpu(args.precision)
    archive, videos_dir = None, args.videos_dir
    if args.hf_repo:
        data_dir, archive, hf_videos = download_from_hf(
            args.hf_repo, args.hf_download_dir or args.work_dir / 'hf_download', args.hf_revision,
            args.hf_subfolder, args.hf_videos, need_videos=videos_dir is None)
        videos_dir = videos_dir or hf_videos
    else:
        data_dir = args.data_dir or Path('../Dataset')
    prepared = prepare_dataset(data_dir, args.work_dir, videos_dir, args.seed, archive=archive)
    if not args.prepare_only:
        run(args, prepared)


if __name__ == '__main__':
    main()
