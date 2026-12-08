"""Single-GPU training, checkpoint recovery and evaluation."""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from transformers import Trainer, TrainingArguments, VideoMAEImageProcessor, VivitImageProcessor, EarlyStoppingCallback, set_seed
from prepare_data import write_json
from .models import VideoFolderDataset, VideoDataCollator, MeanPoolVideoMAEClassifier, EventLevelVideoUnderstandingModel

BACKBONES = {
    "small": "MCG-NJU/videomae-small-finetuned-kinetics",
    "base": "MCG-NJU/videomae-base",
    "large": "MCG-NJU/videomae-large",
    # Notebook Diving48_TimeSformer_Base_v8_clip2_OnlyProposed_local.
    "timesformer": "facebook/timesformer-base-finetuned-k400",
    # Notebook Diving48_ViViT_Base_v8.
    "vivit": "google/vivit-b-16x2-kinetics400",
}
# Frames per clip used in pretraining: TimeSformer-Base 8, ViViT-B/16x2 32, VideoMAE 16.
NUM_FRAMES = {"small": 16, "base": 16, "large": 16, "timesformer": 8, "vivit": 32}
# Backbone model class / run-name tag; VideoMAE keys map to "videomae".
FAMILY = {"timesformer": "timesformer", "vivit": "vivit"}
BACKBONE_NAME = BACKBONES["small"]
# (min GPU GB, batch): notebooks dùng 8 / 4 / 2 trên A100 40GB cho small / base / large.
AUTO_BATCH = {
    "small": ((35, 8), (20, 4), (0, 2)),
    "base": ((35, 4), (20, 2), (0, 1)),
    "large": ((35, 2), (0, 1)),
    "timesformer": ((35, 4), (20, 2), (0, 1)),  # notebook: 4 x 12 on A100 40GB
    "vivit": ((35, 2), (0, 1)),  # 3136 tokens/clip, global attention; notebook: 2 x 24 on A100 40GB
}


def auto_batch_size(backbone, gpu_gb):
    return next(batch for min_gb, batch in AUTO_BATCH[backbone] if gpu_gb >= min_gb)

# =========================
# 10) Metrics: Top@1 và Top@5
# =========================
def topk_predictions(logits, k=5):
    """Return top-k predicted class indices for each sample."""
    k = min(k, logits.shape[1])
    return np.argsort(logits, axis=1)[:, -k:][:, ::-1]


def topk_accuracy(logits, labels, k=5):
    """Top-k accuracy: correct if the true label appears in top-k predictions."""
    topk = topk_predictions(logits, k)
    return np.mean([label in topk_i for label, topk_i in zip(labels, topk)])


def topk_macro_f1(logits, labels, k=5):
    """
    Top-k macro F1 for single-label multi-class classification.
    """
    num_classes = logits.shape[1]
    k = min(k, num_classes)
    topk = topk_predictions(logits, k)

    y_true = np.zeros((len(labels), num_classes), dtype=int)
    y_true[np.arange(len(labels)), labels] = 1

    y_pred = np.zeros((len(labels), num_classes), dtype=int)
    for i, pred_indices in enumerate(topk):
        y_pred[i, pred_indices] = 1

    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def compute_metrics(eval_pred):
    logits, labels = eval_pred

    # Top@1
    top1_preds = np.argmax(logits, axis=-1)
    top1_acc = accuracy_score(labels, top1_preds)
    top1_macro_f1 = f1_score(labels, top1_preds, average="macro", zero_division=0)

    # Top@5
    top5_acc = topk_accuracy(logits, labels, k=5)

    return {
        "top1_macro_f1": top1_macro_f1,
        "top1_acc": top1_acc,
        "top5_acc": top5_acc,
    }

import re
from transformers import TrainerCallback

WARMUP_KWARGS = {"warmup_ratio": 0.1}

def build_training_args(run_name, output_dir):
    return TrainingArguments(
        output_dir=output_dir,
        run_name=run_name,
        remove_unused_columns=False,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        weight_decay=WEIGHT_DECAY,
        **WARMUP_KWARGS,
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        label_smoothing_factor=0.0,  # Model applies smoothing exactly once.

        metric_for_best_model="top1_macro_f1",
        greater_is_better=True,

        save_total_limit=2,
        fp16=(PRECISION == "fp16"),
        bf16=(PRECISION == "bf16"),
        seed=SEED,
        data_seed=SEED,
        restore_callback_states_from_checkpoint=True,
        dataloader_drop_last=False,
        report_to="none",

        dataloader_num_workers=NUM_WORKERS,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=(NUM_WORKERS > 0),
        dataloader_prefetch_factor=2 if NUM_WORKERS > 0 else None,
    )


class EpochProgressCallback(TrainerCallback):
    """Persist epoch metrics and mark a successfully completed training run."""

    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.metrics_csv = os.path.join(output_dir, "epoch_metrics.csv")
        self.done_file = os.path.join(output_dir, "TRAINING_DONE.json")

    def _dump_log_history(self, state):
        os.makedirs(self.output_dir, exist_ok=True)
        pd.DataFrame(state.log_history).to_csv(self.metrics_csv, index=False)

    def on_evaluate(self, args, state, control, **kwargs):
        self._dump_log_history(state)

    def on_train_end(self, args, state, control, **kwargs):
        self._dump_log_history(state)
        with open(self.done_file + ".tmp", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "best_model_checkpoint": state.best_model_checkpoint,
                    "global_step": state.global_step,
                    "epoch": state.epoch,
                },
                f,
            )
        os.replace(self.done_file + ".tmp", self.done_file)


def find_last_valid_checkpoint(output_dir):
    """Checkpoint-<step> mới nhất có đủ file để resume. Bỏ qua checkpoint ghi dở (ví dụ mất kết nối giữa chừng)."""
    if not os.path.isdir(output_dir):
        return None
    candidates = []
    for name in os.listdir(output_dir):
        m = re.fullmatch(r"checkpoint-(\d+)", name)
        path = os.path.join(output_dir, name)
        if m and os.path.isdir(path):
            candidates.append((int(m.group(1)), path))
    for _, path in sorted(candidates, reverse=True):
        has_weights = any(os.path.exists(os.path.join(path, w)) for w in ("model.safetensors", "pytorch_model.bin"))
        has_state = all(os.path.exists(os.path.join(path, f)) for f in ("optimizer.pt", "scheduler.pt", "trainer_state.json", "rng_state.pth"))
        if not (has_weights and has_state):
            print("Bỏ qua checkpoint chưa đầy đủ:", path)
            continue
        broken = corrupt_checkpoint_files(path)
        if broken:
            print(f"Bỏ qua checkpoint hỏng {path}: {', '.join(broken)} (tải / ghi dở?). Lùi về checkpoint trước.")
            continue
        return path
    return None


def corrupt_checkpoint_files(ckpt_dir):
    """Tên các file của checkpoint bị cắt cụt / hỏng. File torch.save là zip: kiểm tra CRC từng phần (đọc hết file,
    vài giây cho optimizer.pt 700 MB); safetensors: kích thước phải khớp header."""
    import struct
    import zipfile
    broken = []
    for name in sorted(os.listdir(ckpt_dir)):
        path = os.path.join(ckpt_dir, name)
        try:
            if name.endswith((".pt", ".pth", ".bin")):
                # torch.save (từ torch 1.6) luôn ghi zip; file cắt cụt mất central directory -> không còn là zip.
                with zipfile.ZipFile(path) as z:
                    if z.testzip() is not None:
                        broken.append(name)
            elif name.endswith(".safetensors"):
                with open(path, "rb") as f:
                    header_len = struct.unpack("<Q", f.read(8))[0]
                    header = json.loads(f.read(header_len))
                end = max((t["data_offsets"][1] for k, t in header.items() if k != "__metadata__"), default=0)
                if os.path.getsize(path) != 8 + header_len + end:
                    broken.append(name)
            elif name == "trainer_state.json":
                with open(path, encoding="utf-8") as f:
                    json.load(f)
        except Exception:
            broken.append(name)
    return broken


def relink_best_checkpoint(ckpt_dir, output_dir):
    """best_model_checkpoint là đường dẫn tuyệt đối của máy đã lưu (trên Modal kèm ID volume của tài khoản đó).
    Checkpoint chép sang máy / tài khoản khác: trỏ lại vào output_dir, nếu không Trainer không nạp được best
    model lúc kết thúc và có thể xoá nhầm nó khi xoay vòng save_total_limit."""
    state_path = os.path.join(ckpt_dir, "trainer_state.json")
    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)
    best = state.get("best_model_checkpoint")
    if not best or os.path.isdir(best):
        return
    local = os.path.join(output_dir, os.path.basename(best.rstrip("/")))
    if os.path.isdir(local):
        print(f"best_model_checkpoint {best} -> {local}")
        state["best_model_checkpoint"] = local
        with open(state_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        os.replace(state_path + ".tmp", state_path)


def load_weights_from_checkpoint(model, ckpt_dir):
    st_path = os.path.join(ckpt_dir, "model.safetensors")
    if os.path.exists(st_path):
        from safetensors.torch import load_file
        state_dict = load_file(st_path)
    else:
        state_dict = torch.load(os.path.join(ckpt_dir, "pytorch_model.bin"), map_location="cpu")
    model.load_state_dict(state_dict)


# Cách optimizer chạy (không phải trạng thái học): phụ thuộc máy/phiên bản torch, không nên lấy từ checkpoint.
OPTIMIZER_IMPL_KEYS = ("fused", "foreach", "capturable")


def optimizer_impl(optimizer):
    """Cờ fused/foreach/capturable của từng param_group (đọc trước khi nạp checkpoint)."""
    optimizer = getattr(optimizer, "optimizer", optimizer)  # AcceleratedOptimizer -> torch optimizer
    return [{k: g[k] for k in OPTIMIZER_IMPL_KEYS if k in g} for g in optimizer.param_groups]


def restore_optimizer_impl(optimizer, impl):
    """Sau optimizer.load_state_dict: trả lại cờ của optimizer hiện tại và đặt tensor step đúng chỗ cờ đó cần.
    torch chọn chỗ đặt step lúc nạp theo cờ của checkpoint: foreach để step trên CPU, còn fused/capturable
    cần step float32 cùng device với tham số."""
    optimizer = getattr(optimizer, "optimizer", optimizer)
    for group, flags in zip(optimizer.param_groups, impl):
        group.update(flags)
        on_device = bool(group.get("fused") or group.get("capturable"))
        for p in group["params"]:
            state = optimizer.state.get(p)
            step = state.get("step") if state else None
            if torch.is_tensor(step):
                state["step"] = step.to(device=p.device, dtype=torch.float32) if on_device else step.cpu()


class ResumeAnywhereTrainer(Trainer):
    """Resume checkpoint tạo trên máy khác. transformers chọn adamw_torch_fused khi torch >= 2.8 và adamw_torch
    khi cũ hơn; optimizer.load_state_dict lại chép cờ fused/foreach của checkpoint vào param_groups. Checkpoint
    Modal (torch 2.6, foreach) nạp vào GB10 (torch 2.9, fused) khi đó lỗi fp16: "Expected grad_scale and
    found_inf to be None". Giữ cờ của optimizer hiện tại; moment/step của Adam vẫn nạp từ checkpoint."""

    def _load_optimizer_and_scheduler(self, checkpoint):
        impl = optimizer_impl(self.optimizer) if self.optimizer is not None else None
        super()._load_optimizer_and_scheduler(checkpoint)
        if impl:
            restore_optimizer_impl(self.optimizer, impl)


def train_model(model, run_name):
    output_dir = os.path.join(MODEL_OUTPUT_ROOT, run_name)
    args = build_training_args(run_name, output_dir)
    progress_cb = EpochProgressCallback(output_dir)

    trainer = ResumeAnywhereTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=VideoDataCollator(),
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE),
            progress_cb,
        ],
    )

    trainer.label_names = ["labels"]
    if os.path.exists(progress_cb.done_file):
        with open(progress_cb.done_file, "r", encoding="utf-8") as f:
            done_info = json.load(f)
        if not done_info.get("best_model_checkpoint"):
            raise RuntimeError(f"{progress_cb.done_file} không có best_model_checkpoint. Xoá file này để train lại/resume.")
        best_ckpt = os.path.join(output_dir, os.path.basename(done_info["best_model_checkpoint"]))
        print(f"[{run_name}] Đã train xong trước đó ({done_info['epoch']:.0f} epoch). Nạp best checkpoint: {best_ckpt}")
        load_weights_from_checkpoint(trainer.model, best_ckpt)
    else:
        resume_ckpt = find_last_valid_checkpoint(output_dir)
        if resume_ckpt:
            print(f"[{run_name}] Tìm thấy checkpoint, TIẾP TỤC train từ: {resume_ckpt}")
            relink_best_checkpoint(resume_ckpt, output_dir)
        else:
            print(f"[{run_name}] Chưa có checkpoint, train từ đầu.")
        trainer.train(resume_from_checkpoint=resume_ckpt)

    val_metrics = trainer.evaluate(eval_dataset=val_dataset)

    print(f"{run_name} validation metric keys:", val_metrics.keys())

    return trainer, val_metrics

def check_gpu(precision):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU unavailable. Install a CUDA-enabled PyTorch build and check nvidia-smi.')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise RuntimeError('Use python train.py with one visible GPU; distributed training is not supported.')
    if precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('This GPU does not support bf16; use --precision fp16 or fp32.')
    print(f'GPU: {torch.cuda.get_device_name(0)}; torch={torch.__version__}', flush=True)


def run(options, prepared):
    # Globals are used by the training helpers ported from the notebook.
    global TRAIN_BATCH_SIZE, EVAL_BATCH_SIZE, GRADIENT_ACCUMULATION_STEPS
    global LEARNING_RATE, NUM_EPOCHS, WEIGHT_DECAY, NUM_WORKERS, PRECISION, SEED
    global MODEL_OUTPUT_ROOT, EARLY_STOPPING_PATIENCE, train_dataset, val_dataset
    work = options.work_dir
    backbone_key, num_clips = options.backbone, options.num_clips
    backbone_name = BACKBONES[backbone_key]
    num_frames = NUM_FRAMES[backbone_key]
    family = FAMILY.get(backbone_key, 'videomae')
    config_path = work / 'training_config.json'
    previous = json.loads(config_path.read_text()) if config_path.exists() else None
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    batch = options.batch_size or (previous['batch_size'] if previous else auto_batch_size(backbone_key, gpu_gb))
    eval_batch = options.eval_batch_size or (previous['eval_batch_size'] if previous else batch)
    # Same keys as before so existing work-dirs still resume.
    config = {
        'backbone': backbone_name, 'batch_size': batch, 'eval_batch_size': eval_batch,
        'gradient_accumulation_steps': 48 // batch, 'epochs': options.epochs,
        'learning_rate': options.learning_rate, 'seed': options.seed,
        'precision': options.precision, 'patience': options.patience,
        'num_frames': num_frames, 'num_clips': num_clips, 'dropout': .25, 'weight_decay': .05,
        'label_smoothing': .05, 'freeze_backbone': False,
        'split_signature': json.loads((prepared / 'READY.json').read_text())['signature'],
    }
    if previous and previous != config:
        diff = [k for k in set(previous) | set(config) if previous.get(k) != config.get(k)]
        raise ValueError(f'Resume configuration changed: {diff}. Restore original flags or use a new --work-dir.')
    write_json(config_path, config)
    TRAIN_BATCH_SIZE, EVAL_BATCH_SIZE = batch, eval_batch
    GRADIENT_ACCUMULATION_STEPS = 48 // batch
    LEARNING_RATE, NUM_EPOCHS, WEIGHT_DECAY = options.learning_rate, options.epochs, .05
    NUM_WORKERS, PRECISION, SEED = options.num_workers, options.precision, options.seed
    EARLY_STOPPING_PATIENCE = options.patience
    MODEL_OUTPUT_ROOT = str(work / 'checkpoints')
    final_root = work / 'final_outputs'
    final_root.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    mapping = json.loads((prepared / 'label_map.json').read_text())
    label2id = mapping['label2id']
    classes = sorted(label2id, key=label2id.get)
    # ViViT scales pixels to [-1, 1]; the TimeSformer checkpoint ships a VideoMAEImageProcessor config.
    processor_cls = VivitImageProcessor if family == 'vivit' else VideoMAEImageProcessor
    processor = processor_cls.from_pretrained(backbone_name)
    datasets = {
        split: VideoFolderDataset(prepared, split, processor, label2id, num_frames=num_frames,
                                  num_clips=num_clips, train=(split == 'train'))
        for split in ('train', 'val', 'test')
    }
    train_dataset, val_dataset = datasets['train'], datasets['val']
    print(f'Backbone {backbone_name}; {num_clips} clips x {num_frames} frames; '
          f'batch {batch} x accumulation {GRADIENT_ACCUMULATION_STEPS} = 48', flush=True)
    selected = ['baseline', 'proposed'] if options.model == 'both' else [options.model]
    # 4-clip runs keep the original run names so old checkpoints resume.
    clip_tag = '' if num_clips == 4 else f'_clip{num_clips}'
    for name in selected:
        set_seed(SEED)
        if name == 'baseline':
            model = MeanPoolVideoMAEClassifier(backbone_name=backbone_name, num_labels=len(classes),
                                               dropout=.25, freeze_backbone=False, label_smoothing=.05,
                                               backbone_family=family)
        else:
            model = EventLevelVideoUnderstandingModel(
                backbone_name=backbone_name, num_labels=len(classes), dropout=.25,
                freeze_backbone=False, label_smoothing=.05, max_num_clips=max(num_clips, 8),
                backbone_family=family)
        # Store task labels rather than Kinetics labels in exported config.
        model.config.id2label = {i: c for c, i in label2id.items()}
        model.config.label2id = label2id
        # VideoMAE: <model>_videomae_<size>_v8...; TimeSformer / ViViT: <model>_<family>_base_v8...
        tag = f'videomae_{backbone_key}' if family == 'videomae' else f'{family}_base'
        run_name = f'{name}_{tag}_v8{clip_tag}_diving48'
        trainer, val_metrics = train_model(model, run_name)
        dest = final_root / name
        dest.mkdir(parents=True, exist_ok=True)
        prediction = trainer.predict(datasets['test'])
        logits, labels = prediction.predictions, prediction.label_ids
        preds = logits.argmax(axis=-1)
        np.savez_compressed(dest / 'test_predictions.npz', logits=logits, labels=labels)
        # Preserve prediction ordering for tracing results back to clips.
        top5 = topk_predictions(logits)
        pd.DataFrame({'video_path': [s[0] for s in datasets['test'].samples],
                      'label': labels, 'prediction': preds,
                      'top5_classes': [json.dumps([classes[i] for i in row]) for row in top5],
                      'hit_top5': [bool(y in row) for y, row in zip(labels, top5)]
                      }).to_csv(dest / 'test_samples.csv', index=False)
        report = classification_report(labels, preds, labels=np.arange(len(classes)),
                                       target_names=classes, zero_division=0, output_dict=True)
        pd.DataFrame(report).transpose().to_csv(dest / 'classification_report.csv')
        matrix = confusion_matrix(labels, preds, labels=np.arange(len(classes)))
        pd.DataFrame(matrix, index=classes, columns=classes).to_csv(dest / 'confusion_matrix.csv')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(18, 16))
        ax.imshow(matrix)
        ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=5)
        ax.set_yticks(range(len(classes)), classes, fontsize=5)
        ax.set(xlabel='Predicted label', ylabel='True label', title=f'{name}: test confusion matrix')
        fig.tight_layout()
        fig.savefig(dest / 'confusion_matrix.png', dpi=150)
        plt.close(fig)
        results = {'model': name, 'validation': val_metrics,
                   'test': compute_metrics((logits, labels))}
        write_json(dest / 'metrics.json', results)
        trainer.save_model(str(dest / 'model'))
        processor.save_pretrained(dest / 'model')
        model.config.save_pretrained(dest / 'model')
        write_json(dest / 'model' / 'label_map.json', mapping)
        write_json(dest / 'model' / 'training_config.json', {**config, 'model': name})
        print(json.dumps(results, indent=2), flush=True)
        # Finish evaluation/export before allocating the second model on the GPU.
        del trainer, model, prediction
        gc.collect()
        torch.cuda.empty_cache()
    rows = []
    for name in ('baseline', 'proposed'):
        metric_path = final_root / name / 'metrics.json'
        if metric_path.exists():
            metric = json.loads(metric_path.read_text())
            rows.append({'model': name, 'backbone': backbone_name,
                         'num_clips': num_clips, 'num_frames': num_frames,
                         **{f'val_{k}': v for k, v in metric['validation'].items()},
                         **{f'test_{k}': v for k, v in metric['test'].items()}})
    pd.DataFrame(rows).to_csv(final_root / 'model_comparison.csv', index=False)
