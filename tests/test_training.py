"""CPU smoke tests with a tiny real VideoMAE backbone, no model download."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import torch
    from transformers import VideoMAEConfig, VideoMAEModel, TrainerCallback
    from videomae_local import training as tr
    from videomae_local.models import MeanPoolVideoMAEClassifier, EventLevelVideoUnderstandingModel
    HAS_ML = True
except ImportError:
    HAS_ML = False


@unittest.skipUnless(HAS_ML, 'Install requirements.txt for CPU training smoke tests')
class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        original_args = tr.TrainingArguments
        def cpu_args(**kwargs):
            return original_args(**kwargs, use_cpu=True, disable_tqdm=True)
        args_patch = patch.object(tr, 'TrainingArguments', side_effect=cpu_args)
        args_patch.start()
        self.addCleanup(args_patch.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        tr.TRAIN_BATCH_SIZE = tr.EVAL_BATCH_SIZE = 1
        tr.GRADIENT_ACCUMULATION_STEPS = 2
        tr.LEARNING_RATE, tr.NUM_EPOCHS, tr.WEIGHT_DECAY = 2e-5, 2, .05
        tr.NUM_WORKERS, tr.PRECISION, tr.SEED = 0, 'fp32', 42
        tr.EARLY_STOPPING_PATIENCE = 3
        tr.MODEL_OUTPUT_ROOT = self.tmp.name
        tr.train_dataset = tr.val_dataset = [
            {'pixel_values': torch.randn(2, 4, 3, 16, 16), 'labels': torch.tensor(i % 2)}
            for i in range(4)
        ]

    @staticmethod
    def backbone(*args, **kwargs):
        config = VideoMAEConfig(image_size=16, patch_size=8, num_frames=4, tubelet_size=2,
                               hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
                               intermediate_size=16)
        return VideoMAEModel(config)

    @staticmethod
    def timesformer(*args, **kwargs):
        from transformers import TimesformerConfig, TimesformerModel
        config = TimesformerConfig(image_size=16, patch_size=8, num_frames=4, hidden_size=8,
                                   num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
        return TimesformerModel(config)

    @staticmethod
    def vivit(*args, add_pooling_layer=True, **kwargs):
        from transformers import VivitConfig, VivitModel
        config = VivitConfig(image_size=16, num_frames=4, tubelet_size=[2, 8, 8], hidden_size=8,
                             num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
        return VivitModel(config, add_pooling_layer=add_pooling_layer)

    def test_both_models_train_predict_and_reload(self):
        with patch('videomae_local.models.VideoMAEModel.from_pretrained', side_effect=self.backbone):
            for name, cls in [('baseline', MeanPoolVideoMAEClassifier), ('proposed', EventLevelVideoUnderstandingModel)]:
                with self.subTest(model=name):
                    model = cls('tiny-local', num_labels=2, label_smoothing=.05)
                    trainer, metrics = tr.train_model(model, name)
                    self.assertIn('eval_top1_macro_f1', metrics)
                    pred = trainer.predict(tr.val_dataset)
                    self.assertEqual(pred.predictions.shape, (4, 2))
                    self.assertEqual(trainer.state.global_step, 4)
                    self.assertIsNotNone(tr.find_last_valid_checkpoint(str(Path(self.tmp.name) / name)))
                    state = {k: v.clone() for k, v in trainer.model.state_dict().items()}
                    reloaded, _ = tr.train_model(cls('tiny-local', num_labels=2, label_smoothing=.05), name)
                    for k, v in reloaded.model.state_dict().items():
                        self.assertTrue(torch.equal(state[k], v), k)

    def test_video_decode_sampling_and_processor(self):
        import av
        import numpy as np
        from transformers import VideoMAEImageProcessor
        from videomae_local.models import VideoFolderDataset, VideoDataCollator
        root = Path(self.tmp.name)
        cls_dir = root / 'train' / 'dive'
        cls_dir.mkdir(parents=True)
        video = cls_dir / 'clip.mp4'
        with av.open(str(video), mode='w') as container:
            stream = container.add_stream('mpeg4', rate=8)
            stream.width = stream.height = 16
            stream.pix_fmt = 'yuv420p'
            for i in range(8):
                frame = av.VideoFrame.from_ndarray(np.full((16, 16, 3), i * 25, dtype=np.uint8), format='rgb24')
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        processor = VideoMAEImageProcessor(size={'shortest_edge': 16}, crop_size={'height': 16, 'width': 16})
        dataset = VideoFolderDataset(root, 'train', processor, {'dive': 0}, num_frames=4, num_clips=2, train=False)
        batch = VideoDataCollator()([dataset[0]])
        self.assertEqual(tuple(batch['pixel_values'].shape), (1, 2, 4, 3, 16, 16))
        self.assertEqual(batch['labels'].tolist(), [0])
        self.assertTrue(torch.isfinite(batch['pixel_values']).all())

    def test_run_exports_and_configuration_guard(self):
        import os
        from types import SimpleNamespace
        from transformers import VideoMAEImageProcessor
        root = Path(self.tmp.name)
        prepared = root / 'prepared'
        prepared.mkdir()
        (prepared / 'READY.json').write_text(json.dumps({'signature': 'test-split'}))
        (prepared / 'label_map.json').write_text(json.dumps({'label2id': {'a': 0, 'b': 1}}))
        class Samples(list):
            pass
        samples = Samples(tr.train_dataset)
        samples.samples = [(f'clip-{i}.mp4', i % 2) for i in range(len(samples))]
        options = SimpleNamespace(work_dir=root, batch_size=1, eval_batch_size=1, epochs=1,
                                  learning_rate=2e-5, seed=42, precision='fp32', patience=3,
                                  num_workers=0, model='both', backbone='small', num_clips=4)
        processor = VideoMAEImageProcessor()
        with patch.dict(os.environ, {'MPLCONFIGDIR': str(root / 'mpl')}), \
             patch('videomae_local.models.VideoMAEModel.from_pretrained', side_effect=self.backbone), \
             patch.object(tr.VideoMAEImageProcessor, 'from_pretrained', return_value=processor), \
             patch.object(tr, 'VideoFolderDataset', return_value=samples), \
             patch.object(torch.cuda, 'get_device_properties', return_value=SimpleNamespace(total_memory=16 * 1024**3)):
            tr.run(options, prepared)
            for name in ('baseline', 'proposed'):
                dest = root / 'final_outputs' / name
                for filename in ('metrics.json', 'test_predictions.npz', 'test_samples.csv',
                                 'confusion_matrix.csv', 'confusion_matrix.png', 'classification_report.csv',
                                 'model/model.safetensors', 'model/config.json', 'model/preprocessor_config.json'):
                    self.assertTrue((dest / filename).is_file(), filename)
            self.assertTrue((root / 'final_outputs' / 'model_comparison.csv').is_file())
            # Default 4-clip small runs keep their original checkpoint names.
            self.assertTrue((root / 'checkpoints' / 'proposed_videomae_small_v8_diving48').is_dir())
            options.epochs = 2
            with self.assertRaisesRegex(ValueError, 'Resume configuration changed'):
                tr.run(options, prepared)

            # clip2 / proposed-only variant (the *_clip2_OnlyProposed notebooks) in a fresh work-dir.
            clip2 = root / 'clip2'
            clip2.mkdir()  # prepare_dataset creates the work-dir in real runs
            clip2_opts = SimpleNamespace(**{**vars(options), 'work_dir': clip2, 'epochs': 1,
                                            'model': 'proposed', 'backbone': 'base', 'num_clips': 2})
            tr.run(clip2_opts, prepared)
            config = json.loads((clip2 / 'training_config.json').read_text())
            self.assertEqual((config['backbone'], config['num_clips']), ('MCG-NJU/videomae-base', 2))
            self.assertTrue((clip2 / 'checkpoints' / 'proposed_videomae_base_v8_clip2_diving48').is_dir())
            self.assertFalse((clip2 / 'final_outputs' / 'baseline').exists())
            import pandas as pd
            row = pd.read_csv(clip2 / 'final_outputs' / 'model_comparison.csv').to_dict('records')
            self.assertEqual([(r['model'], r['num_clips']) for r in row], [('proposed', 2)])

            # TimeSformer-Base notebook (8 frames/clip), proposed-only, 3 clips.
            ts = root / 'timesformer_clip3'
            ts.mkdir()
            ts_opts = SimpleNamespace(**{**vars(clip2_opts), 'work_dir': ts, 'backbone': 'timesformer',
                                         'num_clips': 3})
            with patch('videomae_local.models.TimesformerModel.from_pretrained', side_effect=self.timesformer):
                tr.run(ts_opts, prepared)
            config = json.loads((ts / 'training_config.json').read_text())
            self.assertEqual((config['backbone'], config['num_frames'], config['num_clips']),
                             ('facebook/timesformer-base-finetuned-k400', 8, 3))
            self.assertTrue((ts / 'checkpoints' / 'proposed_timesformer_base_v8_clip3_diving48').is_dir())
            row = pd.read_csv(ts / 'final_outputs' / 'model_comparison.csv').to_dict('records')
            self.assertEqual([(r['model'], r['num_clips'], r['num_frames']) for r in row], [('proposed', 3, 8)])

            # ViViT-Base notebook (32 frames/clip): baseline + proposed, ViViT processor, no pooler.
            vv = root / 'vivit_clip4'
            vv.mkdir()
            vv_opts = SimpleNamespace(**{**vars(clip2_opts), 'work_dir': vv, 'backbone': 'vivit',
                                         'num_clips': 4, 'model': 'both'})
            vivit_processor = tr.VivitImageProcessor()
            with patch('videomae_local.models.VivitModel.from_pretrained', side_effect=self.vivit) as load, \
                 patch.object(tr.VivitImageProcessor, 'from_pretrained', return_value=vivit_processor):
                tr.run(vv_opts, prepared)
            self.assertEqual({c.kwargs.get('add_pooling_layer') for c in load.call_args_list}, {False})
            config = json.loads((vv / 'training_config.json').read_text())
            self.assertEqual((config['backbone'], config['num_frames']), ('google/vivit-b-16x2-kinetics400', 32))
            for name in ('baseline', 'proposed'):
                self.assertTrue((vv / 'checkpoints' / f'{name}_vivit_base_v8_diving48').is_dir())
            saved = json.loads((vv / 'final_outputs' / 'proposed' / 'model' / 'preprocessor_config.json').read_text())
            self.assertEqual(saved['image_processor_type'], 'VivitImageProcessor')

    def test_auto_batch_size_per_backbone(self):
        self.assertEqual([tr.auto_batch_size(b, 40) for b in ('small', 'base', 'large', 'timesformer', 'vivit')], [8, 4, 2, 4, 2])
        self.assertEqual([tr.auto_batch_size(b, 16) for b in ('small', 'base', 'large')], [2, 1, 1])
        for backbone in tr.AUTO_BATCH:
            for gb in (8, 24, 80):
                self.assertEqual(48 % tr.auto_batch_size(backbone, gb), 0)

    def test_resume_after_epoch(self):
        class StopAfterEpoch(TrainerCallback):
            def on_epoch_end(self, args, state, control, **kwargs):
                control.should_training_stop = True
        original_trainer = tr.ResumeAnywhereTrainer
        def make_trainer(**kwargs):
            kwargs['callbacks'].append(StopAfterEpoch())
            return original_trainer(**kwargs)
        with patch('videomae_local.models.VideoMAEModel.from_pretrained', side_effect=self.backbone):
            with patch.object(tr, 'ResumeAnywhereTrainer', side_effect=make_trainer):
                trainer, _ = tr.train_model(MeanPoolVideoMAEClassifier('tiny', 2), 'resume')
            self.assertEqual(trainer.state.global_step, 2)
            # Simulate interruption after the saved epoch, before successful completion marker.
            (Path(self.tmp.name) / 'resume' / 'TRAINING_DONE.json').unlink()
            resumed, _ = tr.train_model(MeanPoolVideoMAEClassifier('tiny', 2), 'resume')
            self.assertEqual(resumed.state.global_step, 4)
            self.assertEqual(resumed.state.epoch, 2)
            done = json.loads((Path(self.tmp.name) / 'resume' / 'TRAINING_DONE.json').read_text())
            self.assertEqual(done['global_step'], 4)
            # optimizer.pt của checkpoint mới nhất bị cắt cụt (tải dở): lùi về checkpoint trước.
            run_dir = Path(self.tmp.name) / 'resume'
            self.assertEqual(tr.find_last_valid_checkpoint(str(run_dir)), str(run_dir / 'checkpoint-4'))
            opt = run_dir / 'checkpoint-4' / 'optimizer.pt'
            opt.write_bytes(opt.read_bytes()[: opt.stat().st_size // 2])
            self.assertEqual(tr.corrupt_checkpoint_files(str(run_dir / 'checkpoint-4')), ['optimizer.pt'])
            self.assertEqual(tr.find_last_valid_checkpoint(str(run_dir)), str(run_dir / 'checkpoint-2'))

    def test_resume_checkpoint_from_other_optimizer_impl(self):
        # Checkpoint Modal (torch 2.6, AdamW foreach) resume trên GB10 (torch 2.9, AdamW fused) và ngược lại.
        class StopAfterEpoch(TrainerCallback):
            def on_epoch_end(self, args, state, control, **kwargs):
                control.should_training_stop = True
        original_trainer = tr.ResumeAnywhereTrainer
        def make_trainer(**kwargs):
            kwargs['callbacks'].append(StopAfterEpoch())
            return original_trainer(**kwargs)
        run_dir = Path(self.tmp.name) / 'other_impl'
        with patch('videomae_local.models.VideoMAEModel.from_pretrained', side_effect=self.backbone):
            with patch.object(tr, 'ResumeAnywhereTrainer', side_effect=make_trainer):
                trainer, _ = tr.train_model(MeanPoolVideoMAEClassifier('tiny', 2), 'other_impl')
            expected = {k: trainer.optimizer.param_groups[0].get(k) for k in tr.OPTIMIZER_IMPL_KEYS}
            # Giả lập checkpoint do optimizer kiểu khác lưu.
            opt_path = run_dir / 'checkpoint-2' / 'optimizer.pt'
            state = torch.load(opt_path, weights_only=False)
            for group in state['param_groups']:
                group['foreach'], group['fused'] = not bool(expected.get('foreach')), None
            torch.save(state, opt_path)
            # ... trên máy / tài khoản Modal khác: best_model_checkpoint là đường dẫn của máy đó.
            state_path = run_dir / 'checkpoint-2' / 'trainer_state.json'
            trainer_state = json.loads(state_path.read_text())
            trainer_state['best_model_checkpoint'] = '/__modal/volumes/vo-other/runs/x/checkpoint-2'
            state_path.write_text(json.dumps(trainer_state))
            (run_dir / 'TRAINING_DONE.json').unlink()
            resumed, _ = tr.train_model(MeanPoolVideoMAEClassifier('tiny', 2), 'other_impl')
            self.assertEqual(resumed.state.global_step, 4)
            self.assertEqual(json.loads(state_path.read_text())['best_model_checkpoint'], str(run_dir / 'checkpoint-2'))
            self.assertTrue(Path(resumed.state.best_model_checkpoint).is_dir())
            for group in resumed.optimizer.param_groups:
                self.assertEqual({k: group.get(k) for k in tr.OPTIMIZER_IMPL_KEYS}, expected)


@unittest.skipUnless(HAS_ML and torch.cuda.is_available(), 'Cần GPU CUDA')
class OptimizerImplCudaTests(unittest.TestCase):
    """Đúng tình huống Modal -> GB10: state AdamW foreach nạp vào AdamW fused (và ngược lại), bước fp16 GradScaler."""

    def check(self, saved_kwargs, live_kwargs):
        layer = torch.nn.Linear(4, 2).cuda()
        def train_step(opt, scaler=None):
            loss = layer(torch.randn(3, 4, device='cuda')).square().mean()
            if scaler is None:
                loss.backward(); opt.step()
            else:
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            opt.zero_grad()
        saved = torch.optim.AdamW(layer.parameters(), lr=1e-3, **saved_kwargs)
        train_step(saved)
        state = saved.state_dict()
        live = torch.optim.AdamW(layer.parameters(), lr=1e-3, **live_kwargs)
        impl = tr.optimizer_impl(live)
        live.load_state_dict(state)
        tr.restore_optimizer_impl(live, impl)
        train_step(live, torch.amp.GradScaler('cuda'))
        for p in layer.parameters():
            self.assertEqual(float(live.state[p]['step']), 2.0)

    def test_foreach_checkpoint_into_fused(self):
        self.check({'foreach': True}, {'fused': True})

    def test_fused_checkpoint_into_foreach(self):
        self.check({'fused': True}, {'foreach': True})


if __name__ == '__main__':
    unittest.main()
