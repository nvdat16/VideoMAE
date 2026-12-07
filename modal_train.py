"""Train Diving48 on Modal H100 GPUs, reusing scripts/train_clip2_proposed.sh.

Data, extracted videos, checkpoints and results live on the Modal Volume "diving48", so a stopped or
timed-out run resumes from its last epoch checkpoint when the same command is run again.

    modal run --detach modal_train.py                                   # TimeSformer, proposed, clips 2,3,5
    modal run --detach modal_train.py --clips 4 --model both            # baseline + proposed, 4 clips
    modal run --detach modal_train.py --backbone base --clips 2         # VideoMAE-Base
    modal run --detach modal_train.py --backbone vivit --clips 4 --model baseline,proposed   # 2 H100 song song
    modal run --detach modal_train.py --hf-repo user/diving48           # data from Hugging Face instead
    modal run --detach modal_train.py --gpu A100-80GB                   # another GPU type

Each (clip count, model) pair runs in its own container on its own H100, in parallel. See README "Train trên Modal".
"""
import os
import shlex
import subprocess
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).parent
APP_DIR = "/root/app"
VOL_DIR = "/vol"
RUNS = f"{VOL_DIR}/runs"
SHARED = f"{RUNS}/diving48_data"
DATASET = f"{VOL_DIR}/Dataset"  # modal volume put diving48 <file> /Dataset/

app = modal.App("diving48-train")
volume = modal.Volume.from_name("diving48", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("procps")  # pgrep, used by the training script
    .pip_install("torch==2.6.0")  # PyPI wheel ships CUDA 12.4, fine for H100
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .env({"HF_HOME": f"{VOL_DIR}/hf_cache", "PYTHONUNBUFFERED": "1"})
    .add_local_file(ROOT / "train.py", f"{APP_DIR}/train.py")
    .add_local_file(ROOT / "prepare_data.py", f"{APP_DIR}/prepare_data.py")
    .add_local_dir(ROOT / "videomae_local", f"{APP_DIR}/videomae_local")
    .add_local_dir(ROOT / "scripts", f"{APP_DIR}/scripts")
)

# Private Hugging Face dataset: HF_TOKEN from the environment, else the token saved by `huggingface-cli login`.
def _local_hf_token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    path = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "token"
    return path.read_text().strip() if path.is_file() else None


_hf_token = _local_hf_token()
hf_secret = modal.Secret.from_dict({"HF_TOKEN": _hf_token} if _hf_token else {})


def _data_env(hf_repo):
    return {"HF_REPO": hf_repo} if hf_repo else {"DATA_DIR": DATASET}


# Files written last by each step: an epoch checkpoint, the end of a model's training, a model's export.
_MARKERS = ("*/checkpoints/*/checkpoint-*/trainer_state.json", "*/checkpoints/*/TRAINING_DONE.json",
            "*/final_outputs/*/model/training_config.json")


def _markers():
    found = set()
    for pattern in _MARKERS:
        for p in Path(RUNS).glob(pattern):
            try:
                found.add((str(p), p.stat().st_mtime))
            except FileNotFoundError:  # old checkpoint rotated away meanwhile
                pass
    return found


def _commit_on_checkpoints(stop):
    """Commit the volume after every epoch checkpoint and every finished model (baseline before proposed),
    so a crash loses at most one epoch and never a completed model's outputs."""
    seen = set()
    while not stop.wait(60):
        done = _markers()
        if done - seen:
            time.sleep(15)  # let the step that wrote the marker finish
            try:
                volume.commit()
                seen |= done
            except Exception as exc:  # keep training even if one commit fails
                print("volume.commit() failed:", exc, flush=True)


@app.function(image=image, volumes={VOL_DIR: volume}, secrets=[hf_secret], cpu=8, memory=16384,
              timeout=4 * 3600)
def prepare(hf_repo: str = ""):
    """Download (HF) and extract the videos once into the volume; shared by every training container."""
    if hf_repo:
        cmd = ["--hf-repo", hf_repo, "--hf-subfolder", ""]
    else:
        missing = [f for f in ("Diving48_rgb.tar.gz", "Diving48_V2_train.json", "Diving48_V2_test.json",
                               "Diving48_vocab.json") if not Path(DATASET, f).exists()]
        if missing and not Path(SHARED, "videos").exists():
            raise FileNotFoundError(f"Missing in volume {DATASET}: {missing}. Upload with `modal volume put`.")
        cmd = ["--data-dir", DATASET]
    subprocess.run(["python", "-u", "train.py", *cmd, "--work-dir", SHARED, "--prepare-only"],
                   cwd=APP_DIR, check=True)
    volume.commit()


@app.function(image=image, gpu="H100", volumes={VOL_DIR: volume}, secrets=[hf_secret], cpu=16,
              memory=65536, timeout=24 * 3600, retries=modal.Retries(max_retries=2, initial_delay=30))
def train(backbone: str, num_clips: int, model: str, extra_args: list, hf_repo: str = "") -> str:
    env = {**os.environ, **_data_env(hf_repo), "NUM_CLIPS": str(num_clips), "MODEL": model, "GPU": "0",
           "RUNS_DIR": RUNS, "VIDEOS_DIR": f"{SHARED}/videos"}
    if hf_repo:  # the training script reads annotations from the shared HF download
        env.pop("HF_REPO")
        env["DATA_DIR"] = f"{SHARED}/hf_download"
    stop = threading.Event()
    threading.Thread(target=_commit_on_checkpoints, args=(stop,), daemon=True).start()
    try:
        rc = subprocess.run(["bash", "scripts/train_clip2_proposed.sh", backbone, "--", *extra_args],
                            cwd=APP_DIR, env=env).returncode
    finally:
        stop.set()
        volume.commit()
    work = f"{RUNS}/diving48_v8_{backbone}_clip{num_clips}_{model}"
    return f"{backbone} clip{num_clips} {model}: {'OK' if rc == 0 else f'LỖI (mã {rc})'} -> {work}"


@app.local_entrypoint()
def main(clips: str = "2,3,5", model: str = "proposed", backbone: str = "timesformer",
         hf_repo: str = "", args: str = "--num-workers 12", gpu: str = "H100"):
    # Comma list = one container per model, e.g. "baseline,proposed" trains both at once on two GPUs.
    models = [m.strip() for m in model.split(",") if m.strip()]
    if not models or any(m not in ("proposed", "baseline", "both") for m in models):
        raise SystemExit("--model phải là proposed, baseline, both hoặc danh sách như baseline,proposed")
    if hf_repo and not _hf_token:
        raise SystemExit("Không thấy token Hugging Face: export HF_TOKEN=hf_... hoặc chạy `huggingface-cli login` "
                         "rồi chạy lại (repo private cần token).")
    clip_list = [int(c) for c in clips.split(",") if c.strip()]
    print("Chuẩn bị dữ liệu trên volume 'diving48' ...")
    prepare.remote(hf_repo)
    calls = [(backbone, n, m, shlex.split(args), hf_repo) for n in clip_list for m in models]
    print(f"Train {backbone} {'+'.join(models)}, clips {clip_list}: {len(calls)} x {gpu}, chạy song song")
    # with_options needs a recent modal client; only use it when changing the GPU type.
    fn = train if gpu == "H100" else train.with_options(gpu=gpu)
    for result in fn.starmap(calls, return_exceptions=True):
        print(result)
