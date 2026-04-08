import argparse
import os
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import requests
import soundfile as sf
import yaml

CHUNK = 1024 * 1024  # 1 MB


# ─── Utilitários ─────────────────────────────────────────────────────────────

def step(msg: str):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


def fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def run(cmd, cwd=None):
    print(f"\n[RUN] {' '.join(map(str, cmd))}")
    process = subprocess.Popen(
        cmd, cwd=cwd,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    for line in process.stdout:
        print(line, end="")
    process.wait()
    if process.returncode != 0:
        raise RuntimeError(f"Erro no comando: {cmd}")


def download(url: str, output: str | Path):
    output = Path(output)
    tmp = output.with_suffix(output.suffix + ".part")
    headers = {}

    existing = tmp.stat().st_size if tmp.exists() else 0
    if existing:
        headers["Range"] = f"bytes={existing}-"

    try:
        r = requests.get(url, headers=headers, stream=True, timeout=30)
    except requests.RequestException as e:
        raise RuntimeError(f"Falha de conexão: {url}\n{e}")

    if r.status_code == 416:
        tmp.rename(output)
        print(f"[OK] Já existe: {output.name}")
        return

    if r.status_code not in (200, 206):
        raise RuntimeError(f"HTTP {r.status_code}: {url}")

    total = int(r.headers.get("Content-Length", 0))
    if r.status_code == 206:
        total += existing

    mode = "ab" if existing else "wb"
    downloaded = existing

    print(f"Baixando: {output.name}  ({fmt_bytes(total) if total else '?'})")
    with open(tmp, mode) as f:
        for chunk in r.iter_content(chunk_size=CHUNK):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    bar = "#" * int(pct // 2)
                    print(f"\r  [{bar:<50}] {pct:5.1f}%  {fmt_bytes(downloaded)}/{fmt_bytes(total)}", end="", flush=True)

    print()
    tmp.rename(output)
    print(f"  Concluído: {output.name}")


# ─── Negative phrases dinâmicas ──────────────────────────────────────────────

def generate_negatives(word: str) -> list[str]:
    """Gera palavras foneticamente similares para uso como negative phrases."""
    normalized = unicodedata.normalize("NFD", word)
    ascii_word = normalized.encode("ascii", "ignore").decode("ascii").lower()
    negatives = [ascii_word]
    if len(ascii_word) >= 3:
        negatives.append(ascii_word[:3])
    for ending in ("a", "i", "e", "o", "u"):
        variant = ascii_word[:-1] + ending
        if variant != ascii_word and variant not in negatives:
            negatives.append(variant)
    return negatives[:6]


# ─── Áudio ───────────────────────────────────────────────────────────────────

def convert_folder_to_16k(folder: Path):
    for wav in folder.glob("*.wav"):
        info = sf.info(wav)
        if info.samplerate == 16000:
            continue
        audio, _ = librosa.load(wav, sr=16000)
        sf.write(wav, audio.astype(np.float32), 16000)


def create_positive_sets(work_dir: Path, model_name: str):
    step("Preparando amostras positivas")
    clips_dir = work_dir / "data" / "clips" / model_name

    model_dir   = work_dir / "my_custom_model" / model_name
    pos_train   = model_dir / "positive_train"
    pos_test    = model_dir / "positive_test"

    for d in (pos_train, pos_test):
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.wav"):
            f.unlink()

    files = sorted(clips_dir.glob("*.wav"))
    if not files:
        raise FileNotFoundError(f"Nenhum .wav encontrado em {clips_dir}. Execute generate_clips.py primeiro.")

    convert_folder_to_16k(clips_dir)

    n_test = max(3, len(files) // 4)
    for i, f in enumerate(files):
        dest = pos_test if i < n_test else pos_train
        shutil.copy(f, dest / f.name)

    print(f"  positive_train: {len(list(pos_train.glob('*.wav')))}")
    print(f"  positive_test:  {len(list(pos_test.glob('*.wav')))}")


def create_background(work_dir: Path) -> Path:
    step("Gerando ruído de fundo")
    bg_dir = work_dir / "data" / "background"
    bg_dir.mkdir(exist_ok=True)
    for f in bg_dir.glob("*.wav"):
        f.unlink()

    sr = 16000
    n_clips = 50

    for i in range(n_clips):
        duration = np.random.randint(8, 15)
        n = sr * duration
        t = np.linspace(0, duration, n)

        white = np.random.normal(0, 0.008, n)

        pink_base = np.cumsum(np.random.normal(0, 0.003, n))
        pink_base -= pink_base.mean()
        pink_base /= (np.abs(pink_base).max() + 1e-9) * 50

        hum_freq = float(np.random.choice([50.0, 60.0]))
        hum = np.sin(2 * np.pi * hum_freq * t) * 0.003

        noise = (white + pink_base + hum).astype(np.float32)
        sf.write(bg_dir / f"noise_{i}.wav", noise, sr)

    print(f"  {n_clips} clips gerados em {bg_dir}")
    return bg_dir


def create_negative_sets(work_dir: Path, model_name: str, bg_dir: Path):
    step("Preparando amostras negativas")
    model_dir  = work_dir / "my_custom_model" / model_name
    neg_train  = model_dir / "negative_train"
    neg_test   = model_dir / "negative_test"

    for d in (neg_train, neg_test):
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.wav"):
            f.unlink()

    bg_files = sorted(bg_dir.glob("*.wav"))
    n_test = max(1, len(bg_files) // 3)

    for i, f in enumerate(bg_files):
        dest = neg_test if i < n_test else neg_train
        shutil.copy(f, dest / f.name)

    print(f"  negative_train: {len(list(neg_train.glob('*.wav')))}")
    print(f"  negative_test:  {len(list(neg_test.glob('*.wav')))}")


# ─── Downloads ───────────────────────────────────────────────────────────────

def setup_models():
    step("Verificando modelos ONNX base")
    models_dir = Path("./openwakeword/openwakeword/resources/models")
    models_dir.mkdir(parents=True, exist_ok=True)

    for name, url in {
        "embedding_model.onnx":  "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/embedding_model.onnx",
        "melspectrogram.onnx":   "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/melspectrogram.onnx",
    }.items():
        dest = models_dir / name
        if dest.exists():
            print(f"  [OK] {name}")
        else:
            download(url, dest)


def download_features():
    step("Verificando datasets de features")
    for filename, url in {
        "openwakeword_features_ACAV100M_2000_hrs_16bit.npy": (
            "https://huggingface.co/datasets/davidscripka/openwakeword_features"
            "/resolve/main/openwakeword_features_ACAV100M_2000_hrs_16bit.npy"
        ),
        "validation_set_features.npy": (
            "https://huggingface.co/datasets/davidscripka/openwakeword_features"
            "/resolve/main/validation_set_features.npy"
        ),
    }.items():
        dest = Path(filename)
        if dest.exists() and not Path(filename + ".part").exists():
            print(f"  [OK] {filename}")
        else:
            download(url, dest)


# ─── RIRs ────────────────────────────────────────────────────────────────────

def generate_rirs() -> bool:
    step("Gerando Room Impulse Responses sintéticas")
    rirs_dir = Path("./data/rirs")
    if rirs_dir.exists() and any(rirs_dir.glob("*.wav")):
        print(f"  [OK] RIRs já existem ({len(list(rirs_dir.glob('*.wav')))} arquivos)")
        return True

    rirs_dir.mkdir(exist_ok=True)
    sr = 16000

    room_profiles = [
        (0.05, 0.15, "banheiro"),
        (0.15, 0.30, "quarto"),
        (0.25, 0.45, "sala"),
        (0.40, 0.70, "cozinha"),
        (0.60, 1.00, "corredor"),
    ]

    idx = 0
    for rt60_min, rt60_max, label in room_profiles:
        for _ in range(6):
            rt60 = np.random.uniform(rt60_min, rt60_max)
            n_samples = int(rt60 * sr * 1.5)
            t = np.arange(n_samples) / sr
            rir = np.random.randn(n_samples) * np.exp(-6.9 * t / rt60)
            rir = (rir / np.abs(rir).max()).astype(np.float32)
            sf.write(rirs_dir / f"rir_{idx:03d}_{label}.wav", rir, sr)
            idx += 1

    print(f"  {idx} RIRs geradas em {rirs_dir}")
    return True


# ─── Config & Treino ─────────────────────────────────────────────────────────

def create_yaml(model_name: str, target_phrase: str, has_rirs: bool = True):
    step("Gerando configuração de treino")
    with open("openwakeword/examples/custom_model.yml", "r", encoding="utf-8") as f:
        cfg = yaml.load(f, Loader=yaml.Loader)

    augmentation_rounds = 2

    model_dir = Path("./my_custom_model") / model_name
    set_sizes = [
        len(list((model_dir / "positive_train").glob("*.wav"))),
        len(list((model_dir / "positive_test").glob("*.wav"))),
        len(list((model_dir / "negative_train").glob("*.wav"))),
        len(list((model_dir / "negative_test").glob("*.wav"))),
    ]
    min_set = min(set_sizes)
    safe_batch = max(1, min_set // augmentation_rounds)
    print(f"  Tamanhos dos sets: {set_sizes} → augmentation_batch_size={safe_batch}")

    cfg["target_phrase"]                  = [target_phrase]
    cfg["model_name"]                     = model_name
    cfg["output_dir"]                     = "./my_custom_model"
    cfg["background_paths"]               = ["./data/background"]
    cfg["rir_paths"]                      = ["./data/rirs"] if has_rirs else []
    cfg["false_positive_validation_data_path"] = "validation_set_features.npy"
    cfg["feature_data_files"]             = {
        "ACAV100M_sample": "openwakeword_features_ACAV100M_2000_hrs_16bit.npy"
    }
    cfg["n_samples"]                      = 50000
    cfg["augmentation_rounds"]            = augmentation_rounds
    cfg["augmentation_batch_size"]        = safe_batch
    cfg["batch_n_per_class"]              = {
        "ACAV100M_sample":    1024,
        "adversarial_negative": 50,
        "positive":            50,
    }
    cfg["layer_size"] = 64
    cfg["custom_negative_phrases"] = generate_negatives(model_name)

    with open("my_model.yaml", "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, allow_unicode=True)

    print(f"  my_model.yaml salvo  (negative phrases: {cfg['custom_negative_phrases']})")


def train():
    step("Iniciando treino")
    run([
        sys.executable,
        "openwakeword/openwakeword/train.py",
        "--training_config", "my_model.yaml",
        "--augment_clips",
        "--train_model",
    ])


# ─── Main ─────────────────────────────────────────────────────────────────────

def main(model_name: str, target_phrase: str):
    t_start = time.time()
    work_dir = Path(".").resolve()

    create_positive_sets(work_dir, model_name)
    bg_dir = create_background(work_dir)
    create_negative_sets(work_dir, model_name, bg_dir)

    setup_models()
    download_features()
    has_rirs = generate_rirs()
    create_yaml(model_name, target_phrase, has_rirs=has_rirs)

    train()

    elapsed = time.time() - t_start
    step("RESULTADO FINAL")
    models = list(Path("my_custom_model").rglob("*.onnx"))
    if models:
        for f in models:
            print(f"  MODEL: {f}")
    else:
        print("  Nenhum modelo .onnx encontrado — verifique os logs acima.")

    print(f"\n  Tempo total: {elapsed/60:.1f} min")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treina modelo de wake word")
    parser.add_argument("--word", required=True, help="Slug do modelo (ex: army)")
    parser.add_argument("--display", required=True, help="Frase para TTS (ex: 'Army')")
    args = parser.parse_args()
    main(args.word, args.display)
