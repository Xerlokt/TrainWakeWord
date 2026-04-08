#!/usr/bin/env python3
"""
Pipeline completo de treinamento de wake word.

Uso:
    python pipeline.py --word army --display "Army"
    python pipeline.py --word aurora --display "Auróra" --skip-clips
    python pipeline.py --word aurora --display "Auróra" --skip-train --skip-convert
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

# Carrega .env se existir
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass


# ─── Argparse ────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Pipeline completo: clips -> treino -> ONNX -> TFLite"
    )
    parser.add_argument("--word",    required=True, help="Slug do modelo (ex: army)")
    parser.add_argument("--display", required=True, help="Frase para TTS (ex: 'Army')")
    parser.add_argument("--skip-clips",   action="store_true",
                        help="Pular geração de clips (usar clips existentes)")
    parser.add_argument("--skip-train",   action="store_true",
                        help="Pular treino (usar .onnx existente)")
    parser.add_argument("--skip-convert", action="store_true",
                        help="Pular conversão para TFLite")
    return parser.parse_args()


# ─── Helpers ─────────────────────────────────────────────────────────────────

def banner(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def run_step(cmd: list[str], step_name: str) -> float:
    """Executa um comando e retorna o tempo decorrido em segundos."""
    banner(step_name)
    print(f"[CMD] {' '.join(cmd)}\n")
    t0 = time.time()
    result = subprocess.run(cmd, text=True)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"\n[FALHA] {step_name} terminou com código {result.returncode}")
        sys.exit(result.returncode)
    print(f"\n[OK] {step_name} - {elapsed/60:.1f} min")
    return elapsed


def check_artifact(path: Path, description: str):
    """Aborta se o artefato esperado não existir."""
    if not path.exists():
        print(f"\n[ERRO] Artefato esperado não encontrado: {path}")
        print(f"       {description}")
        sys.exit(1)


# ─── Etapas ──────────────────────────────────────────────────────────────────

def step_clips(word: str, display: str, skip: bool) -> float:
    clips_dir = Path("data/clips") / word
    if skip:
        count = len(list(clips_dir.glob("*.wav"))) if clips_dir.exists() else 0
        print(f"\n[SKIP] Geracao de clips - usando {count} clips existentes em {clips_dir}")
        if count == 0:
            print("[AVISO] Nenhum clip encontrado! O treino pode falhar.")
        return 0.0
    elapsed = run_step(
        [sys.executable, "scripts/generate_clips.py", "--word", word, "--display", display],
        "Etapa 1/3 — Geração de clips (Edge TTS + Google TTS)"
    )
    count = len(list(clips_dir.glob("*.wav")))
    print(f"  {count} clips em {clips_dir}")
    if count == 0:
        print("[ERRO] Nenhum clip gerado. Abortando.")
        sys.exit(1)
    return elapsed


def step_train(word: str, display: str, skip: bool) -> float:
    onnx_path = Path("my_custom_model") / f"{word}.onnx"
    if skip:
        print(f"\n[SKIP] Treino — verificando {onnx_path}")
        check_artifact(onnx_path, f"Execute sem --skip-train para gerar o modelo.")
        return 0.0
    elapsed = run_step(
        [sys.executable, "scripts/train_wakeword_local.py", "--word", word, "--display", display],
        "Etapa 2/3 — Treino do modelo"
    )
    check_artifact(onnx_path, f"O treino não gerou {onnx_path}")
    return elapsed


def step_convert(word: str, skip: bool) -> float:
    onnx_path   = Path("my_custom_model") / f"{word}.onnx"
    tflite_path = Path("my_custom_model") / f"{word}.tflite"
    if skip:
        print(f"\n[SKIP] Conversão TFLite")
        return 0.0
    check_artifact(onnx_path, f"Precisa do {word}.onnx para converter. Rode sem --skip-train.")
    elapsed = run_step(
        [sys.executable, "scripts/convert_to_tflite.py", "--word", word],
        "Etapa 3/3 - Conversao ONNX -> TFLite"
    )
    check_artifact(tflite_path, f"A conversão não gerou {tflite_path}")
    return elapsed


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    t_total = time.time()

    banner(f"Pipeline wake word - '{args.display}' ({args.word})")
    print(f"  skip-clips:   {args.skip_clips}")
    print(f"  skip-train:   {args.skip_train}")
    print(f"  skip-convert: {args.skip_convert}")

    t_clips   = step_clips(args.word, args.display, args.skip_clips)
    t_train   = step_train(args.word, args.display, args.skip_train)
    t_convert = step_convert(args.word, args.skip_convert)

    elapsed = time.time() - t_total

    banner("PIPELINE CONCLUÍDO")
    onnx_path   = Path("my_custom_model") / f"{args.word}.onnx"
    tflite_path = Path("my_custom_model") / f"{args.word}.tflite"

    print(f"  Word:    {args.word}  ({args.display})")
    if onnx_path.exists():
        print(f"  ONNX:    {onnx_path}  ({onnx_path.stat().st_size/1024:.1f} KB)")
    if tflite_path.exists():
        print(f"  TFLite:  {tflite_path}  ({tflite_path.stat().st_size/1024:.1f} KB)")

    print(f"\n  Tempo total: {elapsed/60:.1f} min")
    if not args.skip_clips:
        print(f"    clips:   {t_clips/60:.1f} min")
    if not args.skip_train:
        print(f"    treino:  {t_train/60:.1f} min")
    if not args.skip_convert:
        print(f"    convert: {t_convert/60:.1f} min")

    print(f"\n  Próximos passos:")
    print(f"    Testar ONNX:   python scripts/test_wakeword.py --word {args.word}")
    print(f"    Testar TFLite: python scripts/test_tflite.py --word {args.word}")
    if tflite_path.exists():
        print(f"    Deploy HAOS:   copiar {tflite_path} -> /share/openwakeword/")


if __name__ == "__main__":
    main()
