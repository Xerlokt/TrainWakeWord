import argparse
import asyncio
import base64
import json
import os
import sys
import wave
from pathlib import Path

import requests

# Carrega .env se existir
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

import edge_tts

# Google TTS usa REST API com GOOGLE_API_KEY
_GOOGLE_TTS_URL = "https://texttospeech.googleapis.com/v1/text:synthesize"

# ─── Constantes Edge TTS ──────────────────────────────────────────────────────
VOICES = [
    "pt-BR-FranciscaNeural",  # feminino
    "pt-BR-AntonioNeural",    # masculino
    "pt-BR-ThalitaNeural",    # feminino (timbre diferente)
]
RATES   = ["-20%", "-10%", "+0%", "+10%", "+20%", "+30%"]
PITCHES = ["-5Hz", "+0Hz", "+5Hz"]

MAX_CONCURRENT = 5
MAX_RETRIES    = 3

# ─── Constantes Google TTS ────────────────────────────────────────────────────
GOOGLE_VOICES = [
    "pt-BR-Neural2-A",   # feminino
    "pt-BR-Neural2-B",   # masculino
    "pt-BR-Wavenet-A",   # feminino alternativo
]

# Mapeamento Edge rate → Google SpeakingRate
_RATE_MAP = {
    "-20%": 0.80, "-10%": 0.90, "+0%": 1.00,
    "+10%": 1.10, "+20%": 1.20, "+30%": 1.30,
}
# Mapeamento Edge pitch → Google Pitch (semitones)
_PITCH_MAP = {"-5Hz": -2.0, "+0Hz": 0.0, "+5Hz": 2.0}


# ─── Helpers ──────────────────────────────────────────────────────────────────

def build_phrases(display: str) -> list[str]:
    return [display, display + "!", display + "?"]


def _write_wav(path: Path, pcm_bytes: bytes, sample_rate: int = 16000, channels: int = 1):
    """Escreve bytes PCM raw (LINEAR16) como arquivo WAV com header correto."""
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # 16-bit = 2 bytes
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


# ─── Provedor 1: Edge TTS ─────────────────────────────────────────────────────

async def _edge_generate_one(
    text: str, voice: str, rate: str, pitch: str,
    out_file: Path, semaphore: asyncio.Semaphore,
) -> bool:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            async with semaphore:
                communicate = edge_tts.Communicate(
                    text=text, voice=voice, rate=rate, pitch=pitch
                )
                await communicate.save(str(out_file))
            if out_file.exists() and out_file.stat().st_size > 0:
                return True
        except Exception as e:
            if attempt == MAX_RETRIES:
                print(
                    f"  [ERRO] {out_file.name} falhou após {MAX_RETRIES} tentativas: {e}",
                    file=sys.stderr,
                )
                return False
            await asyncio.sleep(1)
    return False


async def generate_edge_clips(
    phrases: list[str], clips_dir: Path, start_idx: int = 0
) -> tuple[int, int, int]:
    """Gera clips via Edge TTS. Retorna (ok, err, next_idx)."""
    jobs = []
    idx = start_idx
    for voice in VOICES:
        for phrase in phrases:
            for rate in RATES:
                for pitch in PITCHES:
                    jobs.append((phrase, voice, rate, pitch, clips_dir / f"{idx:03d}.wav"))
                    idx += 1

    total = len(jobs)
    print(f"\n[Edge TTS] Gerando {total} clips  "
          f"({len(VOICES)} vozes × {len(phrases)} frases × "
          f"{len(RATES)} rates × {len(PITCHES)} pitches)")

    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    tasks = [
        _edge_generate_one(phrase, voice, rate, pitch, out, semaphore)
        for phrase, voice, rate, pitch, out in jobs
    ]
    results = await asyncio.gather(*tasks)

    ok = err = 0
    for (phrase, voice, rate, pitch, out), success in zip(jobs, results):
        if success:
            ok += 1
        else:
            err += 1
        short_voice = voice.split("-")[2]
        status = "OK  " if success else "ERRO"
        print(f"  [{status}] {out.name}  {short_voice:<20} rate:{rate:<5} pitch:{pitch}")

    print(f"[Edge TTS] {ok} gerados, {err} com erro")
    return ok, err, idx


# ─── Provedor 2: Google TTS (REST API + API key) ─────────────────────────────

def _google_synthesize(api_key: str, text: str, voice_name: str,
                       speaking_rate: float, pitch: float) -> bytes:
    """Chama a REST API do Google TTS. Retorna bytes PCM LINEAR16."""
    payload = {
        "input": {"text": text},
        "voice": {"languageCode": "pt-BR", "name": voice_name},
        "audioConfig": {
            "audioEncoding": "LINEAR16",
            "sampleRateHertz": 16000,
            "speakingRate": speaking_rate,
            "pitch": pitch,
        },
    }
    resp = requests.post(
        _GOOGLE_TTS_URL,
        params={"key": api_key},
        json=payload,
        timeout=30,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
    audio_b64 = resp.json().get("audioContent", "")
    return base64.b64decode(audio_b64)


def generate_google_clips(
    phrases: list[str], clips_dir: Path, start_idx: int
) -> tuple[int, int, int]:
    """Gera clips via Google TTS REST API com GOOGLE_API_KEY. Retorna (ok, err, next_idx)."""
    api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if not api_key:
        print("\n[Google TTS] GOOGLE_API_KEY nao configurado no .env — pulando.")
        return 0, 0, start_idx

    total = len(GOOGLE_VOICES) * len(phrases) * len(RATES) * len(PITCHES)
    print(f"\n[Google TTS] Gerando {total} clips  "
          f"({len(GOOGLE_VOICES)} vozes x {len(phrases)} frases x "
          f"{len(RATES)} rates x {len(PITCHES)} pitches)")

    ok = err = 0
    idx = start_idx

    for voice_name in GOOGLE_VOICES:
        for phrase in phrases:
            for rate_str in RATES:
                for pitch_str in PITCHES:
                    out_file = clips_dir / f"{idx:03d}.wav"
                    try:
                        pcm = _google_synthesize(
                            api_key, phrase, voice_name,
                            _RATE_MAP[rate_str], _PITCH_MAP[pitch_str],
                        )
                        _write_wav(out_file, pcm, sample_rate=16000)
                        ok += 1
                        short = voice_name.split("-")[-1]
                        print(f"  [OK  ] {out_file.name}  {short:<12} rate:{rate_str:<5} pitch:{pitch_str}")
                    except Exception as e:
                        err += 1
                        print(f"  [ERRO] {out_file.name}: {e}", file=sys.stderr)
                    idx += 1

    print(f"[Google TTS] {ok} gerados, {err} com erro")
    return ok, err, idx


# ─── Main ─────────────────────────────────────────────────────────────────────

async def main(word: str, display: str):
    phrases = build_phrases(display)
    clips_dir = Path("data/clips") / word
    clips_dir.mkdir(parents=True, exist_ok=True)
    for f in clips_dir.glob("*.wav"):
        f.unlink()

    print(f"Gerando clips para '{display}' → {clips_dir}\n")

    # Provedor 1: Edge TTS
    edge_ok, edge_err, next_idx = await generate_edge_clips(phrases, clips_dir, start_idx=0)

    # Provedor 2: Google TTS (síncrono — roda em executor para não bloquear event loop)
    loop = asyncio.get_event_loop()
    g_ok, g_err, _ = await loop.run_in_executor(
        None, generate_google_clips, phrases, clips_dir, next_idx
    )

    total_ok  = edge_ok + g_ok
    total_err = edge_err + g_err
    total     = total_ok + total_err

    print(f"\n{'='*50}")
    print(f"Total — {total_ok} gerados, {total_err} com erro  ({total} tentativas)")
    print(f"Pasta: {clips_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gera clips de TTS para wake word")
    parser.add_argument("--word", required=True, help="Slug do modelo (ex: army)")
    parser.add_argument("--display", required=True, help="Frase para TTS (ex: 'Army')")
    args = parser.parse_args()
    asyncio.run(main(args.word, args.display))
