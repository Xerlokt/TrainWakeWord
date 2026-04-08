import argparse
import sys
import time
import numpy as np
import pyaudio
import openwakeword
from openwakeword.model import Model

_parser = argparse.ArgumentParser(description="Testa wake word via microfone (ONNX)")
_parser.add_argument("--word", default="aurora", help="Slug do modelo (ex: aurora)")
_parser.add_argument("--threshold", type=float, default=0.5,
                     help="Score mínimo para detecção (0.3–0.9)")
_args = _parser.parse_args()

MODEL_PATH  = f"my_custom_model/{_args.word}.onnx"
THRESHOLD   = _args.threshold
SAMPLE_RATE = 16000
CHUNK       = 1280      # 80ms por chunk — padrão do openWakeWord


def bar(score: float, width: int = 40) -> str:
    filled = int(score * width)
    return f"[{'#' * filled:<{width}}] {score:.3f}"


def mic_bar(rms: float, width: int = 20) -> str:
    # RMS de áudio int16 vai até ~32768, normaliza para 0-1
    level = min(rms / 3000, 1.0)
    filled = int(level * width)
    status = "MIC:ATIVO " if level > 0.02 else "MIC:silent"
    return f"{status}[{'|' * filled:<{width}}]"


def main():
    print(f"Carregando modelo: {MODEL_PATH}")
    model = Model(wakeword_models=[MODEL_PATH], inference_framework="onnx")
    print("Modelo carregado.\n")

    pa = pyaudio.PyAudio()

    # Lista microfones disponíveis
    print("Microfones disponíveis:")
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if info["maxInputChannels"] > 0:
            print(f"  [{i}] {info['name']}")

    print("\nUsando microfone padrão. Para trocar, edite o parâmetro 'input_device_index' no código.")
    print(f"\nThreshold: {THRESHOLD}  |  Fale '{_args.word}' para testar")
    print("Ctrl+C para sair\n")

    stream = pa.open(
        rate=SAMPLE_RATE,
        channels=1,
        format=pyaudio.paInt16,
        input=True,
        frames_per_buffer=CHUNK,
    )

    last_detection = 0
    cooldown = 2.0  # segundos entre detecções para evitar múltiplos disparos

    try:
        while True:
            audio = np.frombuffer(stream.read(CHUNK, exception_on_overflow=False), dtype=np.int16)
            prediction = model.predict(audio)
            score = float(list(prediction.values())[0])

            # Nível do microfone + score em tempo real
            rms = float(np.sqrt(np.mean(audio.astype(np.float32) ** 2)))
            print(f"\r  {mic_bar(rms)}  wake:{bar(score)}", end="", flush=True)

            now = time.time()
            if score >= THRESHOLD and (now - last_detection) > cooldown:
                last_detection = now
                print(f"\n\n  *** WAKE WORD DETECTADO! score={score:.3f} ***\n")

    except KeyboardInterrupt:
        print("\n\nEncerrando...")
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()


if __name__ == "__main__":
    main()
