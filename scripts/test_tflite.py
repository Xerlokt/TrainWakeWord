"""
Testa o <word>.tflite diretamente usando TFLite Runtime.
Mesmo comportamento do HAOS ao rodar no Raspberry Pi.
"""
import argparse
import time
import numpy as np
import pyaudio
import tensorflow as tf

_parser = argparse.ArgumentParser(description="Testa wake word via microfone (TFLite)")
_parser.add_argument("--word", default="aurora", help="Slug do modelo (ex: aurora)")
_parser.add_argument("--threshold", type=float, default=0.5,
                     help="Score mínimo para detecção (0.3–0.9)")
_args = _parser.parse_args()

MODEL_PATH  = f"my_custom_model/{_args.word}.tflite"
THRESHOLD   = _args.threshold
SAMPLE_RATE = 16000
CHUNK       = 1280      # 80ms por chunk — padrão do openWakeWord


def bar(score: float, width: int = 40) -> str:
    filled = int(score * width)
    return f"[{'#' * filled:<{width}}] {score:.3f}"


def mic_bar(rms: float, width: int = 20) -> str:
    level = min(rms / 3000, 1.0)
    filled = int(level * width)
    status = "MIC:ATIVO " if level > 0.02 else "MIC:silent"
    return f"{status}[{'|' * filled:<{width}}]"


def load_tflite(model_path: str):
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    return interpreter, input_details, output_details


def predict(interpreter, input_details, output_details, features: np.ndarray) -> float:
    interpreter.set_tensor(input_details[0]["index"], features)
    interpreter.invoke()
    return float(interpreter.get_tensor(output_details[0]["index"])[0][0])


def main():
    print(f"Carregando modelo TFLite: {MODEL_PATH}")
    interpreter, input_details, output_details = load_tflite(MODEL_PATH)

    input_shape = input_details[0]["shape"]  # ex: [1, 16, 96]
    print(f"  Input shape: {input_shape}")
    print(f"  Input dtype: {input_details[0]['dtype']}")

    # Carrega embedding model do openwakeword para extrair features
    import openwakeword
    from openwakeword.utils import AudioFeatures
    print("Carregando extrator de features (openWakeWord)...")
    feature_extractor = AudioFeatures(device="cpu")
    print("Pronto.\n")

    pa = pyaudio.PyAudio()

    print("Microfones disponíveis:")
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if info["maxInputChannels"] > 0:
            print(f"  [{i}] {info['name']}")

    print(f"\nThreshold: {THRESHOLD}  |  Fale '{_args.word}' para testar")
    print("Ctrl+C para sair\n")

    stream = pa.open(
        rate=SAMPLE_RATE,
        channels=1,
        format=pyaudio.paInt16,
        input=True,
        frames_per_buffer=CHUNK,
    )

    # Buffer de áudio para acumular contexto (openWakeWord precisa de ~1.5s)
    audio_buffer = np.zeros(SAMPLE_RATE * 2, dtype=np.int16)
    last_detection = 0
    cooldown = 2.0

    try:
        while True:
            chunk = np.frombuffer(
                stream.read(CHUNK, exception_on_overflow=False), dtype=np.int16
            )

            # Desliza o buffer
            audio_buffer = np.roll(audio_buffer, -CHUNK)
            audio_buffer[-CHUNK:] = chunk

            # Extrai features com o embedding model do openWakeWord (espera int16)
            features = feature_extractor.embed_clips(
                audio_buffer[np.newaxis, :],
                batch_size=1,
            )

            if features.shape[0] == 0:
                continue

            # Pega as últimas 16 frames (formato esperado pelo modelo)
            feat_input = features[-1:].astype(np.float32)  # (1, 16, 96)

            score = predict(interpreter, input_details, output_details, feat_input)

            rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))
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
