"""
Converte <word>.onnx para <word>.tflite
reconstruindo o modelo em Keras com os pesos extraídos do ONNX.
"""
import argparse

import numpy as np
import onnx
from onnx import numpy_helper
import tensorflow as tf
from pathlib import Path

parser = argparse.ArgumentParser(description="Converte modelo ONNX para TFLite")
parser.add_argument("--word", required=True, help="Slug do modelo (ex: aurora)")
args = parser.parse_args()

ONNX_PATH  = f"my_custom_model/{args.word}.onnx"
TFLITE_OUT = f"my_custom_model/{args.word}.tflite"

print(f"Carregando: {ONNX_PATH}")
onnx_model = onnx.load(ONNX_PATH)

# Extrai pesos
W = {w.name: numpy_helper.to_array(w) for w in onnx_model.graph.initializer}

# Dimensões
layer1_w   = W["layer1.weight"]          # (64, 1536)
input_dim  = layer1_w.shape[1]           # 1536 = 16*96
hidden_dim = layer1_w.shape[0]           # 64

print(f"  input_dim={input_dim}  hidden_dim={hidden_dim}")

# ─── Reconstrói em Keras ───────────────────────────────────────────────────

inp = tf.keras.Input(shape=(16, 96), name="input")
x   = tf.keras.layers.Flatten()(inp)

# Camada 1: Linear + LayerNorm + ReLU
x = tf.keras.layers.Dense(hidden_dim, use_bias=True, name="layer1")(x)
x = tf.keras.layers.LayerNormalization(axis=-1, epsilon=1e-5, name="layernorm1")(x)
x = tf.keras.layers.ReLU()(x)

# Bloco FCN: Linear + LayerNorm + ReLU
x = tf.keras.layers.Dense(hidden_dim, use_bias=True, name="block0_fc")(x)
x = tf.keras.layers.LayerNormalization(axis=-1, epsilon=1e-5, name="block0_ln")(x)
x = tf.keras.layers.ReLU()(x)

# Saída: Linear + Sigmoid
x   = tf.keras.layers.Dense(1, use_bias=True, name="last_layer")(x)
out = tf.keras.layers.Activation("sigmoid")(x)

model = tf.keras.Model(inputs=inp, outputs=out)

# ─── Carrega pesos do ONNX ────────────────────────────────────────────────

# Gemm no ONNX usa (out, in) → transpõe para Keras (in, out)
model.get_layer("layer1").set_weights([
    W["layer1.weight"].T,
    W["layer1.bias"],
])
model.get_layer("layernorm1").set_weights([
    W["layernorm1.weight"],
    W["layernorm1.bias"],
])
model.get_layer("block0_fc").set_weights([
    W["blocks.0.fcn_layer.weight"].T,
    W["blocks.0.fcn_layer.bias"],
])
model.get_layer("block0_ln").set_weights([
    W["blocks.0.layer_norm.weight"],
    W["blocks.0.layer_norm.bias"],
])
model.get_layer("last_layer").set_weights([
    W["last_layer.weight"].T,
    W["last_layer.bias"],
])

# ─── Verifica equivalência ONNX vs Keras ─────────────────────────────────

import onnxruntime as ort

dummy = np.random.randn(1, 16, 96).astype(np.float32)
sess  = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
onnx_out = sess.run(None, {sess.get_inputs()[0].name: dummy})[0]
keras_out = model.predict(dummy, verbose=0)

diff = abs(float(onnx_out.flatten()[0]) - float(keras_out.flatten()[0]))
print(f"  ONNX={float(onnx_out.flatten()[0]):.6f}  Keras={float(keras_out.flatten()[0]):.6f}  diff={diff:.6f}")
assert diff < 0.01, f"Diferença muito grande: {diff} — pesos incorretos"
print("  Verificação OK")

# ─── Converte para TFLite ─────────────────────────────────────────────────

print(f"\nConvertendo para TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

Path(TFLITE_OUT).write_bytes(tflite_model)
size_kb = len(tflite_model) / 1024
print(f"Salvo: {TFLITE_OUT}  ({size_kb:.1f} KB)")
print(f"\nConcluído! Copie {args.word}.tflite para /share/openwakeword/ no HAOS.")
