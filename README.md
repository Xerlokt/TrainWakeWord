# Train Wakeword

Pipeline local para treinar modelos de wake word customizados usando [OpenWakeWord](https://github.com/dscripka/openWakeWord).

Gera clips de audio via TTS, treina um modelo DNN, exporta para ONNX e converte para TFLite para deploy no Home Assistant OS.

---

## Instalacao em uma nova maquina

Clone o repositorio e instale as dependencias:

```bash
git clone <url-do-repositorio>
cd train-wakeword
pip install -r requirements.txt
```

Pronto. O git baixa apenas o codigo — os arquivos de dados pesados (modelos `.npy`, clips de audio, modelos treinados) **nao estao no repositorio** porque sao gerados ou baixados automaticamente pelo pipeline.

> **Sobre o arquivo `openwakeword_features_ACAV100M_2000_hrs_16bit.npy` (17 GB):**
> Este arquivo nao esta no git. Ele e o dataset de features do projeto openWakeWord e e baixado automaticamente pelo `train_wakeword_local.py` na primeira execucao. Nao e necessario baixar manualmente nem versionar.

### Requisitos

- Python 3.10+

---

## Configuracao

Crie (ou edite) o arquivo `.env` na raiz do projeto:

```env
# Caminho para o JSON da service account do Google Cloud (opcional)
GOOGLE_APPLICATION_CREDENTIALS=C:\Users\voce\sua-chave.json
```

> Sem o Google TTS configurado, o pipeline funciona normalmente usando apenas o Edge TTS (Microsoft).

---

## Uso basico

### Treinar uma wake word do zero

```bash
python pipeline.py --word aurora --display "Auróra"
```

| Argumento | Descricao |
|---|---|
| `--word` | Slug do modelo — nome do arquivo gerado (ex: `aurora`) |
| `--display` | Frase exata passada ao TTS (ex: `"Auróra"`) |

O pipeline executa 3 etapas em sequencia:

```
Etapa 1: generate_clips.py   -> clips/aurora/   (162+ arquivos .wav)
Etapa 2: train_wakeword_local.py  -> my_custom_model/aurora.onnx
Etapa 3: convert_to_tflite.py    -> my_custom_model/aurora.tflite
```

---

### Pular etapas ja concluidas

```bash
# Clips ja gerados, so treinar e converter
python pipeline.py --word aurora --display "Auróra" --skip-clips

# ONNX ja treinado, so converter para TFLite
python pipeline.py --word aurora --display "Auróra" --skip-clips --skip-train

# Apenas gerar clips (sem treinar)
python pipeline.py --word aurora --display "Auróra" --skip-train --skip-convert
```

| Flag | Efeito |
|---|---|
| `--skip-clips` | Usa clips existentes em `clips/<word>/` |
| `--skip-train` | Usa `.onnx` existente em `my_custom_model/` |
| `--skip-convert` | Nao gera o `.tflite` |

---

### Treinar uma nova wake word

```bash
python pipeline.py --word army --display "Army"
```

Para palavras em portugues com pronuncia especifica, use a forma fonetica no `--display`:

```bash
python pipeline.py --word jarvis --display "Jarvis"
python pipeline.py --word computador --display "Computador"
```

---

## Testar o modelo via microfone

### Modelo ONNX (local, Windows)

```bash
python test_wakeword.py --word aurora
python test_wakeword.py --word aurora --threshold 0.7
```

### Modelo TFLite (mesmo comportamento do HAOS)

```bash
python test_tflite.py --word aurora
python test_tflite.py --word aurora --threshold 0.6
```

| Argumento | Padrao | Descricao |
|---|---|---|
| `--word` | `aurora` | Slug do modelo a carregar |
| `--threshold` | `0.5` | Score minimo para deteccao (0.3 = mais sensivel, 0.9 = mais restrito) |

---

## Deploy no Home Assistant OS

1. Copie o `.tflite` para o Raspberry Pi via SCP:

```bash
scp my_custom_model/aurora.tflite root@192.168.x.x:/share/openwakeword/
```

2. No HAOS: **Configuracoes > Assistentes > Wake word > openWakeWord** e selecione o modelo.

---

## Estrutura de arquivos

```
projeto/
|-- pipeline.py              # Orquestrador principal
|-- generate_clips.py        # Geracao de clips TTS (Edge + Google)
|-- train_wakeword_local.py  # Treino do modelo
|-- convert_to_tflite.py     # Conversao ONNX -> TFLite
|-- test_wakeword.py         # Teste via microfone (ONNX)
|-- test_tflite.py           # Teste via microfone (TFLite)
|-- .env                     # Credenciais (nao versionar)
|-- .gitignore
|-- clips/
|   `-- aurora/              # Clips gerados por wake word
|-- my_custom_model/
|   |-- aurora.onnx          # Modelo treinado
|   `-- aurora.tflite        # Modelo para HAOS
`-- openwakeword/            # Fork local do OpenWakeWord
```

---

## Provedores TTS

| Provedor | Vozes PT-BR | Requisito |
|---|---|---|
| Edge TTS (Microsoft) | Francisca, Antonio, Thalita | Nenhum (gratis) |
| Google Cloud TTS | Neural2-A/B, Wavenet-A | Conta Google Cloud + chave JSON |

Com Google TTS ativo, o total de clips sobe de 162 para ~324 por wake word, melhorando a qualidade do modelo.

---

## Exemplos rapidos

```bash
# Treino completo - aurora (do zero)
python pipeline.py --word aurora --display "Auróra"

# So converter aurora.onnx existente para TFLite
python pipeline.py --word aurora --display "Auróra" --skip-clips --skip-train

# Treino completo - nova palavra
python pipeline.py --word army --display "Army"

# Testar com threshold mais alto (menos falsos positivos)
python test_wakeword.py --word aurora --threshold 0.75
```
