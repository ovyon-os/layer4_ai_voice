#!/usr/bin/env bash
# download_models.sh — Download all models for Aion v1.0
# Usage: ./download_models.sh [models_dir]
# Default models_dir: ./models
set -euo pipefail

MODELS_DIR="${1:-./models}"
BASE_URL_WHISPER="https://huggingface.co/ggerganov/whisper.cpp/resolve/main"
BASE_URL_PIPER="https://huggingface.co/rhasspy/piper-voices/resolve/main"
BASE_URL_PHI="https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf/resolve/main"
BASE_URL_PORCUPINE="https://github.com/Picovoice/picovoice/raw/master/resources/porcupine/resources/keyword_files"

mkdir -p "$MODELS_DIR"
mkdir -p "$MODELS_DIR/huggingface"

info()  { echo -e "\033[1;34m[INFO]\033[0m $*"; }
ok()    { echo -e "\033[1;32m[ OK ]\033[0m $*"; }
fail()  { echo -e "\033[1;31m[FAIL]\033[0m $*"; }

# --- Whisper.cpp tiny model (multilingual) ---
WHISPER_FILE="ggml-tiny.bin"
if [ ! -f "$MODELS_DIR/$WHISPER_FILE" ]; then
    info "Downloading Whisper.cpp tiny model..."
    if command -v wget &>/dev/null; then
        wget -q --show-progress "$BASE_URL_WHISPER/$WHISPER_FILE" -O "$MODELS_DIR/$WHISPER_FILE"
    elif command -v curl &>/dev/null; then
        curl -#L "$BASE_URL_WHISPER/$WHISPER_FILE" -o "$MODELS_DIR/$WHISPER_FILE"
    else
        fail "Need wget or curl"
        exit 1
    fi
    ok "Whisper model downloaded"
else
    ok "Whisper model exists"
fi

# --- Piper TTS voice (French) ---
PIPER_VOICE="fr_FR-mls-medium"
PIPER_ONNX="$PIPER_VOICE.onnx"
PIPER_JSON="$PIPER_VOICE.onnx.json"
if [ ! -f "$MODELS_DIR/$PIPER_ONNX" ]; then
    info "Downloading Piper TTS voice ($PIPER_VOICE)..."
    PIPER_URL="$BASE_URL_PIPER/$PIPER_VOICE/$PIPER_ONNX"
    PIPER_JSON_URL="$BASE_URL_PIPER/$PIPER_VOICE/$PIPER_JSON"
    if command -v wget &>/dev/null; then
        wget -q --show-progress "$PIPER_URL" -O "$MODELS_DIR/$PIPER_ONNX"
        wget -q --show-progress "$PIPER_JSON_URL" -O "$MODELS_DIR/$PIPER_JSON"
    else
        curl -#L "$PIPER_URL" -o "$MODELS_DIR/$PIPER_ONNX"
        curl -#L "$PIPER_JSON_URL" -o "$MODELS_DIR/$PIPER_JSON"
    fi
    ok "Piper TTS voice downloaded"
else
    ok "Piper TTS voice exists"
fi

# --- Phi-3-mini Q4 GGUF ---
PHI_FILE="Phi-3-mini-4k-instruct-q4.gguf"
if [ ! -f "$MODELS_DIR/$PHI_FILE" ]; then
    info "Downloading Phi-3-mini Q4 GGUF..."
    if command -v wget &>/dev/null; then
        wget -q --show-progress "$BASE_URL_PHI/$PHI_FILE" -O "$MODELS_DIR/$PHI_FILE"
    elif command -v curl &>/dev/null; then
        curl -#L "$BASE_URL_PHI/$PHI_FILE" -o "$MODELS_DIR/$PHI_FILE"
    else
        fail "Need wget or curl"
        exit 1
    fi
    ok "Phi-3-mini model downloaded"
else
    ok "Phi-3-mini model exists"
fi

# --- Porcupine wake word (French/English) ---
for lang_code in fr en; do
    PP_FILE="porcupine_${lang_code}_aion.ppn"
    if [ ! -f "$MODELS_DIR/$PP_FILE" ]; then
        info "Downloading Porcupine wake word (${lang_code})..."
        PP_URL="$BASE_URL_PORCUPINE/${lang_code}/aion_${lang_code}.ppn"
        if command -v wget &>/dev/null; then
            wget -q --show-progress "$PP_URL" -O "$MODELS_DIR/$PP_FILE"
        elif command -v curl &>/dev/null; then
            curl -#L "$PP_URL" -o "$MODELS_DIR/$PP_FILE"
        else
            fail "Need wget or curl"
            exit 1
        fi
        ok "Porcupine model (${lang_code}) downloaded"
    else
        ok "Porcupine model (${lang_code}) exists"
    fi
done

# --- Verify sizes ---
info "Model files:"
ls -lh "$MODELS_DIR"/*.bin "$MODELS_DIR"/*.onnx "$MODELS_DIR"/*.gguf "$MODELS_DIR"/*.ppn 2>/dev/null || true

echo ""
info "All models downloaded to $MODELS_DIR"
echo "Models are ready for Aion v1.0"
