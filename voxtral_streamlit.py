import os
import io
import tempfile
from typing import List, Optional

import streamlit as st
import torch

# You can switch between:
#   from modelscope import VoxtralForConditionalGeneration, AutoProcessor
#   from transformers import VoxtralForConditionalGeneration, AutoProcessor
#
# If you installed both libs, prefer "transformers" import first for consistency.
# 如果两个都装了，优先使用 transformers 的同名类；如需改回 modelscope，请把下面两行注释与上面的两行互换。
from transformers import VoxtralForConditionalGeneration, AutoProcessor

# === Config ===
st.set_page_config(page_title="Voxtral Mini 3B - Streamlit", layout="centered")
st.title("Voxtral-Mini-3B-2507 – Streamlit Demo (cuda:0)")
st.caption("Audio + Text understanding and Text-only chat • pinned to a single GPU (cuda:0)")

# --- User-configurable local repo path ---
# 使用你本地缓存的模型目录；也可以替换为 Hugging Face / ModelScope 的在线repo名
DEFAULT_REPO_PATH = "/root/.cache/modelscope/hub/models/mistralai/Voxtral-Mini-3B-2507"

# --- Device / dtype selection pinned to cuda:0 ---
if torch.cuda.is_available():
    device_str = "cuda:0"
else:
    device_str = "cpu"
device = torch.device(device_str)

def pick_dtype():
    # prefer bf16 if the GPU supports it; otherwise use fp16 on CUDA, fp32 on CPU
    if device_str.startswith("cuda") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if device_str.startswith("cuda"):
        return torch.float16
    return torch.float32

# --- Model loader (cached) ---
@st.cache_resource(show_spinner=True)
def load_model_and_processor(repo_path: str):
    dtype = pick_dtype()
    st.write(f"Loading model from: `{repo_path}`")
    st.write(f"Device: `{device_str}` • dtype: `{dtype}`")

    # For single-GPU pin: device_map={"":0} works when CUDA_VISIBLE_DEVICES=0 is set.
    # 单卡固定：配合 CUDA_VISIBLE_DEVICES=0，device_map={"":0} 可确保只用一张卡。
    processor = AutoProcessor.from_pretrained(repo_path, trust_remote_code=True)
    model = VoxtralForConditionalGeneration.from_pretrained(
        repo_path,
        torch_dtype=dtype,
        device_map={"": 0} if device_str.startswith("cuda") else None,
        trust_remote_code=True,
    )

    # If not using device_map (e.g., CPU), move manually
    if not device_str.startswith("cuda"):
        model.to(device)

    model.eval()
    return processor, model

# --- Helpers ---
def save_uploaded_files_to_tmp(files: List) -> List[str]:
    """Persist uploaded audio files to tmp paths and return file paths."""
    paths = []
    for f in files:
        suffix = os.path.splitext(f.name)[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(f.read())
            paths.append(tmp.name)
    return paths

def run_generate(processor, model, conversation, max_new_tokens=256, temperature=0.2):
    # Build model inputs from conversation and run generation
    inputs = processor.apply_chat_template(conversation)
    # Move to device / dtype
    preferred_dtype = pick_dtype()
    inputs = inputs.to(device, dtype=preferred_dtype)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False if temperature == 0.0 else True,
            temperature=temperature,
        )
    # Only decode the newly generated tokens beyond the prompt
    prompt_len = inputs.input_ids.shape[1]
    decoded = processor.batch_decode(outputs[:, prompt_len:], skip_special_tokens=True)
    return decoded[0] if decoded else ""


# --- Sidebar: Model path & common settings ---
with st.sidebar:
    st.header("Settings")
    repo_path = st.text_input("Model repo (local path or repo id)", value=DEFAULT_REPO_PATH)
    max_tokens = st.slider("max_new_tokens", min_value=32, max_value=2048, value=512, step=32)
    st.markdown("**Sampling**")
    temp_asr = st.slider("ASR / audio understanding temperature", 0.0, 1.0, 0.2, 0.1)
    temp_text = st.slider("Text-only temperature", 0.0, 1.0, 0.2, 0.1)
    st.markdown("---")
    st.caption("Pinned to `cuda:0`. Set `CUDA_VISIBLE_DEVICES=0` before launching for safety.")

processor, model = load_model_and_processor(repo_path)

# --- Tabs for two inference flows ---
tab1, tab2 = st.tabs(["🔊 Audio + Text (multi-audio)", "💬 Text-only"])

# ===== Tab 1: Audio + Text (multi audio) =====
with tab1:
    st.subheader("Multi-audio + Text Prompt")
    st.write("Upload 1~N audio files (e.g., WAV/MP3) and add a text prompt. The app will ask the model: *“what's the language in those audio?”* by default.")
    uploaded_files = st.file_uploader("Upload audio file(s)", type=["wav", "mp3", "m4a", "flac", "ogg"], accept_multiple_files=True)
    default_prompt = "what's the language in those audio?"
    user_prompt = st.text_area("Text Prompt", value=default_prompt, height=80)

    col_a, col_b = st.columns([1,1])
    with col_a:
        run_btn = st.button("Run Inference (Audio + Text)")
    with col_b:
        clear_btn = st.button("Clear Output")

    if clear_btn:
        st.session_state.pop("result_tab1", None)

    if run_btn:
        if not uploaded_files:
            st.warning("Please upload at least one audio file.")
        else:
            with st.spinner("Running audio+text inference..."):
                audio_paths = save_uploaded_files_to_tmp(uploaded_files)
                # Build conversation in the exact format you used
                content = [{"type": "audio", "path": p} for p in audio_paths]
                content.append({"type": "text", "text": user_prompt})

                conversation = [
                    {"role": "user", "content": content}
                ]

                try:
                    result = run_generate(
                        processor, model,
                        conversation=conversation,
                        max_new_tokens=max_tokens,
                        temperature=float(temp_asr),
                    )
                    st.session_state["result_tab1"] = result
                except Exception as e:
                    st.error(f"Inference error: {e}")

    if "result_tab1" in st.session_state:
        st.markdown("**Generated response:**")
        st.code(st.session_state["result_tab1"], language="text")

# ===== Tab 2: Text-only =====
with tab2:
    st.subheader("Text-only Chat")
    st.write("Ask the model a text question. Default: *“what's your version?”*")
    text_prompt = st.text_area("Your question", value="what's your version?", height=80)

    col1, col2 = st.columns([1,1])
    with col1:
        run_btn2 = st.button("Run Inference (Text-only)")
    with col2:
        clear_btn2 = st.button("Clear Output ")

    if clear_btn2:
        st.session_state.pop("result_tab2", None)

    if run_btn2:
        with st.spinner("Running text-only inference..."):
            conversation = [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": text_prompt}],
                }
            ]
            try:
                result = run_generate(
                    processor, model,
                    conversation=conversation,
                    max_new_tokens=max_tokens,
                    temperature=float(temp_text),
                )
                st.session_state["result_tab2"] = result
            except Exception as e:
                st.error(f"Inference error: {e}")

    if "result_tab2" in st.session_state:
        st.markdown("**Generated response:**")
        st.code(st.session_state["result_tab2"], language="text")