
from huggingface_hub import hf_hub_download

# Download the audio sample from Hugging Face dataset
audio_path = hf_hub_download(
    repo_id="patrickvonplaten/audio_samples",
    filename="fn_calling.wav",
    repo_type="dataset"
)

print("✅ File downloaded to:", audio_path)