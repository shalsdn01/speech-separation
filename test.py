import os
import sys
import torch
import torchaudio
import soundfile as sf
import huggingface_hub

# 1. torchaudio 최신 버전 삭제 함수 우회 패치 (SpeechBrain import 전에 실행)
if not hasattr(torchaudio, "set_audio_backend"):
    torchaudio.set_audio_backend = lambda x: None
if not hasattr(torchaudio, "get_audio_backend"):
    torchaudio.get_audio_backend = lambda: "soundfile"

# 2. Hugging Face Hub 'use_auth_token' -> 'token' 호환성 패치
_orig_download = huggingface_hub.hf_hub_download
def _patched_download(*args, **kwargs):
    if "use_auth_token" in kwargs:
        kwargs["token"] = kwargs.pop("use_auth_token")
    return _orig_download(*args, **kwargs)
huggingface_hub.hf_hub_download = _patched_download

# 3. k2 Lazy import 충돌 방지
sys.modules['k2'] = None
sys.modules['speechbrain.integrations.k2_fsa'] = None

# 4. SpeechBrain 모듈 로드
try:
    from speechbrain.inference.separation import SepformerSeparation
except ModuleNotFoundError:
    from speechbrain.pretrained import SepformerSeparation


# --- torchcodec 우회용 커스텀 I/O 함수 ---
def load_audio(file_path):
    data, sample_rate = sf.read(file_path, dtype='float32')
    tensor = torch.from_numpy(data)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)  # [1, time]
    else:
        tensor = tensor.T             # [channels, time]
    return tensor, sample_rate

def save_audio(file_path, tensor, sample_rate):
    # tensor를 NumPy 배열로 변환 [1, time] -> [time]
    audio_np = tensor.detach().cpu().squeeze().numpy()
    sf.write(file_path, audio_np, sample_rate)


# --- 경로 및 데이터 설정 ---
LIBRI2MIX_TEST_DIR = "MiniLibriMix"
MIX_BOTH_DIR = os.path.join(LIBRI2MIX_TEST_DIR, "train", "mix_both")
GT_S1_DIR = os.path.join(LIBRI2MIX_TEST_DIR, "train", "s1")
GT_S2_DIR = os.path.join(LIBRI2MIX_TEST_DIR, "train", "s2")

# 1. mix_clean 폴더에서 테스트할 샘플 파일 1개 선택
sample_filename = [f for f in os.listdir(MIX_BOTH_DIR) if f.endswith(".wav")][26]
noisy_mixed_path = os.path.join(MIX_BOTH_DIR, sample_filename)

print(f"입력 파일 (소음+다중 화자): {noisy_mixed_path}")

# 2. SpeechBrain SepFormer 모델 로드
model = SepformerSeparation.from_hparams(
    source="speechbrain/sepformer-libri2mix",
    savedir="pretrained_models/sepformer-libri2mix"
)

# 3. 음원 로드 (soundfile 직접 읽기) 및 separate_batch 추론 실행
print("소음 제거 및 화자 분리 진행 중...")
mix, sample_rate = load_audio(noisy_mixed_path)

est_sources = model.separate_batch(mix)

# 4. 깨끗하게 분리된 화자별 음성 저장 (soundfile 직접 저장 사용)
output_dir = "./clean_extracted_results"
os.makedirs(output_dir, exist_ok=True)

num_speakers = est_sources.shape[2]
extracted_paths = []

for spk_idx in range(num_speakers):
    # [batch, time, speaker] -> [batch, time]
    spk_audio = est_sources[:, :, spk_idx]
    save_path = os.path.join(output_dir, f"clean_spk_{spk_idx + 1}_{sample_filename}")
    save_audio(save_path, spk_audio, sample_rate)
    extracted_paths.append(save_path)
    print(f"추출 완료 (화자 {spk_idx + 1}): {save_path}")

# 5. SI-SNR 정량 평가 (분리 및 잡음 제거 품질 측정)
def compute_si_snr(est, gt, eps=1e-8):
    est = est - torch.mean(est)
    gt = gt - torch.mean(gt)
    s_target = (torch.sum(est * gt) / (torch.sum(gt ** 2) + eps)) * gt
    e_noise = est - s_target
    return (10 * torch.log10((torch.sum(s_target ** 2) + eps) / (torch.sum(e_noise ** 2) + eps))).item()

# 정답 및 분리 음원 로드
gt1, _ = load_audio(os.path.join(GT_S1_DIR, sample_filename))
gt2, _ = load_audio(os.path.join(GT_S2_DIR, sample_filename))
est1, _ = load_audio(extracted_paths[0])
est2, _ = load_audio(extracted_paths[1])

# 길이 동기화
min_len = min(est1.shape[1], est2.shape[1], gt1.shape[1], gt2.shape[1])
est1, est2 = est1[0, :min_len], est2[0, :min_len]
gt1, gt2 = gt1[0, :min_len], gt2[0, :min_len]

# PIT (Permutation Invariant Training) 평가
perm1_score = (compute_si_snr(est1, gt1) + compute_si_snr(est2, gt2)) / 2
perm2_score = (compute_si_snr(est1, gt2) + compute_si_snr(est2, gt1)) / 2
final_si_snr = max(perm1_score, perm2_score)

print("\n" + "=" * 45)
print(f"소음 제거 후 최종 복원 품질 (SI-SNR): {final_si_snr:.2f} dB")
print("=" * 45)