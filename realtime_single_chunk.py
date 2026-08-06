import time
import torch
import torchaudio
import numpy as np
import sounddevice as sd

# ==========================================
# 1. TorchAudio 내장 Causal Conv-TasNet 모델 로드
# ==========================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[Info] 실행 디바이스: {device}")

print("[Info] TorchAudio Causal Conv-TasNet (8kHz Libri2Mix) 모델 로드 중...")
bundle = torchaudio.pipelines.CONVTASNET_BASE_LIBRI2MIX
model = bundle.get_model().to(device)
model.eval()
print("[Info] 모델 로드 완료!")

# ==========================================
# 2. 스트리밍 환경 설정
# ==========================================
SAMPLE_RATE = bundle.sample_rate  # 8000 Hz
CHUNK_SIZE = 800                  # 0.1초 (100ms) 단위 처리

# ==========================================
# 3. 실시간 스트림 콜백 함수
# ==========================================
def audio_callback(indata, outdata, frames, time_info, status):
    if status:
        print(f"[Warning] 오디오 버퍼 상태: {status}")

    try:
        # 1) 마이크 입력 (Numpy -> Tensor)
        audio_data = indata[:, 0]
        
        # 입력 신호 DC offset 제거 및 극소값 방지
        audio_data = audio_data - np.mean(audio_data)
        audio_tensor = torch.from_numpy(audio_data).float().to(device).view(1, 1, -1)

        # 2) 모델 추론
        with torch.no_grad():
            est_sources = model(audio_tensor)

        # 3) 분리된 화자 1 음성 추출
        spk1_audio = est_sources[0, 0, :].cpu().numpy()

        # 4) [핵심] 출력 신호 정규화 및 안정화 처리
        # - Max Abs Scaling: 최고 진폭 기준으로 크기 맞춤
        max_val = np.max(np.abs(spk1_audio))
        if max_val > 0:
            spk1_audio = spk1_audio / max_val  # [-1.0, 1.0] 범위로 정규화

        # - 볼륨 게인 조절 (안전을 위해 20% 수준으로 출력)
        GAIN = 0.2
        spk1_audio = spk1_audio * GAIN

        # - 디지털 클리핑 방지
        spk1_audio = np.clip(spk1_audio, -1.0, 1.0)

        # 5) 스피커 출력 버퍼로 저장
        outdata[:, 0] = spk1_audio

    except Exception as e:
        print(f"[Error in Callback]: {e}")
        outdata.fill(0)

# ==========================================
# 4. 실시간 마이크/스피커 스트림 시작
# ==========================================
print("\n" + "=" * 50)
print("  TorchAudio Causal Conv-TasNet 실시간 음성 분리")
print(f"  - 샘플 레이트: {SAMPLE_RATE} Hz")
print(f"  - 연산 청크 단위: {CHUNK_SIZE} frames ({CHUNK_SIZE/SAMPLE_RATE*1000:.1f} ms 지연시간)")
print("  - 출력: 화자 1 (Speaker 1) 음성만 스피커로 출력")
print("  - 종료하려면 Ctrl+C 를 누르세요.")
print("=" * 50 + "\n")

try:
    with sd.Stream(
        samplerate=SAMPLE_RATE,
        blocksize=CHUNK_SIZE,
        channels=1,
        dtype='float32',
        callback=audio_callback
    ):
        while True:
            time.sleep(0.1)

except KeyboardInterrupt:
    print("\n[Info] 실시간 화자 분리를 종료합니다.")
except Exception as e:
    print(f"\n[Error] 오류 발생: {e}")