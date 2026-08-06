import time
import torch
import torchaudio
import numpy as np
import sounddevice as sd

# ==========================================
# 1. TorchAudio Causal Conv-TasNet 모델 로드
# ==========================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[Info] 실행 디바이스: {device}")

bundle = torchaudio.pipelines.CONVTASNET_BASE_LIBRI2MIX
model = bundle.get_model().to(device)
model.eval()

# ==========================================
# 2. 버퍼 및 스트리밍 환경 설정
# ==========================================
SAMPLE_RATE = bundle.sample_rate  # 8000 Hz
CHUNK_SIZE = 800                  # 0.1초 (100ms) 단위 입력
CONTEXT_TIME = 1.0                # 맥락으로 유지할 이전 데이터 시간 (1.0초)
BUFFER_SIZE = int(SAMPLE_RATE * CONTEXT_TIME)  # 8000 샘플

# 이전 오디오 데이터를 담아둘 링 버퍼 생성 (8000 샘플)
audio_buffer = np.zeros(BUFFER_SIZE, dtype=np.float32)

# ==========================================
# 3. 실시간 스트림 콜백 함수
# ==========================================
def audio_callback(indata, outdata, frames, time_info, status):
    global audio_buffer
    if status:
        print(f"[Warning] 버퍼 상태: {status}")

    try:
        new_data = indata[:, 0]

        # 1) 슬라이딩 윈도우: 이전 데이터를 좌측으로 밀고, 우측 끝에 신규 100ms 추가
        audio_buffer = np.roll(audio_buffer, -CHUNK_SIZE)
        audio_buffer[-CHUNK_SIZE:] = new_data

        # 2) [이전 데이터 + 현재 데이터] 전체(1초)를 모델에 입력
        audio_tensor = torch.from_numpy(audio_buffer).float().to(device).view(1, 1, -1)

        # 3) 모델 추론
        with torch.no_grad():
            est_sources = model(audio_tensor)  # shape: [1, 2, 8000]

        # 4) 화자 1의 전체 연산 결과 중 '가장 마지막 100ms'만 추출
        spk1_full = est_sources[0, 0, :].cpu().numpy()
        spk1_chunk = spk1_full[-CHUNK_SIZE:]

        # 5) 안전한 출력을 위한 볼륨 조절
        outdata[:, 0] = spk1_chunk * 0.5

    except Exception as e:
        print(f"[Error in Callback]: {e}")
        outdata.fill(0)

# ==========================================
# 4. 실시간 마이크/스피커 스트림 시작
# ==========================================
print("\n" + "=" * 50)
print("  슬라이딩 윈도우 기반 실시간 음성 분리 시작")
print(f"  - 샘플 레이트: {SAMPLE_RATE} Hz")
print(f"  - 입력 청크: {CHUNK_SIZE} frames (100ms)")
print(f"  - 유지 컨텍스트: {CONTEXT_TIME}초 ({BUFFER_SIZE} frames)")
print("  - 헤드셋 착용 권장 / Ctrl+C로 종료")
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