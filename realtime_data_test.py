import os
import time
import msvcrt
import torch
import torchaudio
import numpy as np
import sounddevice as sd
import soundfile as sf

# ==========================================
# 1. 파일 목록 확인 및 모델 로드
# ==========================================
MIX_BOTH_DIR = "./MiniLibriMix/train/mix_both"

if not os.path.exists(MIX_BOTH_DIR):
    print(f"[Error] '{MIX_BOTH_DIR}' 디렉토리가 존재하지 않습니다.")
    exit()

wav_files = sorted([f for f in os.listdir(MIX_BOTH_DIR) if f.endswith(".wav")])

if not wav_files:
    print(f"[Error] '{MIX_BOTH_DIR}' 폴더에 .wav 파일이 없습니다.")
    exit()

device = "cpu"
print(f"[Info] 실행 디바이스: {device}")
print("[Info] TorchAudio Causal Conv-TasNet 모델 로딩 중...")

bundle = torchaudio.pipelines.CONVTASNET_BASE_LIBRI2MIX
model = bundle.get_model().to(device)
model.eval()

# ==========================================
# 2. 전역 설정 및 상태 변수
# ==========================================
TARGET_SR = 8000
CHUNK_SIZE = 800  # 100ms
CONTEXT_TIME = 1.0
BUFFER_SIZE = int(TARGET_SR * CONTEXT_TIME)

file_idx = 0
selected_channel = 0  # 0: 원본, 1: 화자1, 2: 화자2
switch_file_flag = False
quit_flag = False

# ==========================================
# 3. 실시간 오디오 재생 콜백 함수
# ==========================================
def audio_callback(outdata, frames, time_info, status):
    global current_pos, audio_buffer, selected_channel

    if current_pos >= file_length:
        outdata.fill(0)
        return

    chunk = audio_data[current_pos : current_pos + frames]
    if len(chunk) < frames:
        chunk = np.pad(chunk, (0, frames - len(chunk)))

    # 1) 슬라이딩 윈도우 버퍼 갱신 (1초 컨텍스트 유지)
    audio_buffer = np.roll(audio_buffer, -frames)
    audio_buffer[-frames:] = chunk

    # 2) 모델 추론 (3D Tensor: [1, 1, 8000])
    audio_tensor = torch.from_numpy(audio_buffer).float().to(device).view(1, 1, -1)
    with torch.no_grad():
        est_sources = model(audio_tensor)

    # 3) 선택된 음성 채널 추출 (마지막 100ms)
    if selected_channel == 1:
        out_signal = est_sources[0, 0, -frames:].cpu().numpy()
    elif selected_channel == 2:
        out_signal = est_sources[0, 1, -frames:].cpu().numpy()
    else:
        out_signal = chunk

    # 4) 스피커 출력 (볼륨 안전 감쇄 0.5)
    outdata[:, 0] = out_signal * 0.5
    current_pos += frames

# ==========================================
# 4. 파일 루프 및 키보드 제어
# ==========================================
print("\n" + "=" * 60)
print("  [실시간 파일 & 음성 분리 빠른 테스트기]")
print("  - [0] 원본 / [1] 화자1 / [2] 화자2 전환")
print("  - [N] 다음 WAV 파일 / [P] 이전 WAV 파일 전환")
print("  - [Q] 프로그램 종료")
print("=" * 60 + "\n")

while not quit_flag:
    filename = wav_files[file_idx]
    filepath = os.path.join(MIX_BOTH_DIR, filename)

    # soundfile로 직접 읽어 torchaudio 백엔드 버그 우회
    data, orig_sr = sf.read(filepath, dtype='float32')

    if data.ndim == 1:
        waveform = torch.from_numpy(data).unsqueeze(0)
    else:
        waveform = torch.from_numpy(data.T)

    # 모노(1채널) 변환
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    # 8kHz 리샘플링
    if orig_sr != TARGET_SR:
        waveform = torchaudio.transforms.Resample(orig_sr, TARGET_SR)(waveform)

    audio_data = waveform.squeeze(0).numpy()
    file_length = len(audio_data)
    current_pos = 0
    audio_buffer = np.zeros(BUFFER_SIZE, dtype=np.float32)
    switch_file_flag = False

    ch_name = "0(원본)" if selected_channel == 0 else f"{selected_channel}(화자{selected_channel})"
    print(f"\r[재생 중 {file_idx+1}/{len(wav_files)}] {filename} | 출력: {ch_name}    ", end="")

    try:
        with sd.OutputStream(
            samplerate=TARGET_SR,
            blocksize=CHUNK_SIZE,
            channels=1,
            dtype='float32',
            callback=audio_callback
        ):
            while current_pos < file_length and not switch_file_flag and not quit_flag:
                if msvcrt.kbhit():
                    key = msvcrt.getch().decode('utf-8', errors='ignore').lower()

                    if key == '1':
                        selected_channel = 1
                        print(f"\r[재생 중 {file_idx+1}/{len(wav_files)}] {filename} | 출력: 1(화자1)    ", end="")
                    elif key == '2':
                        selected_channel = 2
                        print(f"\r[재생 중 {file_idx+1}/{len(wav_files)}] {filename} | 출력: 2(화자2)    ", end="")
                    elif key == '0':
                        selected_channel = 0
                        print(f"\r[재생 중 {file_idx+1}/{len(wav_files)}] {filename} | 출력: 0(원본)     ", end="")
                    elif key == 'n':
                        file_idx = (file_idx + 1) % len(wav_files)
                        switch_file_flag = True
                    elif key == 'p':
                        file_idx = (file_idx - 1) % len(wav_files)
                        switch_file_flag = True
                    elif key == 'q':
                        quit_flag = True
                        break

                time.sleep(0.02)

    except Exception as e:
        print(f"\n[Error] 오류 발생: {e}")
        break

print("\n\n[Info] 음성 분리 테스트 프로그램이 종료되었습니다.")