<<<<<<< HEAD
# speech-separation
live-speech-separation
=======
# Real-Time Speech Separation Tests

이 저장소는 `torchaudio` 및 `speechbrain` 기반 실시간 음성 분리/테스트 스크립트를 포함합니다. 주로 Conv-TasNet과 SepFormer 모델을 사용하여 마이크 입력, 오디오 파일 테스트, 그리고 MiniLibriMix 데이터셋 기반 음성 분리를 수행합니다.

## 주요 파일

- `realtime_sliding_window.py`
  - 슬라이딩 윈도우 방식으로 1초 입력 컨텍스트를 유지하며 실시간 화자 분리 실행
  - 마이크 입력을 받아 모델 추론 후 마지막 청크를 스피커로 출력

- `realtime_single_chunk.py`
  - 100ms 단위 입력을 바로 모델에 전달하여 실시간 분리 수행
  - 화자 1 음성만 출력하는 간단한 실시간 스트리밍 예제

- `realtime_data_test.py`
  - `MiniLibriMix/train/mix_both` 폴더의 WAV 파일을 순차적으로 재생
  - 키보드 입력으로 원본/화자1/화자2 출력 전환 가능
  - 1초 컨텍스트에서 모델을 반복 추론하여 스피커 출력

- `test.py`
  - `SpeechBrain`의 `SepformerSeparation` 모델로 미리 정의된 MiniLibriMix 샘플을 분리
  - 분리된 화자 오디오를 `clean_extracted_results`에 저장
  - 생성된 결과와 정답을 비교하여 SI-SNR 평가 수행

## 요구 데이터

- `MiniLibriMix/`
  - 이 저장소는 MiniLibriMix 데이터셋의 파일 구조를 사용합니다.
  - `MiniLibriMix/train/mix_both`, `MiniLibriMix/train/s1`, `MiniLibriMix/train/s2` 폴더가 존재해야 합니다.

- `pretrained_models/`
  - `test.py`에서 `speechbrain/sepformer-libri2mix` 모델을 저장할 경로로 사용합니다.
  - 모델이 없으면 자동으로 다운로드됩니다.

## 설치 및 실행

1. Python 3.12 환경을 준비합니다.
2. 가상 환경 생성 및 활성화:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. 의존성 설치:
   ```powershell
   pip install -r request.txt
   ```

## 실행 예시

- 슬라이딩 윈도우 실시간 분리:
  ```powershell
  python realtime_sliding_window.py
  ```

- 단일 청크 실시간 분리:
  ```powershell
  python realtime_single_chunk.py
  ```

- 미리 녹음된 MiniLibriMix 파일을 테스트:
  ```powershell
  python realtime_data_test.py
  ```

- SepFormer 분리 및 SI-SNR 평가:
  ```powershell
  python test.py
  ```

## 주의 사항

- 실시간 오디오 모드는 기본 오디오 장치 설정에 따라 다릅니다.
- `sounddevice` 및 `soundfile` 라이브러리가 설치되어 있어야 합니다.
- 8kHz 샘플레이트 모델을 사용하므로 일부 입력 장치에서는 리샘플링 문제가 발생할 수 있습니다.

## 라이선스

본 저장소의 코드는 학습 및 테스트 목적용으로 사용하도록 작성되었습니다.
