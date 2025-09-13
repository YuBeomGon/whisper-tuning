curl -L -o assets/mel_filters.npz \
  https://raw.githubusercontent.com/openai/whisper/main/whisper/assets/mel_filters.npz



python - << 'PY'
import numpy as np
f = np.load("assets/mel_filters.npz")
print(f.files)  # ['mel_80', 'mel_128'] 가 나와야 정상
print(f['mel_128'].shape)  # (128, 201) 예상
PY