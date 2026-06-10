# XTTS-v2 Voice Cloning

Batch voice cloning script built on [Coqui TTS](https://github.com/coqui-ai/TTS)'s
`xtts_v2` multilingual model. For each speaker, it builds several "cloned identities"
from groups of reference recordings and synthesizes multiple sentences per identity.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate

# Install PyTorch with CUDA support (adjust cu124 to match your CUDA version,
# or drop --index-url entirely for CPU-only)
pip install torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
```

## Pretrained model

This project uses **`tts_models/multilingual/multi-dataset/xtts_v2`** (XTTS v2) from
Coqui TTS. Make sure `MODEL_NAME` in `yoursTTS.py` stays set to this exact model.

**Download**: on first run, `TTS(model_name=MODEL_NAME, gpu=True)` downloads the model
automatically into `~/.local/share/tts/`.

**License agreement**: XTTS v2 is distributed under the Coqui Public Model License
(CPML) and the first download prompts for acceptance. To run non-interactively
(e.g. on a server), accept it in advance via:
```bash
export COQUI_TOS_AGREED=1
```

## Expected data layout

Each speaker needs a folder with reference audio files plus a transcript file with at
least 32 non-empty lines (`IDENTITIES_PER_SPEAKER * OUTPUTS_PER_IDENTITY = 4 * 7 = 28`,
with headroom):

```
data/Genuine Data_16kHz/
├── FEMALE/
│   └── F01/
│       ├── *.wav            (>= 40 files: 4 identities x 10 inputs)
│       └── monologues.txt    (>= 32 non-empty lines)
└── MALE/
    └── M01/
        ├── *.wav
        └── monologues.txt
```

## Usage

```bash
python yoursTTS.py
```

For each speaker with enough audio files (`IDENTITIES_PER_SPEAKER * INPUTS_PER_IDENTITY`
= 40) and transcript lines, the script:

1. Splits the speaker's audio files into `IDENTITIES_PER_SPEAKER` (4) groups of
   `INPUTS_PER_IDENTITY` (10) reference files each — one "cloned identity" per group.
2. For each identity, generates `OUTPUTS_PER_IDENTITY` (7) clips from a rotating pool
   of monologue sentences, using all 10 reference files for cloning.
3. Writes outputs to `output/yoursTTS_output/<gender>/<speaker_id>/..._identity{N}_output{M}.wav`.

Adjust `IDENTITIES_PER_SPEAKER`, `INPUTS_PER_IDENTITY`, `OUTPUTS_PER_IDENTITY`, and
`LANGUAGE` at the top of `yoursTTS.py` as needed.
