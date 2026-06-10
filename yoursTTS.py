import os
from pathlib import Path
from TTS.api import TTS

# ========= USER SETTINGS =========
INPUT_DIR   = Path("./data/Genuine Data_16kHz")  # must contain MALE/ and FEMALE/ with speaker subfolders
OUTPUT_DIR  = Path("./output/yoursTTS_output")
SPEAKER_TEXT_FILENAME = "monologues.txt"   # one TXT per speaker folder (at least 32 non-empty lines)
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
LANGUAGE = "en"  # Language code (en, es, fr, de, it, pt, pl, tr, ru, nl, cs, ar, zh-cn, ja, hu, ko)

# LOGIC PARAMETERS
IDENTITIES_PER_SPEAKER = 4    # Number of cloned identities per speaker
INPUTS_PER_IDENTITY = 10      # Audio files used to create each identity
OUTPUTS_PER_IDENTITY = 7      # TTS outputs generated from each identity

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
# =================================

def iter_speaker_folders(root: Path):
    """
    Yield tuples: (gender_name, speaker_folder_path)
    Expected structure:
      root/MALE/M01, root/MALE/M02, ..., root/FEMALE/F01, ...
    Only yield directories that exist.
    """
    for gender in ("MALE", "FEMALE"):
        gender_dir = root / gender
        if not gender_dir.is_dir():
            continue
        for spk_dir in sorted([p for p in gender_dir.iterdir() if p.is_dir()]):
            yield gender, spk_dir

def collect_audio_files(spk_dir: Path):
    """Return sorted list of audio files directly under a speaker folder."""
    files = [p for p in spk_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS]
    return sorted(files)

def main():
    if not INPUT_DIR.is_dir():
        raise SystemExit(f"❌ Input directory not found: {INPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Initialize TTS model (downloads model if needed)
    print("🔄 Initializing TTS model (this may take a while on first run)...")
    tts = TTS(model_name=MODEL_NAME, gpu=True)
    print("✅ TTS model loaded!")

    # Pre-scan speakers
    speakers = list(iter_speaker_folders(INPUT_DIR))
    if not speakers:
        print("⚠️ No speaker folders found under MALE/ or FEMALE/.")
        return

    # Calculate total jobs
    total_jobs = 0
    for _, spk_dir in speakers:
        files = collect_audio_files(spk_dir)
        txt_path = spk_dir / SPEAKER_TEXT_FILENAME
        if files and txt_path.exists():
            total_jobs += IDENTITIES_PER_SPEAKER * OUTPUTS_PER_IDENTITY

    done = 0

    for gender, spk_dir in speakers:
        files = collect_audio_files(spk_dir)
        if not files:
            print(f"ℹ️ {gender}/{spk_dir.name}: no audio files, skipping.")
            continue

        # Check if we have enough audio files
        required_files = IDENTITIES_PER_SPEAKER * INPUTS_PER_IDENTITY
        if len(files) < required_files:
            print(f"❌ {gender}/{spk_dir.name}: need {required_files} audio files "
                  f"({IDENTITIES_PER_SPEAKER} identities × {INPUTS_PER_IDENTITY} inputs), "
                  f"found only {len(files)}. Skipping speaker.")
            continue

        # Load monologues
        txt_path = spk_dir / SPEAKER_TEXT_FILENAME
        if not txt_path.exists():
            print(f"⚠️ {gender}/{spk_dir.name}: missing {SPEAKER_TEXT_FILENAME}, skipping.")
            continue

        raw_lines = txt_path.read_text(encoding="utf-8").splitlines()
        monologues = [ln.strip() for ln in raw_lines if ln.strip() != ""]
        required_monologues = IDENTITIES_PER_SPEAKER * OUTPUTS_PER_IDENTITY  # 4 × 8 = 32
        if len(monologues) < required_monologues:
            print(f"❌ {gender}/{spk_dir.name}: need at least {required_monologues} non-empty lines in "
                  f"{SPEAKER_TEXT_FILENAME}, found {len(monologues)}. Skipping speaker.")
            continue

        print(f"\n{'='*60}")
        print(f"🎙️  Processing {gender}/{spk_dir.name}")
        print(f"   Creating {IDENTITIES_PER_SPEAKER} identities, "
              f"{OUTPUTS_PER_IDENTITY} outputs each")
        print(f"{'='*60}")

        # Process each identity for this speaker
        for identity_idx in range(IDENTITIES_PER_SPEAKER):
            identity_num = identity_idx + 1
            
            # Select audio files for this identity (10 files per identity)
            start_file_idx = identity_idx * INPUTS_PER_IDENTITY
            end_file_idx = start_file_idx + INPUTS_PER_IDENTITY
            identity_files = files[start_file_idx:end_file_idx]

            print(f"\n  📂 Identity {identity_num}/{IDENTITIES_PER_SPEAKER}")
            print(f"     Using files {start_file_idx+1}-{end_file_idx} for cloning")

            # XTTS v2 supports multiple speaker reference files (all 10 files)
            speaker_wav_list = [str(f) for f in identity_files]
            print(f"     🎤 Using {len(speaker_wav_list)} speaker reference files")

            # Generate 8 outputs from this identity, using unique texts for each identity
            text_start_idx = identity_idx * OUTPUTS_PER_IDENTITY  # Identity 1: 0-7, Identity 2: 8-15, etc.
            for output_idx in range(OUTPUTS_PER_IDENTITY):
                text = monologues[text_start_idx + output_idx]
                
                # Build output filename: original_name_identity{N}_output{M}.wav
                # Use the first file of this identity as base name
                base_audio = identity_files[0]
                rel = base_audio.relative_to(INPUT_DIR)
                out_base = rel.with_suffix("")
                out_name = f"{out_base.name}_identity{identity_num}_output{output_idx+1}.wav"
                out_path = OUTPUT_DIR / out_base.parent / out_name

                # Ensure output directory exists
                out_path.parent.mkdir(parents=True, exist_ok=True)

                done += 1
                print(f"     [{done}/{total_jobs}] Generating output {output_idx+1}/{OUTPUTS_PER_IDENTITY}...")

                try:
                    # Generate speech with voice cloning using multiple reference files
                    tts.tts_to_file(
                        text=text,
                        speaker_wav=speaker_wav_list,  # List of all 10 audio files
                        language=LANGUAGE,
                        file_path=str(out_path)
                    )
                    print(f"        ✅ Saved → {out_path.relative_to(OUTPUT_DIR)}")

                except Exception as e:
                    print(f"        ❌ Error generating output {output_idx+1}: {e}")

    print("\n" + "="*60)
    print("🎉 All done!")
    print(f"   Total outputs generated: {done}")
    print("="*60)

if __name__ == "__main__":
    main()
