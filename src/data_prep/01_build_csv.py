import pandas as pd
from pathlib import Path
import os

def parse_speaker_info(spkrinfo_path):
    """Reads SPKRINFO.TXT and creates a dictionary of the ground-truth metadata."""
    speaker_info = {}
    with open(spkrinfo_path, 'r') as f:
        for line in f:
            # Skip comments and empty lines
            if line.startswith(';') or not line.strip():
                continue
            
            # The file is separated by spaces/tabs
            parts = line.split()
            if len(parts) >= 4:
                spkr_id = parts[0].lower()       # e.g., 'abc0'
                sex = parts[1].lower()           # e.g., 'm'
                dr = f"dr{parts[2]}"             # e.g., 'dr1'
                usage = "train" if parts[3] == "TRN" else "test"
                
                speaker_info[spkr_id] = {
                    'sex': sex,
                    'dialect_region': dr,
                    'usage': usage
                }
    return speaker_info

def build_timit_dataframe(timit_root_path):
    root_dir = Path(timit_root_path)
    
    # 1. Load the ground-truth metadata
    spkrinfo_path = root_dir / "DOC" / "SPKRINFO.TXT"
    speaker_metadata = parse_speaker_info(spkrinfo_path)
    
    data = []

    # 2. Walk through both TRAIN and TEST folders looking for audio
    for wav_path in root_dir.rglob("*.[wW][aA][vV]"):
        try:
            # Extract basic info from the filename
            sentence_file = wav_path.name.lower()
            speaker_folder = wav_path.parent.name.lower()
            
            # The folder name is Sex + ID (e.g., 'mabc0'). We just want the ID ('abc0')
            speaker_id = speaker_folder[1:]
            
            sentence_type = sentence_file[:2] # 'sa', 'sx', or 'si'
            sentence_id = sentence_file.split('.')[0]
            
            # 3. Look up the official metadata
            if speaker_id in speaker_metadata:
                meta = speaker_metadata[speaker_id]
            else:
                continue # Skip if speaker isn't in the official text file
                
            # 4. Find the matching .PHN file (critical for your Exp 3.3)
            # This replaces the .WAV extension with .PHN
            phn_path = wav_path.with_suffix('.PHN')
            if not phn_path.exists():
                phn_path = wav_path.with_suffix('.phn') # Try lowercase just in case

            # 5. Find the matching .WRD file 
            wrd_path = wav_path.with_suffix('.WRD')
            if not wrd_path.exists():
                wrd_path = wav_path.with_suffix('.wrd')

            # 6. Find the matching .TXT file
            txt_path = wav_path.with_suffix('.TXT')
            if not txt_path.exists():
                txt_path = wav_path.with_suffix('.txt')
            
            data.append({
                'wav_path': str(wav_path),
                'phn_path': str(phn_path) if phn_path.exists() else None,
                'wrd_path': str(wrd_path) if wrd_path.exists() else None,
                'txt_path': str(txt_path) if txt_path.exists() else None,
                'usage': meta['usage'],
                'is_test': 1 if meta['usage'] == 'test' else 0,
                'dialect_region': meta['dialect_region'],
                'sex': meta['sex'],
                'speaker_id': speaker_id,
                'sentence_type': sentence_type,
                'sentence_id': sentence_id
            })
            
        except Exception as e:
            print(f"Skipping {wav_path} due to error: {e}")
            continue

    df = pd.DataFrame(data)
    
    # Save the output CSV to the data folder
    output_csv = "data/timit_utterances.csv"
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Successfully mapped {len(df)} files. Saved to {output_csv}")
    
    return df

if __name__ == "__main__":
    # Adjust this path if your root folder is named differently
    TIMIT_PATH = "data/TIMIT_LDC93S1/TIMIT" 
    timit_df = build_timit_dataframe(TIMIT_PATH)
    print(timit_df.head())