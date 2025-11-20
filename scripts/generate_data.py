# scripts/1_generate_data.py
"""
Generate synthetic data for training.

Outputs:
  - data/synthetic_train.csv  (columns: hindi, english, homograph_tag)

Behavior:
  - Loads a small slice of IITB parallel corpus (if available)
  - Optionally back-translates English -> Hindi using Helsinki model to augment
"""
import os
import pandas as pd
from datasets import load_dataset
from transformers import MarianMTModel, MarianTokenizer
from config import DATA_DIR, BACKTRANS_MODEL
from src.detector import HomographDetector

SYN_PATH = os.path.join(DATA_DIR, "synthetic_train.csv")

def build_base_parallel(n_samples=2000):
    # Load small slice of IITB if available
    try:
        ds = load_dataset("cfilt/iitb-english-hindi", split=f"train[:{n_samples}]")
        df = pd.DataFrame([{"hindi": x["translation"]["hi"], "english": x["translation"]["en"]} for x in ds])
        return df
    except Exception as e:
        print("Could not load IITB dataset (internet required).", e)
        return pd.DataFrame(columns=["hindi", "english"])

def backtranslate_augment(df, limit=2000):
    """
    Use an English->Hindi model to back-translate English text to Hindi and
    create a synthetic Hindi -> English pair (keeping original English).
    """
    try:
        print("Loading back-translation model:", BACKTRANS_MODEL)
        tokenizer = MarianTokenizer.from_pretrained(BACKTRANS_MODEL)
        model = MarianMTModel.from_pretrained(BACKTRANS_MODEL)
    except Exception as e:
        print("Back-translation model load failed:", e)
        return df

    rows = []
    count = 0
    for _, row in df.iterrows():
        eng = row["english"]
        if not isinstance(eng, str) or not eng.strip():
            continue
        inputs = tokenizer.prepare_seq2seq_batch([eng], return_tensors="pt")
        translated = model.generate(**inputs)
        hindi_bt = tokenizer.batch_decode(translated, skip_special_tokens=True)[0]
        rows.append({"hindi": hindi_bt, "english": eng})
        count += 1
        if count >= limit:
            break
    if rows:
        aug = pd.DataFrame(rows)
        df_out = pd.concat([df, aug], ignore_index=True)
        df_out = df_out.drop_duplicates().reset_index(drop=True)
        return df_out
    return df

def tag_homographs(df):
    det = HomographDetector()
    tags = []
    for _, row in df.iterrows():
        hindi = row.get("hindi", "")
        found = det.scan(str(hindi))
        tags.append(bool(found))
    df["homograph_tag"] = tags
    return df

def main():
    print("Building base parallel data (small slice)...")
    base = build_base_parallel(n_samples=1000)
    if base.empty:
        print("No base parallel data; creating small manual examples.")
        base = pd.DataFrame([
            {"hindi": "कल मैं स्कूल गया।", "english": "I went to school yesterday."},
            {"hindi": "कल का मौसम अच्छा था।", "english": "The weather was good yesterday."},
            {"hindi": "अधिकांश लोग बैंक में पैसा रखते हैं।", "english": "Most people keep money in the bank."},
            {"hindi": "मैंने एक नया खेल खेला।", "english": "I played a new game."},
            {"hindi": "राम ने सेब खाया।", "english": "Ram ate an apple."}
        ])

    print("Attempting back-translation augmentation (this requires internet)...")
    augmented = backtranslate_augment(base, limit=500)

    print("Tagging homographs...")
    final = tag_homographs(augmented)

    print(f"Saving synthetic dataset to {SYN_PATH} ...")
    final.to_csv(SYN_PATH, index=False)
    print("Done. Rows:", len(final))

if __name__ == "__main__":
    main()
