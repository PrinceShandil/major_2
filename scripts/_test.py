# scripts/3_test.py
import sys
import os
import argparse
import json
import torch
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast
from src.detector import HomographDetector
from config import MODEL_DIR, DEVICE
from src.utils import setup_logger

logger = setup_logger("test", level="INFO")

def load_model_and_tokenizer(model_dir):
    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    model = MBartForConditionalGeneration.from_pretrained(model_dir).to(DEVICE)
    tokenizer = MBart50TokenizerFast.from_pretrained(model_dir)
    tokenizer.src_lang = "hi_IN"
    return model, tokenizer

def translate_text(model, tokenizer, text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    gen = model.generate(**inputs, forced_bos_token_id=tokenizer.lang_code_to_id["en_XX"])
    out = tokenizer.batch_decode(gen, skip_special_tokens=True)[0]
    return out

def run(test_sentences, model_dir=None, save_json=None):
    model_dir = model_dir or os.path.join(MODEL_DIR, "final_homograph_model")
    if not os.path.exists(model_dir):
        logger.error("Model not found at %s. Please run training first.", model_dir)
        return

    model, tokenizer = load_model_and_tokenizer(model_dir)
    detector = HomographDetector()

    results = []
    print("\n" + "="*120)
    print(f"{'Input Hindi':<50} | {'Detected Homographs (best sense)'}")
    print("="*120)

    for text in test_sentences:
        matches = detector.scan(text)
        if not matches:
            detected_str = "None"
        else:
            parts = []
            for m in matches:
                best = m.get("best_sense")
                if best:
                    parts.append(f"{m['key']} -> {best.get('sense')} ({best.get('score',0)})")
                else:
                    parts.append(f"{m['key']} -> NoScore")
            detected_str = "; ".join(parts)

        # translate
        try:
            translation = translate_text(model, tokenizer, text)
        except Exception as e:
            translation = f"[translation error: {e}]"

        print(f"{text:<50} | {detected_str} | {translation}")
        results.append({"hindi": text, "homograph_detection": detected_str, "translation": translation})

    if save_json:
        with open(save_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info("Saved results to %s", save_json)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, help="Single Hindi sentence to test.")
    parser.add_argument("--input-file", type=str, help="CSV/TSV file with a 'hindi' column for batch testing.")
    parser.add_argument("--model-dir", type=str, default=None, help="Path to trained model. Defaults to models/final_homograph_model")
    parser.add_argument("--save-json", type=str, help="Optional path to save results as JSON.")
    args = parser.parse_args()

    if args.text:
        sentences = [args.text]
    elif args.input_file:
        import pandas as pd
        df = pd.read_csv(args.input_file)
        if "hindi" not in df.columns:
            raise ValueError("Input file must have a 'hindi' column.")
        sentences = df["hindi"].astype(str).tolist()
    else:
        # default: the five sentences you specified
        sentences = [
            "कल मैं स्कूल गया।",
            "कल का मौसम अच्छा था।",
            "अधिकांश लोग बैंक में पैसा रखते हैं।",
            "मैंने एक नया खेल खेला।",
            "राम ने सेब खाया।"
        ]

    run(sentences, model_dir=args.model_dir, save_json=args.save_json)
