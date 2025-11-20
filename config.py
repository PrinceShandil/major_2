# config.py
import os
import torch

# Hardware Setup (canonical torch.device)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Model names (Helsinki for back-translation; MBART for main)
BACKTRANS_MODEL = "Helsinki-NLP/opus-mt-en-hi"
MAIN_MODEL = "facebook/mbart-large-50-many-to-many-mmt"

# Training Hyperparameters
BATCH_SIZE = 4          # adjust to your GPU
GRAD_ACCUMULATION = 8   # effective batch size = BATCH_SIZE * GRAD_ACCUMULATION
LEARNING_RATE = 3e-5
EPOCHS = 1              # set to 3 for full training
MAX_LENGTH = 128

# Homograph Dictionary (richer format with optional 'keywords' for scoring)
# Each entry is a list of sense dicts: {"sense": ..., "gloss": ..., "keywords": [...]}
HOMOGRAPH_DICT = {
    "सोना": [
        {"sense": "gold", "gloss": "metal / gold (noun)", "keywords": ["सोना", "सुनहरा", "चांदी"]},
        {"sense": "sleep", "gloss": "sleep (verb/noun)", "keywords": ["सोया", "नींद", "सोना (verb)"]}
    ],
    "कल": [
        {"sense": "yesterday", "gloss": "the day before today", "keywords": ["बीता", "गया", "कल ही"]},
        {"sense": "tomorrow", "gloss": "the day after today", "keywords": ["आएगा", "आना", "सुबह"]}
    ],
    "पर": [
        {"sense": "on", "gloss": "on/top/preposition", "keywords": ["ऊपर", "ऊपर", "पर"]},
        {"sense": "but", "gloss": "conjunction 'but'", "keywords": ["हालाँकि", "परन्तु", "लेकिन"]},
    ],
    "फल": [
        {"sense": "fruit", "gloss": "fruit (noun)", "keywords": ["फल", "खाना", "बाग"]},
        {"sense": "result", "gloss": "result/outcome", "keywords": ["परिणाम", "नतीजा", "श्रेणी"]}
    ],
    "उत्तर": [
        {"sense": "north", "gloss": "direction north", "keywords": ["उत्तरी", "दिशा", "उत्तर दिशा"]},
        {"sense": "answer", "gloss": "answer/response", "keywords": ["उत्तर दिया", "प्रश्न", "जवाब"]}
    ],
    "पत्र": [
        {"sense": "letter", "gloss": "written letter", "keywords": ["पत्र", "लिखा", "डाक"]},
        {"sense": "leaf", "gloss": "leaf of a plant", "keywords": ["पत्ती", "पेड़", "पत्ते"]}
    ],
    "हार": [
        {"sense": "defeat", "gloss": "defeat (loss)", "keywords": ["हार गया", "हारना", "खोना"]},
        {"sense": "necklace", "gloss": "garment/jewelry", "keywords": ["माल", "हार", "गले में"]}
    ],
    "मगर": [
        {"sense": "crocodile", "gloss": "the reptile", "keywords": ["मगरमच्छ", "नदी", "जल"]},
        {"sense": "but", "gloss": "conjunction 'but'", "keywords": ["परन्तु", "लेकिन", "हालाँकि"]}
    ]
}
