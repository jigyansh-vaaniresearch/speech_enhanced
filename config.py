"""
Configuration module for Speech Enhancement ASR Pipeline
Handles all configuration, paths, and environment variables
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ==================== PATHS ====================
BASE_DIR = Path(__file__).parent
#AUDIO_SAMPLES_DIR = BASE_DIR / "audio_samples"
AUDIO_SAMPLES_DIR = BASE_DIR / "stable_money_audio"

# ENHANCED_AUDIO_DIR = BASE_DIR / "enhanced_audio"
ENHANCED_AUDIO_DIR = BASE_DIR / "stable_money_enhancedaudio"
#RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR = BASE_DIR / "resultsstablemoney"

GROUND_TRUTH_DIR = BASE_DIR / "stable_money_groundtruth"
LOGS_DIR = RESULTS_DIR / "logs"

# Create directories if they don't exist
for directory in [AUDIO_SAMPLES_DIR, ENHANCED_AUDIO_DIR, RESULTS_DIR, GROUND_TRUTH_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ==================== API KEYS ====================
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")
AICOUSTICS_API_KEY = os.getenv("AICOUSTICS_API_KEY")

if not DEEPGRAM_API_KEY:
    raise ValueError("DEEPGRAM_API_KEY not found in .env file")
if not AICOUSTICS_API_KEY:
    raise ValueError("AICOUSTICS_API_KEY not found in .env file")

# ==================== API ENDPOINTS ====================
DEEPGRAM_API_ENDPOINT = "https://api.deepgram.com/v1/listen"
AICOUSTICS_API_ENDPOINT = "https://api.ai-coustics.io/v2/enhance"

# ==================== AUDIO CONFIGURATION ====================
SUPPORTED_AUDIO_FORMATS = [".wav", ".mp3", ".flac", ".ogg"]
SAMPLE_RATE = 16000
MONO = True
AUDIO_CHUNK_DURATION = 120

# ==================== SPEECH ENHANCEMENT SETTINGS ====================
ENHANCEMENT_MODEL = os.getenv("ENHANCEMENT_MODEL", "lark")
ENHANCEMENT_LEVEL = float(os.getenv("ENHANCEMENT_LEVEL", 0.75))

ENHANCEMENT_PARAMS = {
    "model": ENHANCEMENT_MODEL,
    "enhancement_level": ENHANCEMENT_LEVEL,
    "format": "wav"
}

# ==================== ASR CONFIGURATION ====================
DEEPGRAM_MODEL = os.getenv("DEEPGRAM_MODEL", "nova-2")

ASR_PARAMS = {
    "model": DEEPGRAM_MODEL,
    "language": "en",
    "punctuate": True,
    "profanity_filter": False,
    "redact": False,
}

# ==================== WER CALCULATION ====================
CASE_SENSITIVE_WER = False

# ==================== PIPELINE SETTINGS ====================
BATCH_SIZE = 5
TIMEOUT_SECONDS = 300
MAX_RETRIES = 3
RETRY_DELAY = 2

# ==================== LOGGING ====================
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_FILE = LOGS_DIR / "pipeline.log"

# ==================== VALIDATION ====================
def validate_config():
    """Validate configuration parameters"""
    errors = []
    
    if not DEEPGRAM_API_KEY:
        errors.append("DEEPGRAM_API_KEY is empty")
    if not AICOUSTICS_API_KEY:
        errors.append("AICOUSTICS_API_KEY is empty")
    
    if not (0.0 <= ENHANCEMENT_LEVEL <= 1.0):
        errors.append(f"ENHANCEMENT_LEVEL must be between 0.0 and 1.0, got {ENHANCEMENT_LEVEL}")
    
    valid_models = ["lark", "finch", "finch2"]
    if ENHANCEMENT_MODEL not in valid_models:
        errors.append(f"ENHANCEMENT_MODEL must be one of {valid_models}, got {ENHANCEMENT_MODEL}")
    
    if BATCH_SIZE < 1:
        errors.append(f"BATCH_SIZE must be at least 1, got {BATCH_SIZE}")
    
    if errors:
        raise ValueError("Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors))
    
    return True

validate_config()

def print_config_summary():
    """Print configuration summary for verification"""
    summary = f"""
 CONFIGURATION
    
    PATHS:
      Base Directory: {BASE_DIR}
      Audio Samples: {AUDIO_SAMPLES_DIR}
      Enhanced Audio: {ENHANCED_AUDIO_DIR}
      Results: {RESULTS_DIR}
      Ground Truth: {GROUND_TRUTH_DIR}
    
    SPEECH ENHANCEMENT:
      Model: {ENHANCEMENT_MODEL}
      Enhancement Level: {ENHANCEMENT_LEVEL}
    
    ASR:
      Model: {DEEPGRAM_MODEL}
      Sample Rate: {SAMPLE_RATE} Hz
    
    PROCESSING:
      Batch Size: {BATCH_SIZE}
      Timeout: {TIMEOUT_SECONDS}s
      Max Retries: {MAX_RETRIES}
        """
    return summary
