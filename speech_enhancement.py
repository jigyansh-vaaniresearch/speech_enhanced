"""
Speech Enhancement Module – AI-Coustics Enhancement API v2 (Debug/Direct Download Mode)
"""

import time
import json
import requests
import logging
import ssl
from requests.adapters import HTTPAdapter
from urllib3.poolmanager import PoolManager
from pathlib import Path
from typing import Optional, Tuple, Dict

from config import (
    AICOUSTICS_API_KEY,
    ENHANCEMENT_MODEL,
    ENHANCEMENT_LEVEL,
    MAX_RETRIES,
    RETRY_DELAY,
    TIMEOUT_SECONDS,
    ENHANCED_AUDIO_DIR,
    LOGS_DIR
)

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOGS_DIR / "speech_enhancement.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# === CUSTOM SSL ADAPTER ===
class SSLAdapter(HTTPAdapter):
    def init_poolmanager(self, connections, maxsize, block=False):
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        ctx.options &= ~ssl.OP_NO_TLSv1_3
        self.poolmanager = PoolManager(
            num_pools=connections,
            maxsize=maxsize,
            block=block,
            ssl_context=ctx
        )

class SpeechEnhancer:
    """
    AI-Coustics v2 Implementation with Direct Download Polling
    """

    BASE_URL = "https://api.ai-coustics.io/v2/medias"

    def __init__(self, api_key: str = AICOUSTICS_API_KEY):
        self.api_key = api_key
        self.headers = {
            "X-API-Key": self.api_key,
            "User-Agent": "SpeechEnhancer/2.1"
        }
        self.session = requests.Session()
        adapter = SSLAdapter()
        self.session.mount("https://", adapter)

        logger.info(f"SpeechEnhancer initialized (v2 Direct Poll)")
        logger.info(f"Endpoint: {self.BASE_URL}")

    # ----------------------------------------------------------------------
    def enhance_audio(
        self,
        input_audio_path: Path,
        output_audio_path: Optional[Path] = None,
        model: str = ENHANCEMENT_MODEL,
        enhancement_level: float = ENHANCEMENT_LEVEL
    ) -> Tuple[bool, str, Optional[Path]]:

        if not input_audio_path.exists():
            return False, f"Input file not found: {input_audio_path}", None

        if output_audio_path is None:
            output_audio_path = ENHANCED_AUDIO_DIR / f"{input_audio_path.stem}_enhanced.wav"

        model_map = {"lark": "LARK_V2", "finch": "FINCH_V2"}
        api_model = model_map.get(model.lower(), "LARK_V2")
        api_level = int(enhancement_level * 100) if enhancement_level <= 1.0 else int(enhancement_level)

        for attempt in range(MAX_RETRIES):
            try:
                # 1. Submit Job
                job_id = self._submit(input_audio_path, api_model, api_level)
                if not job_id:
                    raise RuntimeError("Failed to submit job")

                logger.info(f"Job ID obtained: {job_id}. Starting polling...")

                ok = self._poll_and_download(job_id, output_audio_path)
                
                if ok:
                    return True, "Enhancement successful", output_audio_path
                else:
                    raise RuntimeError("Polling/Download failed")

            except Exception as e:
                logger.error(f"Error: {e}")
                if attempt < MAX_RETRIES - 1:
                    logger.warning(f"Retrying in {RETRY_DELAY}s...")
                    time.sleep(RETRY_DELAY)
                else:
                    return False, str(e), None

        return False, "Max retries exceeded", None

    # ----------------------------------------------------------------------
    def _submit(self, input_audio_path: Path, model: str, intensity: int) -> Optional[str]:
        try:
            with open(input_audio_path, "rb") as f:
                files = {"file": (input_audio_path.name, f, "audio/wav")}
                params = {
                    "enhancement_model": model,
                    "enhancement_level": intensity,
                    "transcode": "WAV"
                }
                data = {"media_enhancement": json.dumps(params)}

                resp = self.session.post(
                    self.BASE_URL,
                    headers=self.headers,
                    files=files,
                    data=data,
                    timeout=TIMEOUT_SECONDS
                )
                
                # --- DEBUG LOGGING ---
                # This will print the exact response from the server to the logs
                try:
                    logger.info(f"Server Response: {resp.json()}")
                except:
                    logger.info(f"Server Response (Text): {resp.text}")
                # ---------------------

                resp.raise_for_status()
                body = resp.json()
                
                # Try to find the best ID
                return body.get("uid") or body.get("id")

        except Exception as e:
            logger.error(f"Submit failed: {e}")
            return None

    # ----------------------------------------------------------------------
    def _poll_and_download(self, job_id: str, output_path: Path, timeout_sec: int = 300) -> bool:
        """
        Polls the /file endpoint directly. 
        If it returns 200, it downloads.
        If it returns 404/403/422, it waits.
        """
        download_url = f"{self.BASE_URL}/{job_id}/file"
        start_time = time.time()
        
        logger.info(f"Polling download URL: {download_url}")

        while time.time() - start_time < timeout_sec:
            try:
                # We use stream=True to get headers first without downloading body
                r = self.session.get(download_url, headers=self.headers, stream=True, timeout=TIMEOUT_SECONDS)
                
                if r.status_code == 200:
                    logger.info("File is ready! Downloading...")
                    with open(output_path, "wb") as f:
                        for chunk in r.iter_content(8192):
                            f.write(chunk)
                    logger.info(f"Saved to: {output_path}")
                    return True
                
                # If 404 Not Found or 422 Unprocessable Entity, it likely means processing isn't done
                # If 405, then even the file endpoint is wrong, which we will see in logs
                elif r.status_code in [404, 422, 403]:
                    # Still processing
                    pass
                else:
                    logger.warning(f"Polling status: {r.status_code} - Waiting...")

                r.close()
                time.sleep(3)

            except Exception as e:
                logger.error(f"Polling error: {e}")
                time.sleep(3)

        logger.error("Polling timed out")
        return False

    # ----------------------------------------------------------------------
    def batch_enhance(self, files: list) -> Dict[str, Tuple[bool, str, Optional[Path]]]:
        results = {}
        for idx, path in enumerate(files, 1):
            logger.info(f"Processing {idx}/{len(files)}: {path.name}")
            results[str(path)] = self.enhance_audio(path)
            time.sleep(1)
        return results