import logging
import json
from pathlib import Path
from typing import Optional, Dict, List, Tuple
# Deepgram SDK v3 imports
from deepgram import DeepgramClient, PrerecordedOptions, FileSource
import asyncio
import sys

# Hack for some environments to prevent PyAudio errors if not needed
sys.modules['pyaudio'] = None

from config import (
    DEEPGRAM_API_KEY,
    DEEPGRAM_MODEL,
    TIMEOUT_SECONDS,
    MAX_RETRIES,
    RETRY_DELAY,
    RESULTS_DIR,
    LOGS_DIR
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOGS_DIR / "asr_pipeline.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ASRPipeline:
    """Handles speech-to-text transcription using Deepgram SDK v3"""
    
    def __init__(self, api_key: str = DEEPGRAM_API_KEY):
        self.api_key = api_key
        # Initialize the v3 Client
        self.deepgram = DeepgramClient(api_key)
        self.model = DEEPGRAM_MODEL
        logger.info(f"ASRPipeline initialized with model: {self.model}")
    
    async def transcribe_file(
        self,
        audio_file_path: Path,
        language: str = "en"
    ) -> Tuple[bool, str, Optional[Dict]]:
        """Transcribe a single audio file"""
        
        if not audio_file_path.exists():
            error_msg = f"Audio file not found: {audio_file_path}"
            logger.error(error_msg)
            return False, error_msg, None
        
        logger.info(f"Transcribing: {audio_file_path.name}")
        
        # v3 Options
        options = PrerecordedOptions(
            model=self.model,
            language=language,
            smart_format=True,
            profanity_filter=False,
        )
        
        for attempt in range(MAX_RETRIES):
            try:
                with open(audio_file_path, 'rb') as audio:
                    buffer_data = audio.read()

                # v3 requires a payload dictionary with 'buffer'
                payload: FileSource = {
                    "buffer": buffer_data,
                }

                # === THE FIX IS HERE ===
                # Changed from .rest to .prerecorded
                response = self.deepgram.listen.prerecorded.v("1").transcribe_file(
                    payload, 
                    options, 
                    timeout=TIMEOUT_SECONDS
                )
                
                # Convert response to dict for easier parsing
                response_json = json.loads(response.to_json())

                if "results" in response_json and "channels" in response_json["results"]:
                    transcript = response_json["results"]["channels"][0]["alternatives"][0]["transcript"]
                    confidence = response_json["results"]["channels"][0]["alternatives"][0].get("confidence", -1)
                    
                    logger.info(f"Transcription successful: {len(transcript)} characters")
                    
                    return True, "Transcription successful", {
                        "file": audio_file_path.name,
                        "transcript": transcript,
                        "confidence": confidence,
                    }
                else:
                    error_msg = "Invalid response format from Deepgram"
                    logger.error(error_msg)
                    return False, error_msg, None
            
            except Exception as e:
                error_msg = f"Transcription error: {str(e)}"
                logger.error(error_msg)
                
                if attempt < MAX_RETRIES - 1:
                    logger.info(f"Retrying... (attempt {attempt + 2}/{MAX_RETRIES})")
                    await asyncio.sleep(RETRY_DELAY)
                else:
                    return False, error_msg, None
        
        return False, "Max retries exceeded", None
    
    async def batch_transcribe(
        self,
        audio_files: List[Path],
        language: str = "en"
    ) -> Dict[str, Tuple[bool, str, Optional[Dict]]]:
        """Transcribe multiple audio files"""
        
        logger.info(f"Starting batch transcription of {len(audio_files)} files")
        
        results = {}
        for idx, audio_file in enumerate(audio_files, 1):
            logger.info(f"Processing {idx}/{len(audio_files)}: {audio_file.name}")
            success, message, transcription = await self.transcribe_file(audio_file, language)
            results[str(audio_file)] = (success, message, transcription)
            
            # Small delay to respect rate limits
            if idx < len(audio_files):
                await asyncio.sleep(0.5)
        
        logger.info(f"Batch transcription complete")
        return results


class TranscriptionManager:
    """Manages transcription results storage"""
    
    def __init__(self, results_dir: Path = RESULTS_DIR):
        self.results_dir = results_dir
        self.results_dir.mkdir(parents=True, exist_ok=True)
    
    def save_transcriptions(
        self,
        transcriptions: Dict,
        filename: str = "transcriptions.json"
    ) -> bool:
        """Save transcriptions to JSON file"""
        
        try:
            output_path = self.results_dir / filename
            
            data_to_save = {}
            for file_path, (success, message, transcription) in transcriptions.items():
                if success and transcription:
                    data_to_save[Path(file_path).name] = {
                        "transcript": transcription.get("transcript", ""),
                        "confidence": transcription.get("confidence", -1),
                        "file_path": str(file_path)
                    }
                else:
                    data_to_save[Path(file_path).name] = {
                        "transcript": "",
                        "confidence": -1,
                        "error": message,
                        "file_path": str(file_path)
                    }
            
            with open(output_path, 'w') as f:
                json.dump(data_to_save, f, indent=2)
            
            logger.info(f"Transcriptions saved to {output_path}")
            return True
        
        except Exception as e:
            logger.error(f"Error saving transcriptions: {str(e)}")
            return False
    
    def extract_transcripts(self, transcriptions_dict: Dict) -> Dict[str, str]:
        """Extract just the transcript text"""
        
        return {
            filename: data.get("transcript", "")
            for filename, data in transcriptions_dict.items()
        }


def run_async_transcription(audio_files: List[Path]) -> Dict[str, Tuple[bool, str, Optional[Dict]]]:
    """Wrapper to run async transcription in sync context"""
    
    pipeline = ASRPipeline()
    loop = asyncio.get_event_loop()
    results = loop.run_until_complete(pipeline.batch_transcribe(audio_files))
    return results