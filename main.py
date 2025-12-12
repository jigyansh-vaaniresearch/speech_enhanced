"""
Main Pipeline Orchestration - Speech Enhancement ASR Evaluation
"""

import sys
import logging
from pathlib import Path
from typing import Dict, List
import asyncio

from config import (
    print_config_summary,
    AUDIO_SAMPLES_DIR,
    ENHANCED_AUDIO_DIR,
    GROUND_TRUTH_DIR,
    RESULTS_DIR,
    LOGS_DIR,
    SUPPORTED_AUDIO_FORMATS,
    LOG_LEVEL,
    LOG_FORMAT
)

from speech_enhancement import SpeechEnhancer
from asr_pipeline import ASRPipeline, TranscriptionManager, run_async_transcription
from wer_calculator import WERCalculator, ResultsManager

# Setup logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format=LOG_FORMAT,
    handlers=[
        logging.FileHandler(LOGS_DIR / "pipeline.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class SpeechEnhancementPipeline:
    """Main orchestration class"""
    
    def __init__(self):
        logger.info("Initializing Speech Enhancement ASR Pipeline...")
        
        self.speech_enhancer = SpeechEnhancer()
        self.transcription_manager = TranscriptionManager()
        self.wer_calculator = WERCalculator()
        self.results_manager = ResultsManager()
        
        logger.info("Pipeline components initialized")
    
    def get_audio_files(self) -> List[Path]:
        """Get all audio files from samples directory"""
        
        if not AUDIO_SAMPLES_DIR.exists():
            logger.error(f"Audio samples directory not found: {AUDIO_SAMPLES_DIR}")
            return []
        
        audio_files = []
        for ext in SUPPORTED_AUDIO_FORMATS:
            audio_files.extend(AUDIO_SAMPLES_DIR.glob(f"*{ext}"))
        
        logger.info(f"Found {len(audio_files)} audio files")
        for audio_file in audio_files:
            logger.info(f"  - {audio_file.name}")
        
        return sorted(audio_files)
    
    def get_ground_truth(self) -> Dict[str, str]:
        """Load ground truth transcriptions"""
        
        if not GROUND_TRUTH_DIR.exists():
            logger.error(f"Ground truth directory not found: {GROUND_TRUTH_DIR}")
            return {}
        
        ground_truth = {}
        
        # Search for all .txt files
        for gt_file in GROUND_TRUTH_DIR.glob("*.txt"):
            # Clean filename: remove _ground_truth suffix if it exists, remove extension
            base_name = gt_file.stem.replace("_ground_truth", "")
            
            try:
                with open(gt_file, 'r', encoding='utf-8') as f:
                    text = f.read().strip()
                    ground_truth[base_name] = text
                    logger.debug(f"Loaded ground truth for {base_name}")
            except Exception as e:
                logger.error(f"Error reading ground truth file {gt_file}: {str(e)}")
        
        logger.info(f"Loaded {len(ground_truth)} ground truth transcriptions")
        return ground_truth
    
    async def run_baseline_transcription(
        self,
        audio_files: List[Path]
    ) -> Dict[str, Dict]:
        """Run ASR on original audio"""
        
        logger.info("\n" + "=" * 70)
        logger.info("STEP 1: BASELINE TRANSCRIPTION (Original Audio)")
        logger.info("=" * 70)
        
        pipeline = ASRPipeline()
        results = await pipeline.batch_transcribe(audio_files)
        
        baseline_transcripts = {}
        for file_path, (success, message, transcription) in results.items():
            filename = Path(file_path).stem
            if success and transcription:
                baseline_transcripts[filename] = transcription["transcript"]
            else:
                logger.error(f"Failed to transcribe {filename}: {message}")
                baseline_transcripts[filename] = ""
        
        self.transcription_manager.save_transcriptions(
            results,
            "baseline_transcriptions.json"
        )
        
        logger.info(f"Baseline transcription complete: {len(baseline_transcripts)} files")
        return baseline_transcripts
    
    def run_speech_enhancement(
        self,
        audio_files: List[Path]
    ) -> Dict[str, Path]:
        """Apply speech enhancement"""
        
        logger.info("\n" + "=" * 70)
        logger.info("STEP 2: SPEECH ENHANCEMENT")
        logger.info("=" * 70)
        
        enhanced_files = {}
        
        for idx, audio_file in enumerate(audio_files, 1):
            logger.info(f"\nEnhancing {idx}/{len(audio_files)}: {audio_file.name}")
            
            success, message, output_path = self.speech_enhancer.enhance_audio(audio_file)
            
            if success and output_path:
                enhanced_files[audio_file.stem] = output_path
                logger.info(f"✓ Enhancement successful: {output_path.name}")
            else:
                logger.error(f"✗ Enhancement failed: {message}")
                enhanced_files[audio_file.stem] = None
        
        logger.info(f"\nSpeech enhancement complete: {len([v for v in enhanced_files.values() if v])} files enhanced")
        return enhanced_files
    
    async def run_enhanced_transcription(
        self,
        enhanced_files: Dict[str, Path]
    ) -> Dict[str, Dict]:
        """Run ASR on enhanced audio"""
        
        logger.info("\n" + "=" * 70)
        logger.info("STEP 3: TRANSCRIPTION OF ENHANCED AUDIO")
        logger.info("=" * 70)
        
        valid_files = [p for p in enhanced_files.values() if p is not None]
        
        if not valid_files:
            logger.error("No enhanced files available for transcription")
            return {}
        
        pipeline = ASRPipeline()
        results = await pipeline.batch_transcribe(valid_files)
        
        enhanced_transcripts = {}
        for file_path, (success, message, transcription) in results.items():
            # === FIX: Strip generic suffixes so it matches ground truth ===
            filename = Path(file_path).stem
            # This ensures "audio_enhanced.wav" becomes just "audio"
            filename = filename.replace("_enhanced", "").replace("_lark", "").replace("_finch", "")
            
            if success and transcription:
                enhanced_transcripts[filename] = transcription["transcript"]
        
        self.transcription_manager.save_transcriptions(
            results,
            "enhanced_transcriptions.json"
        )
        
        logger.info(f"Enhanced transcription complete: {len(enhanced_transcripts)} files")
        return enhanced_transcripts
    
    def calculate_wer_metrics(
        self,
        ground_truth: Dict[str, str],
        baseline_transcripts: Dict[str, str],
        enhanced_transcripts: Dict[str, str]
    ) -> Dict:
        """Calculate WER for both transcriptions"""
        
        logger.info("\n" + "=" * 70)
        logger.info("STEP 4: WER CALCULATION")
        logger.info("=" * 70)
        
        logger.info("\nCalculating baseline WER...")
        baseline_wer = self.wer_calculator.compare_transcriptions(
            ground_truth,
            baseline_transcripts
        )
        baseline_aggregate = self.wer_calculator.calculate_aggregate_wer(baseline_wer)
        
        logger.info(f"Baseline Average WER: {baseline_aggregate['average_wer']:.4f} ({baseline_aggregate['average_wer_percentage']})")
        
        logger.info("\nCalculating enhanced WER...")
        enhanced_wer = self.wer_calculator.compare_transcriptions(
            ground_truth,
            enhanced_transcripts
        )
        enhanced_aggregate = self.wer_calculator.calculate_aggregate_wer(enhanced_wer)
        
        logger.info(f"Enhanced Average WER: {enhanced_aggregate['average_wer']:.4f} ({enhanced_aggregate['average_wer_percentage']})")
        
        logger.info("\nComparing baseline vs enhanced...")
        comparison = self.wer_calculator.compare_baseline_vs_enhanced(
            baseline_wer,
            enhanced_wer
        )
        
        return {
            "baseline_wer": baseline_wer,
            "baseline_aggregate": baseline_aggregate,
            "enhanced_wer": enhanced_wer,
            "enhanced_aggregate": enhanced_aggregate,
            "comparison": comparison
        }
    
    def generate_results(self, metrics: Dict) -> bool:
        """Generate and save all results"""
        
        logger.info("\n" + "=" * 70)
        logger.info("STEP 5: GENERATING RESULTS")
        logger.info("=" * 70)
        
        try:
            self.results_manager.save_wer_results(
                metrics,
                "wer_metrics.json"
            )
            
            self.results_manager.save_comparison_csv(
                metrics["comparison"],
                "wer_comparison.csv"
            )
            
            self.results_manager.generate_report(
                metrics["baseline_aggregate"],
                metrics["enhanced_aggregate"],
                metrics["comparison"],
                "wer_report.txt"
            )
            
            self._print_summary(metrics)
            
            logger.info("Results generated successfully")
            return True
        
        except Exception as e:
            logger.error(f"Error generating results: {str(e)}")
            return False
    
    def _print_summary(self, metrics: Dict) -> None:
        """Print summary to console"""
        
        baseline_agg = metrics["baseline_aggregate"]
        enhanced_agg = metrics["enhanced_aggregate"]
        comparison_agg = metrics["comparison"].get("aggregate", {})
        
        summary = f"""
 SPEECH ENHANCEMENT ASR EVALUATION - FINAL RESULTS 

BASELINE RESULTS (Without Enhancement)
  Files Processed:     {baseline_agg['successful_files']}/{baseline_agg['total_files']}
  Average WER:         {baseline_agg['average_wer']:.4f} ({baseline_agg['average_wer_percentage']})
  Min WER:             {baseline_agg['min_wer']:.4f}
  Max WER:             {baseline_agg['max_wer']:.4f}

ENHANCED RESULTS (With Speech Enhancement)
  Files Processed:     {enhanced_agg['successful_files']}/{enhanced_agg['total_files']}
  Average WER:         {enhanced_agg['average_wer']:.4f} ({enhanced_agg['average_wer_percentage']})
  Min WER:             {enhanced_agg['min_wer']:.4f}
  Max WER:             {enhanced_agg['max_wer']:.4f}

IMPROVEMENT SUMMARY

"""
        
        if comparison_agg:
            summary += f"""  Average Improvement: {comparison_agg['average_absolute_improvement']:.4f} ({comparison_agg['average_absolute_improvement_percentage']})
  Max Improvement:     {comparison_agg['max_improvement']:.4f}
  Files Improved:      {comparison_agg['files_improved']}/{comparison_agg['total_files']}
  Files Degraded:      {comparison_agg['files_degraded']}/{comparison_agg['total_files']}
"""
        
        summary += f"""
RESULTS LOCATION
  Directory:           {RESULTS_DIR}
  Metrics JSON:        wer_metrics.json
  Comparison CSV:      wer_comparison.csv
  Report:              wer_report.txt


        """
        
        logger.info(summary)
        print(summary)
    
    async def run_complete_pipeline(self) -> bool:
        """Run complete end-to-end pipeline"""
        
        logger.info(print_config_summary())
        
        audio_files = self.get_audio_files()
        if not audio_files:
            logger.error("No audio files found in samples directory")
            return False
        
        ground_truth = self.get_ground_truth()
        if not ground_truth:
            logger.warning("No ground truth transcriptions found")
        
        baseline_transcripts = await self.run_baseline_transcription(audio_files)
        
        enhanced_files = self.run_speech_enhancement(audio_files)
        
        enhanced_transcripts = await self.run_enhanced_transcription(enhanced_files)
        
        if ground_truth:
            metrics = self.calculate_wer_metrics(
                ground_truth,
                baseline_transcripts,
                enhanced_transcripts
            )
            
            self.generate_results(metrics)
        else:
            logger.warning("Skipping WER calculation - no ground truth available")
        
        logger.info("\n✓ Pipeline execution complete")
        return True


async def main():
    """Main entry point"""
    
    try:
        pipeline = SpeechEnhancementPipeline()
        success = await pipeline.run_complete_pipeline()
        
        if success:
            logger.info("Pipeline completed successfully")
            sys.exit(0)
        else:
            logger.error("Pipeline failed")
            sys.exit(1)
    
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
