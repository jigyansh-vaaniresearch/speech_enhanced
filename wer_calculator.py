"""
Word Error Rate (WER) Calculator Module (Robust Normalization)
"""

import logging
import json
import re
from pathlib import Path
from typing import Dict, Optional, Tuple
from jiwer import wer as calculate_jiwer, cer
import pandas as pd

from config import RESULTS_DIR, LOGS_DIR

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOGS_DIR / "wer_calculator.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class WERCalculator:
    """Calculates Word Error Rate for ASR evaluation"""
    
    def __init__(self, case_sensitive: bool = False):
        self.case_sensitive = case_sensitive
        logger.info(f"WERCalculator initialized (case_sensitive={case_sensitive})")
    
    def normalize_text(self, text: str) -> str:
        """
        Cleans ground truth text to match ASR output format.
        Removes Speaker labels (Agent:, Customer:) and extra whitespace.
        """
        if not text:
            return ""

        # 1. Remove Speaker Labels (e.g., "Agent:", "Customer:", "Speaker 1:")
        # This regex matches any word followed by a colon at the start of a line
        text = re.sub(r'^\s*[\w\s]+:\s*', '', text, flags=re.MULTILINE)
        
        # 2. Convert to lower case if not case sensitive
        if not self.case_sensitive:
            text = text.lower()
            
        # 3. Remove punctuation (optional, but recommended for WER)
        text = re.sub(r'[^\w\s]', '', text)
        
        # 4. Collapse multiple spaces into one
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text

    def calculate_wer(self, reference: str, hypothesis: str) -> float:
        """Calculate Word Error Rate"""
        ref_norm = self.normalize_text(reference)
        hyp_norm = self.normalize_text(hypothesis)
        
        if not ref_norm:
            logger.warning("Reference text is empty after normalization")
            return 1.0 if hyp_norm else 0.0
            
        return calculate_jiwer(ref_norm, hyp_norm)
    
    def calculate_cer(self, reference: str, hypothesis: str) -> float:
        """Calculate Character Error Rate"""
        ref_norm = self.normalize_text(reference)
        hyp_norm = self.normalize_text(hypothesis)
        
        if not ref_norm:
            return 1.0 if hyp_norm else 0.0
            
        return cer(ref_norm, hyp_norm)
    
    def compare_transcriptions(
        self,
        ground_truth_dict: Dict[str, str],
        hypothesis_dict: Dict[str, str]
    ) -> Dict[str, Dict]:
        """Compare multiple transcriptions"""
        
        results = {}
        
        logger.info("Comparing transcriptions...")
        
        # Match keys regardless of suffixes
        for gt_filename, ground_truth in ground_truth_dict.items():
            
            # Find matching hypothesis key
            hyp_key = None
            if gt_filename in hypothesis_dict:
                hyp_key = gt_filename
            else:
                # Try simple matching if exact key missing
                for k in hypothesis_dict.keys():
                    if gt_filename in k:
                        hyp_key = k
                        break
            
            if not hyp_key:
                logger.warning(f"No hypothesis found for {gt_filename}")
                continue
            
            hypothesis = hypothesis_dict[hyp_key]
            
            wer = self.calculate_wer(ground_truth, hypothesis)
            cer_score = self.calculate_cer(ground_truth, hypothesis)
            
            results[gt_filename] = {
                "ground_truth_raw": ground_truth[:100],
                "hypothesis_raw": hypothesis[:100],
                "wer": wer,
                "cer": cer_score,
                "wer_percentage": f"{wer * 100:.2f}%"
            }
        
        return results
    
    def calculate_aggregate_wer(self, results: Dict[str, Dict]) -> Dict:
        """Calculate aggregate statistics from WER results"""
        
        valid_results = [r for r in results.values() if r.get("wer") is not None]
        
        if not valid_results:
            return {
                "total_files": 0,
                "successful_files": 0,
                "average_wer": None, # Handle this safely in main.py
                "average_wer_percentage": "N/A"
            }
        
        wer_scores = [r["wer"] for r in valid_results]
        
        aggregate = {
            "total_files": len(results),
            "successful_files": len(valid_results),
            "failed_files": len(results) - len(valid_results),
            "average_wer": sum(wer_scores) / len(wer_scores),
            "average_wer_percentage": f"{(sum(wer_scores) / len(wer_scores)) * 100:.2f}%",
            "min_wer": min(wer_scores),
            "max_wer": max(wer_scores),
        }
        
        return aggregate
    
    def compare_baseline_vs_enhanced(self, baseline_results: Dict, enhanced_results: Dict) -> Dict:
        """Compare baseline WER vs enhanced WER"""
        comparison = {"files": {}, "aggregate": {}}
        
        for filename in baseline_results.keys():
            baseline = baseline_results.get(filename, {})
            enhanced = enhanced_results.get(filename, {})
            
            b_wer = baseline.get("wer")
            e_wer = enhanced.get("wer")
            
            if b_wer is None or e_wer is None:
                continue
                
            improvement = b_wer - e_wer
            
            comparison["files"][filename] = {
                "baseline_wer": b_wer,
                "enhanced_wer": e_wer,
                "absolute_improvement": improvement,
                "improved": e_wer < b_wer
            }
            
        # Calculate aggregates
        improvements = [c["absolute_improvement"] for c in comparison["files"].values()]
        if improvements:
            comparison["aggregate"] = {
                "average_absolute_improvement": sum(improvements) / len(improvements),
                "files_improved": sum(1 for i in improvements if i > 0),
                "total_files": len(improvements)
            }
            
        return comparison

# (Keep ResultsManager class as is from previous code, or ensure it handles the data correctly)
class ResultsManager:
    """Manages saving and loading WER results"""
    
    def __init__(self, results_dir: Path = RESULTS_DIR):
        self.results_dir = results_dir
        self.results_dir.mkdir(parents=True, exist_ok=True)
    
    def save_wer_results(self, results: Dict, filename: str = "wer_metrics.json") -> bool:
        try:
            output_path = self.results_dir / filename
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2)
            return True
        except Exception as e:
            logger.error(f"Error saving WER results: {str(e)}")
            return False
            
    def save_comparison_csv(self, comparison: Dict, filename: str = "wer_comparison.csv") -> bool:
        try:
            output_path = self.results_dir / filename
            rows = []
            for fname, data in comparison.get("files", {}).items():
                rows.append({
                    "filename": fname,
                    "baseline_wer": data["baseline_wer"],
                    "enhanced_wer": data["enhanced_wer"],
                    "improvement": data["absolute_improvement"]
                })
            df = pd.DataFrame(rows)
            df.to_csv(output_path, index=False)
            return True
        except Exception:
            return False

    def generate_report(self, b_agg, e_agg, comp, filename="wer_report.txt"):
        # Placeholder for simple report generation
        pass    