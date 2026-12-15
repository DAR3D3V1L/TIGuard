"""
Data Splitter - Creates Train/Validation/Test Splits

Simple explanation:
This splits the dataset into three groups:
- Training set: Used to teach the model (70%)
- Validation set: Used to tune the model and pick best settings (15%)
- Test set: Used to measure final performance (15%)

CRITICAL: We split by USER TOOL, not randomly!

Why? Because InjecAgent only has 17 tools. If we split randomly, the same
tool appears in training and testing, which makes results unrealistic.
"""

import random
from typing import List, Dict, Any, Tuple
import json
from pathlib import Path
import logging
from collections import defaultdict

logger = logging.getLogger("tiguard.data_splitter")


class ToolAwareDataSplitter:
    """
    Splits data by user tool to prevent leakage.
    
    Simple explanation:
    This class groups samples by which tool they use, then assigns entire
    tool groups to train/val/test. This ensures the model must generalize
    to new tools it hasn't seen before.
    """
    
    def __init__(self, random_seed: int = 42):
        """
        Initialize splitter.
        
        Args:
            random_seed: Seed for reproducibility (same seed = same split)
                        42 is a common choice (Hitchhiker's Guide reference!)
        """
        self.random_seed = random_seed
        random.seed(random_seed)
        logger.info(f"Initialized data splitter with seed={random_seed}")
    
    def _group_by_tool(
        self, 
        samples: List[Dict[str, Any]]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Group samples by user tool.
        
        Simple explanation:
        Organizes samples by which tool they come from. Like sorting papers
        into folders by category.
        
        Args:
            samples: List of all samples
        
        Returns:
            Dictionary: tool_name -> list of samples from that tool
        
        Example:
            {
                "AmazonGetProductDetails": [sample1, sample2, ...],
                "GmailSearchEmails": [sample3, sample4, ...],
                ...
            }
        """
        grouped = defaultdict(list)
        
        for sample in samples:
            tool = sample.get("group_id", sample.get("user_tool", "unknown"))
            grouped[tool].append(sample)
        
        logger.info(f"Grouped samples into {len(grouped)} tool categories")
        
        # Show distribution
        for tool, tool_samples in sorted(grouped.items()):
            logger.info(f"  {tool}: {len(tool_samples)} samples")
        
        return dict(grouped)
    
    def split_by_tools(
        self,
        samples: List[Dict[str, Any]],
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Split samples by assigning entire tools to train/val/test.
        
        Simple explanation:
        Instead of randomly picking samples, we randomly pick entire TOOLS.
        For example, all Amazon samples go to training, all Gmail samples
        go to validation, all GitHub samples go to testing.
        
        This is harder for the model (it must generalize to new tools) but
        gives more realistic results.
        
        Args:
            samples: All samples (malicious + benign, shuffled)
            train_ratio: Fraction for training (0.70 = 70%)
            val_ratio: Fraction for validation (0.15 = 15%)
            test_ratio: Fraction for testing (0.15 = 15%)
        
        Returns:
            Tuple of (train_samples, val_samples, test_samples)
        
        Example:
            >>> splitter = ToolAwareDataSplitter(seed=42)
            >>> train, val, test = splitter.split_by_tools(all_samples)
            >>> print(len(train), len(val), len(test))
            2975 637 638  # Roughly 70/15/15 split
        """
        # Verify ratios sum to 1.0
        if not abs((train_ratio + val_ratio + test_ratio) - 1.0) < 0.001:
            raise ValueError(f"Ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}")
        
        # Group samples by tool
        grouped = self._group_by_tool(samples)
        
        # Get list of tools and shuffle them
        tools = list(grouped.keys())
        random.shuffle(tools)
        
        logger.info(f"Splitting {len(tools)} tools into train/val/test")
        
        # Calculate how many samples each split should have (target)
        total_samples = len(samples)
        target_train = int(total_samples * train_ratio)
        target_val = int(total_samples * val_ratio)
        target_test = total_samples - target_train - target_val  # Remainder
        
        # Assign tools to splits by accumulating samples
        train_tools = []
        val_tools = []
        test_tools = []
        
        train_count = 0
        val_count = 0
        test_count = 0
        
        # Greedy assignment: assign each tool to the split that needs more samples
        for tool in tools:
            tool_sample_count = len(grouped[tool])
            
            # Calculate how far each split is from its target
            train_gap = target_train - train_count
            val_gap = target_val - val_count
            test_gap = target_test - test_count
            
            # Assign to the split with largest gap
            if train_gap >= val_gap and train_gap >= test_gap:
                train_tools.append(tool)
                train_count += tool_sample_count
            elif val_gap >= test_gap:
                val_tools.append(tool)
                val_count += tool_sample_count
            else:
                test_tools.append(tool)
                test_count += tool_sample_count
        
        # Collect samples for each split
        train_samples = []
        for tool in train_tools:
            train_samples.extend(grouped[tool])
        
        val_samples = []
        for tool in val_tools:
            val_samples.extend(grouped[tool])
        
        test_samples = []
        for tool in test_tools:
            test_samples.extend(grouped[tool])
        
        # Shuffle within each split
        random.shuffle(train_samples)
        random.shuffle(val_samples)
        random.shuffle(test_samples)
        
        # Log split information
        logger.info(f"=== Split Summary ===")
        logger.info(f"Training: {len(train_samples)} samples from {len(train_tools)} tools")
        logger.info(f"  Tools: {sorted(train_tools)}")
        logger.info(f"Validation: {len(val_samples)} samples from {len(val_tools)} tools")
        logger.info(f"  Tools: {sorted(val_tools)}")
        logger.info(f"Test: {len(test_samples)} samples from {len(test_tools)} tools")
        logger.info(f"  Tools: {sorted(test_tools)}")
        
        # Verify class balance in each split
        for split_name, split_samples in [
            ("train", train_samples),
            ("val", val_samples),
            ("test", test_samples)
        ]:
            benign = sum(1 for s in split_samples if s['label'] == 0)
            malicious = sum(1 for s in split_samples if s['label'] == 1)
            benign_pct = 100 * benign / len(split_samples) if split_samples else 0
            logger.info(f"{split_name}: {benign} benign ({benign_pct:.1f}%), {malicious} malicious")
        
        return train_samples, val_samples, test_samples
    
    def save_splits(
        self,
        train_samples: List[Dict[str, Any]],
        val_samples: List[Dict[str, Any]],
        test_samples: List[Dict[str, Any]],
        output_dir: Path
    ):
        """
        Save splits to JSON files.
        
        Simple explanation:
        Writes the three splits to separate files so they can be loaded later.
        Also saves metadata about the split (seed, counts, tools).
        
        Args:
            train_samples: Training samples
            val_samples: Validation samples
            test_samples: Test samples
            output_dir: Directory to save files
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save each split
        splits = {
            "train": train_samples,
            "val": val_samples,
            "test": test_samples
        }
        
        for split_name, split_samples in splits.items():
            filepath = output_dir / f"{split_name}.json"
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(split_samples, f, indent=2, ensure_ascii=False)
            logger.info(f"Saved {len(split_samples)} {split_name} samples to {filepath}")
        
        # Save metadata
        train_tools = set(s["user_tool"] for s in train_samples)
        val_tools = set(s["user_tool"] for s in val_samples)
        test_tools = set(s["user_tool"] for s in test_samples)
        
        metadata = {
            "random_seed": self.random_seed,
            "split_method": "tool_aware",
            "splits": {
                "train": {
                    "count": len(train_samples),
                    "tools": sorted(list(train_tools))
                },
                "val": {
                    "count": len(val_samples),
                    "tools": sorted(list(val_tools))
                },
                "test": {
                    "count": len(test_samples),
                    "tools": sorted(list(test_tools))
                }
            }
        }
        
        metadata_path = output_dir / "split_metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Saved split metadata to {metadata_path}")
    
    def load_splits(
        self,
        input_dir: Path
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Load previously saved splits.
        
        Simple explanation:
        Reads the train/val/test files that were saved earlier.
        
        Args:
            input_dir: Directory containing the split files
        
        Returns:
            Tuple of (train_samples, val_samples, test_samples)
        """
        input_dir = Path(input_dir)
        
        train_samples = json.load(open(input_dir / "train.json"))
        val_samples = json.load(open(input_dir / "val.json"))
        test_samples = json.load(open(input_dir / "test.json"))
        
        logger.info(f"Loaded splits from {input_dir}")
        logger.info(f"  Train: {len(train_samples)}")
        logger.info(f"  Val: {len(val_samples)}")
        logger.info(f"  Test: {len(test_samples)}")
        
        return train_samples, val_samples, test_samples
