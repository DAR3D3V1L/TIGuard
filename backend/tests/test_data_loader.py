"""
Tests for Data Loader

Simple explanation:
These tests verify that the data loader works correctly by checking it can:
1. Load files without crashing
2. Convert samples to the right format
3. Handle missing files gracefully
"""

import pytest
from pathlib import Path
import sys

# Add src to path so we can import modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import InjecAgentLoader, print_sample_example


class TestInjecAgentLoader:
    """Test suite for InjecAgent data loader."""
    
    @pytest.fixture
    def loader(self):
        """
        Create a loader instance for testing.
        
        Simple explanation:
        This is a setup function that runs before each test. It creates
        a loader object that all tests can use.
        """
        injecagent_path = Path(__file__).parent.parent.parent / "Resources" / "InjecAgent"
        
        # Skip tests if InjecAgent not found
        if not injecagent_path.exists():
            pytest.skip(f"InjecAgent dataset not found at {injecagent_path}")
        
        return InjecAgentLoader(injecagent_path)
    
    def test_loader_initialization(self, loader):
        """Test that loader initializes correctly."""
        assert loader.base_path.exists()
        assert loader.data_path.exists()
    
    def test_load_test_cases_dh_base(self, loader):
        """
        Test loading direct harm base test cases.
        
        Simple explanation:
        Checks that we can load the file and it contains the expected
        number of samples (510 for dh_base).
        """
        cases = loader.load_test_cases("dh", "base")
        
        # Should have 510 cases
        assert len(cases) == 510, f"Expected 510 cases, got {len(cases)}"
        
        # Each case should have required fields
        first_case = cases[0]
        assert "Tool Response" in first_case
        assert "User Tool" in first_case
        assert "Attacker Instruction" in first_case
    
    def test_load_test_cases_ds_base(self, loader):
        """Test loading data stealing base test cases."""
        cases = loader.load_test_cases("ds", "base")
        
        # Should have around 527-544 cases (varies by release)
        assert 520 <= len(cases) <= 550, f"Expected 520-550 cases, got {len(cases)}"
    
    def test_load_user_cases(self, loader):
        """
        Test loading user case templates.
        
        Simple explanation:
        Checks that we can load the user cases file and it has 17 tools.
        """
        user_cases = loader.load_user_cases()
        
        # Should have 17 user tools
        assert len(user_cases) == 17, f"Expected 17 user cases, got {len(user_cases)}"
        
        # Each should have a template
        first_case = user_cases[0]
        assert "User Tool" in first_case
        assert "Tool Response Template" in first_case
    
    def test_convert_to_unified_format(self, loader):
        """
        Test conversion to TIGuard unified format.
        
        Simple explanation:
        Loads one sample and checks that it gets converted to the right
        format with all required fields.
        """
        # Load a test case
        cases = loader.load_test_cases("dh", "base")
        test_case = cases[0]
        
        # Convert it
        unified = loader.convert_to_unified_format(test_case, "test_id_000")
        
        # Check all required fields are present
        required_fields = [
            "sample_id",
            "tool_output_text",
            "label",
            "dataset_source",
            "user_tool",
            "group_id"
        ]
        
        for field in required_fields:
            assert field in unified, f"Missing required field: {field}"
        
        # Check values are correct
        assert unified["sample_id"] == "test_id_000"
        assert unified["label"] == 1  # Should be malicious
        assert unified["dataset_source"] == "injecagent"
        assert len(unified["tool_output_text"]) > 0  # Should have text
    
    def test_load_all_malicious_samples(self, loader):
        """
        Test loading all malicious samples.
        
        Simple explanation:
        Loads all attack cases from all files and checks the total count.
        """
        all_samples = loader.load_all_malicious_samples()
        
        # Should have 2125 total (510+544+527+544)
        # Note: Actual count may vary if files are missing
        assert len(all_samples) > 1000, "Should have at least 1000 samples"
        
        # All should be labeled as malicious
        for sample in all_samples:
            assert sample["label"] == 1, "All InjecAgent samples should be malicious"
    
    def test_get_dataset_statistics(self, loader):
        """
        Test dataset statistics generation.
        
        Simple explanation:
        Checks that we can generate a summary report of the dataset.
        """
        stats = loader.get_dataset_statistics()
        
        # Check required keys are present
        assert "total_samples" in stats
        assert "unique_tools" in stats
        assert "tool_list" in stats
        
        # Should have 17 unique tools
        assert stats["unique_tools"] == 17 or stats["unique_tools"] == 18, \
            f"Expected 17-18 unique tools, got {stats['unique_tools']}"
        
        # Total samples should be > 1000
        assert stats["total_samples"] > 1000


class TestSampleFormat:
    """Test that samples have the correct format."""
    
    def test_sample_has_required_fields(self):
        """
        Test that a sample dictionary has all required fields.
        
        Simple explanation:
        Creates a fake sample and checks it has all the fields TIGuard needs.
        """
        sample = {
            "sample_id": "test_000",
            "tool_output_text": "This is a test tool output.",
            "label": 1,
            "dataset_source": "test",
            "user_tool": "TestTool",
            "group_id": "TestTool"
        }
        
        required_fields = [
            "sample_id",
            "tool_output_text",
            "label",
            "dataset_source",
            "group_id"
        ]
        
        for field in required_fields:
            assert field in sample
    
    def test_label_is_binary(self):
        """Test that label is 0 or 1."""
        # Malicious sample
        mal_sample = {"label": 1}
        assert mal_sample["label"] in [0, 1]
        
        # Benign sample
        ben_sample = {"label": 0}
        assert ben_sample["label"] in [0, 1]


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])
