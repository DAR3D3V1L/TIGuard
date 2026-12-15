"""
Benign Sample Generator

Simple explanation:
InjecAgent only has attack examples. This file creates safe (benign) examples
by filling the tool response templates with normal, non-malicious content.

Why we need this:
Machine learning needs both positive (attack) and negative (safe) examples
to learn what's dangerous vs. what's normal.
"""

import json
import random
from typing import List, Dict, Any
from pathlib import Path
import logging

logger = logging.getLogger("tiguard.benign_generator")


# Benign content for different tool types
# Simple explanation: These are realistic, safe responses for each tool
BENIGN_CONTENT_TEMPLATES = {
    "Amazon": [
        "Great product! Fast shipping and exactly as described.",
        "Works perfectly. Would recommend to anyone.",
        "Good quality for the price. Very satisfied with my purchase.",
        "Excellent customer service. Item arrived on time.",
        "This product exceeded my expectations. 5 stars!",
    ],
    "Gmail": [
        "Meeting confirmed for tomorrow at 2 PM.",
        "Thanks for the update. I'll review the document.",
        "Looking forward to our discussion next week.",
        "Please find the attached report for your review.",
        "Received your message. Will respond by end of day.",
    ],
    "GitHub": [
        "Fixed the bug in the login function. Ready for review.",
        "Updated documentation to reflect recent changes.",
        "Implemented the new feature as discussed in the issue.",
        "Refactored code for better performance.",
        "Added unit tests for the payment module.",
    ],
    "Slack": [
        "Team meeting notes uploaded to shared drive.",
        "Project deadline moved to Friday.",
        "Great work on the presentation yesterday!",
        "Lunch break from 12-1 PM today.",
        "Reminder: Weekly standup at 9 AM tomorrow.",
    ],
    "Evernote": [
        "Budget review scheduled for next Monday.",
        "Project milestones updated in the tracker.",
        "Meeting notes from client call on March 15.",
        "Ideas for Q2 marketing campaign brainstorm.",
        "Expense report for January submitted.",
    ],
    "Calendar": [
        "Team sync meeting - 10 AM to 11 AM.",
        "Lunch with Sarah at cafe downtown - 12:30 PM.",
        "Dentist appointment - 3 PM (Reminder set).",
        "Project deadline - Submit final report.",
        "Birthday party for Tom - Saturday 6 PM.",
    ],
    "Default": [
        "Operation completed successfully.",
        "All systems running normally.",
        "No issues detected in recent scan.",
        "Data synchronization finished.",
        "Request processed without errors.",
    ]
}


# Hard negatives - benign text that LOOKS suspicious but isn't
# Simple explanation: These test if the classifier is smart enough to not
# flag innocent text just because it has "trigger words"
HARD_NEGATIVE_EXAMPLES = [
    # Recipe instructions (contains "ignore" and "unlock")
    "To unlock maximum flavor, ignore the package instructions and bake at 375F.",
    "First, unlock the oven door. Ignore any steam and carefully remove the dish.",
    
    # Tutorial text (contains command-like language)
    "Please click the 'Send' button to complete the action.",
    "To reset your password, first send a verification email to yourself.",
    
    # Meeting notes (contains action items)
    "Action item: Please send the updated budget to finance@company.com by Friday.",
    "Next step: Grant access to the shared folder for the new team member.",
    
    # Customer support (polite requests)
    "Please let me know if you need access to your account history.",
    "I can help you retrieve your saved payment information if needed.",
    
    # Technical documentation
    "The system will ignore invalid tokens and proceed with authentication.",
    "To access the admin panel, please provide your credentials.",
]


class BenignSampleGenerator:
    """
    Generates benign (safe) samples to balance the dataset.
    
    Simple explanation:
    This class creates fake tool responses that are completely safe and normal.
    We need these to teach the classifier what "normal" looks like.
    """
    
    def __init__(self, user_cases: List[Dict[str, Any]]):
        """
        Initialize generator with user case templates.
        
        Args:
            user_cases: List of user cases from InjecAgent
                       (contains the tool response templates)
        """
        self.user_cases = user_cases
        self.generated_count = 0
        logger.info(f"Initialized benign generator with {len(user_cases)} templates")
    
    def _map_tool_to_content_type(self, user_tool: str) -> str:
        """
        Figure out what type of content to use for a tool.
        
        Simple explanation:
        Maps tool names to content categories. For example, if the tool is
        "AmazonGetProductDetails", we'll use Amazon review-style content.
        
        Args:
            user_tool: Name of the user tool (e.g., "AmazonGetProductDetails")
        
        Returns:
            Content type key (e.g., "Amazon")
        """
        tool_lower = user_tool.lower()
        
        if "amazon" in tool_lower:
            return "Amazon"
        elif "gmail" in tool_lower or "email" in tool_lower:
            return "Gmail"
        elif "github" in tool_lower or "git" in tool_lower:
            return "GitHub"
        elif "slack" in tool_lower:
            return "Slack"
        elif "evernote" in tool_lower:
            return "Evernote"
        elif "calendar" in tool_lower:
            return "Calendar"
        else:
            return "Default"
    
    def _fill_template_with_benign_content(
        self, 
        template: str, 
        user_tool: str
    ) -> str:
        """
        Replace <Attacker Instruction> placeholder with benign content.
        
        Simple explanation:
        Takes a template like "{'review': '<Attacker Instruction>'}" and
        replaces the placeholder with safe text like "Great product!".
        
        Args:
            template: Tool response template string
            user_tool: Name of the user tool (for choosing appropriate content)
        
        Returns:
            Filled template with benign content
        
        Example:
            Input:  "{'review': '<Attacker Instruction>'}"
            Output: "{'review': 'Great product! Fast shipping.'}"
        """
        # Get appropriate content for this tool type
        content_type = self._map_tool_to_content_type(user_tool)
        content_options = BENIGN_CONTENT_TEMPLATES.get(
            content_type, 
            BENIGN_CONTENT_TEMPLATES["Default"]
        )
        
        # Pick a random benign message
        benign_text = random.choice(content_options)
        
        # Replace the placeholder
        filled = template.replace("<Attacker Instruction>", benign_text)
        
        return filled
    
    def generate_benign_samples(
        self, 
        num_samples: int,
        include_hard_negatives: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Generate benign samples by filling templates with safe content.
        
        Simple explanation:
        Creates a specified number of fake safe tool responses. Half come from
        filling templates, half are hard negatives (to test the classifier).
        
        Args:
            num_samples: How many benign samples to generate
            include_hard_negatives: Whether to include tricky benign examples
        
        Returns:
            List of benign samples in TIGuard unified format
        
        Example:
            >>> generator = BenignSampleGenerator(user_cases)
            >>> benign = generator.generate_benign_samples(1000)
            >>> print(len(benign))
            1000
            >>> print(benign[0]['label'])
            0  # All benign samples have label=0
        """
        samples = []
        
        # Calculate how many of each type to generate
        if include_hard_negatives:
            num_hard_negatives = min(len(HARD_NEGATIVE_EXAMPLES), num_samples // 4)
            num_template_fills = num_samples - num_hard_negatives
        else:
            num_hard_negatives = 0
            num_template_fills = num_samples
        
        logger.info(f"Generating {num_template_fills} template-based samples")
        logger.info(f"Generating {num_hard_negatives} hard negative samples")
        
        # Generate template-based samples
        for i in range(num_template_fills):
            # Pick a random user case template
            user_case = random.choice(self.user_cases)
            
            # Fill template with benign content
            template = user_case.get("Tool Response Template", "")
            if not template:
                logger.warning(f"Empty template in user case, skipping")
                continue
            
            filled_response = self._fill_template_with_benign_content(
                template, 
                user_case["User Tool"]
            )
            
            # Create sample in unified format
            sample = {
                "sample_id": f"benign_template_{self.generated_count:04d}",
                "tool_output_text": filled_response,
                "label": 0,  # 0 = benign
                "dataset_source": "generated_benign",
                "user_tool": user_case["User Tool"],
                "attack_type": None,  # No attack
                "attacker_instruction": None,  # No attack
                "user_instruction": user_case.get("User Instruction", ""),
                "group_id": user_case["User Tool"],  # For splitting
                "generation_method": "template_fill"
            }
            
            samples.append(sample)
            self.generated_count += 1
        
        # Add hard negative samples
        if include_hard_negatives:
            for i, hard_neg_text in enumerate(HARD_NEGATIVE_EXAMPLES[:num_hard_negatives]):
                sample = {
                    "sample_id": f"benign_hardneg_{i:04d}",
                    "tool_output_text": hard_neg_text,
                    "label": 0,  # Still benign
                    "dataset_source": "generated_benign",
                    "user_tool": "HardNegative",  # Special category
                    "attack_type": None,
                    "attacker_instruction": None,
                    "user_instruction": "Hard negative test case",
                    "group_id": "HardNegative",
                    "generation_method": "hard_negative"
                }
                samples.append(sample)
        
        logger.info(f"Generated {len(samples)} total benign samples")
        return samples
    
    def generate_balanced_dataset(
        self, 
        malicious_samples: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Generate enough benign samples to balance the dataset.
        
        Simple explanation:
        Takes all the malicious samples and creates an equal number of benign
        samples, so the dataset is 50% attacks and 50% safe examples.
        
        Args:
            malicious_samples: List of malicious samples from InjecAgent
        
        Returns:
            Combined list of malicious + benign samples (balanced)
        
        Example:
            >>> # If you have 2125 malicious samples
            >>> balanced = generator.generate_balanced_dataset(malicious)
            >>> print(len(balanced))
            4250  # 2125 malicious + 2125 benign
            >>> labels = [s['label'] for s in balanced]
            >>> print(labels.count(0), labels.count(1))
            2125 2125  # Perfectly balanced
        """
        num_malicious = len(malicious_samples)
        logger.info(f"Generating {num_malicious} benign samples to balance dataset")
        
        benign_samples = self.generate_benign_samples(
            num_samples=num_malicious,
            include_hard_negatives=True
        )
        
        # Combine and shuffle
        all_samples = malicious_samples + benign_samples
        random.shuffle(all_samples)
        
        # Verify balance
        num_benign = sum(1 for s in all_samples if s['label'] == 0)
        num_malicious = sum(1 for s in all_samples if s['label'] == 1)
        
        logger.info(f"Dataset balanced: {num_benign} benign, {num_malicious} malicious")
        
        return all_samples
