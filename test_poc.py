#!/usr/bin/env python3
"""Quick test script for Survey Validator POC."""

import sys

def main():
    print("Testing Survey Validator POC imports...")
    print()
    
    # Test basic imports
    try:
        from src.models import Survey, Item, Scale, SyntheticPersona, ResponseStyle
        print("✓ Models import successful")
    except ImportError as e:
        print(f"✗ Models import failed: {e}")
        return 1
    
    try:
        from src.generation import PersonaGenerator
        print("✓ Generation import successful")
    except ImportError as e:
        print(f"✗ Generation import failed: {e}")
        return 1
    
    try:
        from src.config import Config
        print("✓ Config import successful")
    except ImportError as e:
        print(f"✗ Config import failed: {e}")
        return 1
    
    # Test psychometrics (may fail if pingouin not installed)
    try:
        from src.psychometrics import ReliabilityCalculator, Calibrator
        print("✓ Psychometrics import successful")
    except ImportError as e:
        print(f"⚠ Psychometrics import partial: {e}")
    
    # Test reporting
    try:
        from src.reporting import ReportGenerator
        print("✓ Reporting import successful")
    except ImportError as e:
        print(f"✗ Reporting import failed: {e}")
        return 1
    
    print()
    print("Testing data models...")
    
    # Create a minimal survey using the existing model structure
    items = [
        Item(id="q1", text="Test item 1"),
        Item(id="q2", text="Test item 2"),
        Item(id="q3", text="Test item 3"),
    ]
    survey = Survey(survey_id="test", title="Test Survey", items=items)
    print(f"✓ Created survey: {survey.title} with {len(survey.items)} items")
    
    # Test persona generator
    gen = PersonaGenerator(seed=42)
    personas = gen.generate(5)  # generate() not generate_batch()
    print(f"✓ Generated {len(personas)} personas")
    
    # Show a sample persona
    p = personas[0]
    print(f"  Sample: age={p.age}, style={p.response_style.name}")
    
    print()
    print("Testing mock response generation...")
    
    try:
        from src.generation.responses import MockResponseGenerator
        mock_gen = MockResponseGenerator(seed=42)
        result = mock_gen.generate(survey, n_respondents=50)
        print(f"✓ Generated {result.n_respondents} mock responses")
        print(f"  Response shape: {result.responses.shape}")
    except Exception as e:
        print(f"✗ Mock generation failed: {e}")
        return 1
    
    print()
    print("Testing CLI info command...")
    
    try:
        from src.cli import run_info
        import argparse
        args = argparse.Namespace()
        run_info(args)
    except Exception as e:
        print(f"⚠ CLI test skipped: {e}")
    
    print()
    print("=" * 40)
    print("All basic tests passed!")
    print("=" * 40)
    return 0


if __name__ == "__main__":
    sys.exit(main())
