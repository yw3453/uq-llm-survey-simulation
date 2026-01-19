"""CLI entry point for survey validator."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .config import Config, APIConfig
from .models.survey import Survey
from .generation.responses import ResponseGenerator, MockResponseGenerator
from .reporting.generator import ReportGenerator


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Survey Validator POC - Generate synthetic responses and validate surveys",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Validate a survey with mock data (no API keys needed)
  python -m src.cli validate survey.json --mock
  
  # Validate with real LLM responses
  python -m src.cli validate survey.json --n-respondents 100
  
  # Generate responses only
  python -m src.cli generate survey.json --output responses.csv
  
Environment variables:
  OPENAI_API_KEY      OpenAI API key
  ANTHROPIC_API_KEY   Anthropic API key
  GOOGLE_API_KEY      Google AI API key
        """,
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Validate command
    validate_parser = subparsers.add_parser(
        "validate", help="Validate a survey and generate report"
    )
    validate_parser.add_argument(
        "survey", type=str, help="Path to survey JSON file"
    )
    validate_parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="Output path for report (default: stdout)"
    )
    validate_parser.add_argument(
        "--format", "-f", choices=["json", "text"], default="text",
        help="Output format (default: text)"
    )
    validate_parser.add_argument(
        "--n-respondents", "-n", type=int, default=300,
        help="Number of synthetic respondents (default: 300)"
    )
    validate_parser.add_argument(
        "--mock", action="store_true",
        help="Use mock data instead of LLM (no API keys needed)"
    )
    validate_parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducibility"
    )
    validate_parser.add_argument(
        "--no-factor-analysis", action="store_true",
        help="Skip factor analysis"
    )
    
    # Generate command
    generate_parser = subparsers.add_parser(
        "generate", help="Generate synthetic responses only"
    )
    generate_parser.add_argument(
        "survey", type=str, help="Path to survey JSON file"
    )
    generate_parser.add_argument(
        "--output", "-o", type=str, required=True,
        help="Output path for responses (CSV)"
    )
    generate_parser.add_argument(
        "--n-respondents", "-n", type=int, default=300,
        help="Number of synthetic respondents"
    )
    generate_parser.add_argument(
        "--mock", action="store_true",
        help="Use mock data instead of LLM"
    )
    generate_parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducibility"
    )
    
    # Info command
    info_parser = subparsers.add_parser(
        "info", help="Show configuration info"
    )
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        sys.exit(1)
    
    if args.command == "validate":
        run_validate(args)
    elif args.command == "generate":
        run_generate(args)
    elif args.command == "info":
        run_info(args)


def run_validate(args):
    """Run survey validation."""
    # Load survey
    survey_path = Path(args.survey)
    if not survey_path.exists():
        print(f"Error: Survey file not found: {survey_path}", file=sys.stderr)
        sys.exit(1)
    
    with open(survey_path) as f:
        survey_data = json.load(f)
    
    survey = Survey.from_dict(survey_data)
    print(f"Loaded survey: {survey.title} ({survey.n_items} items)", file=sys.stderr)
    
    # Generate responses
    if args.mock:
        print("Using mock data (random responses)", file=sys.stderr)
        generator = MockResponseGenerator(seed=args.seed)
        result = generator.generate(survey, n_respondents=args.n_respondents)
    else:
        api_config = APIConfig.from_env()
        if not api_config.has_any_key():
            print(
                "Error: No API keys found. Set OPENAI_API_KEY, ANTHROPIC_API_KEY, "
                "or GOOGLE_API_KEY environment variables, or use --mock.",
                file=sys.stderr,
            )
            sys.exit(1)
        
        print(f"Using LLM providers: {', '.join(api_config.available_providers())}", file=sys.stderr)
        generator = ResponseGenerator(
            openai_key=api_config.openai_key,
            anthropic_key=api_config.anthropic_key,
            google_key=api_config.google_key,
            seed=args.seed,
        )
        result = asyncio.run(generator.generate(survey, n_respondents=args.n_respondents))
    
    print(f"Generated {result.n_respondents} responses", file=sys.stderr)
    
    # Generate report
    report_gen = ReportGenerator(
        run_factor_analysis=not args.no_factor_analysis,
    )
    report = report_gen.generate_from_result(survey, result)
    
    # Output report
    if args.output:
        report_gen.save_report(report, args.output, format=args.format)
        print(f"Report saved to: {args.output}", file=sys.stderr)
    else:
        if args.format == "json":
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(report.summary())


def run_generate(args):
    """Run response generation only."""
    # Load survey
    survey_path = Path(args.survey)
    if not survey_path.exists():
        print(f"Error: Survey file not found: {survey_path}", file=sys.stderr)
        sys.exit(1)
    
    with open(survey_path) as f:
        survey_data = json.load(f)
    
    survey = Survey.from_dict(survey_data)
    print(f"Loaded survey: {survey.title} ({survey.n_items} items)", file=sys.stderr)
    
    # Generate responses
    if args.mock:
        print("Using mock data (random responses)", file=sys.stderr)
        generator = MockResponseGenerator(seed=args.seed)
        result = generator.generate(survey, n_respondents=args.n_respondents)
    else:
        api_config = APIConfig.from_env()
        if not api_config.has_any_key():
            print(
                "Error: No API keys found. Set environment variables or use --mock.",
                file=sys.stderr,
            )
            sys.exit(1)
        
        generator = ResponseGenerator(
            openai_key=api_config.openai_key,
            anthropic_key=api_config.anthropic_key,
            google_key=api_config.google_key,
            seed=args.seed,
        )
        result = asyncio.run(generator.generate(survey, n_respondents=args.n_respondents))
    
    # Save responses
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.responses.to_csv(output_path, index=False)
    print(f"Responses saved to: {output_path}", file=sys.stderr)
    print(f"Shape: {result.responses.shape}", file=sys.stderr)


def run_info(args):
    """Show configuration info."""
    api_config = APIConfig.from_env()
    
    print("Survey Validator POC")
    print("=" * 40)
    print()
    print("API Keys:")
    print(f"  OpenAI:    {'✓ configured' if api_config.openai_key else '✗ not set'}")
    print(f"  Anthropic: {'✓ configured' if api_config.anthropic_key else '✗ not set'}")
    print(f"  Google:    {'✓ configured' if api_config.google_key else '✗ not set'}")
    print()
    
    if api_config.has_any_key():
        print(f"Available providers: {', '.join(api_config.available_providers())}")
    else:
        print("No API keys configured. Use --mock for testing without APIs.")
    print()
    print("Set environment variables:")
    print("  export OPENAI_API_KEY=sk-...")
    print("  export ANTHROPIC_API_KEY=sk-ant-...")
    print("  export GOOGLE_API_KEY=...")


if __name__ == "__main__":
    main()
