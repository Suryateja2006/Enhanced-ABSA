"""
Unified runner script for Enhanced TD-BERT.
Supports training, evaluation, and inference with single entry point.
"""

import sys
import os

# Add src/ to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import argparse


def main():
    parser = argparse.ArgumentParser(description='Enhanced TD-BERT Runner')
    parser.add_argument('command', choices=['train', 'predict', 'evaluate'],
                       help='Command to run')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Configuration file')
    
    args, unknown = parser.parse_known_args()
    
    if args.command == 'train':
        from train import main as train_main
        train_main()
    elif args.command == 'predict':
        from predict import main as predict_main
        predict_main()
    elif args.command == 'evaluate':
        print("Evaluation command not yet implemented")
        sys.exit(1)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()
