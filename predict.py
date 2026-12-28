"""
Inference script wrapper for Enhanced TD-BERT.
Imports from src/ directory for clean organization.
"""

import sys
import os

# Add src/ to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Import the actual prediction module
from predict import *

if __name__ == '__main__':
    main()
