"""V3 Pipeline Main Module."""
import sys
import os
# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.data_v3_pipeline.pipeline import main
main()
