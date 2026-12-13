import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath("__file__"))))
from training.data_v3_pipeline.pipeline import main

if __name__ == "__main__":
    main()
