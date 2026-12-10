import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / 'e412_model_routing'))
from route import main

if __name__ == '__main__':
    main(alternative='sc7', output_dir=OUT)
