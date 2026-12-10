"""Independent rollouts never consume the execution-cluster winner."""
import sys
from generate_scale import gen, main

if __name__ == "__main__":
    # Omit the unused online vote. Final selection still executes every candidate.
    gen.signature = lambda sql, path: None
    main(*sys.argv[1:])
