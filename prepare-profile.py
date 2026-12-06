"""Generate the uniform 40-layer by 256-expert Strata residency ranking."""
import argparse
import struct
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    layers, experts = 40, 256
    pairs = layers * experts
    with args.output.open("xb") as stream:
        stream.write(b"STRP" + struct.pack("<5I", 1, layers, experts, pairs, pairs))
        for expert in range(experts):
            for layer in range(layers):
                stream.write(struct.pack("<HH", layer, expert))
        for layer in range(layers):
            slots = (expert * layers + layer for expert in range(experts))
            stream.write(struct.pack(f"<{experts}i", *slots))


if __name__ == "__main__":
    main()
