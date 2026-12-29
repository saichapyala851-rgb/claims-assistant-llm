"""Write a small synthetic text file for CPU smoke tests.

The sentences come from simple templates, so the file is original, has no
license questions, and has enough repeated structure for a tiny model to
learn something visible in a minute of CPU training.

    python scripts/make_tiny_data.py --out data/tiny.txt
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

NAMES = ["Asha", "Ben", "Chen", "Dina", "Eli", "Farah", "Gopal", "Hana", "Ivan", "Jade"]
PLACES = ["the market", "the library", "the park", "the station", "the bakery", "the river", "the school"]
ITEMS = ["bread", "apples", "a book", "tea", "rice", "a map", "flowers", "coffee"]
WEATHER = ["sunny", "cold", "rainy", "windy", "warm", "cloudy"]
FEELINGS = ["happy", "tired", "curious", "calm", "busy", "hungry"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def story(rng: random.Random) -> str:
    a, b = rng.sample(NAMES, 2)
    place = rng.choice(PLACES)
    item = rng.choice(ITEMS)
    day = rng.choice(DAYS)
    lines = [
        f"On {day} the weather was {rng.choice(WEATHER)}.",
        f"{a} walked to {place} to buy {item}.",
        f"At {place}, {a} met {b}, who was feeling {rng.choice(FEELINGS)}.",
        f'"Hello, {b}," said {a}. "Do you want some {item.replace("a ", "")}?"',
        f"{b} said yes, and they shared it together.",
        f"Then {a} went home, and {b} stayed at {place} until evening.",
    ]
    if rng.random() < 0.5:
        n = rng.randint(2, 9)
        lines.append(f"{a} counted {n} birds on the way home, then {n + 1}.")
    return " ".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/tiny.txt")
    p.add_argument("--stories", type=int, default=400)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    rng = random.Random(args.seed)  # noqa: S311 - synthetic test text, not security
    text = "\n\n".join(story(rng) for _ in range(args.stories)) + "\n"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"wrote {len(text):,} characters to {args.out}")


if __name__ == "__main__":
    main()
