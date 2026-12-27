"""Build the simulator dataset from the UCI Online Retail workbook."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import random
import re


DATA_PATH = Path(__file__).resolve().parent / "data" / "simulation_data.json"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/352/online%2Bretail"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
SOURCE_ROWS = 12_000
STOCK_CODE = re.compile(r"[0-9]{5}[A-Z]{0,2}")

# The first matching category wins. Unmatched titles are left out.
CATEGORY_RULES = {
    "节庆用品": r"CHRISTMAS|XMAS|HALLOWEEN|EASTER|BIRTHDAY|PARTY|BAUBLES?",
    "玩具游戏": r"TOYS?|GAMES?|PUZZLES?|DOLLS?|TEDDY|MARBLES|SKIPPING ROPE|PLAYING CARDS|SNAP CARDS",
    "灯饰香氛": r"CANDLES?|CANDLESTICKS?|T[- ]?LIGHTS?|LANTERNS?|INCENSE|DIFFUSERS?|LAMPS?",
    "饰品配件": r"NECKLACES?|BRACELETS?|EARRINGS?|BROOCH(?:ES)?|HAIR CLIPS?|KEY\s?RINGS?|PENDANTS?",
    "厨房餐具": (
        r"MUGS?|CUPS?|TEAPOTS?|PLATES?|BOWLS?|CUTLERY|SPOONS?|SAUCERS?|NAPKINS?|CAKE CASES|LUNCH (?:BAGS?|BOX(?:ES)?)"
    ),
    "文具纸品": (
        r"NOTE ?BOOKS?|PENCILS?|PENS?|ERASERS?|STICKERS?|CARDS?|DIAR(?:Y|IES)|CALENDARS?|GIFT TAGS?|WRAPPING PAPER"
    ),
    "收纳包袋": r"BAGS?|SACKS?|STORAGE|BASKETS?|POUCH(?:ES)?|PURSES?|BOX(?:ES)?",
    "家居装饰": r"HANGING|PLAQUES?|METAL SIGNS?|WALL|VASES?|MIRRORS?|WREATHS?|CLOCKS?|BUNTING",
}
CATEGORY_PATTERNS = {
    category: re.compile(rf"\b(?:{alternatives})\b")
    for category, alternatives in CATEGORY_RULES.items()
}


def read_workbook(path: Path) -> tuple[dict[str, Counter[str]], dict[str, set[str]], str]:
    # Only regeneration needs this dependency. The simulator reads the generated JSON.
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise SystemExit("Install openpyxl to regenerate data: python3 -m pip install openpyxl==3.1.5") from exc

    workbook = load_workbook(path, read_only=True, data_only=True)
    titles: defaultdict[str, Counter[str]] = defaultdict(Counter)
    buyers: defaultdict[str, set[str]] = defaultdict(set)
    row_hash = hashlib.sha256()
    try:
        rows = workbook.active.iter_rows(values_only=True)
        header = next(rows, ())
        required = ("InvoiceNo", "StockCode", "Description", "Quantity", "UnitPrice", "CustomerID")
        if any(field not in header for field in required):
            raise ValueError("The workbook is missing required UCI Online Retail columns.")
        indices = [header.index(field) for field in required]
        rows_read = 0
        for row in islice(rows, SOURCE_ROWS):
            rows_read += 1
            values = [row[index] for index in indices]
            encoded_row = json.dumps(values, ensure_ascii=False, separators=(",", ":")) + "\n"
            row_hash.update(encoded_row.encode("utf-8"))
            invoice, item, title, qty, price, buyer = values
            if not str(invoice).isdigit() or buyer is None or not isinstance(title, str):
                continue
            if not isinstance(qty, (int, float)) or not isinstance(price, (int, float)) or qty <= 0 or price <= 0:
                continue
            item_id = str(item).strip().upper()
            title = " ".join(title.upper().split())
            if STOCK_CODE.fullmatch(item_id) and title:
                titles[item_id][title] += 1
                buyers[item_id].add(str(buyer))
        if rows_read != SOURCE_ROWS:
            raise ValueError(f"Expected {SOURCE_ROWS} data rows, found {rows_read}.")
    finally:
        workbook.close()
    return titles, buyers, row_hash.hexdigest()


def build_dataset(workbook_path: Path, *, seed: int, per_category: int, num_users: int) -> dict:
    titles, buyers, row_hash = read_workbook(workbook_path)
    categories = list(CATEGORY_PATTERNS)
    products = {category: [] for category in categories}
    category_buyers = {category: set() for category in categories}
    for item_id, descriptions in titles.items():
        title = min(descriptions, key=lambda text: (-descriptions[text], text))
        category = next(
            (name for name, pattern in CATEGORY_PATTERNS.items() if pattern.search(title)),
            None,
        )
        if category is not None:
            products[category].append((item_id, title, len(buyers[item_id])))
            category_buyers[category].update(buyers[item_id])

    items = []
    for category in categories:
        selected = sorted(products[category], key=lambda item: (-item[2], item[0]))[:per_category]
        if len(selected) != per_category:
            raise ValueError(f"{category} has only {len(selected)} eligible items, expected {per_category}.")
        max_popularity = math.log1p(selected[0][2])
        min_popularity = math.log1p(selected[-1][2])
        popularity_range = max_popularity - min_popularity
        for item_id, title, count in selected:
            scaled = (math.log1p(count) - min_popularity) / popularity_range if popularity_range else 0.5
            items.append({
                "item_id": item_id,
                "category": category,
                "quality": round(0.35 + 0.60 * scaled, 6),
                "title": title,
            })

    # Use aggregate popularity to vary persona frequency, with no one-to-one customer mapping.
    rng = random.Random(seed)
    weights = [math.sqrt(len(category_buyers[category])) for category in categories]
    users = []
    indices = range(len(categories))
    for number in range(1, num_users + 1):
        primary = rng.choices(indices, weights=weights)[0]
        secondary_weights = [weight if index != primary else 0.0 for index, weight in enumerate(weights)]
        secondary = rng.choices(indices, weights=secondary_weights)[0]
        interests = [rng.uniform(0.15, 0.50) for _ in indices]
        interests[primary] = rng.uniform(0.75, 0.95)
        interests[secondary] = rng.uniform(0.52, 0.72)
        users.append({"user_id": f"U{number:04d}", "interests": [round(value, 6) for value in interests]})

    return {
        "source": {
            "name": "Online Retail",
            "creator": "Daqing Chen",
            "publisher": "UCI Machine Learning Repository",
            "url": SOURCE_URL,
            "doi": "10.24432/C5BW33",
            "license": "CC BY 4.0",
            "license_url": LICENSE_URL,
            "data_rows": f"first {SOURCE_ROWS} worksheet rows after the header",
            "input_columns": ["InvoiceNo", "StockCode", "Description", "Quantity", "UnitPrice", "CustomerID"],
            "input_rows_sha256": row_hash,
        },
        "generation": {
            "seed": seed,
            "items_per_category": per_category,
            "eligible_products_by_category": {cat: len(products[cat]) for cat in categories},
            "unique_buyers_by_category": {cat: len(category_buyers[cat]) for cat in categories},
        },
        "categories": categories,
        "items": items,
        "users": users,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, help="UCI Online Retail.xlsx, extracted from the official ZIP")
    parser.add_argument("--output", type=Path, default=DATA_PATH)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--items-per-category", type=int, default=30)
    parser.add_argument("--users", type=int, default=600)
    args = parser.parse_args()
    if args.items_per_category * len(CATEGORY_PATTERNS) < 200 or args.users < 500:
        parser.error("The project requires at least 200 items and 500 virtual users.")
    try:
        data = build_dataset(args.workbook, seed=args.seed, per_category=args.items_per_category, num_users=args.users)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Data generation failed: {exc}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(f"{args.output}: {len(data['items'])} items across {len(data['categories'])} categories, {len(data['users'])} virtual users")


if __name__ == "__main__":
    main()
