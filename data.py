"""Download approved snapshots and build a local Pokémon singles table."""

import argparse
import csv
from datetime import date
from decimal import Decimal
from functools import lru_cache
import json
from pathlib import Path
import re
import tempfile
import time
from urllib.request import Request, urlopen

import py7zr

BASE = "https://tcgcsv.com"
CACHE = Path("downloads")
FIRST = date(2024, 2, 8)
USER_AGENT = "CardAdvisor/1.0"


def shift(day, months):
    year, month = divmod(day.year * 12 + day.month - 1 + months, 12)
    return date(year, month + 1, day.day)


def archive(day):
    return f"prices-{day}.ppmd.7z"


def save(path, endpoint):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    if partial.exists():
        raise ValueError(f"Previous download incomplete: {partial}")
    print(f"Fetching {endpoint}", flush=True)
    request = Request(BASE + endpoint, headers={"User-Agent": USER_AGENT})
    with partial.open("xb") as file, urlopen(request, timeout=90) as response:
        while chunk := response.read(1024 * 1024):
            file.write(chunk)
        expected = response.headers.get("Content-Length")
        if expected is not None and file.tell() != int(expected):
            raise ValueError(f"Incomplete download: {endpoint}")
    partial.rename(path)
    time.sleep(0.1)


def results(path):
    with path.open(encoding="utf-8") as file:
        payload = json.load(file, parse_float=Decimal)
    if not payload["success"]:
        raise ValueError(f"Unsuccessful source response: {path}")
    return payload["results"]


def price_members(source, day, group=None):
    group_pattern = re.escape(str(group)) if group is not None else r"\d+"
    pattern = re.compile(rf"{day}/3/({group_pattern})/prices")
    return [name for name in source.getnames() if pattern.fullmatch(name)]


def extract(day, group=None):
    with tempfile.TemporaryDirectory() as directory:
        with py7zr.SevenZipFile(CACHE / archive(day)) as source:
            members = price_members(source, day, group)
            if not members:
                raise ValueError(f"No Pokémon price files in {archive(day)}")
            source.extract(path=directory, targets=members)
        for name in sorted(members):
            path = Path(directory) / name
            yield path.parent.name, results(path)


def catalog(group):
    return CACHE / "catalog" / f"{group}.json"


def fetch_catalog(groups):
    save(CACHE / "catalog" / "last-updated.txt", "/last-updated.txt")
    for group_id in sorted(groups):
        save(catalog(group_id), f"/tcgplayer/3/{group_id}/products")


def snapshots(through):
    days = []
    current = FIRST
    while current <= through:
        days.append(current)
        current = shift(current, 3)
    return days


@lru_cache(maxsize=None)
def catalog_singles(group):
    singles = {}
    for item in results(catalog(group)):
        name = item["name"]
        fields = {field["name"]: field["value"]
                  for field in item.get("extendedData", [])}
        if ((fields.get("Number") or fields.get("Rarity"))
                and not re.search(r"\b(code card|online code|card lot)\b", name, re.I)):
            singles[item["productId"]] = (name, group)
    return singles


def prices(day, group=None, require_catalog=True):
    singles = {}
    metadata = {}
    for group_id, records in extract(day, group):
        if not catalog(group_id).is_file():
            if require_catalog:
                raise ValueError(f"Missing catalog for historical group {group_id}")
            continue
        group_singles = catalog_singles(group_id)
        metadata.update(group_singles)
        for item in records:
            product_id = item["productId"]
            raw_price = item["marketPrice"]
            if product_id not in group_singles or raw_price is None:
                continue
            value = Decimal(raw_price)
            if value.is_finite() and value > 0:
                key = product_id, item["subTypeName"]
                if key in singles:
                    raise ValueError(f"Duplicate price for {key} on {day}")
                singles[key] = value
    return singles, metadata


def build(days):
    if len(days) < 3:
        raise ValueError("At least three quarterly snapshots are required")
    output = Path("output/cards.csv")
    output.parent.mkdir(exist_ok=True)
    past = {}
    current, names = prices(days[0])
    next_prices, next_names = prices(days[1], require_catalog=len(days) > 3)
    staged_output = output.with_suffix(".partial")
    with staged_output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["decision_date", "outcome_date", "product_id", "printing",
                         "card_name", "group_id", "price", "price_3m_before",
                         "price_6m_after", "up"])
        for index, day in enumerate(days[:-2]):
            future, future_names = prices(days[index + 2], require_catalog=index + 2 < len(days) - 2)
            for key, price in sorted(current.items()):
                product_id, printing = key
                name, group_id = names[product_id]
                later = future.get(key)
                up = int(later >= price * Decimal("1.20")) if later is not None else ""
                writer.writerow([day, days[index + 2], product_id, printing, name,
                                 group_id, price, past.get(key), later, up])
            past = current
            current, names = next_prices, next_names
            next_prices, next_names = future, future_names
    staged_output.replace(output)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["dry-fetch", "dry-check", "fetch", "build"])
    parser.add_argument("--through", type=date.fromisoformat, default=date(2026, 11, 8))
    args = parser.parse_args()
    days = snapshots(args.through)
    try:
        if args.command == "dry-fetch":
            save(CACHE / archive(FIRST), f"/archive/tcgplayer/{archive(FIRST)}")
            fetch_catalog({3170})
        elif args.command == "dry-check":
            records = list(extract(FIRST, 3170))[0][1]
            singles, names = prices(FIRST, 3170)
            print(f"Silver Tempest on {FIRST}: {len(records)} archive price records, "
                  f"{len(singles)} priced single-card printings")
            for (product_id, printing), value in list(sorted(singles.items()))[:8]:
                print(f"{product_id} {names[product_id][0]} | {printing} | USD {value}")
        elif args.command == "fetch":
            for day in days:
                save(CACHE / archive(day), f"/archive/tcgplayer/{archive(day)}")
            groups = set()
            for day in days[:-2]:
                with py7zr.SevenZipFile(CACHE / archive(day)) as source:
                    groups.update(name.split("/")[2] for name in price_members(source, day))
            fetch_catalog(groups)
        else:
            build(days)
    except (OSError, ValueError, py7zr.exceptions.ArchiveError) as error:
        parser.exit(1, f"Stopped: {error}\n")


if __name__ == "__main__":
    main()
