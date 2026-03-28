#!/usr/bin/env python3
"""Downloads and normalizes Dune: Imperium base-set card data.

This script is intentionally deterministic. It fetches the Dune Cards Hub API,
filters to the 2020 base set, flattens grouped attributes, OCRs cards without
direct textual descriptions, and regenerates a C++ manifest plus a JSON review
artifact.
"""

from __future__ import annotations

import dataclasses
import html
import json
import os
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests
from PIL import Image, ImageFilter, ImageOps


ROOT = Path(__file__).resolve().parent
JSON_OUT = ROOT / "base_game_manifest.json"
CC_OUT = ROOT / "base_game_cards.cc"

BASE_LIST_URL = "https://dunecardshub.com/api/cards?limit=1000"
CARD_DETAIL_URL = "https://dunecardshub.com/api/cards/{card_id}"
SITE_ROOT = "https://dunecardshub.com"
BASE_EXPANSION = "Dune: Imperium"

EXPECTED_TYPE_COUNTS = {
    "imperium": 43,
    "intrigue": 34,
    "location": 22,
    "conflict": 18,
    "leader": 8,
    "other": 10,
}

MANUAL_BASE_COUNTS = {
    "Convincing Argument": 8,
    "Dagger": 8,
    "Diplomacy": 4,
    "Dune, The Desert Planet": 8,
    "Reconnaissance": 4,
    "Seek Allies": 4,
    "Signet Ring": 4,
    "Arrakis Liaison": 8,
    "The Spice Must Flow": 10,
    "Foldspace": 6,
}

BASE_COUNT_OVERRIDES = {
    # The public deck metadata undercounts this base-set imperium card.
    "Spice Hunter": 2,
}

SPACE_GROUP_BITS = {
    "Agent icon: Emperor": 1 << 0,
    "Agent icon: Spacing Guild": 1 << 1,
    "Agent icon: Bene Gesserit": 1 << 2,
    "Agent icon: Fremen": 1 << 3,
    "Agent icon: Landsraad": 1 << 4,
    "Agent icon: City": 1 << 5,
    "Agent icon: Spice Trade": 1 << 6,
}

FACTION_BITS = {
    "Faction: Emperor": 1 << 0,
    "Faction: Spacing Guild": 1 << 1,
    "Faction: Bene Geserit": 1 << 2,
    "Faction: Bene Gesserit": 1 << 2,
    "Faction: Fremen": 1 << 3,
}

RUNTIME_EFFECT_FLAGS = {
    "Gain one Influence": 1 << 0,
    "Emperor bump": 1 << 1,
    "Spacing Guild bump": 1 << 2,
    "Bene Geserit bump": 1 << 3,
    "Freman bump": 1 << 4,
}

MANUAL_SPACE_GROUP_MASKS = {
    "Diplomacy": ((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3)),
    "Seek Allies": ((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3)),
    "Dune, The Desert Planet": (1 << 6),
    "Reconnaissance": (1 << 5),
    "Signet Ring": (1 << 4),
    "Arrakis Liaison": ((1 << 4) | (1 << 5) | (1 << 6)),
}

SPECIAL_RULE_ENUMS = {
    "": "CardSpecialRule::kNone",
    "Foldspace": "CardSpecialRule::kFoldspace",
    "Kwisatz Haderach": "CardSpecialRule::kKwisatzHaderach",
    "Carryall": "CardSpecialRule::kCarryall",
    "Power Play": "CardSpecialRule::kPowerPlay",
    "Assassination Mission": "CardSpecialRule::kAssassinationMission",
}


@dataclasses.dataclass(frozen=True)
class FlatAttribute:
    group: str
    name: str
    value: int | None


@dataclasses.dataclass(frozen=True)
class NormalizedCard:
    source_id: int
    name: str
    slug: str
    type: str
    base_count: int
    display_type: str | None
    expansion_name: str
    description_text: str
    ocr_text: str
    image_path: str
    faction_mask: int
    space_group_mask: int
    runtime_effect_flags: int
    special_rule: str
    attributes: tuple[FlatAttribute, ...]


def _runtime_metadata(
    name: str, attributes: tuple[FlatAttribute, ...]
) -> tuple[int, int, int, str]:
    faction_mask = 0
    space_group_mask = 0
    runtime_effect_flags = 0
    for attribute in attributes:
        if attribute.group == "general":
            faction_mask |= FACTION_BITS.get(attribute.name, 0)
        if attribute.group == "on_play":
            space_group_mask |= SPACE_GROUP_BITS.get(attribute.name, 0)
            runtime_effect_flags |= RUNTIME_EFFECT_FLAGS.get(attribute.name, 0)
    if not space_group_mask:
        space_group_mask = MANUAL_SPACE_GROUP_MASKS.get(name, 0)
    special_rule = name if name in SPECIAL_RULE_ENUMS else ""
    return faction_mask, space_group_mask, runtime_effect_flags, special_rule


def _get_json(url: str) -> Any:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.json()


def _flatten_text(value: str | None) -> str:
    if not value:
        return ""
    text = re.sub(r"<br\\s*/?>", "\n", value, flags=re.IGNORECASE)
    text = re.sub(r"</div\\s*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _ocr_image(image_url: str) -> str:
    response = requests.get(image_url, timeout=30)
    response.raise_for_status()
    with tempfile.TemporaryDirectory() as tmpdir:
        image_path = Path(tmpdir) / "card.webp"
        processed_path = Path(tmpdir) / "card.png"
        image_path.write_bytes(response.content)

        image = Image.open(image_path).convert("L")
        width, height = image.size
        cropped = image.crop((0, int(height * 0.28), width, height))
        cropped = cropped.resize((cropped.width * 3, cropped.height * 3))
        cropped = ImageOps.autocontrast(cropped)
        cropped = cropped.filter(ImageFilter.SHARPEN)
        cropped = cropped.point(lambda px: 255 if px > 170 else 0)
        cropped.save(processed_path)

        proc = subprocess.run(
            ["tesseract", str(processed_path), "stdout", "--psm", "11"],
            check=True,
            capture_output=True,
            text=True,
        )
        text = proc.stdout.replace("\x0c", "").strip()
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


def _normalize_card(card_stub: dict[str, Any]) -> NormalizedCard:
    detail = _get_json(CARD_DETAIL_URL.format(card_id=card_stub["id"]))
    card = detail["card"]
    grouped = detail["groupedAttributes"]
    public_decks = detail.get("publicDecks", [])

    attributes: list[FlatAttribute] = []
    if isinstance(grouped, dict):
        for group_name in sorted(grouped):
            for entry in grouped[group_name]:
                attr = entry["attribute"]
                value = entry.get("value")
                attributes.append(
                    FlatAttribute(
                        group=group_name,
                        name=str(attr["name"]),
                        value=int(value) if value is not None else None,
                    )
                )

    description_text = _flatten_text(card.get("description"))
    image_path = str(card["fullImagePath"])
    ocr_text = ""
    if not description_text:
        ocr_text = _ocr_image(urljoin(SITE_ROOT, image_path))

    base_count = 0
    for deck in public_decks:
        if deck.get("slug") == "dune-imperium":
            base_count = int(deck["count"])
            break
    if base_count == 0:
        if card["type"] in ("leader", "location"):
            base_count = 1
        elif card["type"] == "other":
            base_count = MANUAL_BASE_COUNTS[str(card["name"])]
        else:
            raise ValueError(
                f"Missing base deck count for {card['name']} ({card['type']})."
            )
    base_count = BASE_COUNT_OVERRIDES.get(str(card["name"]), base_count)
    faction_mask, space_group_mask, runtime_effect_flags, special_rule = (
        _runtime_metadata(str(card["name"]), tuple(attributes))
    )

    return NormalizedCard(
        source_id=int(card["id"]),
        name=str(card["name"]),
        slug=str(card["slug"]),
        type=str(card["type"]),
        base_count=base_count,
        display_type=(
            None if card.get("displayType") in (None, "") else str(card["displayType"])
        ),
        expansion_name=str(card["expansionName"]),
        description_text=description_text,
        ocr_text=ocr_text,
        image_path=image_path,
        faction_mask=faction_mask,
        space_group_mask=space_group_mask,
        runtime_effect_flags=runtime_effect_flags,
        special_rule=special_rule,
        attributes=tuple(attributes),
    )


def _load_base_cards() -> list[NormalizedCard]:
    all_cards = _get_json(BASE_LIST_URL)
    base_cards = [
        card
        for card in all_cards
        if card["expansionName"] == BASE_EXPANSION
    ]
    normalized = [_normalize_card(card) for card in sorted(base_cards, key=lambda c: c["id"])]

    type_counts = Counter(card.type for card in normalized)
    if dict(type_counts) != EXPECTED_TYPE_COUNTS:
        raise ValueError(
            f"Unexpected base-set counts: {dict(type_counts)} != {EXPECTED_TYPE_COUNTS}"
        )
    return normalized


def _card_type_enum(card_type: str) -> str:
    return {
        "imperium": "CardType::kImperium",
        "intrigue": "CardType::kIntrigue",
        "leader": "CardType::kLeader",
        "conflict": "CardType::kConflict",
        "location": "CardType::kLocation",
        "other": "CardType::kOther",
    }[card_type]


def _c_string(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace("\"", "\\\"")
        .replace("\n", "\\n")
    )
    return f"\"{escaped}\""


def _write_json(cards: list[NormalizedCard]) -> None:
    payload = {
        "source": BASE_LIST_URL,
        "expansion": BASE_EXPANSION,
        "type_counts": dict(Counter(card.type for card in cards)),
        "cards": [
            {
                "source_id": card.source_id,
                "name": card.name,
                "slug": card.slug,
                "type": card.type,
                "base_count": card.base_count,
                "display_type": card.display_type,
                "expansion_name": card.expansion_name,
                "description_text": card.description_text,
                "ocr_text": card.ocr_text,
                "image_path": card.image_path,
                "faction_mask": card.faction_mask,
                "space_group_mask": card.space_group_mask,
                "runtime_effect_flags": card.runtime_effect_flags,
                "special_rule": card.special_rule,
                "attributes": [
                    dataclasses.asdict(attribute) for attribute in card.attributes
                ],
            }
            for card in cards
        ],
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n")


def _write_cc(cards: list[NormalizedCard]) -> None:
    attributes: list[FlatAttribute] = []
    card_rows: list[str] = []
    for card in cards:
        offset = len(attributes)
        attributes.extend(card.attributes)
        card_rows.append(
            "  {"
            f"{card.source_id}, "
            f"{_c_string(card.name)}, "
            f"{_c_string(card.slug)}, "
            f"{_card_type_enum(card.type)}, "
            f"{card.base_count}, "
            f"{'nullptr' if card.display_type is None else _c_string(card.display_type)}, "
            f"{_c_string(card.expansion_name)}, "
            f"{'nullptr' if not card.description_text else _c_string(card.description_text)}, "
            f"{'nullptr' if not card.ocr_text else _c_string(card.ocr_text)}, "
            f"{_c_string(card.image_path)}, "
            f"{card.faction_mask}, "
            f"{card.space_group_mask}, "
            f"{card.runtime_effect_flags}, "
            f"{SPECIAL_RULE_ENUMS[card.special_rule]}, "
            f"{offset}, "
            f"{len(card.attributes)}"
            "},"
        )

    attr_rows = []
    for attribute in attributes:
        attr_rows.append(
            "  {"
            f"{_c_string(attribute.group)}, "
            f"{_c_string(attribute.name)}, "
            f"{0 if attribute.value is None else attribute.value}, "
            f"{'false' if attribute.value is None else 'true'}"
            "},"
        )

    contents = f"""// Copyright 2026 DeepMind Technologies Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// AUTO-GENERATED by generate_base_data.py. Do not edit by hand.

#include "open_spiel/games/dune_imperium/base_game_cards.h"

namespace open_spiel {{
namespace dune_imperium {{

extern const int kNumBaseGameCards = {len(cards)};
extern const int kNumBaseGameAttributes = {len(attributes)};

extern const RawCardRecord kBaseGameCards[] = {{
{os.linesep.join(card_rows)}
}};

extern const FlatAttribute kBaseGameAttributes[] = {{
{os.linesep.join(attr_rows)}
}};

}}  // namespace dune_imperium
}}  // namespace open_spiel
"""
    CC_OUT.write_text(contents)


def main() -> None:
    cards = _load_base_cards()
    _write_json(cards)
    _write_cc(cards)
    print(f"Wrote {JSON_OUT}")
    print(f"Wrote {CC_OUT}")


if __name__ == "__main__":
    main()
