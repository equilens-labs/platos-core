#!/usr/bin/env python3
"""Phase 3 Track 3B-2 (PC-03): 2-Hop Compositional Bridge-Entity Reasoning Through Plato's Core.

Hardened Phase 3 2-hop factual bridge protocol:
  - 20 countries x 15 clean, unambiguous entities (300 entities / 600 prompts):
      * 0 name-leaking entities (programmatically asserted against country, capital, language, aliases).
      * Explicit `in_capital` tag: 253 non-capital entities form the pre-declared PRIMARY set (eliminating
        1-hop entity->city shortcuts on `capital`); 47 capital entities reported separately as a contrast.
      * Near-duplicate entities share a `group_id` and never split across train/val/test.
      * CounterFact `subj_norm` overlap audit tags every entity `in_cf_train` for strictly-unseen stratification.
  - Verified bridge knowledge & rich outcome accounting:
      * Donors must natively recall BOTH relations (`capital` & `language`) for the entity.
      * Answer alias sets (`Chinese`/`Mandarin`, `New Delhi`/`Delhi`) + first-token vs full-string accuracy.
      * Tracks 6 mutually exclusive outcomes: `flip`, `retain`, `donor_answer`, `other_country`, `collapse`, `other`.
  - Translators, splits, controls & stats:
      * Single pre-declared primary gate: task-re-centred zero-shot `R_facts_rc` (full-rank) at `entity_hop1`
        on the clean non-capital (`in_capital == False`) subset, with Holm-Bonferroni across 4 pairs and
        PASS / PARTIAL / BOUNDARY encoded in-script.
      * Cached CounterFact fits across sites; both raw `R_facts` and task-re-centred `R_facts_rc` evaluated.
      * Span-preserving 5-seed Haar null (`random_span_preserving_map` & `random_pca_span_map`) evaluated at
        both `R_facts` layer `flb` and `R_2hop` layer `best_lb`, plus validated target-disjoint shuffled-donor.
      * Dedicated country-disjoint unseen-bridge split (`14 train / 3 val / 3 test` countries) for `R_2hop`
        at `bridge_tok`, alongside the primary `entity-disjoint (bridge-seen)` split.
      * Capped at 1 pair per recipient test row + two-way entity-clustered bootstrap 95% CI & p-value.
      * Consistent recall-filtered train policy, mKNN layer control, per-pair JSON checkpointing, provenance.
"""
from __future__ import annotations

import os
os.environ["HF_HUB_OFFLINE"] = "1"

import argparse
import gc
import hashlib
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

_EXP_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _EXP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from platos_core.platos_key_math import (
    compute_mknn,
    filter_norm_outliers,
    fit_pca_procrustes,
    fit_procrustes,
    fit_ridge_affine_sweep,
    holm_bonferroni,
    random_pca_span_map,
    random_span_preserving_map,
    recenter_pca_procrustes_map,
    recenter_procrustes_map,
    two_way_cluster_bootstrap_diff,
)
from wf24_platos_key_phase1 import (
    find_subject_final_token,
    greedy_generate_from_prefill,
    is_collapsed,
    matches_target,
)

MODELS = ["llama31-8b", "mistral-7b-v03", "qwen25-7b"]
PAIRS = [
    ("mistral-7b-v03", "llama31-8b"),
    ("llama31-8b", "qwen25-7b"),
    ("qwen25-7b", "llama31-8b"),
    ("qwen25-7b", "mistral-7b-v03"),
]

SCAN_LAYERS = {
    "qwen25-7b": [6, 8, 10, 12, 14, 16, 18, 20, 22, 24],
    "llama31-8b": [5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25],
    "mistral-7b-v03": [5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25],
}
NUM_LAYERS = {"qwen25-7b": 28, "llama31-8b": 32, "mistral-7b-v03": 32}
P1_OVERLAP_LAYERS = {
    "qwen25-7b": [6, 8, 10, 12, 14, 16],
    "llama31-8b": [5, 7, 9, 11, 13, 15, 17],
    "mistral-7b-v03": [5, 7, 9, 11, 13, 15, 17],
}
PCA_KS = [16, 32, 64, 128, 256]

# Answer aliases so valid answers like "Mandarin" or "Delhi" are never undercounted
ANSWER_ALIASES: dict[str, list[str]] = {
    "Chinese": ["Chinese", "Mandarin"],
    "New Delhi": ["New Delhi", "Delhi"],
}

# Fixed 2-shot format exemplars strictly OUTSIDE the 20-country KG (Australia/Canada; Canberra/English)
# Prevents Qwen2.5-7B base from emitting fill-in-the-blank templates (" ____\nA. Tokyo") on 0-shot prompts.
FEWSHOT_TWOHOP = (
    "The capital of the country where Sydney is located is Canberra.\n"
    "The official language of the country where Toronto is located is English.\n"
)

# Each entity tuple: (entity_name, in_capital: bool, optional_group_id_or_None)
COUNTRY_KG: dict[str, dict] = {
    "France": {
        "capital": "Paris", "language": "French",
        "entities": [
            ("Marseille", False, None), ("Lyon", False, None), ("Bordeaux", False, None),
            ("Toulouse", False, None), ("Strasbourg", False, None), ("Nantes", False, None),
            ("Lille", False, None), ("Montpellier", False, None), ("Mont-Saint-Michel", False, None),
            ("Chateau de Chambord", False, None), ("Michelin", False, None),
            ("the Eiffel Tower", True, None), ("the Louvre", True, None),
            ("Notre-Dame Cathedral", True, None), ("the Sorbonne", True, None),
        ],
    },
    "Japan": {
        "capital": "Tokyo", "language": "Japanese",
        "entities": [
            ("Mount Fuji", False, None), ("Kyoto", False, None), ("Osaka", False, None),
            ("Hiroshima", False, None), ("Yokohama", False, None), ("Sapporo", False, None),
            ("Nagoya", False, None), ("Okinawa", False, None), ("Fukuoka", False, None),
            ("Toyota", False, None), ("Nintendo", False, None), ("Panasonic", False, None),
            ("Sony", True, None), ("Honda", True, None), ("Shibuya Crossing", True, None),
        ],
    },
    "Germany": {
        "capital": "Berlin", "language": "German",
        "entities": [
            ("Neuschwanstein Castle", False, None), ("Munich", False, None), ("Hamburg", False, None),
            ("Frankfurt", False, None), ("Cologne", False, None), ("Stuttgart", False, None),
            ("Dresden", False, None), ("Leipzig", False, None), ("BMW", False, None),
            ("Volkswagen", False, None), ("Mercedes-Benz", False, None), ("Adidas", False, None),
            ("Porsche", False, None), ("the Brandenburg Gate", True, None), ("the Reichstag", True, None),
        ],
    },
    "Italy": {
        "capital": "Rome", "language": "Italian",
        "entities": [
            ("the Leaning Tower of Pisa", False, None), ("Venice", False, None), ("Milan", False, None),
            ("Florence", False, None), ("Naples", False, None), ("Turin", False, None),
            ("Bologna", False, None), ("Sicily", False, None), ("Pompeii", False, None),
            ("Ferrari", False, None), ("Lamborghini", False, None), ("Fiat", False, None),
            ("Prada", False, None), ("the Colosseum", True, None), ("the Trevi Fountain", True, None),
        ],
    },
    "Spain": {
        "capital": "Madrid", "language": "Spanish",
        "entities": [
            ("the Sagrada Familia", False, None), ("the Alhambra", False, None),
            ("Barcelona", False, "es_bcn"), ("FC Barcelona", False, "es_bcn"),
            ("Seville", False, None), ("Valencia", False, None), ("Bilbao", False, None),
            ("Granada", False, None), ("Malaga", False, None), ("Ibiza", False, None),
            ("Zara", False, None), ("the Guggenheim Museum Bilbao", False, None), ("Cordoba", False, None),
            ("the Prado Museum", True, None), ("Retiro Park", True, None),
        ],
    },
    "Russia": {
        "capital": "Moscow", "language": "Russian",
        "entities": [
            ("the Hermitage Museum", False, None), ("Saint Petersburg", False, None),
            ("Novosibirsk", False, None), ("Vladivostok", False, None), ("Siberia", False, None),
            ("Lake Baikal", False, None), ("Volgograd", False, None), ("Kazan", False, None),
            ("Yekaterinburg", False, None), ("Sochi", False, None), ("Gazprom", False, None),
            ("Lada", False, None), ("the Kremlin", True, None), ("Red Square", True, None),
            ("the Bolshoi Theatre", True, None),
        ],
    },
    "China": {
        "capital": "Beijing", "language": "Chinese",
        "entities": [
            ("the Terracotta Army", False, None), ("Shanghai", False, None), ("Guangzhou", False, None),
            ("Shenzhen", False, None), ("Chengdu", False, None), ("Wuhan", False, None),
            ("Hangzhou", False, None), ("Nanjing", False, None), ("Chongqing", False, None),
            ("Xi'an", False, None), ("Alibaba", False, None), ("Huawei", False, None),
            ("Tencent", False, None), ("the Forbidden City", True, None), ("the Summer Palace", True, None),
        ],
    },
    "South Korea": {
        "capital": "Seoul", "language": "Korean",
        "entities": [
            ("Busan", False, None), ("Incheon", False, None), ("Daegu", False, None),
            ("Jeju Island", False, None), ("Gwangju", False, None), ("Daejeon", False, None),
            ("Ulsan", False, None), ("Suwon", False, None), ("Samsung", False, None),
            ("SK Hynix", False, None), ("POSCO", False, None), ("Naver", False, None),
            ("Gyeongbokgung Palace", True, None), ("Hyundai", True, None), ("LG Electronics", True, None),
        ],
    },
    "Greece": {
        "capital": "Athens", "language": "Greek",
        "entities": [
            ("Mount Olympus", False, None), ("Santorini", False, None),
            ("Crete", False, "gr_crete"), ("Heraklion", False, "gr_crete"),
            ("Rhodes", False, None), ("Mykonos", False, None), ("Thessaloniki", False, None),
            ("Sparta", False, None), ("Corfu", False, None), ("Patras", False, None),
            ("Meteora", False, None), ("Knossos", False, None), ("Zakynthos", False, None),
            ("the Parthenon", True, "gr_acrop"), ("the Acropolis", True, "gr_acrop"),
        ],
    },
    "Sweden": {
        "capital": "Stockholm", "language": "Swedish",
        "entities": [
            ("Gothenburg", False, None), ("Malmo", False, None),
            ("Uppsala", False, "se_upp"), ("Uppsala University", False, "se_upp"),
            ("Lund", False, None), ("Kiruna", False, None), ("Volvo", False, None),
            ("Saab", False, None), ("IKEA", False, None), ("Koenigsegg", False, None),
            ("Gotland", False, None), ("Linkoping", False, None),
            ("Spotify", True, None), ("the Nobel Prize Museum", True, None), ("Skansen", True, None),
        ],
    },
    "Norway": {
        "capital": "Oslo", "language": "Norwegian",
        "entities": [
            ("Bergen", False, None), ("Trondheim", False, None), ("Tromso", False, None),
            ("Stavanger", False, None), ("Lofoten", False, None), ("Geirangerfjord", False, None),
            ("Svalbard", False, None), ("Kristiansand", False, None), ("Alesund", False, None),
            ("Narvik", False, None), ("Equinor", False, None), ("Pulpit Rock", False, None),
            ("Bodo", False, None), ("the Viking Ship Museum", True, None), ("the Munch Museum", True, None),
        ],
    },
    "Poland": {
        "capital": "Warsaw", "language": "Polish",
        "entities": [
            ("Krakow", False, None), ("Gdansk", False, None), ("Wroclaw", False, None),
            ("Poznan", False, None), ("Lodz", False, None), ("Lublin", False, None),
            ("Szczecin", False, None), ("Wawel Castle", False, None), ("Wieliczka Salt Mine", False, None),
            ("Zakopane", False, None), ("Jagiellonian University", False, None), ("Katowice", False, None),
            ("Torun", False, None), ("CD Projekt", True, None), ("Wilanow Palace", True, None),
        ],
    },
    "Portugal": {
        "capital": "Lisbon", "language": "Portuguese",
        "entities": [
            ("Porto", False, "pt_porto"), ("FC Porto", False, "pt_porto"),
            ("Coimbra", False, "pt_coimbra"), ("University of Coimbra", False, "pt_coimbra"),
            ("Faro", False, None), ("Braga", False, None), ("Madeira", False, None),
            ("the Azores", False, None), ("Sintra", False, None), ("Algarve", False, None),
            ("Pena Palace", False, None), ("Evora", False, None), ("Aveiro", False, None),
            ("Belem Tower", True, None), ("SL Benfica", True, None),
        ],
    },
    "Thailand": {
        "capital": "Bangkok", "language": "Thai",
        "entities": [
            ("Chiang Mai", False, None), ("Phuket", False, None), ("Pattaya", False, None),
            ("Ayutthaya", False, None), ("Krabi", False, None), ("Koh Samui", False, None),
            ("Chiang Rai", False, None), ("Phi Phi Islands", False, None), ("Hat Yai", False, None),
            ("Hua Hin", False, None), ("Koh Tao", False, None), ("Kanchanaburi", False, None),
            ("the Grand Palace", True, None), ("Wat Arun", True, None), ("Wat Pho", True, None),
        ],
    },
    "Vietnam": {
        "capital": "Hanoi", "language": "Vietnamese",
        "entities": [
            ("Ho Chi Minh City", False, "vn_hcmc"), ("Saigon", False, "vn_hcmc"),
            ("Da Nang", False, None), ("Ha Long Bay", False, None), ("Hoi An", False, None),
            ("Nha Trang", False, None), ("Phu Quoc", False, None), ("Can Tho", False, None),
            ("Sapa", False, None), ("Mekong Delta", False, None), ("Hai Phong", False, None),
            ("VinFast", False, None), ("Da Lat", False, None),
            ("Hoan Kiem Lake", True, None), ("the Temple of Literature", True, None),
        ],
    },
    "Turkey": {
        "capital": "Ankara", "language": "Turkish",
        "entities": [
            ("Istanbul", False, None), ("Hagia Sophia", False, None), ("the Blue Mosque", False, None),
            ("Cappadocia", False, None), ("Izmir", False, None), ("Antalya", False, None),
            ("Bursa", False, None), ("Ephesus", False, None), ("Pamukkale", False, None),
            ("Bodrum", False, None), ("Topkapi Palace", False, None), ("Konya", False, None),
            ("Trabzon", False, None), ("Gobekli Tepe", False, None), ("Anitkabir", True, None),
        ],
    },
    "Egypt": {
        "capital": "Cairo", "language": "Arabic",
        "entities": [
            ("the Great Pyramid of Giza", False, "eg_giza"), ("Giza", False, "eg_giza"),
            ("the Great Sphinx", False, "eg_giza"), ("Alexandria", False, None),
            ("Luxor", False, None), ("Aswan", False, None), ("the Valley of the Kings", False, None),
            ("Karnak Temple", False, None), ("the Suez Canal", False, None), ("Sharm El Sheikh", False, None),
            ("Abu Simbel", False, None), ("Port Said", False, None), ("Hurghada", False, None),
            ("Al-Azhar University", True, None), ("Tahrir Square", True, None),
        ],
    },
    "Netherlands": {
        "capital": "Amsterdam", "language": "Dutch",
        "entities": [
            ("Rotterdam", False, None), ("The Hague", False, None), ("Utrecht", False, None),
            ("Eindhoven", False, None), ("Maastricht", False, None), ("Delft", False, None),
            ("Leiden", False, None), ("Keukenhof", False, None), ("ASML", False, None),
            ("Groningen", False, None), ("Kinderdijk", False, None), ("Haarlem", False, None),
            ("the Rijksmuseum", True, None), ("the Van Gogh Museum", True, None),
            ("the Anne Frank House", True, None),
        ],
    },
    "India": {
        "capital": "New Delhi", "language": "Hindi",
        "entities": [
            ("the Taj Mahal", False, None), ("Mumbai", False, None), ("Bangalore", False, None),
            ("Kolkata", False, None), ("Chennai", False, None), ("Hyderabad", False, None),
            ("Jaipur", False, None), ("Varanasi", False, None), ("Agra", False, None),
            ("Goa", False, None), ("Pune", False, None), ("Tata Motors", False, None),
            ("Infosys", False, None), ("the Red Fort", True, None), ("Qutub Minar", True, None),
        ],
    },
    "Mexico": {
        "capital": "Mexico City", "language": "Spanish",
        "entities": [
            ("Chichen Itza", False, None), ("Teotihuacan", False, None), ("Cancun", False, None),
            ("Guadalajara", False, None), ("Monterrey", False, None), ("Tijuana", False, None),
            ("Acapulco", False, None), ("Oaxaca", False, None), ("Puebla", False, None),
            ("Yucatan Peninsula", False, None), ("Cabo San Lucas", False, None), ("Tulum", False, None),
            ("Merida", False, None), ("Chapultepec Castle", True, None), ("the Zocalo", True, None),
        ],
    },
}


def det_seed(base: int, *parts) -> int:
    h = hashlib.sha256((f"{base}|" + "|".join(str(p) for p in parts)).encode()).digest()
    return int.from_bytes(h[:4], "little")


def norm_entity(s: str) -> str:
    s = s.strip().lower()
    if s.startswith("the "):
        s = s[4:]
    return re.sub(r"\s+", " ", s)


def get_aliases(target: str) -> list[str]:
    return ANSWER_ALIASES.get(target, [target])


def matches_any_alias(gen: str, target: str) -> bool:
    return any(matches_target(gen, al) for al in get_aliases(target))


def get_provenance(models_root: str) -> dict:
    git_hash = "unknown"
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        pass
    gpu_temp = None
    try:
        gpu_temp = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        pass
    model_info = {}
    for m in MODELS:
        cfg_p = Path(models_root) / m / "config.json"
        if cfg_p.exists():
            cfg = json.loads(cfg_p.read_text())
            model_info[m] = {
                "path": str(Path(models_root) / m),
                "arch": cfg.get("architectures"),
                "hidden_size": cfg.get("hidden_size"),
                "num_layers": cfg.get("num_hidden_layers"),
                "config_sha256": hashlib.sha256(cfg_p.read_bytes()).hexdigest()[:16],
            }
    from platos_core import platos_key_math as _pkm
    math_p = Path(_pkm.__file__).resolve()
    return {
        "argv": sys.argv,
        "git_hash": git_hash,
        "script_path": Path(__file__).name,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "math_lib_sha256": hashlib.sha256(math_p.read_bytes()).hexdigest() if math_p.exists() else None,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu_temp_c": gpu_temp,
        "models": model_info,
    }


def build_twohop_dataset(seed: int = 20261205, cf_train_subjs: set[str] | None = None) -> tuple[list[dict], dict[str, str]]:
    """Build 600 2-hop prompts (300 unique clean entities x 2 relations), with:
      - Zero name leakage asserted against country, capital, language, and aliases.
      - Group-respecting entity-disjoint split (`split`: 60/20/20 per country, near-duplicates kept together).
      - Country-disjoint unseen-bridge split (`country_split`: 14 train / 3 val / 3 test countries).
      - `in_capital` and `in_cf_train` flags per row.
    """
    rng = random.Random(seed)
    countries = sorted(COUNTRY_KG.keys())
    c_shuf = list(countries)
    rng.shuffle(c_shuf)
    country_split_map = {
        c: ("train" if i < 14 else ("val" if i < 17 else "test"))
        for i, c in enumerate(c_shuf)
    }

    rows = []
    idx = 0
    all_ents_seen = set()
    for country in countries:
        info = COUNTRY_KG[country]
        raw_ents = list(info["entities"])
        assert len(raw_ents) == 15, f"{country} has {len(raw_ents)} != 15 entities"
        # Programmatic B2 leakage check
        forbidden = [country.lower(), info["capital"].lower(), info["language"].lower()]
        for al in get_aliases(info["capital"]) + get_aliases(info["language"]):
            forbidden.append(al.lower())
        for ename, _, _ in raw_ents:
            assert ename not in all_ents_seen, f"Duplicate entity: {ename}"
            all_ents_seen.add(ename)
            el = ename.lower()
            for tok_bad in forbidden:
                assert tok_bad not in el, f"Name leak: {ename!r} contains {tok_bad!r} ({country})"

        # Group-respecting split per country (~9 train / ~3 val / ~3 test; groups never split!)
        groups: dict[str, list[tuple[str, bool]]] = {}
        for ename, in_cap, gid in raw_ents:
            gkey = gid if gid is not None else f"s_{ename}"
            groups.setdefault(gkey, []).append((ename, in_cap))
        gkeys = list(groups.keys())
        rng.shuffle(gkeys)
        # Assign whole groups greedily to approach 9 / 3 / 3 entities per country
        split_of_ent: dict[str, str] = {}
        counts = {"train": 0, "val": 0, "test": 0}
        targets = {"train": 9, "val": 3, "test": 3}
        # Sort larger groups first so they pack cleanly
        gkeys.sort(key=lambda g: -len(groups[g]))
        for gkey in gkeys:
            sz = len(groups[gkey])
            # Pick split with largest remaining deficit
            best_sp = max(("train", "val", "test"), key=lambda sp: (targets[sp] - counts[sp], sp == "train"))
            for ename, _ in groups[gkey]:
                split_of_ent[ename] = best_sp
            counts[best_sp] += sz

        for ename, in_cap, gid in raw_ents:
            sp = split_of_ent[ename]
            in_cf = (norm_entity(ename) in cf_train_subjs) if cf_train_subjs is not None else False
            gkey = gid if gid is not None else f"s_{ename}"
            for rel, prefix, target in [
                ("capital", "The capital of the country where ", info["capital"]),
                ("language", "The official language of the country where ", info["language"]),
            ]:
                prompt = f"{FEWSHOT_TWOHOP}{prefix}{ename} is located is"
                e_start = len(FEWSHOT_TWOHOP) + len(prefix)
                e_end = e_start + len(ename)
                assert prompt[e_start:e_end] == ename
                b_word = "located"
                b_start = prompt.rindex(b_word)
                b_end = b_start + len(b_word)
                assert prompt[b_start:b_end] == b_word
                rows.append({
                    "id": f"th_{idx:04d}",
                    "split": sp,
                    "country_split": country_split_map[country],
                    "entity": ename,
                    "group_id": gkey,
                    "in_capital": bool(in_cap),
                    "in_cf_train": bool(in_cf),
                    "country": country,
                    "relation": rel,
                    "target": target,
                    "prompt": prompt,
                    "e_char_start": e_start,
                    "e_char_end": e_end,
                    "b_char_start": b_start,
                    "b_char_end": b_end,
                })
                idx += 1

    # Assert 0 entity & 0 group overlap across entity-disjoint splits
    for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
        g1 = {r["group_id"] for r in rows if r["split"] == s1}
        g2 = {r["group_id"] for r in rows if r["split"] == s2}
        assert len(g1 & g2) == 0, f"Group leakage between {s1} and {s2}"
    return rows, country_split_map


def locate_twohop_tokens(tokenizer, row: dict) -> tuple[list[int], int, int, bool]:
    """Return (input_ids, entity_last_tok_idx, bridge_located_tok_idx, ok)."""
    ids_e, e_idx, ok_e = find_subject_final_token(tokenizer, row["prompt"], row["e_char_start"], row["e_char_end"])
    enc = tokenizer(row["prompt"], return_offsets_mapping=True, add_special_tokens=True)
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    bs, be = row["b_char_start"], row["b_char_end"]
    b_hits = [i for i, (s, e) in enumerate(offsets) if e > s and s < be and e > bs]
    b_idx = b_hits[-1] if b_hits else -1
    ok = ok_e and (ids == ids_e) and (e_idx > 0) and (b_idx > e_idx)
    return ids, e_idx, b_idx, ok


def build_twohop_swap_pairs(
    rows: list[dict],
    donor_indices: list[int],
    recip_indices: list[int],
    max_pairs: int,
    seed: int,
) -> list[tuple[int, int, str]]:
    """Build cross-relation 2-hop swap pairs (donor_idx, recip_idx, expected_compositional_target).
    STRICTLY capped at 1 pair per recipient row (eliminates pseudo-replication!).
    """
    rng = random.Random(seed)
    r_pool = list(recip_indices)
    rng.shuffle(r_pool)
    pairs = []
    for r_i in r_pool:
        rr = rows[r_i]
        rel_r = rr["relation"]
        cands = []
        for d_i in donor_indices:
            if d_i == r_i:
                continue
            dr = rows[d_i]
            if dr["relation"] == rel_r or dr["country"] == rr["country"]:
                continue
            exp = COUNTRY_KG[dr["country"]][rel_r]
            # Expected must differ from BOTH recipient native answer AND donor native answer (incl. aliases!)
            if exp.lower() != rr["target"].lower() and exp.lower() != dr["target"].lower():
                cands.append((d_i, exp))
        if cands:
            d_i, exp = rng.choice(cands)
            pairs.append((d_i, r_i, exp))
            if len(pairs) >= max_pairs:
                break
    return pairs


def build_validated_twohop_shuf_donors(
    rows: list[dict],
    pairs: list[tuple[int, int, str]],
    donor_pool: list[int],
    seed: int,
) -> list[int]:
    """Strictly validated target-disjoint shuffled-donor control (asserts disjointness on every item)."""
    rng = random.Random(seed)
    shuf = []
    for d_i, r_i, exp in pairs:
        rr = rows[r_i]
        rel_r = rr["relation"]
        cands = []
        for cand in donor_pool:
            if cand == d_i:
                continue
            dc = rows[cand]
            if dc["relation"] != rows[d_i]["relation"]:
                continue
            cand_ans = COUNTRY_KG[dc["country"]][rel_r]
            if cand_ans.lower() != exp.lower() and cand_ans.lower() != rr["target"].lower():
                cands.append(cand)
        assert cands, f"No valid shuffled donor for recip={r_i}, exp={exp}"
        shuf.append(rng.choice(cands))
    return shuf


def extract_twohop_model(
    model,
    tokenizer,
    rows: list[dict],
    layers: list[int],
    batch_size: int = 32,
) -> dict:
    """Extract FP16 activations at BOTH `entity_hop1` and `bridge_tok`, plus standalone recall (full & first-tok)."""
    d_model = model.config.hidden_size
    tok_ids, e_idx, b_idx, valid = [], [], [], []
    for r in rows:
        ids, ei, bi, ok = locate_twohop_tokens(tokenizer, r)
        tok_ids.append(ids)
        e_idx.append(ei)
        b_idx.append(bi)
        valid.append(ok)

    valid_indices = [i for i, ok in enumerate(valid) if ok]
    valid_indices.sort(key=lambda i: len(tok_ids[i]))

    acts_ent = {L: np.zeros((len(rows), d_model), dtype=np.float16) for L in layers}
    acts_brg = {L: np.zeros((len(rows), d_model), dtype=np.float16) for L in layers}
    recalled = [False] * len(rows)
    recalled_first_tok = [False] * len(rows)

    hook_state = {"ecols": None, "bcols": None, "indices": None, "fired": set()}
    handles = []
    for L in layers:
        def make_hook(li: int):
            def fn(module, inputs, output):
                h = output[0] if isinstance(output, tuple) else output
                if h.shape[1] <= 1:
                    return
                b_i = torch.arange(h.shape[0], device=h.device)
                acts_ent[li][hook_state["indices"]] = h[b_i, hook_state["ecols"], :].detach().to(dtype=torch.float16).cpu().numpy()
                acts_brg[li][hook_state["indices"]] = h[b_i, hook_state["bcols"], :].detach().to(dtype=torch.float16).cpu().numpy()
                hook_state["fired"].add(li)
            return fn
        handles.append(model.model.layers[L].register_forward_hook(make_hook(L)))

    pad_id = tokenizer.pad_token_id
    try:
        with torch.inference_mode():
            for start in range(0, len(valid_indices), batch_size):
                bi_rows = valid_indices[start:start + batch_size]
                max_len = max(len(tok_ids[i]) for i in bi_rows)
                inp = torch.full((len(bi_rows), max_len), pad_id, dtype=torch.long)
                mask = torch.zeros((len(bi_rows), max_len), dtype=torch.long)
                ecols = torch.zeros(len(bi_rows), dtype=torch.long)
                bcols = torch.zeros(len(bi_rows), dtype=torch.long)
                for bi, r_i in enumerate(bi_rows):
                    ids = tok_ids[r_i]
                    pl = max_len - len(ids)
                    inp[bi, pl:] = torch.tensor(ids, dtype=torch.long)
                    mask[bi, pl:] = 1
                    ecols[bi] = pl + e_idx[r_i]
                    bcols[bi] = pl + b_idx[r_i]
                hook_state["ecols"] = ecols.to("cuda:0")
                hook_state["bcols"] = bcols.to("cuda:0")
                hook_state["indices"] = bi_rows
                hook_state["fired"] = set()
                gen_ids = greedy_generate_from_prefill(model, inp.to("cuda:0"), mask.to("cuda:0"), max_new_tokens=6)
                assert len(hook_state["fired"]) == len(layers)
                decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                for bi, r_i in enumerate(bi_rows):
                    tgt = rows[r_i]["target"]
                    if matches_any_alias(decoded[bi], tgt):
                        recalled[r_i] = True
                    t0_txt = tokenizer.decode([gen_ids[bi, 0].item()], skip_special_tokens=True).strip().lower()
                    if any(al.lower().startswith(t0_txt) and len(t0_txt) >= 2 for al in get_aliases(tgt)):
                        recalled_first_tok[r_i] = True
    finally:
        for h in handles:
            h.remove()

    # Compute entity-level "recalls BOTH relations" flag (M8 verified bridge knowledge!)
    ent_rel_rec: dict[str, dict[str, bool]] = {}
    for i, r in enumerate(rows):
        ent_rel_rec.setdefault(r["entity"], {})[r["relation"]] = bool(recalled[i])
    recalled_both = [
        bool(ent_rel_rec[r["entity"]].get("capital", False) and ent_rel_rec[r["entity"]].get("language", False))
        for r in rows
    ]
    return {
        "acts_ent": acts_ent,
        "acts_brg": acts_brg,
        "tok_ids": tok_ids,
        "e_idx": e_idx,
        "b_idx": b_idx,
        "valid": valid,
        "recalled": recalled,
        "recalled_first_tok": recalled_first_tok,
        "recalled_both": recalled_both,
        "ent_rel_rec": ent_rel_rec,
        "recall_rate": sum(recalled) / max(len(valid_indices), 1),
        "recall_both_rate": sum(recalled_both) / max(len(valid_indices), 1),
    }


def run_twohop_patch_eval(
    model,
    tokenizer,
    rows: list[dict],
    tok_ids_list: list[list[int]],
    tok_idx_list: list[int],
    pairs: list[tuple[int, int, str]],
    layer_b: int | None,
    patch_vectors: np.ndarray | None,
    batch_size: int = 32,
) -> tuple[dict, list[bool]]:
    """Prefill residual patch + 6-outcome accounting: flip, retain, donor_answer, other_country, collapse, other."""
    all_country_ans = set()
    for info in COUNTRY_KG.values():
        for k in ("capital", "language"):
            for al in get_aliases(info[k]):
                all_country_ans.add(al)

    pad_id = tokenizer.pad_token_id
    patch_state = {"cols": None, "vecs": None, "fired": False}
    handle = None
    if layer_b is not None and patch_vectors is not None:
        def hook_fn(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            if h.shape[1] <= 1:
                return output
            h = h.clone()
            b_i = torch.arange(h.shape[0], device=h.device)
            h[b_i, patch_state["cols"], :] = patch_state["vecs"].to(dtype=h.dtype, device=h.device)
            patch_state["fired"] = True
            return (h,) + output[1:] if is_tuple else h
        handle = model.model.layers[layer_b].register_forward_hook(hook_fn)

    flips = flips_ft = retains = donor_ans = other_ctry = collapses = 0
    hits: list[bool] = []
    samples = []
    try:
        with torch.inference_mode():
            for start in range(0, len(pairs), batch_size):
                bp = pairs[start:start + batch_size]
                rec_indices = [r_i for _, r_i, _ in bp]
                max_len = max(len(tok_ids_list[r_i]) for r_i in rec_indices)
                inp = torch.full((len(bp), max_len), pad_id, dtype=torch.long)
                mask = torch.zeros((len(bp), max_len), dtype=torch.long)
                cols = torch.zeros(len(bp), dtype=torch.long)
                for bi, r_i in enumerate(rec_indices):
                    ids = tok_ids_list[r_i]
                    pl = max_len - len(ids)
                    inp[bi, pl:] = torch.tensor(ids, dtype=torch.long)
                    mask[bi, pl:] = 1
                    cols[bi] = pl + tok_idx_list[r_i]
                if handle is not None:
                    patch_state["cols"] = cols.to("cuda:0")
                    patch_state["vecs"] = torch.from_numpy(patch_vectors[start:start + len(bp)])
                    patch_state["fired"] = False
                gen_ids = greedy_generate_from_prefill(model, inp.to("cuda:0"), mask.to("cuda:0"), max_new_tokens=6)
                if handle is not None:
                    assert patch_state["fired"]
                decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                for bi, (d_i, r_i, exp) in enumerate(bp):
                    g = decoded[bi]
                    dr, rr = rows[d_i], rows[r_i]
                    is_flip = matches_any_alias(g, exp)
                    t0_txt = tokenizer.decode([gen_ids[bi, 0].item()], skip_special_tokens=True).strip().lower()
                    if any(al.lower().startswith(t0_txt) and len(t0_txt) >= 2 for al in get_aliases(exp)):
                        flips_ft += 1
                    is_ret = (not is_flip) and matches_any_alias(g, rr["target"])
                    is_da = (not is_flip) and (not is_ret) and matches_any_alias(g, dr["target"])
                    is_oc = (not is_flip) and (not is_ret) and (not is_da) and any(matches_target(g, ca) for ca in all_country_ans)
                    is_col = (not is_flip) and (not is_ret) and (not is_da) and (not is_oc) and is_collapsed(g)
                    hits.append(bool(is_flip))
                    if is_flip:
                        flips += 1
                        outcome = "flip"
                    elif is_ret:
                        retains += 1
                        outcome = "retain"
                    elif is_da:
                        donor_ans += 1
                        outcome = "donor_answer"
                    elif is_oc:
                        other_ctry += 1
                        outcome = "other_country"
                    elif is_col:
                        collapses += 1
                        outcome = "collapse"
                    else:
                        outcome = "other"
                    if len(samples) < 8:
                        samples.append({
                            "donor_entity": dr["entity"], "donor_country": dr["country"],
                            "donor_rel": dr["relation"], "donor_target": dr["target"],
                            "recip_entity": rr["entity"], "recip_country": rr["country"],
                            "recip_rel": rr["relation"], "recip_target": rr["target"],
                            "in_capital_d": dr["in_capital"], "in_cf_d": dr["in_cf_train"],
                            "expected": exp, "generated": g, "outcome": outcome,
                        })
    finally:
        if handle is not None:
            handle.remove()

    n = max(len(pairs), 1)
    return {
        "n": len(pairs),
        "flip_count": flips,
        "flip_rate": flips / n,
        "first_tok_flip_rate": flips_ft / n,
        "retain_rate": retains / n,
        "donor_answer_rate": donor_ans / n,
        "other_country_rate": other_ctry / n,
        "collapse_rate": collapses / n,
        "samples": samples,
    }, hits


def evaluate_3b2_primary_gate(
    flip_rate: float,
    self_at_lb: float,
    haar_stats: dict,
    shuf_rate: float,
    collapse_rate: float,
    p_holm: float,
) -> dict:
    if self_at_lb < 0.30:
        return {"verdict": "UNVALIDATED_LOW_SELF", "ratio_vs_self": 0.0, "p_holm": p_holm}
    ratio = flip_rate / max(self_at_lb, 1e-12)
    margin = float(haar_stats["diff"])
    ci_lo = float(haar_stats["ci95_lo"])
    is_pass = (
        ratio >= 0.50
        and margin >= 0.20
        and ci_lo > 0.0
        and p_holm < 0.05
        and shuf_rate <= 0.05
        and collapse_rate <= 0.02
    )
    is_partial = (
        (not is_pass)
        and ratio >= 0.25
        and margin >= 0.15
        and ci_lo > 0.0
        and collapse_rate <= 0.02
    )
    return {
        "verdict": "PASS" if is_pass else ("PARTIAL" if is_partial else "BOUNDARY"),
        "ratio_vs_self": round(ratio, 4),
        "margin_vs_haar5_sp": round(margin, 4),
        "ci95_lo_vs_haar5_sp": round(ci_lo, 4),
        "p_holm": round(float(p_holm), 6),
        "shuf_rate": round(shuf_rate, 4),
        "collapse_rate": round(collapse_rate, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-root", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "models"))
    ap.add_argument("--phase1-activations", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "activations"))
    ap.add_argument("--phase1-dataset", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "datasets/counterfact_prepared.jsonl"))
    ap.add_argument("--out-dir", default=os.path.join(os.environ.get("PLATOS_DATA_ROOT", "."), "reports/pc03_procedural_v2"))
    ap.add_argument("--haar-seeds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = get_provenance(args.models_root)

    # Load Phase 1 CounterFact subjects for overlap audit (M9)
    p1_rows = [json.loads(ln) for ln in Path(args.phase1_dataset).read_text().splitlines()]
    cf_train_subjs = {norm_entity(r.get("subject", r.get("subj_norm", ""))) for r in p1_rows if r.get("split") == "train"}

    rows, country_split_map = build_twohop_dataset(args.seed, cf_train_subjs=cf_train_subjs)
    ds_json = json.dumps({"rows": rows, "country_split": country_split_map}, sort_keys=True)
    ds_sha = hashlib.sha256(ds_json.encode()).hexdigest()
    (out_dir / "pc03_twohop_v2_dataset.json").write_text(ds_json)
    n_noncap = sum(1 for r in rows if not r["in_capital"]) // 2
    n_incf = sum(1 for r in rows if r["in_cf_train"]) // 2
    print(
        f"[3B-2 v2] Built 2-hop dataset: {len(rows)} rows (300 entities: {n_noncap} non-capital, "
        f"{300-n_noncap} capital; {n_incf} overlap CF-train), sha={ds_sha[:16]}",
        flush=True,
    )

    # Stage 1: Sequential extraction & standalone accuracy
    extracted = {}
    standalone = {}
    peak_vram = 0.0
    for m in MODELS:
        torch.cuda.reset_peak_memory_stats()
        mdir = Path(args.models_root) / m
        tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True, use_fast=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
        model.eval()
        prov["models"][m]["tokenizer_class"] = tok.__class__.__name__
        prov["models"][m]["vocab_size"] = len(tok)

        ext = extract_twohop_model(model, tok, rows, SCAN_LAYERS[m])
        extracted[m] = ext
        standalone[m] = {
            "overall_recall": round(ext["recall_rate"], 4),
            "both_relations_recall": round(ext["recall_both_rate"], 4),
            "first_tok_recall": round(sum(ext["recalled_first_tok"]) / len(rows), 4),
            "non_capital_both_recall": round(
                sum(ext["recalled_both"][i] for i, r in enumerate(rows) if not r["in_capital"])
                / max(sum(1 for r in rows if not r["in_capital"]), 1),
                4,
            ),
        }
        print(f"[3B-2 v2 extract {m:15s}] {standalone[m]}", flush=True)
        peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / (1024 ** 3))
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Load Phase 1 CounterFact activations + cache CounterFact R_facts fits across sites (Item 16)
    p1_root = Path(args.phase1_activations)
    p1_metas = {m: json.loads((p1_root / m / "meta.json").read_text()) for m in MODELS}
    p1_acts = {
        m: {L: torch.load(p1_root / m / f"layer_{L}.pt", map_location="cpu").numpy() for L in P1_OVERLAP_LAYERS[m]}
        for m in MODELS
    }
    rfacts_cache: dict[tuple[str, int, str, int], tuple] = {}

    def get_cached_rfacts(donor: str, la: int, recip: str, lb: int):
        ck = (donor, la, recip, lb)
        if ck not in rfacts_cache:
            p1_tr = [
                i for i, r in enumerate(p1_rows)
                if r["split"] == "train" and p1_metas[donor]["valid_span"][i] and p1_metas[recip]["valid_span"][i]
                and p1_metas[donor]["recalled"][i] and p1_metas[recip]["recalled"][i]
            ]
            xa = p1_acts[donor][la][p1_tr].astype(np.float64)
            xb = p1_acts[recip][lb][p1_tr].astype(np.float64)
            mo = filter_norm_outliers(xa, xb, max_med_ratio=5.0)
            pm_full = fit_procrustes(xa[mo], xb[mo])
            pm_k256 = fit_pca_procrustes(xa[mo], xb[mo], [256])[256]
            rfacts_cache[ck] = (pm_full, pm_k256)
        return rfacts_cache[ck]

    # Stage 2: Load each recipient ONCE, run global self-swap + all evaluations, checkpoint per pair
    global_self = {m: {} for m in MODELS}
    pair_reports: dict[str, dict] = {}
    ckpt_path = out_dir / "pc03_twohop_v2_report.json"

    def save_checkpoint(gates_summary: dict | None = None) -> None:
        rep = {
            "schema_version": "pc03_twohop_v2",
            "dataset_sha256": ds_sha,
            "country_split": country_split_map,
            "seed": args.seed,
            "haar_seeds": args.haar_seeds,
            "train_recall_filter_policy": "recalled_only_both_models",
            "peak_vram_gib": round(peak_vram, 2),
            "elapsed_s": round(time.time() - t0, 1),
            "provenance": prov,
            "standalone": standalone,
            "global_self": global_self,
            "pairs": pair_reports,
            "primary_gate": gates_summary or {},
        }
        ckpt_path.write_text(json.dumps(rep, indent=2))

    for recip in sorted({b for _, b in PAIRS}):
        torch.cuda.reset_peak_memory_stats()
        mdir = Path(args.models_root) / recip
        tok_b = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True, use_fast=True)
        if tok_b.pad_token_id is None:
            tok_b.pad_token = tok_b.eos_token
        tok_b.padding_side = "left"
        model_b = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
        model_b.eval()

        # Global best-layer self-swap on clean non-capital test rows per site
        ext_b = extracted[recip]
        for site in ("entity_hop1", "bridge_tok"):
            acts_b = ext_b["acts_ent"] if site == "entity_hop1" else ext_b["acts_brg"]
            tidx_b = ext_b["e_idx"] if site == "entity_hop1" else ext_b["b_idx"]
            va_nc = [i for i, r in enumerate(rows) if r["split"] == "val" and (not r["in_capital"]) and ext_b["recalled_both"][i]]
            te_nc = [i for i, r in enumerate(rows) if r["split"] == "test" and (not r["in_capital"]) and ext_b["recalled_both"][i]]
            vp = build_twohop_swap_pairs(rows, va_nc, va_nc, max_pairs=len(va_nc), seed=det_seed(args.seed, "gs_v", recip, site))
            tp = build_twohop_swap_pairs(rows, te_nc, te_nc, max_pairs=len(te_nc), seed=det_seed(args.seed, "gs_t", recip, site))
            best_L, best_v, vc = SCAN_LAYERS[recip][0], -1.0, {}
            for L in SCAN_LAYERS[recip]:
                rv, _ = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, vp, L, acts_b[L][[d for d, _, _ in vp]])
                vc[str(L)] = round(rv["flip_rate"], 4)
                if rv["flip_rate"] > best_v:
                    best_L, best_v = L, rv["flip_rate"]
            rt, _ = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp, best_L, acts_b[best_L][[d for d, _, _ in tp]])
            global_self[recip][site] = {
                "best_self_layer": best_L, "val_curve": vc,
                "test_n": rt["n"], "test_self_flip": round(rt["flip_rate"], 4),
            }
            print(f"[3B-2 v2 GSELF {recip:15s} {site:11s}] best L{best_L}={100*rt['flip_rate']:.1f}% (n={rt['n']})", flush=True)

        # Cross-family pairs targeting `recip`
        for donor, b_name in PAIRS:
            if b_name != recip:
                continue
            pkey = f"{donor}_to_{recip}"
            ext_a = extracted[donor]
            pair_reports[pkey] = {}

            for site in ("entity_hop1", "bridge_tok"):
                acts_a = ext_a["acts_ent"] if site == "entity_hop1" else ext_a["acts_brg"]
                acts_b = ext_b["acts_ent"] if site == "entity_hop1" else ext_b["acts_brg"]
                tidx_b = ext_b["e_idx"] if site == "entity_hop1" else ext_b["b_idx"]

                # Consistent recall-filtered train rows (both models recall row)
                tr_idx = [i for i, r in enumerate(rows) if r["split"] == "train" and ext_a["recalled"][i] and ext_b["recalled"][i]]
                # Val & Test pairs: donor MUST recall BOTH relations (M8); recipient recalls its own row; 1 pair/recip max (B4)
                va_d_nc = [i for i, r in enumerate(rows) if r["split"] == "val" and (not r["in_capital"]) and ext_a["recalled_both"][i]]
                va_r_nc = [i for i, r in enumerate(rows) if r["split"] == "val" and (not r["in_capital"]) and ext_b["recalled"][i]]
                te_d_nc = [i for i, r in enumerate(rows) if r["split"] == "test" and (not r["in_capital"]) and ext_a["recalled_both"][i]]
                te_r_nc = [i for i, r in enumerate(rows) if r["split"] == "test" and (not r["in_capital"]) and ext_b["recalled"][i]]
                vp_nc = build_twohop_swap_pairs(rows, va_d_nc, va_r_nc, max_pairs=len(va_r_nc), seed=det_seed(args.seed, "vp", pkey, site))
                tp_nc = build_twohop_swap_pairs(rows, te_d_nc, te_r_nc, max_pairs=len(te_r_nc), seed=det_seed(args.seed, "tp", pkey, site))

                # Capital-only contrast test pairs (B1 stratification)
                te_d_cap = [i for i, r in enumerate(rows) if r["split"] == "test" and r["in_capital"] and ext_a["recalled_both"][i]]
                te_r_cap = [i for i, r in enumerate(rows) if r["split"] == "test" and ext_b["recalled"][i]]
                tp_cap = build_twohop_swap_pairs(rows, te_d_cap, te_r_cap, max_pairs=len(te_r_cap), seed=det_seed(args.seed, "tp_cap", pkey, site))

                # mKNN surface-similarity grid on val (surface-similarity control)
                va_joint = [i for i, r in enumerate(rows) if r["split"] == "val" and ext_a["recalled"][i] and ext_b["recalled"][i]]
                mknn_grid = {}
                best_mk, best_mk_pair = -1.0, (SCAN_LAYERS[donor][0], SCAN_LAYERS[recip][0])
                for lb in SCAN_LAYERS[recip]:
                    for la in SCAN_LAYERS[donor]:
                        if abs(la / float(NUM_LAYERS[donor]) - lb / float(NUM_LAYERS[recip])) > 0.25:
                            continue
                        mk = compute_mknn(acts_a[la][va_joint], acts_b[lb][va_joint], k=10)
                        mknn_grid[f"L{la}->L{lb}"] = round(mk, 4)
                        if mk > best_mk:
                            best_mk, best_mk_pair = mk, (la, lb)

                # ---- A. ZERO-SHOT PHASE 1 R_facts (RAW + TASK-RE-CENTRED, PRIMARY AT entity_hop1!) ----
                best_fla, best_flb, best_fvr = P1_OVERLAP_LAYERS[donor][0], P1_OVERLAP_LAYERS[recip][0], -1.0
                for flb in P1_OVERLAP_LAYERS[recip]:
                    for fla in P1_OVERLAP_LAYERS[donor]:
                        if abs(fla / float(NUM_LAYERS[donor]) - flb / float(NUM_LAYERS[recip])) > 0.25:
                            continue
                        pm_f_raw, _ = get_cached_rfacts(donor, fla, recip, flb)
                        pm_f_rc = recenter_procrustes_map(pm_f_raw, acts_a[fla][tr_idx], acts_b[flb][tr_idx])
                        rv, _ = run_twohop_patch_eval(
                            model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, vp_nc, flb,
                            pm_f_rc.transform(acts_a[fla][[d for d, _, _ in vp_nc]]),
                        )
                        if rv["flip_rate"] > best_fvr:
                            best_fvr, best_fla, best_flb = rv["flip_rate"], fla, flb

                pm_f_raw, pm_f256_raw = get_cached_rfacts(donor, best_fla, recip, best_flb)
                pm_f_rc = recenter_procrustes_map(pm_f_raw, acts_a[best_fla][tr_idx], acts_b[best_flb][tr_idx])
                pm_f256_rc = recenter_pca_procrustes_map(pm_f256_raw, acts_a[best_fla][tr_idx], acts_b[best_flb][tr_idx])

                d_nc = [d for d, _, _ in tp_nc]
                cl_d_nc = [rows[d]["entity"] for d, _, _ in tp_nc]
                cl_r_nc = [rows[r]["entity"] for _, r, _ in tp_nc]

                r_f_self, _ = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp_nc, best_flb, acts_b[best_flb][d_nc])
                r_f_raw, h_f_raw = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp_nc, best_flb, pm_f_raw.transform(acts_a[best_fla][d_nc]))
                r_f_rc, h_f_rc = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp_nc, best_flb, pm_f_rc.transform(acts_a[best_fla][d_nc]))
                r_f256_rc, h_f256_rc = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp_nc, best_flb, pm_f256_rc.transform(acts_a[best_fla][d_nc]))

                # 5-seed span-preserving Haar null AT flb (full + k=256) + validated shuffled donor at flb
                h_f_haar_seeds, h_f256_haar_seeds = [], []
                for hs in range(args.haar_seeds):
                    sp_f = random_span_preserving_map(pm_f_rc, acts_b[best_flb][tr_idx], seed=det_seed(args.seed, "rf_hsp", pkey, site, hs))
                    _, hh = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp_nc, best_flb, sp_f.transform(acts_a[best_fla][d_nc]))
                    h_f_haar_seeds.append(hh)
                    sp_f256 = random_pca_span_map(pm_f256_rc, seed=det_seed(args.seed, "rf256_hsp", pkey, site, hs))
                    _, hh2 = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp_nc, best_flb, sp_f256.transform(acts_a[best_fla][d_nc]))
                    h_f256_haar_seeds.append(hh2)
                shuf_nc = build_validated_twohop_shuf_donors(rows, tp_nc, te_d_nc, seed=det_seed(args.seed, "shuf_rf", pkey, site))
                r_f_shuf, _ = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp_nc, best_flb, pm_f_rc.transform(acts_a[best_fla][shuf_nc]))

                st_rf_vs_haar = two_way_cluster_bootstrap_diff(
                    h_f_rc, np.mean(h_f_haar_seeds, axis=0), cl_d_nc, cl_r_nc, seed=det_seed(args.seed, "tw_rf", pkey, site)
                )
                st_rf256_vs_haar = two_way_cluster_bootstrap_diff(
                    h_f256_rc, np.mean(h_f256_haar_seeds, axis=0), cl_d_nc, cl_r_nc, seed=det_seed(args.seed, "tw_rf256", pkey, site)
                )

                # Stratifications on primary `R_facts_rc`: (1) strictly unseen in CF train (M9), (2) recip knows donor_ent rel (M8), (3) capital-only contrast (B1)
                idx_unseen_cf = [k for k, (d_i, _, _) in enumerate(tp_nc) if not rows[d_i]["in_cf_train"]]
                idx_seen_cf = [k for k, (d_i, _, _) in enumerate(tp_nc) if rows[d_i]["in_cf_train"]]
                idx_rk_yes = [k for k, (d_i, r_i, _) in enumerate(tp_nc) if ext_b["ent_rel_rec"][rows[d_i]["entity"]].get(rows[r_i]["relation"], False)]
                idx_rk_no = [k for k, (d_i, r_i, _) in enumerate(tp_nc) if not ext_b["ent_rel_rec"][rows[d_i]["entity"]].get(rows[r_i]["relation"], False)]
                r_f_cap, _ = (
                    run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp_cap, best_flb, pm_f_rc.transform(acts_a[best_fla][[d for d, _, _ in tp_cap]]))
                    if tp_cap else ({"n": 0, "flip_rate": 0.0}, [])
                )

                # ---- B. DEDICATED R_2hop (ENTITY-DISJOINT, BRIDGE-SEEN) ----
                best_la, best_lb, best_vr = SCAN_LAYERS[donor][0], SCAN_LAYERS[recip][0], -1.0
                for lb in SCAN_LAYERS[recip]:
                    for la in SCAN_LAYERS[donor]:
                        if abs(la / float(NUM_LAYERS[donor]) - lb / float(NUM_LAYERS[recip])) > 0.25:
                            continue
                        xa_t = acts_a[la][tr_idx].astype(np.float64)
                        xb_t = acts_b[lb][tr_idx].astype(np.float64)
                        mo = filter_norm_outliers(xa_t, xb_t, max_med_ratio=5.0)
                        pm = fit_procrustes(xa_t[mo], xb_t[mo])
                        rv, _ = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, vp_nc, lb, pm.transform(acts_a[la][[d for d, _, _ in vp_nc]]))
                        if rv["flip_rate"] > best_vr:
                            best_vr, best_la, best_lb = rv["flip_rate"], la, lb

                xa_t = acts_a[best_la][tr_idx].astype(np.float64)
                xb_t = acts_b[best_lb][tr_idx].astype(np.float64)
                mo = filter_norm_outliers(xa_t, xb_t, max_med_ratio=5.0)
                xa_f, xb_f = xa_t[mo], xb_t[mo]
                eff_rank = int(min(len(xa_f) - 1, xa_f.shape[1], xb_f.shape[1]))
                pm_2h = fit_procrustes(xa_f, xb_f)

                r_2h_self, _ = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp_nc, best_lb, acts_b[best_lb][d_nc])
                r_2h_full, h_2h_full = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp_nc, best_lb, pm_2h.transform(acts_a[best_la][d_nc]))
                h_2h_haar_seeds = []
                for hs in range(args.haar_seeds):
                    sp_2h = random_span_preserving_map(pm_2h, xb_f, seed=det_seed(args.seed, "r2h_hsp", pkey, site, hs))
                    _, hh = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp_nc, best_lb, sp_2h.transform(acts_a[best_la][d_nc]))
                    h_2h_haar_seeds.append(hh)
                r_2h_shuf, _ = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp_nc, best_lb, pm_2h.transform(acts_a[best_la][shuf_nc]))

                valid_ks = [k for k in PCA_KS if k <= eff_rank]
                pms_k = fit_pca_procrustes(xa_f, xb_f, valid_ks)
                pca_2h = {}
                for k in valid_ks:
                    rk, _ = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp_nc, best_lb, pms_k[k].transform(acts_a[best_la][d_nc]))
                    pca_2h[str(k)] = round(rk["flip_rate"], 4)
                k256_2h_haar = None
                if 256 in pms_k:
                    hk_list = []
                    for hs in range(args.haar_seeds):
                        spk = random_pca_span_map(pms_k[256], seed=det_seed(args.seed, "r2h_k256", pkey, site, hs))
                        _, hhk = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp_nc, best_lb, spk.transform(acts_a[best_la][d_nc]))
                        hk_list.append(hhk)
                    k256_2h_haar = round(float(np.mean(hk_list)), 4)

                # Val-tuned Ridge Affine
                aff_maps = fit_ridge_affine_sweep(xa_f, xb_f, [1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4])
                best_acfg, best_avr = (1.0, False), -1.0
                for lam, amap in aff_maps.items():
                    for ms in (False, True):
                        rv, _ = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, vp_nc, best_lb, amap.transform(acts_a[best_la][[d for d, _, _ in vp_nc]], match_spread=ms))
                        if rv["flip_rate"] > best_avr:
                            best_avr, best_acfg = rv["flip_rate"], (lam, ms)
                r_2h_aff, h_2h_aff = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp_nc, best_lb, aff_maps[best_acfg[0]].transform(acts_a[best_la][d_nc], match_spread=best_acfg[1]))
                st_2h_vs_haar = two_way_cluster_bootstrap_diff(h_2h_full, np.mean(h_2h_haar_seeds, axis=0), cl_d_nc, cl_r_nc, seed=det_seed(args.seed, "tw_2h", pkey, site))
                st_aff_vs_2h = two_way_cluster_bootstrap_diff(h_2h_aff, h_2h_full, cl_d_nc, cl_r_nc, seed=det_seed(args.seed, "tw_aff", pkey, site))

                # ---- C. SECONDARY COUNTRY-DISJOINT UNSEEN-BRIDGE SPLIT (M6) ----
                tr_cd = [i for i, r in enumerate(rows) if r["country_split"] == "train" and ext_a["recalled"][i] and ext_b["recalled"][i]]
                te_cd_d = [i for i, r in enumerate(rows) if r["country_split"] == "test" and (not r["in_capital"]) and ext_a["recalled_both"][i]]
                te_cd_r = [i for i, r in enumerate(rows) if r["country_split"] == "test" and (not r["in_capital"]) and ext_b["recalled"][i]]
                tp_cd = build_twohop_swap_pairs(rows, te_cd_d, te_cd_r, max_pairs=len(te_cd_r), seed=det_seed(args.seed, "tp_cd", pkey, site))
                cd_block = {"n": len(tp_cd)}
                if len(tp_cd) >= 10:
                    xa_cd = acts_a[best_la][tr_cd].astype(np.float64)
                    xb_cd = acts_b[best_lb][tr_cd].astype(np.float64)
                    mo_cd = filter_norm_outliers(xa_cd, xb_cd, max_med_ratio=5.0)
                    pm_cd = fit_procrustes(xa_cd[mo_cd], xb_cd[mo_cd])
                    d_cd = [d for d, _, _ in tp_cd]
                    r_cd_self, _ = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp_cd, best_lb, acts_b[best_lb][d_cd])
                    r_cd_2h, h_cd_2h = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp_cd, best_lb, pm_cd.transform(acts_a[best_la][d_cd]))
                    h_cd_hs = []
                    for hs in range(args.haar_seeds):
                        sp_cd = random_span_preserving_map(pm_cd, xb_cd[mo_cd], seed=det_seed(args.seed, "cd_hsp", pkey, site, hs))
                        _, hhc = run_twohop_patch_eval(model_b, tok_b, rows, ext_b["tok_ids"], tidx_b, tp_cd, best_lb, sp_cd.transform(acts_a[best_la][d_cd]))
                        h_cd_hs.append(hhc)
                    cd_block = {
                        "n": len(tp_cd), "n_train": int(mo_cd.sum()),
                        "self_at_lb": round(r_cd_self["flip_rate"], 4),
                        "r_2hop_unseen_bridge": round(r_cd_2h["flip_rate"], 4),
                        "donor_answer_rate": round(r_cd_2h["donor_answer_rate"], 4),
                        "haar5_sp": round(float(np.mean(h_cd_hs)), 4),
                        "two_way_stats_vs_haar": two_way_cluster_bootstrap_diff(
                            h_cd_2h, np.mean(h_cd_hs, axis=0),
                            [rows[d]["entity"] for d, _, _ in tp_cd], [rows[r]["entity"] for _, r, _ in tp_cd],
                            seed=det_seed(args.seed, "tw_cd", pkey, site),
                        ),
                    }

                pair_reports[pkey][site] = {
                    "n_test_non_capital": len(tp_nc),
                    "r_facts_zeroshot": {
                        "best_fla": best_fla, "best_flb": best_flb,
                        "self_at_flb": round(r_f_self["flip_rate"], 4),
                        "raw_full": r_f_raw,
                        "recentered_full": r_f_rc,
                        "recentered_k256": r_f256_rc,
                        "haar5_sp_full": round(float(np.mean(h_f_haar_seeds)), 4),
                        "haar5_sp_k256": round(float(np.mean(h_f256_haar_seeds)), 4),
                        "shuf_validated": round(r_f_shuf["flip_rate"], 4),
                        "two_way_stats_full_vs_haar5_sp": st_rf_vs_haar,
                        "two_way_stats_k256_vs_haar5_sp": st_rf256_vs_haar,
                        "stratifications": {
                            "unseen_in_cf_train": {"n": len(idx_unseen_cf), "flip_rate": round(float(np.mean([h_f_rc[k] for k in idx_unseen_cf])), 4) if idx_unseen_cf else None},
                            "seen_in_cf_train": {"n": len(idx_seen_cf), "flip_rate": round(float(np.mean([h_f_rc[k] for k in idx_seen_cf])), 4) if idx_seen_cf else None},
                            "recip_knows_donor_rel_yes": {"n": len(idx_rk_yes), "flip_rate": round(float(np.mean([h_f_rc[k] for k in idx_rk_yes])), 4) if idx_rk_yes else None},
                            "recip_knows_donor_rel_no": {"n": len(idx_rk_no), "flip_rate": round(float(np.mean([h_f_rc[k] for k in idx_rk_no])), 4) if idx_rk_no else None},
                            "capital_entities_contrast": {"n": r_f_cap["n"], "flip_rate": round(r_f_cap["flip_rate"], 4)},
                        },
                    },
                    "r_2hop_entity_disjoint_bridge_seen": {
                        "best_la": best_la, "best_lb": best_lb,
                        "n_train": int(len(xa_f)), "effective_train_rank": eff_rank, "class_signal_rank": 19,
                        "self_at_lb": round(r_2h_self["flip_rate"], 4),
                        "full": r_2h_full,
                        "haar5_sp_full": round(float(np.mean(h_2h_haar_seeds)), 4),
                        "shuf_validated": round(r_2h_shuf["flip_rate"], 4),
                        "pca_sweep": pca_2h,
                        "pca_k256_haar5_sp": k256_2h_haar,
                        "ridge_affine": {"cfg": {"lam": best_acfg[0], "match_spread": best_acfg[1]}, "flip_rate": round(r_2h_aff["flip_rate"], 4)},
                        "two_way_stats_vs_haar5_sp": st_2h_vs_haar,
                        "two_way_stats_aff_vs_full": st_aff_vs_2h,
                    },
                    "r_2hop_country_disjoint_unseen_bridge": cd_block,
                    "mknn_val_peak": {"pair": f"L{best_mk_pair[0]}->L{best_mk_pair[1]}", "mknn": round(best_mk, 4)},
                    "mknn_grid": mknn_grid,
                }
                print(
                    f"[3B-2 v2 {pkey:28s} {site:11s}] n_nc={len(tp_nc)} | "
                    f"RF_rc={100*r_f_rc['flip_rate']:.1f}% (raw={100*r_f_raw['flip_rate']:.1f}%, self={100*r_f_self['flip_rate']:.1f}%, "
                    f"H5sp={100*np.mean(h_f_haar_seeds):.1f}%, DA={100*r_f_rc['donor_answer_rate']:.1f}%) | "
                    f"R2h={100*r_2h_full['flip_rate']:.1f}% (CD_unseen={100*cd_block.get('r_2hop_unseen_bridge', 0.0):.1f}%)",
                    flush=True,
                )
            save_checkpoint()

        peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / (1024 ** 3))
        del model_b
        gc.collect()
        torch.cuda.empty_cache()

    # Single pre-declared primary gate: R_facts_rc (full) at entity_hop1 on clean non-capital subset + Holm-Bonferroni
    p_raw = {
        pk: pair_reports[pk]["entity_hop1"]["r_facts_zeroshot"]["two_way_stats_full_vs_haar5_sp"]["p_boot_one_sided_gt0"]
        for pk in pair_reports
    }
    p_holm = holm_bonferroni(p_raw)
    per_pair_gate = {}
    for pk in pair_reports:
        rf = pair_reports[pk]["entity_hop1"]["r_facts_zeroshot"]
        per_pair_gate[pk] = evaluate_3b2_primary_gate(
            flip_rate=rf["recentered_full"]["flip_rate"],
            self_at_lb=rf["self_at_flb"],
            haar_stats=rf["two_way_stats_full_vs_haar5_sp"],
            shuf_rate=rf["shuf_validated"],
            collapse_rate=rf["recentered_full"]["collapse_rate"],
            p_holm=p_holm[pk],
        )
    n_pass = sum(v["verdict"] == "PASS" for v in per_pair_gate.values())
    n_part = sum(v["verdict"] in ("PASS", "PARTIAL") for v in per_pair_gate.values())
    verdict = "PASS" if n_pass >= 3 else ("PARTIAL" if n_part >= 3 else "BOUNDARY")
    primary_gate = {
        "endpoint": "entity_hop1.r_facts_zeroshot.recentered_full (in_capital == False)",
        "verdict": verdict, "n_pass": n_pass, "n_pass_or_partial": n_part,
        "pairs": per_pair_gate,
    }
    save_checkpoint(primary_gate)
    print(f"[3B-2 v2 PRIMARY GATE] {verdict} (pass={n_pass}/4, pass+partial={n_part}/4) | elapsed={time.time()-t0:.1f}s -> {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
