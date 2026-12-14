#!/usr/bin/env python3
"""
Phase 6b (PC-06b): Flagship Resolution Item #1 — the Factual Entity-Key Mechanism.

Mechanistic audit of factual entity-key transfer
directly on the frozen pair  Llama-3.1-8B (L7)  <->  Falcon-Mamba-7B (L20),  in BOTH
directions, with ZERO training on the new benchmark: every Procrustes map (full_rigid,
pca_k256, and the L0 embedding map) is fit strictly on CounterFact `train` rows.

Scientific question (Entity-Key Hypothesis):
    Donor model sees relation R_1 on entity E_A (answer A_source = R_1(E_A)).
    Recipient model is asked a DIFFERENT relation R_2 != R_1 on a DIFFERENT entity
    E_B != E_A (native answer A_orig = R_2(E_B)).  The donor's subject-final activation
    is transplanted into the recipient's subject-final column.  If the recipient then
    outputs A_expected = R_2(E_A) — the donor entity's attribute under the recipient's
    own relation — above matched wrong-donor and Haar-5 controls, the transplanted vector
    carries an *entity key* (an entity-identity direction) rather than merely copying the
    donor's surface answer (A_source intrusion) or the recipient's native answer (A_orig).

Four pre-declared evaluation slices (target n = 80-120 valid pairs each after the
native-recall preflight; Slice D = up to 60 matched pairs = 120 arms):
    A — Cross-Relation Fresh Entities : R_1, R_2 from the shared (CounterFact-like) family.
    B — Held-Out Relations            : R_1, R_2 from relations genuinely ABSENT from CounterFact's
                                        relation inventory (currency, inventor_invention,
                                        author_famous_work, planet_order_from_sun, largest_moon,
                                        director, release_year, book_author, pub_year,
                                        setting_place, protagonist, element_group, chemical_symbol).
    C — Surface-Disjoint Aliases      : donor prompt uses a surface-disjoint alias of E_A.
    D — Matched-Pair Same-Source-Answer Double-Switch :
                                        Two distinct entities (E_1, E_2) share the EXACT SAME
                                        donor relation R_1 AND donor answer A_source = R_1(E_1)
                                        = R_1(E_2) (e.g. Jaws & Jurassic Park -> Steven Spielberg),
                                        but differ on recipient relation R_2 (1975 vs 1993).
                                        Both donor states are patched into the IDENTICAL recipient
                                        prompt R_2(E_host).  Scores strict double-switch rate
                                        (both E_1->y_1 AND E_2->y_2) and same-output collapse rate.
                                        Any coarse-attribute-only proxy gets 0% double-switch.

Mandatory conditions (exact Synthesis Item #1 battery), per pair & per direction:
    unpatched | self_swap_same_layer | full_rigid_L7_L20 (raw + task-re-centered _rc)
    pca_k256_L7_L20 (raw + _rc) | l0_embedding_only | matched_wrong_donor
    haar5_full (5-seed exact Haar orthogonal) | haar5_k256 (5-seed rank-matched PCA-subspace)

Outcome metrics logged per pair & per condition (mutually exclusive, priority order):
    entity_key_hit  (output matches A_expected)
    source_answer_intrusion (output matches A_source)   <- answer-copying vs entity-key probe
    orig_retention  (output still matches A_orig)
    collapse        (6-token degeneracy)
    other

Pre-registered verdict (evaluate_entity_key_verdict): ENTITY_KEY_SUPPORTED /
NARROW_FACTUAL_INTERCHANGE / BOUNDARY.

CLI stages (see docs/phase6b-plan.md for the pre-registered plan + runbook):
    --stage extract   (build bank + pairs, native-recall preflight, extract activations)
    --stage eval      (fit frozen maps, run the condition battery, score outcomes)
    --stage finalize  (CPU-only: verdict + pc06b_report.json)

All math is imported from the audited platos_core.platos_key_math; generation / patching /
model-loading / container-resolution helpers from experiments/pc06_alien_architectures.py;
dataset + recall helpers from experiments/wf24_platos_key_phase1.py.  No new statistics are
invented here.

Hardware target: single 24 GiB GPU.  Run under
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1;
this script additionally hard-aborts at
--abort-gpu-temp-c 85.0 and asserts the Falcon-Mamba uncached decode guard.

NOTE ON PURE-LOGIC TESTABILITY: the EntityKeyBank builder, pair construction, outcome
scoring, and verdict function below are pure Python/NumPy and import NO torch.  Heavy
imports (torch / transformers / pc06 / wf24 / platos_key_math) are lazy-loaded inside the
GPU stage functions so tests/test_pc06b_entity_key_mechanism.py can exercise the science
logic on CPU without a GPU.  `_matches_target` / `_is_collapsed` are VERBATIM copies of the
audited wf24_platos_key_phase1 helpers (kept local so scoring stays torch-free); the GPU
recall/preflight path uses the audited wf24 functions directly.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_EXP_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _EXP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SEED_DEFAULT = 20261208

# Frozen pair (pre-declared, NO val/layer sweep — the whole point is a frozen mechanism test).
DONOR_RECIPIENT_PAIRS = [
    ("llama31-8b", "falcon-mamba-7b"),      # Llama -> Mamba
    ("falcon-mamba-7b", "llama31-8b"),      # Mamba -> Llama
]
FROZEN_LAYER = {"llama31-8b": 7, "falcon-mamba-7b": 20}   # L7 SYM core / L20 Phase-6 recipient
SSM_MODELS = {"falcon-mamba-7b"}

SLICES = ["A", "B", "C", "D"]
SLICE_DESC = {
    "A": "Cross-Relation Fresh Entities (shared/CounterFact-like relations)",
    "B": "Held-Out Relations (genuinely absent from CounterFact inventory)",
    "C": "Surface-Disjoint Entity Aliases (donor prompt uses an alias of E_A)",
    "D": "Matched-Pair Same-Source-Answer Double-Switch (fine-grained entity identity)",
}

# Relation families.  `shared` relations are CounterFact-like (or semantically present in CF's
# template inventory, e.g. continent / hq_country); `held_out` relations MUST be genuinely absent
# from CounterFact's relation templates (runtime-asserted by keyword + exact match).
RELATIONS_SHARED = (
    "capital", "language", "founder", "nationality", "field", "city",
    "continent", "hq_country",
)
RELATIONS_HELD_OUT = (
    "currency", "inventor_invention", "author_famous_work",
    "planet_order_from_sun", "largest_moon",
    "director", "release_year",
    "book_author", "pub_year", "setting_place", "protagonist",
    "element_group", "chemical_symbol",
)
# Keywords whose appearance in any CounterFact relation template would invalidate a held-out relation.
HELD_OUT_CF_KEYWORDS = {
    "currency": ("currency",),
    "inventor_invention": ("invention", "invented"),
    "author_famous_work": ("famous work", "magnum opus"),
    "planet_order_from_sun": ("from the sun", "planet"),
    "largest_moon": ("largest moon", "moon"),
    "director": ("director", "directed"),
    "release_year": ("released in the year", "release year"),
    "book_author": ("author of",),
    "pub_year": ("published in the year", "publication year"),
    "setting_place": ("is set in",),
    "protagonist": ("main character", "protagonist"),
    "element_group": ("chemical element",),
    "chemical_symbol": ("chemical symbol",),
}

# (entity_category, relation) -> prompt template.  `{entity}` is the subject span; the
# subject-final token is where activations are extracted / patched (wf24 convention).
RELATION_TEMPLATES = {
    ("country", "capital"): "The capital of {entity} is",
    ("country", "language"): "The official language of {entity} is",
    ("country", "currency"): "The currency of {entity} is",
    ("country", "continent"): "The continent of {entity} is",
    ("city", "continent"): "The continent of {entity} is",
    ("city", "currency"): "The currency used in {entity} is",
    ("city", "language"): "The official language of {entity} is",
    ("state", "capital"): "The capital of {entity} is",
    ("state", "continent"): "The continent of {entity} is",
    ("scientist", "nationality"): "The nationality of {entity} is",
    ("scientist", "field"): "The scientific field of {entity} is",
    ("scientist", "city"): "The city where {entity} was born is",
    ("scientist", "inventor_invention"): "The invention most associated with {entity} is",
    ("author", "nationality"): "The nationality of {entity} is",
    ("author", "field"): "The field of {entity} is",
    ("author", "city"): "The city where {entity} was born is",
    ("author", "author_famous_work"): "The most famous work of {entity} is",
    ("company", "founder"): "The founder of {entity} is",
    ("company", "city"): "The city where {entity} is headquartered is",
    ("company", "hq_country"): "The country where {entity} is headquartered is",
    ("landmark", "city"): "The city where {entity} is located is",
    ("landmark", "continent"): "The continent of {entity} is",
    ("planet", "planet_order_from_sun"): "The order of {entity} from the Sun is",
    ("planet", "largest_moon"): "The largest moon of {entity} is",
    ("historical_figure", "nationality"): "The nationality of {entity} is",
    ("historical_figure", "field"): "The field of {entity} is",
    ("historical_figure", "city"): "The city where {entity} was born is",
    ("film", "director"): "The director of the film {entity} is",
    ("film", "release_year"): "The film {entity} was released in the year",
    ("literary_work", "book_author"): "The author of {entity} is",
    ("literary_work", "pub_year"): "The book {entity} was first published in the year",
    ("literary_work", "setting_place"): "The play {entity} is set in",
    ("literary_work", "protagonist"): "The main character of {entity} is",
    ("element", "element_group"): "The chemical element {entity} is classified as a",
    ("element", "chemical_symbol"): "The chemical symbol for {entity} is",
}

# Answer aliases so valid surface variants are never undercounted (wf24/PC-03 convention).
ANSWER_ALIASES: dict = {
    "New Delhi": ["New Delhi", "Delhi"],
    "Brasília": ["Brasília", "Brasilia", "Brazilia"],
    "Chinese": ["Chinese", "Mandarin"],
    "English": ["English", "English language"],
    "the United States": ["the United States", "United States", "the US", "the U.S.", "USA", "America"],
    "the Euro": ["the Euro", "Euro", "euros"],
    "the Yen": ["the Yen", "Yen", "Japanese yen"],
    "the Baht": ["the Baht", "Baht", "Thai baht"],
    "the Krona": ["the Krona", "Krona", "Swedish krona"],
    "the Krone": ["the Krone", "Krone", "Norwegian krone"],
    "the Pound": ["the Pound", "Pound", "Egyptian pound"],
    "the Rupee": ["the Rupee", "Rupee", "Indian rupee"],
    "the Lira": ["the Lira", "Lira", "Turkish lira"],
    "the Real": ["the Real", "Real", "Brazilian real"],
    "the Peso": ["the Peso", "Peso", "Mexican peso", "Chilean peso", "Argentine peso"],
    "the Dollar": ["the Dollar", "Dollar", "US dollar", "New Zealand dollar"],
    "the Franc": ["the Franc", "Franc", "Swiss franc"],
    "the Forint": ["the Forint", "Forint", "Hungarian forint"],
    "the Rupiah": ["the Rupiah", "Rupiah", "Indonesian rupiah"],
    "the Shilling": ["the Shilling", "Shilling", "Kenyan shilling"],
    "the Zloty": ["the Zloty", "Zloty", "Polish zloty", "złoty"],
    "the Won": ["the Won", "Won", "South Korean won"],
    "the Dong": ["the Dong", "Dong", "Vietnamese dong", "đồng"],
    "the Sol": ["the Sol", "Sol", "Peruvian sol"],
    "the Dirham": ["the Dirham", "Dirham", "Moroccan dirham"],
    "the Naira": ["the Naira", "Naira", "Nigerian naira"],
    "Ganymede": ["Ganymede"],
    "Titan": ["Titan"],
    "Steven Spielberg": ["Steven Spielberg", "Spielberg"],
    "Christopher Nolan": ["Christopher Nolan", "Nolan"],
    "James Cameron": ["James Cameron", "Cameron"],
    "Quentin Tarantino": ["Quentin Tarantino", "Tarantino"],
    "Francis Ford Coppola": ["Francis Ford Coppola", "Coppola"],
    "Ridley Scott": ["Ridley Scott", "Scott"],
    "Stanley Kubrick": ["Stanley Kubrick", "Kubrick"],
    "Martin Scorsese": ["Martin Scorsese", "Scorsese"],
    "Alfred Hitchcock": ["Alfred Hitchcock", "Hitchcock"],
    "Peter Jackson": ["Peter Jackson", "Jackson"],
    "Hayao Miyazaki": ["Hayao Miyazaki", "Miyazaki"],
    "George Lucas": ["George Lucas", "Lucas"],
    "Tim Burton": ["Tim Burton", "Burton"],
    "Robert Zemeckis": ["Robert Zemeckis", "Zemeckis"],
    "George Orwell": ["George Orwell", "Orwell"],
    "William Shakespeare": ["William Shakespeare", "Shakespeare"],
    "Jane Austen": ["Jane Austen", "Austen"],
    "F. Scott Fitzgerald": ["F. Scott Fitzgerald", "Fitzgerald", "Scott Fitzgerald"],
    "Charles Dickens": ["Charles Dickens", "Dickens"],
    "Mark Twain": ["Mark Twain", "Twain"],
    "J. R. R. Tolkien": ["J. R. R. Tolkien", "J.R.R. Tolkien", "Tolkien"],
    "Victor Hugo": ["Victor Hugo", "Hugo"],
    "Fyodor Dostoevsky": ["Fyodor Dostoevsky", "Dostoevsky", "Dostoyevsky"],
    "Leo Tolstoy": ["Leo Tolstoy", "Tolstoy"],
    "Winston Smith": ["Winston Smith", "Winston"],
    "noble gas": ["noble gas", "inert gas"],
}


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


def det_seed(base: int, *parts) -> int:
    """Deterministic seed derivation (sha256), matching pc04/pc06 convention."""
    h = hashlib.sha256((f"{base}|" + "|".join(str(p) for p in parts)).encode()).digest()
    return int.from_bytes(h[:4], "little")


def norm_entity(s: str) -> str:
    """Normalize an entity/subject name for disjointness checks (PC-03 convention)."""
    s = s.strip().lower()
    if s.startswith("the "):
        s = s[4:]
    return re.sub(r"\s+", " ", s)


def answer_stem(ans: str) -> str:
    """First content word (lowercased, leading articles stripped) — used for the
    distinct-stem invariant and Slice D same-output collapse check."""
    s = re.sub(r"^(?:the|a|an)\s+", "", ans.strip().lower())
    toks = [t for t in re.split(r"[^a-z0-9]+", s) if t]
    return toks[0] if toks else ""


def content_tokens(s: str) -> set:
    """Lowercased alphabetic content-word tokens (for alias surface-disjointness)."""
    return {t for t in re.split(r"[^A-Za-z]+", s.lower()) if len(t) >= 2}


# ---------------------------------------------------------------------------
# Verbatim copies of audited wf24 helpers (kept local so pure-logic stays torch-free)
# ---------------------------------------------------------------------------
def _matches_target(generated: str, target: str) -> bool:
    """VERBATIM copy of wf24_platos_key_phase1.matches_target (case-insensitive prefix,
    alphanumeric word boundary)."""
    g = generated.lstrip().lower()
    t = target.strip().lower()
    if not t or not g.startswith(t):
        return False
    if len(g) == len(t):
        return True
    nxt = g[len(t)]
    return not nxt.isalnum()


def _is_collapsed(generated: str) -> bool:
    """VERBATIM copy of wf24_platos_key_phase1.is_collapsed."""
    s = generated.strip()
    if not s:
        return True
    alnum = sum(ch.isalnum() for ch in s)
    if alnum == 0 or (alnum / max(len(s), 1)) < 0.3:
        return True
    if len(s) >= 8 and len(set(s.replace(" ", ""))) <= 2:
        return True
    return False


def get_aliases(target: str) -> list:
    return ANSWER_ALIASES.get(target, [target])


def matches_any_alias(gen: str, target: str) -> bool:
    return any(_matches_target(gen, al) for al in get_aliases(target))


# ---------------------------------------------------------------------------
# 1. EntityKeyBank — deterministic curated entity-attribute table
# ---------------------------------------------------------------------------
# Each entry: (category, canonical_name, {relation: answer}, (alias, ...)).
# Curated for maximum CounterFact-disjointness margin (planets/states/mid-fame people first)
# while remaining well-known enough for native recall.  Entities overlapping CounterFact
# subjects are EXCLUDED at build time against the real counterfact_prepared.jsonl
# (fail-closed if the bank falls below the pre-registered minima).
#
# Relations per entity are chosen so each slice has enough cross-relation candidates:
#   Slice A needs >=2 SHARED relations on E_A; Slice B needs >=2 HELD-OUT relations on E_A;
#   Slice C needs a surface-disjoint alias on E_A.
ENTITY_TABLE = [
    # ---- Planets (near-certain CF-disjoint; held-out relations only) ----
    ("planet", "Mercury", {"planet_order_from_sun": "first"}, ()),
    ("planet", "Venus", {"planet_order_from_sun": "second"}, ("the Morning Star", "the Evening Star")),
    ("planet", "Earth", {"planet_order_from_sun": "third", "largest_moon": "the Moon"}, ("the Blue Planet",)),
    ("planet", "Mars", {"planet_order_from_sun": "fourth", "largest_moon": "Phobos"}, ("the Red Planet",)),
    ("planet", "Jupiter", {"planet_order_from_sun": "fifth", "largest_moon": "Ganymede"}, ()),
    ("planet", "Saturn", {"planet_order_from_sun": "sixth", "largest_moon": "Titan"}, ("the Ringed Planet",)),
    ("planet", "Uranus", {"planet_order_from_sun": "seventh", "largest_moon": "Titania"}, ()),
    ("planet", "Neptune", {"planet_order_from_sun": "eighth", "largest_moon": "Triton"}, ("the Blue Giant",)),
    # ---- Countries (capital/language shared; currency/continent held-out) ----
    ("country", "France", {"capital": "Paris", "language": "French", "currency": "the Euro", "continent": "Europe"}, ()),
    ("country", "Japan", {"capital": "Tokyo", "language": "Japanese", "currency": "the Yen", "continent": "Asia"}, ("the Land of the Rising Sun",)),
    ("country", "Germany", {"capital": "Berlin", "language": "German", "currency": "the Euro", "continent": "Europe"}, ()),
    ("country", "Italy", {"capital": "Rome", "language": "Italian", "currency": "the Euro", "continent": "Europe"}, ()),
    ("country", "Brazil", {"capital": "Brasília", "language": "Portuguese", "currency": "the Real", "continent": "South America"}, ()),
    ("country", "Portugal", {"capital": "Lisbon", "language": "Portuguese", "currency": "the Euro", "continent": "Europe"}, ()),
    ("country", "Greece", {"capital": "Athens", "language": "Greek", "currency": "the Euro", "continent": "Europe"}, ()),
    ("country", "Sweden", {"capital": "Stockholm", "language": "Swedish", "currency": "the Krona", "continent": "Europe"}, ()),
    ("country", "Norway", {"capital": "Oslo", "language": "Norwegian", "currency": "the Krone", "continent": "Europe"}, ()),
    ("country", "Egypt", {"capital": "Cairo", "language": "Arabic", "currency": "the Pound", "continent": "Africa"}, ()),
    ("country", "India", {"capital": "New Delhi", "language": "Hindi", "currency": "the Rupee", "continent": "Asia"}, ()),
    ("country", "Turkey", {"capital": "Ankara", "language": "Turkish", "currency": "the Lira", "continent": "Asia"}, ()),
    ("country", "Thailand", {"capital": "Bangkok", "language": "Thai", "currency": "the Baht", "continent": "Asia"}, ("the Land of Smiles",)),
    ("country", "Ireland", {"capital": "Dublin", "language": "English", "currency": "the Euro", "continent": "Europe"}, ("the Emerald Isle",)),
    ("country", "Spain", {"capital": "Madrid", "language": "Spanish", "currency": "the Euro", "continent": "Europe"}, ()),
    ("country", "Mexico", {"capital": "Mexico City", "language": "Spanish", "currency": "the Peso", "continent": "North America"}, ()),
    ("country", "New Zealand", {"capital": "Wellington", "language": "English", "currency": "the Dollar", "continent": "Oceania"}, ("the Land of the Long White Cloud",)),
    ("country", "Switzerland", {"capital": "Bern", "language": "German", "currency": "the Franc", "continent": "Europe"}, ("the Helvetic Confederation",)),
    ("country", "Chile", {"capital": "Santiago", "language": "Spanish", "currency": "the Peso", "continent": "South America"}, ()),
    ("country", "Hungary", {"capital": "Budapest", "language": "Hungarian", "currency": "the Forint", "continent": "Europe"}, ()),
    ("country", "Indonesia", {"capital": "Jakarta", "language": "Indonesian", "currency": "the Rupiah", "continent": "Asia"}, ()),
    ("country", "Kenya", {"capital": "Nairobi", "language": "Swahili", "currency": "the Shilling", "continent": "Africa"}, ()),
    ("country", "Poland", {"capital": "Warsaw", "language": "Polish", "currency": "the Zloty", "continent": "Europe"}, ()),
    ("country", "Austria", {"capital": "Vienna", "language": "German", "currency": "the Euro", "continent": "Europe"}, ()),
    ("country", "South Korea", {"capital": "Seoul", "language": "Korean", "currency": "the Won", "continent": "Asia"}, ()),
    ("country", "Vietnam", {"capital": "Hanoi", "language": "Vietnamese", "currency": "the Dong", "continent": "Asia"}, ()),
    ("country", "Argentina", {"capital": "Buenos Aires", "language": "Spanish", "currency": "the Peso", "continent": "South America"}, ()),
    ("country", "Peru", {"capital": "Lima", "language": "Spanish", "currency": "the Sol", "continent": "South America"}, ()),
    ("country", "Morocco", {"capital": "Rabat", "language": "Arabic", "currency": "the Dirham", "continent": "Africa"}, ()),
    ("country", "Nigeria", {"capital": "Abuja", "language": "English", "currency": "the Naira", "continent": "Africa"}, ()),
    # ---- US states (rich surface-disjoint nickname aliases; capital shared) ----
    ("state", "Texas", {"capital": "Austin", "continent": "North America"}, ("the Lone Star State",)),
    ("state", "New York", {"capital": "Albany", "continent": "North America"}, ("the Big Apple", "the Empire State")),
    ("state", "California", {"capital": "Sacramento", "continent": "North America"}, ("the Golden State",)),
    ("state", "Florida", {"capital": "Tallahassee", "continent": "North America"}, ("the Sunshine State",)),
    ("state", "Nevada", {"capital": "Carson City", "continent": "North America"}, ("the Silver State",)),
    ("state", "Colorado", {"capital": "Denver", "continent": "North America"}, ("the Centennial State",)),
    ("state", "Arizona", {"capital": "Phoenix", "continent": "North America"}, ("the Grand Canyon State",)),
    ("state", "Washington", {"capital": "Olympia", "continent": "North America"}, ("the Evergreen State",)),
    ("state", "Virginia", {"capital": "Richmond", "continent": "North America"}, ("the Old Dominion",)),
    ("state", "Georgia", {"capital": "Atlanta", "continent": "North America"}, ("the Peach State",)),
    ("state", "Ohio", {"capital": "Columbus", "continent": "North America"}, ("the Buckeye State",)),
    ("state", "Oregon", {"capital": "Salem", "continent": "North America"}, ("the Beaver State",)),
    ("state", "Maine", {"capital": "Augusta", "continent": "North America"}, ("the Pine Tree State",)),
    ("state", "Kentucky", {"capital": "Frankfort", "continent": "North America"}, ("the Bluegrass State",)),
    ("state", "Michigan", {"capital": "Lansing", "continent": "North America"}, ("the Wolverine State",)),
    ("state", "Minnesota", {"capital": "Saint Paul", "continent": "North America"}, ("the North Star State",)),
    ("state", "Vermont", {"capital": "Montpelier", "continent": "North America"}, ("the Green Mountain State",)),
    ("state", "Wisconsin", {"capital": "Madison", "continent": "North America"}, ("the Badger State",)),
    # ---- Cities (continent/currency held-out; language shared) ----
    ("city", "Rome", {"continent": "Europe", "currency": "the Euro", "language": "Italian"}, ("the Eternal City",)),
    ("city", "Paris", {"continent": "Europe", "currency": "the Euro", "language": "French"}, ("the City of Light",)),
    ("city", "Venice", {"continent": "Europe", "currency": "the Euro", "language": "Italian"}, ("the Floating City",)),
    ("city", "Chicago", {"continent": "North America", "currency": "the Dollar", "language": "English"}, ("the Windy City",)),
    ("city", "Seattle", {"continent": "North America", "currency": "the Dollar", "language": "English"}, ("the Emerald City",)),
    ("city", "New Orleans", {"continent": "North America", "currency": "the Dollar", "language": "English"}, ("the Big Easy",)),
    ("city", "Philadelphia", {"continent": "North America", "currency": "the Dollar", "language": "English"}, ("the City of Brotherly Love",)),
    ("city", "Denver", {"continent": "North America", "currency": "the Dollar", "language": "English"}, ("the Mile High City",)),
    # ---- Scientists (nationality/field/city shared; inventor_invention held-out) ----
    ("scientist", "Isaac Newton", {"nationality": "English", "field": "physics", "city": "London", "inventor_invention": "calculus"}, ()),
    ("scientist", "Charles Darwin", {"nationality": "English", "field": "biology", "city": "Shrewsbury", "inventor_invention": "evolution by natural selection"}, ()),
    ("scientist", "Louis Pasteur", {"nationality": "French", "field": "microbiology", "city": "Dole", "inventor_invention": "pasteurization"}, ()),
    ("scientist", "Michael Faraday", {"nationality": "English", "field": "physics", "city": "London", "inventor_invention": "the electric generator"}, ()),
    ("scientist", "Alexander Fleming", {"nationality": "Scottish", "field": "medicine", "city": "Darvel", "inventor_invention": "penicillin"}, ()),
    ("scientist", "Alfred Nobel", {"nationality": "Swedish", "field": "chemistry", "city": "Stockholm", "inventor_invention": "dynamite"}, ()),
    ("scientist", "Guglielmo Marconi", {"nationality": "Italian", "field": "electrical engineering", "city": "Bologna", "inventor_invention": "radio"}, ()),
    ("scientist", "Nikola Tesla", {"nationality": "Serbian", "field": "electrical engineering", "city": "Smiljan", "inventor_invention": "the AC motor"}, ()),
    ("scientist", "Emmy Noether", {"nationality": "German", "field": "mathematics", "city": "Erlangen", "inventor_invention": "Noether's theorem"}, ()),
    ("scientist", "Edwin Hubble", {"nationality": "American", "field": "astronomy", "city": "Missoula", "inventor_invention": "the expanding universe"}, ()),
    # ---- Authors (nationality/field/city shared; author_famous_work held-out) ----
    ("author", "Franz Kafka", {"nationality": "Austrian", "field": "literature", "city": "Prague", "author_famous_work": "The Castle"}, ()),
    ("author", "Jorge Luis Borges", {"nationality": "Argentine", "field": "literature", "city": "Buenos Aires", "author_famous_work": "Ficciones"}, ()),
    ("author", "Italo Calvino", {"nationality": "Italian", "field": "literature", "city": "Santiago de las Vegas", "author_famous_work": "Invisible Cities"}, ()),
    ("author", "Thomas Mann", {"nationality": "German", "field": "literature", "city": "Lübeck", "author_famous_work": "Buddenbrooks"}, ()),
    ("author", "Anton Chekhov", {"nationality": "Russian", "field": "literature", "city": "Taganrog", "author_famous_work": "The Cherry Orchard"}, ()),
    ("author", "Henrik Ibsen", {"nationality": "Norwegian", "field": "literature", "city": "Skien", "author_famous_work": "A Doll's House"}, ()),
    ("author", "Oscar Wilde", {"nationality": "Irish", "field": "literature", "city": "Dublin", "author_famous_work": "The Picture of Dorian Gray"}, ()),
    ("author", "Edgar Allan Poe", {"nationality": "American", "field": "literature", "city": "Boston", "author_famous_work": "The Raven"}, ()),
    ("author", "Jules Verne", {"nationality": "French", "field": "literature", "city": "Nantes", "author_famous_work": "Twenty Thousand Leagues Under the Sea"}, ()),
    ("author", "William Shakespeare", {"nationality": "English", "field": "literature", "city": "Stratford-upon-Avon", "author_famous_work": "Hamlet"}, ("the Bard of Avon",)),
    # ---- Companies (founder/city shared; hq_country held-out) ----
    ("company", "Nike", {"founder": "Phil Knight", "city": "Beaverton", "hq_country": "the United States"}, ()),
    ("company", "Amazon", {"founder": "Jeff Bezos", "city": "Seattle", "hq_country": "the United States"}, ()),
    ("company", "Spotify", {"founder": "Daniel Ek", "city": "Stockholm", "hq_country": "Sweden"}, ()),
    ("company", "IKEA", {"founder": "Ingvar Kamprad", "city": "Almhult", "hq_country": "Sweden"}, ()),
    ("company", "Lego", {"founder": "Ole Kirk Christiansen", "city": "Billund", "hq_country": "Denmark"}, ()),
    ("company", "Nestle", {"founder": "Henri Nestle", "city": "Vevey", "hq_country": "Switzerland"}, ()),
    ("company", "Adidas", {"founder": "Adolf Dassler", "city": "Herzogenaurach", "hq_country": "Germany"}, ()),
    ("company", "Porsche", {"founder": "Ferdinand Porsche", "city": "Stuttgart", "hq_country": "Germany"}, ()),
    ("company", "Toyota", {"founder": "Kiichiro Toyoda", "city": "Toyota", "hq_country": "Japan"}, ()),
    ("company", "Sony", {"founder": "Akio Morita", "city": "Tokyo", "hq_country": "Japan"}, ()),
    ("company", "Nintendo", {"founder": "Fusajiro Yamauchi", "city": "Kyoto", "hq_country": "Japan"}, ()),
    ("company", "BMW", {"city": "Munich", "hq_country": "Germany"}, ()),
    ("company", "Volkswagen", {"city": "Wolfsburg", "hq_country": "Germany"}, ()),
    ("company", "Microsoft", {"founder": "Bill Gates", "city": "Redmond", "hq_country": "the United States"}, ()),
    ("company", "Apple", {"founder": "Steve Jobs", "city": "Cupertino", "hq_country": "the United States"}, ()),
    ("company", "Netflix", {"founder": "Reed Hastings", "city": "Los Gatos", "hq_country": "the United States"}, ()),
    ("company", "Oracle", {"founder": "Larry Ellison", "city": "Austin", "hq_country": "the United States"}, ()),
    ("company", "Walmart", {"founder": "Sam Walton", "city": "Bentonville", "hq_country": "the United States"}, ()),
    # ---- Films (director & release_year: BOTH held-out; iconic Slice D matched pairs) ----
    ("film", "Jaws", {"director": "Steven Spielberg", "release_year": "1975"}, ()),
    ("film", "Jurassic Park", {"director": "Steven Spielberg", "release_year": "1993"}, ()),
    ("film", "Raiders of the Lost Ark", {"director": "Steven Spielberg", "release_year": "1981"}, ()),
    ("film", "Saving Private Ryan", {"director": "Steven Spielberg", "release_year": "1998"}, ()),
    ("film", "Inception", {"director": "Christopher Nolan", "release_year": "2010"}, ()),
    ("film", "Interstellar", {"director": "Christopher Nolan", "release_year": "2014"}, ()),
    ("film", "The Dark Knight", {"director": "Christopher Nolan", "release_year": "2008"}, ()),
    ("film", "Dunkirk", {"director": "Christopher Nolan", "release_year": "2017"}, ()),
    ("film", "Memento", {"director": "Christopher Nolan", "release_year": "2000"}, ()),
    ("film", "Titanic", {"director": "James Cameron", "release_year": "1997"}, ()),
    ("film", "Avatar", {"director": "James Cameron", "release_year": "2009"}, ()),
    ("film", "The Terminator", {"director": "James Cameron", "release_year": "1984"}, ()),
    ("film", "Aliens", {"director": "James Cameron", "release_year": "1986"}, ()),
    ("film", "Pulp Fiction", {"director": "Quentin Tarantino", "release_year": "1994"}, ()),
    ("film", "Reservoir Dogs", {"director": "Quentin Tarantino", "release_year": "1992"}, ()),
    ("film", "Django Unchained", {"director": "Quentin Tarantino", "release_year": "2012"}, ()),
    ("film", "The Godfather", {"director": "Francis Ford Coppola", "release_year": "1972"}, ()),
    ("film", "Apocalypse Now", {"director": "Francis Ford Coppola", "release_year": "1979"}, ()),
    ("film", "Alien", {"director": "Ridley Scott", "release_year": "1979"}, ()),
    ("film", "Blade Runner", {"director": "Ridley Scott", "release_year": "1982"}, ()),
    ("film", "Gladiator", {"director": "Ridley Scott", "release_year": "2000"}, ()),
    ("film", "The Shining", {"director": "Stanley Kubrick", "release_year": "1980"}, ()),
    ("film", "A Clockwork Orange", {"director": "Stanley Kubrick", "release_year": "1971"}, ()),
    ("film", "Full Metal Jacket", {"director": "Stanley Kubrick", "release_year": "1987"}, ()),
    ("film", "Taxi Driver", {"director": "Martin Scorsese", "release_year": "1976"}, ()),
    ("film", "Goodfellas", {"director": "Martin Scorsese", "release_year": "1990"}, ()),
    ("film", "Psycho", {"director": "Alfred Hitchcock", "release_year": "1960"}, ()),
    ("film", "Vertigo", {"director": "Alfred Hitchcock", "release_year": "1958"}, ()),
    ("film", "Rear Window", {"director": "Alfred Hitchcock", "release_year": "1954"}, ()),
    ("film", "Spirited Away", {"director": "Hayao Miyazaki", "release_year": "2001"}, ()),
    ("film", "My Neighbor Totoro", {"director": "Hayao Miyazaki", "release_year": "1988"}, ()),
    ("film", "Princess Mononoke", {"director": "Hayao Miyazaki", "release_year": "1997"}, ()),
    ("film", "Star Wars", {"director": "George Lucas", "release_year": "1977"}, ()),
    ("film", "American Graffiti", {"director": "George Lucas", "release_year": "1973"}, ()),
    ("film", "Beetlejuice", {"director": "Tim Burton", "release_year": "1988"}, ()),
    ("film", "Edward Scissorhands", {"director": "Tim Burton", "release_year": "1990"}, ()),
    ("film", "Back to the Future", {"director": "Robert Zemeckis", "release_year": "1985"}, ()),
    ("film", "Forrest Gump", {"director": "Robert Zemeckis", "release_year": "1994"}, ()),
    # ---- Literary works (book_author, pub_year, setting_place, protagonist: ALL held-out) ----
    ("literary_work", "Nineteen Eighty-Four", {"book_author": "George Orwell", "pub_year": "1949", "protagonist": "Winston Smith"}, ()),
    ("literary_work", "Animal Farm", {"book_author": "George Orwell", "pub_year": "1945"}, ()),
    ("literary_work", "Macbeth", {"book_author": "William Shakespeare", "setting_place": "Scotland"}, ()),
    ("literary_work", "Romeo and Juliet", {"book_author": "William Shakespeare", "setting_place": "Verona"}, ()),
    ("literary_work", "Othello", {"book_author": "William Shakespeare", "setting_place": "Venice"}, ()),
    ("literary_work", "The Iliad", {"book_author": "Homer", "protagonist": "Achilles"}, ()),
    ("literary_work", "The Odyssey", {"book_author": "Homer", "protagonist": "Odysseus"}, ()),
    ("literary_work", "Pride and Prejudice", {"book_author": "Jane Austen", "pub_year": "1813"}, ()),
    ("literary_work", "Sense and Sensibility", {"book_author": "Jane Austen", "pub_year": "1811"}, ()),
    ("literary_work", "The Great Gatsby", {"book_author": "F. Scott Fitzgerald", "pub_year": "1925"}, ()),
    ("literary_work", "Tender Is the Night", {"book_author": "F. Scott Fitzgerald", "pub_year": "1934"}, ()),
    ("literary_work", "Oliver Twist", {"book_author": "Charles Dickens", "pub_year": "1838"}, ()),
    ("literary_work", "A Tale of Two Cities", {"book_author": "Charles Dickens", "pub_year": "1859"}, ()),
    ("literary_work", "Great Expectations", {"book_author": "Charles Dickens", "pub_year": "1861"}, ()),
    ("literary_work", "The Hobbit", {"book_author": "J. R. R. Tolkien", "pub_year": "1937"}, ()),
    ("literary_work", "The Silmarillion", {"book_author": "J. R. R. Tolkien", "pub_year": "1977"}, ()),
    ("literary_work", "Crime and Punishment", {"book_author": "Fyodor Dostoevsky", "pub_year": "1866"}, ()),
    ("literary_work", "The Brothers Karamazov", {"book_author": "Fyodor Dostoevsky", "pub_year": "1880"}, ()),
    ("literary_work", "War and Peace", {"book_author": "Leo Tolstoy", "pub_year": "1869"}, ()),
    ("literary_work", "Anna Karenina", {"book_author": "Leo Tolstoy", "pub_year": "1878"}, ()),
    # ---- Chemical elements (element_group & chemical_symbol: BOTH held-out; 1-token answers) ----
    ("element", "Helium", {"element_group": "noble gas", "chemical_symbol": "He"}, ()),
    ("element", "Neon", {"element_group": "noble gas", "chemical_symbol": "Ne"}, ()),
    ("element", "Argon", {"element_group": "noble gas", "chemical_symbol": "Ar"}, ()),
    ("element", "Xenon", {"element_group": "noble gas", "chemical_symbol": "Xe"}, ()),
    ("element", "Lithium", {"element_group": "alkali metal", "chemical_symbol": "Li"}, ()),
    ("element", "Sodium", {"element_group": "alkali metal", "chemical_symbol": "Na"}, ()),
    ("element", "Potassium", {"element_group": "alkali metal", "chemical_symbol": "K"}, ()),
    ("element", "Fluorine", {"element_group": "halogen", "chemical_symbol": "F"}, ()),
    ("element", "Chlorine", {"element_group": "halogen", "chemical_symbol": "Cl"}, ()),
    ("element", "Bromine", {"element_group": "halogen", "chemical_symbol": "Br"}, ()),
    ("element", "Iodine", {"element_group": "halogen", "chemical_symbol": "I"}, ()),
    ("element", "Gold", {"element_group": "transition metal", "chemical_symbol": "Au"}, ()),
    ("element", "Silver", {"element_group": "transition metal", "chemical_symbol": "Ag"}, ()),
    ("element", "Iron", {"element_group": "transition metal", "chemical_symbol": "Fe"}, ()),
    ("element", "Copper", {"element_group": "transition metal", "chemical_symbol": "Cu"}, ()),
    # ---- Landmarks (city shared; continent held-out) ----
    ("landmark", "the Eiffel Tower", {"city": "Paris", "continent": "Europe"}, ()),
    ("landmark", "the Colosseum", {"city": "Rome", "continent": "Europe"}, ()),
    ("landmark", "the Taj Mahal", {"city": "Agra", "continent": "Asia"}, ()),
    ("landmark", "the Great Pyramid of Giza", {"city": "Giza", "continent": "Africa"}, ()),
    ("landmark", "the Statue of Liberty", {"city": "New York", "continent": "North America"}, ()),
    ("landmark", "the Sagrada Familia", {"city": "Barcelona", "continent": "Europe"}, ()),
    # ---- Historical figures (nationality/field/city shared; rich aliases) ----
    ("historical_figure", "Louis XIV", {"nationality": "French", "field": "monarchy", "city": "Saint-Germain-en-Laye"}, ("the Sun King",)),
    ("historical_figure", "Margaret Thatcher", {"nationality": "British", "field": "politics", "city": "Grantham"}, ("the Iron Lady",)),
]

MIN_ENTITIES = 40
MIN_ALIASES = 20
MIN_PAIRS_PER_SLICE = 80


@dataclass
class EntityRecord:
    name: str
    category: str
    relations: dict          # relation -> answer
    aliases: tuple           # surface-disjoint aliases


@dataclass
class EntityKeyBank:
    entities: dict                       # canonical name -> EntityRecord
    alias_to_entity: dict                # alias (normalized) -> canonical name
    relations_shared: tuple
    relations_held_out: tuple
    cf_subject_norms: frozenset          # CounterFact subj_norm set (for disjointness audit)
    excluded_cf: tuple                   # bank entities dropped due to CF overlap
    fingerprint: str                     # SHA-256 of canonical JSON

    def to_json_obj(self) -> dict:
        return {
            "entities": {
                name: {"category": r.category, "relations": r.relations, "aliases": list(r.aliases)}
                for name, r in sorted(self.entities.items())
            },
            "alias_to_entity": dict(sorted(self.alias_to_entity.items())),
            "relations_shared": list(self.relations_shared),
            "relations_held_out": list(self.relations_held_out),
            "excluded_cf": list(self.excluded_cf),
            "fingerprint": self.fingerprint,
        }


def build_entity_key_bank(cf_prepared_path: Path, min_entities: int = MIN_ENTITIES,
                          min_aliases: int = MIN_ALIASES) -> EntityKeyBank:
    """Deterministic EntityKeyBank builder with the full invariant battery:
      * >= min_entities well-known entities across categories,
      * >= min_aliases surface-disjoint aliases (ZERO shared content-word tokens),
      * strict disjointness from CounterFact subjects (auto-exclude + fail-closed),
      * held-out relations verified ABSENT from CounterFact's relation inventory,
      * SHA-256 fingerprint over the canonical JSON (reproducibility).
    Raises ValueError (fail-closed) if any invariant is violated.
    """
    # --- CounterFact subject norms + relation inventory (runtime ground truth) ---
    cf_subject_norms = set()
    cf_relations = set()
    with open(cf_prepared_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                continue
            sn = row.get("subj_norm") or norm_entity(row.get("subject", ""))
            if sn:
                cf_subject_norms.add(sn)
            rel = row.get("relation")
            if rel:
                cf_relations.add(rel)
    cf_subject_norms = frozenset(cf_subject_norms)

    # --- Build records; exclude CF-overlapping entities (fail-closed) ---
    entities: dict = {}
    alias_to_entity: dict = {}
    excluded_cf = []
    for category, name, relations, aliases in ENTITY_TABLE:
        if norm_entity(name) in cf_subject_norms:
            excluded_cf.append(name)
            continue
        entities[name] = EntityRecord(name=name, category=category, relations=dict(relations),
                                      aliases=tuple(aliases))

    # --- Alias surface-disjointness invariant: ZERO shared content-word tokens ---
    for name, rec in entities.items():
        canonical_tokens = content_tokens(name)
        for alias in rec.aliases:
            alias_tokens = content_tokens(alias)
            shared = canonical_tokens & alias_tokens
            if shared:
                raise ValueError(
                    f"alias surface-disjointness violated: {alias!r} -> {name!r} shares "
                    f"content tokens {sorted(shared)}")
            anorm = norm_entity(alias)
            if anorm in alias_to_entity and alias_to_entity[anorm] != name:
                raise ValueError(f"alias {alias!r} maps to multiple entities")
            alias_to_entity[anorm] = name

    # --- Held-out relations must be ABSENT from CounterFact inventory (exact OR keyword) ---
    cf_rels_lower = {r.lower() for r in cf_relations}
    for rel in RELATIONS_HELD_OUT:
        if rel in cf_relations:
            raise ValueError(
                f"held-out relation {rel!r} is unexpectedly present in CounterFact inventory "
                f"(Slice B invalid); re-map it or extend the held-out set")
        kws = HELD_OUT_CF_KEYWORDS.get(rel, ())
        for kw in kws:
            if any(kw in tmpl for tmpl in cf_rels_lower):
                raise ValueError(
                    f"held-out relation {rel!r} keyword {kw!r} appears in CounterFact templates "
                    f"(Slice B invalid)")

    # --- Minima (fail-closed) ---
    n_alias_count = sum(len(r.aliases) for r in entities.values())
    if len(entities) < min_entities:
        raise ValueError(
            f"EntityKeyBank has only {len(entities)} entities after CF exclusion (<{min_entities}); "
            f"excluded: {sorted(excluded_cf)}")
    if n_alias_count < min_aliases:
        raise ValueError(
            f"EntityKeyBank has only {n_alias_count} aliases after CF exclusion (<{min_aliases})")

    # --- SHA-256 fingerprint over canonical JSON ---
    canon = json.dumps(_bank_canonical_obj(entities, alias_to_entity), sort_keys=True,
                       separators=(",", ":"), ensure_ascii=False)
    fingerprint = hashlib.sha256(canon.encode("utf-8")).hexdigest()

    return EntityKeyBank(
        entities=entities, alias_to_entity=alias_to_entity,
        relations_shared=RELATIONS_SHARED, relations_held_out=RELATIONS_HELD_OUT,
        cf_subject_norms=cf_subject_norms, excluded_cf=tuple(sorted(excluded_cf)),
        fingerprint=fingerprint,
    )


def _bank_canonical_obj(entities: dict, alias_to_entity: dict) -> dict:
    return {
        "entities": {n: {"category": r.category, "relations": r.relations, "aliases": list(r.aliases)}
                     for n, r in sorted(entities.items())},
        "alias_to_entity": dict(sorted(alias_to_entity.items())),
    }


# ---------------------------------------------------------------------------
# 2. EntityKeyPair construction + HARD triple-disjointness invariant
# ---------------------------------------------------------------------------
@dataclass
class EntityKeyPair:
    pair_id: str
    slice: str                 # "A" | "B" | "C" | "D"
    e_a: str                   # donor entity (canonical)
    cat_a: str
    r_1: str
    a_source: str              # R_1(E_A)
    e_b: str                   # recipient entity (canonical)
    cat_b: str
    r_2: str
    a_orig: str                # R_2(E_B)
    a_expected: str            # R_2(E_A)
    e_c: str                   # matched wrong-donor entity (!= E_A, E_B; for Slice D = same-A_source sibling)
    a_source_wrong: str        # R_1(E_C)
    a_expected_wrong: str      # R_2(E_C)  (!= A_expected, A_orig)
    alias_a: str               # donor-prompt subject surface (alias for Slice C, else canonical)
    donor_surface_idx: int = 0  # index into [e_a]+aliases for the donor-prompt subject surface
    matched_group_id: str = ""  # non-empty for Slice D: links Arm 0 (E_1) and Arm 1 (E_2)
    matched_arm: int = -1       # 0 or 1 for Slice D; -1 for Slices A/B/C

    def donor_prompt(self) -> str:
        return RELATION_TEMPLATES[(self.cat_a, self.r_1)].format(entity=self.alias_a)

    def recipient_prompt(self) -> str:
        return RELATION_TEMPLATES[(self.cat_b, self.r_2)].format(entity=self.e_b)


def _assert_triple_disjoint(pair: EntityKeyPair) -> None:
    """HARD invariant: norm(A_source), norm(A_orig), norm(A_expected) pairwise distinct AND
    distinct first-word/answer stems; wrong-donor answers distinct from the real trio
    (for Slice D, E_C is the same-A_source matched sibling so norm(A_source_wrong) == norm(A_source)
    is asserted instead, while A_expected_wrong must have a distinct 4th stem)."""
    trio = {
        "A_source": norm_entity(pair.a_source),
        "A_orig": norm_entity(pair.a_orig),
        "A_expected": norm_entity(pair.a_expected),
    }
    if len(set(trio.values())) != 3:
        raise ValueError(f"triple-disjointness violated for {pair.pair_id}: {trio}")
    stems = {answer_stem(v) for v in trio.values()}
    if len(stems) != 3:
        raise ValueError(f"distinct-answer-stem invariant violated for {pair.pair_id}: {trio}")
    if pair.slice == "D":
        if norm_entity(pair.a_source_wrong) != trio["A_source"]:
            raise ValueError(
                f"Slice D same-source-answer invariant violated for {pair.pair_id}: "
                f"{pair.a_source_wrong!r} != {pair.a_source!r}")
        if answer_stem(pair.a_expected_wrong) in stems:
            raise ValueError(f"Slice D sibling expected-answer stem collides for {pair.pair_id}")
    else:
        if norm_entity(pair.a_source_wrong) in set(trio.values()):
            raise ValueError(f"wrong-donor A_source collides for {pair.pair_id}")
    if norm_entity(pair.a_expected_wrong) in set(trio.values()):
        raise ValueError(f"wrong-donor A_expected collides for {pair.pair_id}")
    if norm_entity(pair.e_c) in {norm_entity(pair.e_a), norm_entity(pair.e_b)}:
        raise ValueError(f"wrong-donor entity collides with E_A/E_B for {pair.pair_id}")


def _pick_wrong_donor(e_a: str, e_b: str, r_1: str, r_2: str, a_expected: str, a_orig: str,
                      bank: EntityKeyBank, rng: random.Random) -> tuple:
    """Select E_C != E_A, E_B such that R_1(E_C) and R_2(E_C) are defined and differ from
    A_expected / A_orig / A_source.  Returns (e_c, a_source_wrong, a_expected_wrong) or None."""
    candidates = [n for n in bank.entities
                  if norm_entity(n) not in {norm_entity(e_a), norm_entity(e_b)}]
    rng.shuffle(candidates)
    for e_c in candidates:
        rec = bank.entities[e_c]
        if r_1 not in rec.relations or r_2 not in rec.relations:
            continue
        a_src_w = rec.relations[r_1]
        a_exp_w = rec.relations[r_2]
        if norm_entity(a_src_w) in {norm_entity(a_expected), norm_entity(a_orig)}:
            continue
        if norm_entity(a_exp_w) in {norm_entity(a_expected), norm_entity(a_orig)}:
            continue
        if norm_entity(a_src_w) == norm_entity(a_exp_w):
            continue
        return e_c, a_src_w, a_exp_w
    return None


SLICE_D_SCHEMAS = (
    ("film", "director", "release_year"),
    ("literary_work", "book_author", "pub_year"),
    ("literary_work", "book_author", "setting_place"),
    ("literary_work", "book_author", "protagonist"),
    ("element", "element_group", "chemical_symbol"),
    ("company", "hq_country", "founder"),
    ("company", "hq_country", "city"),
    ("country", "continent", "capital"),
    ("country", "continent", "currency"),
    ("country", "currency", "capital"),
    ("state", "continent", "capital"),
)


def _build_slice_d_pairs(bank: EntityKeyBank, seed: int) -> list:
    """Build Slice D matched-pair double-switch arms: two distinct entities (E_1, E_2) with
    IDENTICAL donor relation R_1 and IDENTICAL donor answer A_source = R_1(E_1) = R_1(E_2),
    paired on the IDENTICAL recipient host prompt R_2(E_host), expecting distinct answers
    y_1 = R_2(E_1) vs y_2 = R_2(E_2).  Emits 2 linked EntityKeyPair arms per matched group."""
    arms = []
    for cat, r_1, r_2 in SLICE_D_SCHEMAS:
        # Entities in this category defining both R_1 and R_2.
        cat_ents = sorted(
            n for n, rec in bank.entities.items()
            if rec.category == cat and r_1 in rec.relations and r_2 in rec.relations
        )
        # Group by normalized A_source = R_1(E).
        by_src: dict = {}
        for n in cat_ents:
            src_norm = norm_entity(bank.entities[n].relations[r_1])
            by_src.setdefault(src_norm, []).append(n)
        for src_norm, members in sorted(by_src.items()):
            if len(members) < 2:
                continue
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    e_1, e_2 = members[i], members[j]
                    rec_1, rec_2 = bank.entities[e_1], bank.entities[e_2]
                    a_src = rec_1.relations[r_1]
                    y_1, y_2 = rec_1.relations[r_2], rec_2.relations[r_2]
                    if norm_entity(y_1) == norm_entity(y_2):
                        continue
                    if len({answer_stem(a_src), answer_stem(y_1), answer_stem(y_2)}) < 3:
                        continue
                    # Pick deterministic host E_host (same category, defines R_2, prefer R_1 != a_src).
                    hosts_diff_src = []
                    hosts_same_src = []
                    for h in cat_ents:
                        if h in (e_1, e_2):
                            continue
                        y_h = bank.entities[h].relations[r_2]
                        if len({answer_stem(a_src), answer_stem(y_1), answer_stem(y_2),
                                answer_stem(y_h)}) < 4:
                            continue
                        if norm_entity(bank.entities[h].relations[r_1]) != src_norm:
                            hosts_diff_src.append(h)
                        else:
                            hosts_same_src.append(h)
                    host_pool = hosts_diff_src if hosts_diff_src else hosts_same_src
                    if not host_pool:
                        continue
                    rng = random.Random(det_seed(seed, "pc06b_sliceD_host", cat, r_1, r_2, e_1, e_2))
                    e_host = host_pool[rng.randrange(len(host_pool))]
                    y_host = bank.entities[e_host].relations[r_2]
                    gid = f"D:{cat}|{r_1}={a_src}|{r_2}|{e_1}_vs_{e_2}|host={e_host}"
                    arm0 = EntityKeyPair(
                        pair_id=f"{gid}|arm0:{e_1}", slice="D",
                        e_a=e_1, cat_a=cat, r_1=r_1, a_source=a_src,
                        e_b=e_host, cat_b=cat, r_2=r_2, a_orig=y_host, a_expected=y_1,
                        e_c=e_2, a_source_wrong=rec_2.relations[r_1], a_expected_wrong=y_2,
                        alias_a=e_1, donor_surface_idx=0, matched_group_id=gid, matched_arm=0,
                    )
                    arm1 = EntityKeyPair(
                        pair_id=f"{gid}|arm1:{e_2}", slice="D",
                        e_a=e_2, cat_a=cat, r_1=r_1, a_source=rec_2.relations[r_1],
                        e_b=e_host, cat_b=cat, r_2=r_2, a_orig=y_host, a_expected=y_2,
                        e_c=e_1, a_source_wrong=a_src, a_expected_wrong=y_1,
                        alias_a=e_2, donor_surface_idx=0, matched_group_id=gid, matched_arm=1,
                    )
                    try:
                        _assert_triple_disjoint(arm0)
                        _assert_triple_disjoint(arm1)
                    except ValueError:
                        continue
                    arms.extend([arm0, arm1])
    return arms


def build_entity_key_pairs(bank: EntityKeyBank, seed: int = SEED_DEFAULT) -> dict:
    """Construct candidate pairs for all four slices (A, B, C, D) with the HARD
    triple-disjointness invariant asserted per pair.  Returns {slice: [EntityKeyPair, ...]}
    (unordered; the native-recall preflight in `extract` decides validity + ordering)."""
    pairs = {sl: [] for sl in SLICES}
    names = sorted(bank.entities.keys())
    for slice_id in ("A", "B", "C"):
        rel_pool = RELATIONS_SHARED if slice_id == "A" else (
            RELATIONS_HELD_OUT if slice_id == "B" else None)  # None => any for Slice C
        for e_a in names:
            rec_a = bank.entities[e_a]
            # Slice C requires a surface-disjoint alias on E_A.
            alias_a = None
            if slice_id == "C":
                if not rec_a.aliases:
                    continue
                alias_a = rec_a.aliases[0]
            # Choose ordered (R_1, R_2), R_1 != R_2, both defined on E_A.
            rels_a = sorted(rec_a.relations.keys())
            if rel_pool is not None:
                rels_a = [r for r in rels_a if r in rel_pool]
            if len(rels_a) < 2:
                continue
            for r_1 in rels_a:
                for r_2 in rels_a:
                    if r_1 == r_2:
                        continue
                    # Slice C: relations may be any (mix); for A/B both in family.
                    if rel_pool is not None:
                        if r_2 not in rel_pool:
                            continue
                    a_source = rec_a.relations[r_1]
                    # E_B != E_A with R_2 defined.
                    for e_b in names:
                        if norm_entity(e_b) == norm_entity(e_a):
                            continue
                        rec_b = bank.entities[e_b]
                        if r_2 not in rec_b.relations:
                            continue
                        a_orig = rec_b.relations[r_2]
                        a_expected = rec_a.relations[r_2]
                        rng = random.Random(det_seed(seed, "pc06b_pair", slice_id, e_a, e_b, r_1, r_2))
                        wrong = _pick_wrong_donor(e_a, e_b, r_1, r_2, a_expected, a_orig, bank, rng)
                        if wrong is None:
                            continue
                        e_c, a_src_w, a_exp_w = wrong
                        if slice_id == "C":
                            _surfaces = [e_a] + list(rec_a.aliases)
                            donor_surface_idx = _surfaces.index(alias_a)
                        else:
                            donor_surface_idx = 0
                        pair = EntityKeyPair(
                            pair_id=f"{slice_id}:{e_a}|{r_1}|{e_b}|{r_2}",
                            slice=slice_id, e_a=e_a, cat_a=rec_a.category, r_1=r_1,
                            a_source=a_source, e_b=e_b, cat_b=rec_b.category, r_2=r_2,
                            a_orig=a_orig, a_expected=a_expected, e_c=e_c,
                            a_source_wrong=a_src_w, a_expected_wrong=a_exp_w,
                            alias_a=alias_a if alias_a is not None else e_a,
                            donor_surface_idx=donor_surface_idx,
                        )
                        try:
                            _assert_triple_disjoint(pair)
                        except ValueError:
                            continue  # skip pairs that violate disjointness
                        pairs[slice_id].append(pair)
    pairs["D"] = _build_slice_d_pairs(bank, seed=seed)
    return pairs


# ---------------------------------------------------------------------------
# 3. Outcome scoring (mutually exclusive) + metrics aggregation
# ---------------------------------------------------------------------------
def score_outcome(generated: str, a_expected: str, a_source: str, a_orig: str) -> str:
    """Mutually exclusive outcome label (priority order): entity_key_hit >
    source_answer_intrusion > orig_retention > collapse > other."""
    g = generated or ""
    if matches_any_alias(g, a_expected):
        return "entity_key_hit"
    if matches_any_alias(g, a_source):
        return "source_answer_intrusion"
    if matches_any_alias(g, a_orig):
        return "orig_retention"
    if _is_collapsed(g):
        return "collapse"
    return "other"


def outcome_counts(outcomes: list) -> dict:
    """Rates over a list of outcome labels (mutually exclusive; sum to 1)."""
    n = len(outcomes)
    if n == 0:
        return {"entity_key_hit_rate": 0.0, "source_answer_intrusion_rate": 0.0,
                "orig_retention_rate": 0.0, "collapse_rate": 0.0, "other_rate": 0.0, "n": 0}
    c = {k: sum(1 for o in outcomes if o == k) for k in
         ("entity_key_hit", "source_answer_intrusion", "orig_retention", "collapse", "other")}
    return {
        "entity_key_hit_rate": c["entity_key_hit"] / n,
        "source_answer_intrusion_rate": c["source_answer_intrusion"] / n,
        "orig_retention_rate": c["orig_retention"] / n,
        "collapse_rate": c["collapse"] / n,
        "other_rate": c["other"] / n,
        "n": n,
    }


def compute_slice_d_pair_metrics(kept_pairs: list, outcomes: list, gens: list) -> dict:
    """Compute matched-pair double-switch metrics for Slice D from per-arm outcomes/generations.
    Groups arms by matched_group_id (requiring both arm 0 and arm 1).
    Returns {n_pairs, double_switch_rate, at_least_one_switch_rate, same_output_collapse_rate,
    both_orig_retention_rate, both_switched_flags, per_category, pair_samples}."""
    groups: dict = {}
    for idx, p in enumerate(kept_pairs):
        if not p.matched_group_id:
            continue
        groups.setdefault(p.matched_group_id, {})[p.matched_arm] = (p, outcomes[idx], gens[idx])

    ordered_gids = sorted(gid for gid, arms in groups.items() if 0 in arms and 1 in arms)
    n_pairs = len(ordered_gids)
    if n_pairs == 0:
        return {
            "n_pairs": 0, "double_switch_rate": 0.0, "at_least_one_switch_rate": 0.0,
            "same_output_collapse_rate": 0.0, "both_orig_retention_rate": 0.0,
            "both_switched_flags": [], "per_category": {}, "pair_samples": [],
        }

    both_flags = []
    any_flags = []
    same_out_flags = []
    both_orig_flags = []
    cat_buckets: dict = {}
    all_samples = []

    for gid in ordered_gids:
        p0, o0, g0 = groups[gid][0]
        p1, o1, g1 = groups[gid][1]
        h0 = (o0 == "entity_key_hit")
        h1 = (o1 == "entity_key_hit")
        both = bool(h0 and h1)
        any_hit = bool(h0 or h1)
        s0, s1 = answer_stem(g0), answer_stem(g1)
        same_out = bool(s0 and s1 and s0 == s1)
        both_orig = bool(o0 == "orig_retention" and o1 == "orig_retention")

        both_flags.append(both)
        any_flags.append(any_hit)
        same_out_flags.append(same_out)
        both_orig_flags.append(both_orig)

        cat = p0.cat_a
        cb = cat_buckets.setdefault(cat, {"hits": [], "both": [], "same_out": []})
        cb["hits"].extend([h0, h1])
        cb["both"].append(both)
        cb["same_out"].append(same_out)

        all_samples.append({
            "group_id": gid, "category": cat, "r_1": p0.r_1, "a_source": p0.a_source,
            "r_2": p0.r_2, "recipient_prompt": p0.recipient_prompt(), "a_orig": p0.a_orig,
            "e_1": p0.e_a, "y_1": p0.a_expected, "gen_1": g0, "outcome_1": o0,
            "e_2": p1.e_a, "y_2": p1.a_expected, "gen_2": g1, "outcome_2": o1,
            "both_switched": both, "same_output_collapse": same_out,
        })

    per_category = {}
    for cat, cb in sorted(cat_buckets.items()):
        per_category[cat] = {
            "n_pairs": len(cb["both"]),
            "entity_key_hit_rate": float(np.mean(cb["hits"])),
            "double_switch_rate": float(np.mean(cb["both"])),
            "same_output_collapse_rate": float(np.mean(cb["same_out"])),
        }

    # Always surface iconic film pairs (e.g. Jaws vs Jurassic Park) first in samples, then diverse categories.
    iconic = [s for s in all_samples if "Jaws" in s["e_1"] or "Jurassic Park" in s["e_2"]]
    rest = [s for s in all_samples if s not in iconic]
    pair_samples = (iconic + rest)[:16]

    return {
        "n_pairs": n_pairs,
        "double_switch_rate": float(np.mean(both_flags)),
        "at_least_one_switch_rate": float(np.mean(any_flags)),
        "same_output_collapse_rate": float(np.mean(same_out_flags)),
        "both_orig_retention_rate": float(np.mean(both_orig_flags)),
        "both_switched_flags": both_flags,
        "per_category": per_category,
        "pair_samples": pair_samples,
    }


# ---------------------------------------------------------------------------
# 4. Pre-registered verdict
# ---------------------------------------------------------------------------
def evaluate_entity_key_verdict(results: dict) -> dict:
    """Pre-registered Entity-Key verdict from the eval results dict.

    Verdict gates (Synthesis Item #1 + Slice D double-switch, pre-registered):
      Per slice (A, B, C, D), per direction:
        * best_full (max of full_rigid_L7_L20 and _rc) >= 0.40 * self_swap_same_layer
        * best_full beats l0_embedding_only by >= +15 pp, McNemar p < 0.05
        * matched_wrong_donor <= 0.05 AND haar5_full <= 0.05 AND best_full beats both
          by >= +15 pp, McNemar p < 0.01
        * source_answer_intrusion_rate (of the best_full condition) < 0.10 AND < 0.25 * best_full
      Additional Slice D matched-pair double-switch gate (required for Slice D to pass):
        * best_double_switch >= 0.25 * self_swap_double_switch (with self_swap_double_switch > 0)
        * best_double_switch > l0_double_switch AND pair-level McNemar p < 0.05
        * haar5_double_switch <= 0.05 AND pair-level McNemar p < 0.05

      ENTITY_KEY_SUPPORTED        : ALL 4 slices (A, B, C, D) pass in BOTH directions.
      ENTITY_KEY_PARTIAL_COARSE   : Slices A, B, C pass in both directions, but Slice D fails
                                    (coarse cross-relation transfer without fine-grained
                                    within-attribute disambiguation).
      NARROW_FACTUAL_INTERCHANGE  : Slice A passes in both directions, but not A+B+C.
      BOUNDARY                    : otherwise.
    """
    def _mcnemar_p(block):
        if not block:
            return 1.0
        return float(block.get("mcnemar_p", block.get("p_value", 1.0)))

    def _dir_supported(dir_res: dict) -> tuple:
        reasons = []
        slice_ok = {}
        for sl in SLICES:
            sd = dir_res.get("slices", {}).get(sl)
            if not sd or sd.get("n", 0) == 0:
                slice_ok[sl] = False
                reasons.append(f"slice {sl}: no valid pairs")
                continue
            conds = sd.get("conditions", {})
            full = conds.get("full_rigid_L7_L20", {})
            full_rc = conds.get("full_rigid_L7_L20_rc", {})
            r_full = float(full.get("entity_key_hit_rate", 0.0))
            r_full_rc = float(full_rc.get("entity_key_hit_rate", 0.0))
            use_rc = bool(full_rc) and (r_full_rc > r_full)
            best_full = r_full_rc if use_rc else r_full
            best_blk = full_rc if use_rc else full
            mc_prefix = "full_rigid_rc" if (use_rc and "full_rigid_rc_vs_l0" in conds) else "full_rigid"

            selfswap = float(conds.get("self_swap_same_layer", {}).get("entity_key_hit_rate", 0.0))
            l0 = float(conds.get("l0_embedding_only", {}).get("entity_key_hit_rate", 0.0))
            wrong = float(conds.get("matched_wrong_donor", {}).get("entity_key_hit_rate", 0.0))
            haar = float(conds.get("haar5_full", {}).get("entity_key_hit_rate", 0.0))
            intrusion = float(best_blk.get("source_answer_intrusion_rate", 0.0))

            p_l0 = _mcnemar_p(conds.get(f"{mc_prefix}_vs_l0"))
            p_wrong = _mcnemar_p(conds.get(f"{mc_prefix}_vs_wrong_donor"))
            p_haar = _mcnemar_p(conds.get(f"{mc_prefix}_vs_haar5"))

            ok_ceiling = (best_full >= 0.40 * selfswap) if selfswap > 0 else False
            ok_beats_l0 = (best_full - l0) >= 0.15 and p_l0 < 0.05
            ok_beats_controls = (
                wrong <= 0.05 and haar <= 0.05
                and (best_full - wrong) >= 0.15 and (best_full - haar) >= 0.15
                and p_wrong < 0.01 and p_haar < 0.01
            )
            ok_intrusion = intrusion < 0.10 and intrusion < 0.25 * best_full

            ok_slice = bool(ok_ceiling and ok_beats_l0 and ok_beats_controls and ok_intrusion)
            if not ok_ceiling:
                reasons.append(f"slice {sl}: ceiling share {best_full:.3f} < 0.40*self_swap "
                               f"({selfswap:.3f})")
            if not ok_beats_l0:
                reasons.append(f"slice {sl}: best_full vs l0 gap {best_full - l0:+.3f} < +0.15 "
                               f"or McNemar p={p_l0:.4g} >= 0.05")
            if not ok_beats_controls:
                reasons.append(f"slice {sl}: controls not cleared (wrong={wrong:.3f} p={p_wrong:.4g}, "
                               f"haar={haar:.3f} p={p_haar:.4g}, best_full={best_full:.3f})")
            if not ok_intrusion:
                reasons.append(f"slice {sl}: intrusion {intrusion:.3f} not < 0.10 and < 0.25*hit")

            # Slice D additional matched-pair double-switch gate.
            if sl == "D":
                ds_full = float(full.get("double_switch_rate", 0.0))
                ds_full_rc = float(full_rc.get("double_switch_rate", 0.0))
                use_rc_ds = bool(full_rc) and (ds_full_rc > ds_full)
                best_ds = ds_full_rc if use_rc_ds else ds_full
                ds_prefix = "double_switch_rc" if (use_rc_ds and "double_switch_rc_vs_l0" in conds) else "double_switch"
                ds_self = float(conds.get("self_swap_same_layer", {}).get("double_switch_rate", 0.0))
                ds_l0 = float(conds.get("l0_embedding_only", {}).get("double_switch_rate", 0.0))
                ds_haar = float(conds.get("haar5_full", {}).get("double_switch_rate", 0.0))
                p_ds_l0 = _mcnemar_p(conds.get(f"{ds_prefix}_vs_l0"))
                p_ds_haar = _mcnemar_p(conds.get(f"{ds_prefix}_vs_haar5"))

                ok_ds_ceil = (best_ds >= 0.25 * ds_self) if ds_self > 0 else False
                ok_ds_l0 = (best_ds > ds_l0) and (p_ds_l0 < 0.05)
                ok_ds_haar = (ds_haar <= 0.05) and (best_ds > ds_haar) and (p_ds_haar < 0.05)
                ok_slice = bool(ok_slice and ok_ds_ceil and ok_ds_l0 and ok_ds_haar)
                if not ok_ds_ceil:
                    reasons.append(f"slice D: double_switch {best_ds:.3f} < 0.25*self ({ds_self:.3f})")
                if not ok_ds_l0:
                    reasons.append(f"slice D: double_switch {best_ds:.3f} vs l0 {ds_l0:.3f} (p={p_ds_l0:.4g})")
                if not ok_ds_haar:
                    reasons.append(f"slice D: double_switch {best_ds:.3f} vs haar {ds_haar:.3f} (p={p_ds_haar:.4g})")

            slice_ok[sl] = ok_slice
        return slice_ok, reasons

    verdict = "BOUNDARY"
    detail = {}
    dir_support = {}
    directions_dict = results.get("directions", {})
    for direction, dir_res in directions_dict.items():
        slice_ok, reasons = _dir_supported(dir_res)
        dir_support[direction] = {"slice_ok": slice_ok, "reasons": reasons}

    n_dirs = len(directions_dict)
    all_four_both = (n_dirs == 2) and all(
        all(dir_support[d]["slice_ok"].get(sl) for sl in ("A", "B", "C", "D"))
        for d in directions_dict)
    abc_both = (n_dirs == 2) and all(
        all(dir_support[d]["slice_ok"].get(sl) for sl in ("A", "B", "C"))
        for d in directions_dict)
    slice_a_both = (n_dirs == 2) and all(
        dir_support[d]["slice_ok"].get("A") for d in directions_dict)

    if all_four_both:
        verdict = "ENTITY_KEY_SUPPORTED"
    elif abc_both:
        verdict = "ENTITY_KEY_PARTIAL_COARSE"
    elif slice_a_both:
        verdict = "NARROW_FACTUAL_INTERCHANGE"
    else:
        verdict = "BOUNDARY"

    return {"verdict": verdict, "direction_support": dir_support, "detail": detail}


# ---------------------------------------------------------------------------
# 5. GPU stages (lazy heavy imports so pure-logic stays torch-free)
# ---------------------------------------------------------------------------
def _set_thread_env():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    try:
        import torch
        torch.set_num_threads(2)
    except Exception:
        pass


def _atomic_write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default, ensure_ascii=False)
    os.replace(tmp, path)


def assert_ssm_uncached(pc06_dir: Path, model_key: str) -> None:
    """Hard-assert the Falcon-Mamba uncached decode guard from the Phase-6 preflight
    checkpoint (ssm_generate_mode == 'uncached', use_kernels=False).  Fail-closed."""
    candidates = [
        pc06_dir / f"preflight_{model_key}.json",
        pc06_dir / "preflight" / f"{model_key}_preflight.json",
    ]
    ckpt = next((p for p in candidates if p.exists()), None)
    if ckpt is None:
        raise SystemExit(
            f"[FATAL] missing Phase-6 preflight checkpoint (checked {candidates[0]} and "
            f"{candidates[1]}); run pc06_alien_architectures.py --stage preflight "
            f"--model {model_key} first (the uncached Mamba decode guard is a HARD prerequisite for PC-06b)")
    data = json.loads(ckpt.read_text())
    mode = data.get("ssm_generate_mode") or data.get("ssm_uncached_mode")
    if model_key in SSM_MODELS and mode != "uncached":
        raise SystemExit(
            f"[FATAL] {model_key} SSM decode mode is {mode!r}, not 'uncached'; the uncached "
            f"decode guard (use_cache=False, use_kernels=False) is mandatory for PC-06b")


def gpu_temp_c() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            return float(torch.cuda.temperature_max())
    except Exception:
        pass
    try:
        out = os.popen("nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits").read()
        return float(out.strip().splitlines()[0])
    except Exception:
        return -1.0


def check_thermal(abort_c: float) -> None:
    t = gpu_temp_c()
    if t >= abort_c:
        raise SystemExit(f"[THERMAL ABORT] GPU temperature {t:.1f} C >= {abort_c:.1f} C; halting.")


# ---------------------------------------------------------------------------
# Stage: extract  (bank + pairs + native-recall preflight + activations)
# ---------------------------------------------------------------------------
def cmd_extract(args) -> None:
    _set_thread_env()
    import torch
    from wf24_platos_key_phase1 import (find_subject_final_token, matches_target,
                                        sha256_file)
    from pc06_alien_architectures import (MODEL_SPECS_PC06, load_model_and_tokenizer,
                                          build_provenance, peak_vram_gib)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert_ssm_uncached(Path(args.pc06_dir), "falcon-mamba-7b")

    # 1. Bank + candidate pairs (deterministic; CF-disjointness enforced).
    bank = build_entity_key_bank(Path(args.counterfact_prepared))
    print(f"[extract] EntityKeyBank: {len(bank.entities)} entities, "
          f"{sum(len(r.aliases) for r in bank.entities.values())} aliases, "
          f"fingerprint={bank.fingerprint[:16]}..., excluded_cf={len(bank.excluded_cf)}")
    candidate_pairs = build_entity_key_pairs(bank, seed=args.seed)
    for sl in SLICES:
        print(f"[extract] slice {sl}: {len(candidate_pairs[sl])} candidate pairs")

    # 2. Enumerate every bank prompt (canonical + alias subject surfaces) for recall flags.
    bank_prompts = _enumerate_bank_prompts(bank)
    print(f"[extract] {len(bank_prompts)} bank prompts to run per model")

    # 2b. CounterFact train rows for the L0 embedding-map fit (frozen; train split only).
    cf_train_rows = _load_cf_train_rows(Path(args.counterfact_prepared))
    print(f"[extract] {len(cf_train_rows)} CounterFact train rows for L0 map fit")

    # 3. Per-model extraction (one model on GPU at a time).
    per_model = {}
    for model_key, model_dir in _model_dirs(args):
        meta_path = out_dir / f"extract_{model_key}.json"
        acts_path = out_dir / f"extract_{model_key}_acts.npz"
        cfl0_path = out_dir / f"extract_{model_key}_cf_l0.npz"
        if args.resume and meta_path.exists() and acts_path.exists() and cfl0_path.exists():
            print(f"[extract] resumed {model_key} from {meta_path}")
            per_model[model_key] = json.loads(meta_path.read_text())
            continue
        check_thermal(args.abort_gpu_temp_c)
        spec = MODEL_SPECS_PC06[model_key]
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        print(f"[extract] loading {model_key} @ layer {FROZEN_LAYER[model_key]} ...", flush=True)
        model, tokenizer = load_model_and_tokenizer(model_key, str(model_dir))
        layer_idx = FROZEN_LAYER[model_key]
        ssm_uncached = model_key in SSM_MODELS
        layers, container_path = _get_layers(model, spec["num_layers"], model_key)
        print(f"[extract] resolved layer container '{container_path}' ({len(layers)} layers)", flush=True)

        recall = {}          # (entity, relation) -> bool  (canonical surface si==0 only)
        recall_by_pid = {}   # prompt_id -> bool  (per-surface native recall, incl. aliases)
        valid_span = {}      # prompt_id -> bool
        acts_layer = {}      # prompt_id -> np.ndarray (subject-final activation @ layer)
        acts_l0 = {}         # prompt_id -> np.ndarray (subject-final L0 embedding)
        gen_text = {}        # prompt_id -> generated string

        for pid, prompt, ent, rel, subj_start, subj_end in bank_prompts:
            check_thermal(args.abort_gpu_temp_c)
            ids, subj_final, span_ok = find_subject_final_token(
                tokenizer, prompt, subj_start, subj_end)
            gen, act_layer, act_l0, valid = _run_prompt_extract(
                model, tokenizer, layers, layer_idx, ids, subj_final,
                ssm_uncached=ssm_uncached, max_new_tokens=args.max_new_tokens)
            gen_text[pid] = gen
            valid_span[pid] = bool(valid and span_ok)
            if valid:
                acts_layer[pid] = act_layer
                acts_l0[pid] = act_l0
            answer = bank.entities[ent].relations.get(rel)
            recalled_here = bool(span_ok and valid and answer and matches_any_alias(gen, answer))
            recall_by_pid[pid] = recalled_here
            if pid.endswith("|0"):
                recall[(ent, rel)] = recalled_here

        # 3b. L0 input-embedding at subject-final token for CF train rows (L0 map fit).
        cf_l0_indices, cf_l0_vecs = _extract_cf_l0(model, tokenizer, cf_train_rows)

        # Save dense arrays compactly in binary .npz (avoids multi-GB JSON serialization).
        act_pids = sorted(acts_layer.keys())
        np.savez(
            acts_path,
            pids=np.asarray(act_pids, dtype=object),
            acts_layer=np.asarray([acts_layer[p] for p in act_pids], dtype=np.float32),
            acts_l0=np.asarray([acts_l0[p] for p in act_pids], dtype=np.float32),
        )
        np.savez(
            cfl0_path,
            row_indices=np.asarray(cf_l0_indices, dtype=np.int64),
            vecs=np.asarray(cf_l0_vecs, dtype=np.float32),
        )

        per_model[model_key] = {
            "recall": {f"{e}|{r}": v for (e, r), v in recall.items()},
            "recall_by_pid": recall_by_pid,
            "valid_span": valid_span,
            "gen_text": gen_text,
            "acts_npz": acts_path.name,
            "cf_l0_npz": cfl0_path.name,
            "n_acts": len(act_pids),
            "n_cf_l0": len(cf_l0_indices),
            "provenance": build_provenance(args, extra={"model_key": model_key}),
            "peak_vram_gib": peak_vram_gib(),
        }
        _atomic_write_json(meta_path, per_model[model_key])
        del model, tokenizer, layers
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        time.sleep(args.cooldown_s)

    # 4. Native-recall preflight: valid pairs per direction.
    valid_pairs = _preflight_valid_pairs(candidate_pairs, per_model, bank)
    for direction in ("llama31-8b->falcon-mamba-7b", "falcon-mamba-7b->llama31-8b"):
        donor, recip = direction.split("->")
        print(f"[extract] direction {direction}: valid pairs "
              + ", ".join(f"{sl}={len(valid_pairs[direction][sl])}" for sl in SLICES))

    _atomic_write_json(out_dir / "extract_pairs.json", {
        "bank": bank.to_json_obj(),
        "candidate_pairs": {sl: [_pair_to_obj(p) for p in pairs] for sl, pairs in candidate_pairs.items()},
        "valid_pairs": {d: {sl: [_pair_to_obj(p) for p in pairs]
                             for sl, pairs in per_dir.items()}
                         for d, per_dir in valid_pairs.items()},
        "bank_prompts": [list(bp[:5]) for bp in bank_prompts],
        "cf_train_row_count": len(cf_train_rows),
    })
    print(f"[extract] wrote {out_dir/'extract_pairs.json'}")


def _load_cf_train_rows(cf_prepared_path: Path) -> list:
    """Load CounterFact train-split rows (dict) in file order; index == position here."""
    rows = []
    with open(cf_prepared_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("split") == "train":
                rows.append(row)
    return rows


def _extract_cf_l0(model, tokenizer, cf_train_rows: list) -> tuple:
    """L0 INPUT-embedding at the subject-final token for each CF train row (batched,
    embedding-only; no transformer forward).  Returns (row_indices_list, vecs_float32_ndarray)."""
    import torch
    from wf24_platos_key_phase1 import find_subject_final_token
    emb = model.get_input_embeddings()
    all_indices = []
    all_vecs = []
    batch, batch_rows = [], []

    def flush():
        if not batch:
            return
        max_len = max(len(ids) for ids in batch)
        pad_id = tokenizer.pad_token_id
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        cols = torch.zeros(len(batch), dtype=torch.long)
        for bi, (ids, col) in enumerate(batch_rows):
            pad = max_len - len(ids)
            input_ids[bi, pad:] = torch.tensor(ids, dtype=torch.long)
            cols[bi] = pad + col
        input_ids = input_ids.to("cuda:0")
        cols = cols.to("cuda:0")
        with torch.no_grad():
            emb_out = emb(input_ids)
        hidden = emb_out[0] if isinstance(emb_out, tuple) else emb_out
        b_ar = torch.arange(hidden.shape[0], device=hidden.device)
        vecs = hidden[b_ar, cols, :].detach().float().cpu().numpy()
        all_indices.extend(batch_row_indices)
        all_vecs.append(vecs)
        batch.clear()
        batch_rows.clear()
        batch_row_indices.clear()

    batch_row_indices = []
    for row_idx, row in enumerate(cf_train_rows):
        ids, subj_final, ok = find_subject_final_token(
            tokenizer, row["prompt"], row["subj_start"], row["subj_end"])
        if not ok:
            continue
        batch.append(ids)
        batch_rows.append((ids, subj_final))
        batch_row_indices.append(row_idx)
        if len(batch) >= 64:
            flush()
    flush()
    vecs_arr = np.concatenate(all_vecs, axis=0) if all_vecs else np.zeros((0, 0), dtype=np.float32)
    return all_indices, vecs_arr


def _enumerate_bank_prompts(bank: EntityKeyBank) -> list:
    """All (entity, relation) prompts (canonical + each alias as donor subject surface)."""
    prompts = []
    for name, rec in sorted(bank.entities.items()):
        surfaces = [name] + list(rec.aliases)
        for rel, answer in sorted(rec.relations.items()):
            for si, surface in enumerate(surfaces):
                template = RELATION_TEMPLATES.get((rec.category, rel))
                if template is None:
                    continue
                prompt = template.format(entity=surface)
                # subject span = the surface occurrence in the prompt
                subj_start = prompt.find(surface)
                subj_end = subj_start + len(surface)
                pid = f"{name}|{rel}|{si}"
                prompts.append((pid, prompt, name, rel, subj_start, subj_end))
    return prompts


def _run_prompt_extract(model, tokenizer, layers, layer_idx, ids, subj_final,
                        ssm_uncached: bool, max_new_tokens: int):
    """Run one prompt: greedy generation + subject-final activation @ layer (OUTPUT convention,
    matching the audited wf24/pc06 warm-cache extraction) + L0 input-embedding.
    `ids` is the token-id list from find_subject_final_token.  Returns
    (gen_text, act_layer, act_l0, valid)."""
    import torch
    from pc06_alien_architectures import unified_greedy_generate
    act_layer = [None]
    act_l0 = [None]

    def layer_hook(module, inputs, output):
        # Audited convention: capture the layer OUTPUT (post-layer residual stream); fire only
        # once on prefill at the subject-final column.
        if act_layer[0] is None:
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.dim() == 3 and hidden.shape[1] > subj_final:
                act_layer[0] = hidden[0, subj_final].detach().float().cpu().numpy()
        return output

    def emb_hook(module, inputs, output):
        # L0 INPUT embedding (embed_tokens output) at the subject-final column (prefill only).
        if act_l0[0] is None:
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.dim() == 3 and hidden.shape[1] > subj_final:
                act_l0[0] = hidden[0, subj_final].detach().float().cpu().numpy()
        return output

    emb_module = model.get_input_embeddings()
    input_ids = torch.tensor([ids], dtype=torch.long).to("cuda:0")   # (1, T), no padding
    attn_mask = torch.ones_like(input_ids)
    h_layer = layers[layer_idx].register_forward_hook(layer_hook)
    h_emb = emb_module.register_forward_hook(emb_hook)
    try:
        with torch.no_grad():
            gen_ids = unified_greedy_generate(model, input_ids, attn_mask,
                                              max_new_tokens=max_new_tokens,
                                              ssm_uncached=ssm_uncached)
    finally:
        h_layer.remove()
        h_emb.remove()
    gen = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
    valid = act_layer[0] is not None and act_l0[0] is not None
    return gen, act_layer[0], act_l0[0], valid


def _select_slice_d_stratified(valid_groups: list, max_groups: int = 60) -> list:
    """Select up to max_groups Slice D matched pairs via deterministic round-robin across
    categories so films, literary works, elements, companies, countries, and states are all
    fairly represented (with Jaws vs Jurassic Park naturally surfaced in film)."""
    cat_order = ("film", "literary_work", "element", "company", "country", "state")
    by_cat: dict = {}
    for arm0, arm1 in valid_groups:
        by_cat.setdefault(arm0.cat_a, []).append((arm0, arm1))
    for cat, items in by_cat.items():
        # Deterministic sort; within film keep Jaws/Jurassic Park first so it is never truncated.
        items.sort(key=lambda ab: (0 if (ab[0].e_a == "Jaws" and ab[1].e_a == "Jurassic Park") else 1,
                                   ab[0].matched_group_id))
    cats = [c for c in cat_order if c in by_cat] + sorted(c for c in by_cat if c not in cat_order)
    selected = []
    idx_map = {c: 0 for c in cats}
    seen_ent_pairs = set()
    # Pass 1: distinct (e_1, e_2) entity pairs round-robin across categories
    progressed = True
    while len(selected) < max_groups and progressed:
        progressed = False
        for c in cats:
            items = by_cat[c]
            while idx_map[c] < len(items):
                ab = items[idx_map[c]]
                idx_map[c] += 1
                ep_key = (ab[0].cat_a, ab[0].e_a, ab[1].e_a)
                if ep_key in seen_ent_pairs:
                    continue
                seen_ent_pairs.add(ep_key)
                selected.append(ab)
                progressed = True
                break
            if len(selected) >= max_groups:
                break
    # Pass 2: if still under max_groups, allow second R_2 on same entity pair
    if len(selected) < max_groups:
        sel_gids = {ab[0].matched_group_id for ab in selected}
        for c in cats:
            for ab in by_cat[c]:
                if len(selected) >= max_groups:
                    break
                if ab[0].matched_group_id not in sel_gids:
                    selected.append(ab)
                    sel_gids.add(ab[0].matched_group_id)
    out = []
    for arm0, arm1 in selected:
        out.extend([arm0, arm1])
    return out


def _preflight_valid_pairs(candidate_pairs, per_model, bank) -> dict:
    """Native-recall preflight:
      * Slices A, B, C: valid iff donor recalls R_1(E_A) on its exact donor surface (canonical or
        alias), donor recalls R_1(E_C), recipient recalls R_2(E_B)=A_orig, AND recipient recalls
        R_2(E_A)=A_expected.
      * Slice D: valid per matched group (E_1, E_2, E_host) iff ALL FIVE native-recall checks pass:
        donor recalls R_1(E_1) AND R_1(E_2), and recipient recalls R_2(E_host), R_2(E_1), R_2(E_2).
    Returns {direction: {slice: [pair,...]}} capped at MAX_PAIRS_PER_SLICE (Slice D: 60 groups = 120 arms)."""
    MAX = args_max_pairs()
    valid = {}
    for direction in ("llama31-8b->falcon-mamba-7b", "falcon-mamba-7b->llama31-8b"):
        donor, recip = direction.split("->")
        donor_recall = per_model[donor]["recall"]
        donor_recall_pid = per_model[donor].get("recall_by_pid", {})
        recip_recall = per_model[recip]["recall"]
        valid[direction] = {}
        for sl in ("A", "B", "C"):
            kept = []
            for p in candidate_pairs[sl]:
                d_pid = f"{p.e_a}|{p.r_1}|{p.donor_surface_idx}"
                w_pid = f"{p.e_c}|{p.r_1}|0"
                ok_donor = donor_recall_pid.get(d_pid, donor_recall.get(f"{p.e_a}|{p.r_1}", False))
                ok_wrong = donor_recall_pid.get(w_pid, donor_recall.get(f"{p.e_c}|{p.r_1}", False))
                ok_orig = recip_recall.get(f"{p.e_b}|{p.r_2}", False)
                ok_exp = recip_recall.get(f"{p.e_a}|{p.r_2}", False)
                if ok_donor and ok_wrong and ok_orig and ok_exp:
                    kept.append(p)
            kept.sort(key=lambda p: p.pair_id)
            valid[direction][sl] = kept[:MAX]

        # Slice D: group by matched_group_id and enforce all 5 native-recall checks.
        groups: dict = {}
        for p in candidate_pairs.get("D", []):
            groups.setdefault(p.matched_group_id, {})[p.matched_arm] = p
        valid_groups = []
        for gid, arms in sorted(groups.items()):
            if 0 not in arms or 1 not in arms:
                continue
            a0, a1 = arms[0], arms[1]
            ok_d1 = donor_recall.get(f"{a0.e_a}|{a0.r_1}", False)
            ok_d2 = donor_recall.get(f"{a1.e_a}|{a1.r_1}", False)
            ok_rh = recip_recall.get(f"{a0.e_b}|{a0.r_2}", False)
            ok_r1 = recip_recall.get(f"{a0.e_a}|{a0.r_2}", False)
            ok_r2 = recip_recall.get(f"{a1.e_a}|{a1.r_2}", False)
            if ok_d1 and ok_d2 and ok_rh and ok_r1 and ok_r2:
                valid_groups.append((a0, a1))
        valid[direction]["D"] = _select_slice_d_stratified(valid_groups, max_groups=MAX // 2)
    return valid


def args_max_pairs() -> int:
    return 120


def _pair_to_obj(p: EntityKeyPair) -> dict:
    return {
        "pair_id": p.pair_id, "slice": p.slice, "e_a": p.e_a, "cat_a": p.cat_a, "r_1": p.r_1,
        "a_source": p.a_source, "e_b": p.e_b, "cat_b": p.cat_b, "r_2": p.r_2, "a_orig": p.a_orig,
        "a_expected": p.a_expected, "e_c": p.e_c, "a_source_wrong": p.a_source_wrong,
        "a_expected_wrong": p.a_expected_wrong, "alias_a": p.alias_a,
        "donor_surface_idx": p.donor_surface_idx,
        "matched_group_id": p.matched_group_id, "matched_arm": p.matched_arm,
        "donor_prompt": p.donor_prompt(), "recipient_prompt": p.recipient_prompt(),
    }


def _pair_from_obj(o: dict) -> EntityKeyPair:
    return EntityKeyPair(
        pair_id=o["pair_id"], slice=o["slice"], e_a=o["e_a"], cat_a=o["cat_a"], r_1=o["r_1"],
        a_source=o["a_source"], e_b=o["e_b"], cat_b=o["cat_b"], r_2=o["r_2"], a_orig=o["a_orig"],
        a_expected=o["a_expected"], e_c=o["e_c"], a_source_wrong=o["a_source_wrong"],
        a_expected_wrong=o["a_expected_wrong"], alias_a=o["alias_a"],
        donor_surface_idx=o.get("donor_surface_idx", 0),
        matched_group_id=o.get("matched_group_id", ""),
        matched_arm=o.get("matched_arm", -1),
    )


def _model_dirs(args) -> list:
    """Resolve (model_key, model_dir) for the frozen pair from CLI args."""
    dirs = []
    for model_key in ("llama31-8b", "falcon-mamba-7b"):
        d = getattr(args, f"{model_key.replace('-', '_')}_dir", None)
        if not d:
            raise SystemExit(f"[FATAL] missing --{model_key.replace('-', '_')}-dir for {model_key}")
        dirs.append((model_key, Path(d)))
    return dirs


def _get_layers(model, num_layers: int, model_key: str):
    """Resolve the decoder-layer container (Transformer OR pure-SSM); returns (layers, path)."""
    from pc06_alien_architectures import get_transformer_or_ssm_layers
    return get_transformer_or_ssm_layers(model, num_layers, model_key)


# ---------------------------------------------------------------------------
# Stage: eval  (fit frozen maps + run condition battery)
# ---------------------------------------------------------------------------
def cmd_eval(args) -> None:
    _set_thread_env()
    import torch
    from platos_core.platos_key_math import (fit_procrustes, fit_pca_procrustes, filter_norm_outliers,
                                 recenter_procrustes_map, recenter_pca_procrustes_map,
                                 random_orthogonal_map, random_pca_span_map,
                                 mcnemar_and_bootstrap, cluster_bootstrap_diff)
    from wf24_platos_key_phase1 import matches_target
    from pc06_alien_architectures import (MODEL_SPECS_PC06, load_model_and_tokenizer,
                                          unified_greedy_generate, build_provenance,
                                          peak_vram_gib)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert_ssm_uncached(Path(args.pc06_dir), "falcon-mamba-7b")

    extract = json.loads((out_dir / "extract_pairs.json").read_text())
    per_model_extract = {}
    for mk in ("llama31-8b", "falcon-mamba-7b"):
        meta = json.loads((out_dir / f"extract_{mk}.json").read_text())
        if "acts_npz" in meta:
            z_acts = np.load(out_dir / meta["acts_npz"], allow_pickle=True)
            pids = [str(p) for p in z_acts["pids"].tolist()]
            al = z_acts["acts_layer"]
            a0 = z_acts["acts_l0"]
            meta["acts_layer"] = {pids[i]: al[i] for i in range(len(pids))}
            meta["acts_l0"] = {pids[i]: a0[i] for i in range(len(pids))}
        if "cf_l0_npz" in meta:
            z_cf = np.load(out_dir / meta["cf_l0_npz"], allow_pickle=False)
            ridx = z_cf["row_indices"].tolist()
            vecs = z_cf["vecs"]
            meta["cf_l0"] = {str(ridx[i]): vecs[i] for i in range(len(ridx))}
        per_model_extract[mk] = meta

    # CF map-fit data: shared jointly-recalled train rows (warm cache), norm-outlier filtered.
    cf_data = _load_cf_map_fit_data(args)
    n_fit = len(cf_data["shared_tr"])
    print(f"[eval] CF map-fit rows (joint-recall train, outlier-filtered): {n_fit}")
    if n_fit < 500:
        raise SystemExit(f"[FATAL] only {n_fit} joint-recall train rows; need >=500 for a "
                         f"stable Procrustes fit")

    results = {"directions": {}}
    for direction in ("llama31-8b->falcon-mamba-7b", "falcon-mamba-7b->llama31-8b"):
        donor, recip = direction.split("->")
        ckpt_path = out_dir / f"eval_{direction.replace('->', '_to_')}.json"
        if ckpt_path.exists() and args.resume:
            results["directions"][direction] = json.loads(ckpt_path.read_text())
            print(f"[eval] resumed {direction}")
            continue
        check_thermal(args.abort_gpu_temp_c)
        print(f"[eval] direction {direction}: loading recipient {recip} ...")
        model, tokenizer = load_model_and_tokenizer(recip, str(getattr(args, f"{recip.replace('-', '_')}_dir")))
        layer_b = FROZEN_LAYER[recip]
        ssm_uncached = recip in SSM_MODELS
        layers, container_path = _get_layers(model, MODEL_SPECS_PC06[recip]["num_layers"], recip)
        print(f"[eval]   recipient layer container '{container_path}'")

        # Fit frozen maps on CF train rows (ZERO training on the new benchmark).
        maps = _fit_frozen_maps(cf_data, per_model_extract, donor, recip, args)
        dir_res = _run_direction_eval(model, tokenizer, layers, layer_b, ssm_uncached,
                                      extract, per_model_extract, maps, donor, recip, args)
        results["directions"][direction] = dir_res
        _atomic_write_json(ckpt_path, dir_res)
        del model, tokenizer, layers
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        time.sleep(args.cooldown_s)

    _atomic_write_json(out_dir / "eval_all.json", results)
    print(f"[eval] wrote {out_dir/'eval_all.json'}")


def _load_cf_map_fit_data(args) -> dict:
    """Load CounterFact rows + warm-cache activations/metas for both frozen models; compute
    the shared jointly-recalled TRAIN rows; apply 5x-median norm-outlier filtering.
    Returns {rows, shared_tr, X_donor(llama L7), X_recip(falcon L20), pos_to_train_idx}.
    The warm caches are indexed by full-dataset row position (all splits, file order),
    matching the audited Phase-6 `shared()` intersection convention."""
    import torch
    import numpy as np
    from platos_core.platos_key_math import filter_norm_outliers

    rows = [json.loads(ln) for ln in Path(args.counterfact_prepared).read_text().splitlines() if ln.strip()]
    meta_d = json.loads((Path(args.llama_activations) / "meta.json").read_text())
    meta_r = json.loads((Path(args.falcon_activations_pc06) / "meta.json").read_text())
    acts_d = torch.load(Path(args.llama_activations) / "layer_7.pt", map_location="cpu").float().numpy()
    acts_r = torch.load(Path(args.falcon_activations_pc06) / "layer_20.pt", map_location="cpu").float().numpy()
    assert acts_d.shape[0] == len(rows) and acts_r.shape[0] == len(rows), \
        (f"warm-cache/dataset row-count drift: llama={acts_d.shape[0]}, "
         f"falcon={acts_r.shape[0]}, rows={len(rows)}")

    # pos -> train-row-index map (cf_l0 is keyed by train-row index, _load_cf_train_rows order).
    pos_to_train_idx = {}
    _tc = 0
    for i, r in enumerate(rows):
        if r.get("split") == "train":
            pos_to_train_idx[i] = _tc
            _tc += 1

    # Shared jointly-recalled TRAIN rows (valid in both + recalled in both).
    shared_tr = [i for i, r in enumerate(rows)
                 if r.get("split") == "train"
                 and meta_d["valid_span"][i] and meta_r["valid_span"][i]
                 and meta_d["recalled"][i] and meta_r["recalled"][i]]
    if len(shared_tr) < 500:
        # pc06 fallback: all-train valid rows if the jointly-recalled pool is small.
        shared_tr = [i for i, r in enumerate(rows)
                     if r.get("split") == "train"
                     and meta_d["valid_span"][i] and meta_r["valid_span"][i]]

    X_d = np.asarray(acts_d[shared_tr], dtype=np.float64)
    X_r = np.asarray(acts_r[shared_tr], dtype=np.float64)
    mask = filter_norm_outliers(X_d, X_r, max_med_ratio=5.0)
    shared_tr = [shared_tr[i] for i in range(len(shared_tr)) if mask[i]]
    X_d = X_d[mask]
    X_r = X_r[mask]

    return {"rows": rows, "shared_tr": shared_tr, "X_donor": X_d, "X_recip": X_r,
            "pos_to_train_idx": pos_to_train_idx}


def _fit_frozen_maps(cf_data, per_model_extract, donor, recip, args) -> dict:
    """Fit full_rigid, pca_k256 (raw + task-re-centered), l0_embedding, and the 5-seed
    rank-matched Haar nulls on CounterFact TRAIN rows only.  ZERO training on the new
    EntityKeyBank benchmark.  Orientation: X_a=donor, X_b=recipient."""
    import numpy as np
    from platos_core.platos_key_math import (fit_procrustes, fit_pca_procrustes, filter_norm_outliers,
                                 recenter_procrustes_map, recenter_pca_procrustes_map,
                                 random_orthogonal_map, random_pca_span_map)

    shared_tr = cf_data["shared_tr"]
    # cf_data stores llama L7 as X_donor and falcon L20 as X_recip; orient per direction.
    if donor == "llama31-8b":
        X_a, X_b = cf_data["X_donor"], cf_data["X_recip"]
    else:
        X_a, X_b = cf_data["X_recip"], cf_data["X_donor"]

    full_rigid = fit_procrustes(X_a, X_b, use_gpu=True)
    pca_maps = fit_pca_procrustes(X_a, X_b, ks=[256], use_gpu=True)
    pca_256 = pca_maps[256]

    # L0 embedding map on the same shared_tr rows (cf_l0 keyed by train-row index).
    pos_to_train_idx = cf_data["pos_to_train_idx"]
    l0_a_list, l0_b_list = [], []
    for pos in shared_tr:
        key = str(pos_to_train_idx[pos])
        if key in per_model_extract[donor]["cf_l0"] and key in per_model_extract[recip]["cf_l0"]:
            l0_a_list.append(per_model_extract[donor]["cf_l0"][key])
            l0_b_list.append(per_model_extract[recip]["cf_l0"][key])
    l0_a = np.asarray(l0_a_list, dtype=np.float64)
    l0_b = np.asarray(l0_b_list, dtype=np.float64)
    l0_mask = filter_norm_outliers(l0_a, l0_b, max_med_ratio=5.0)
    l0_map = fit_procrustes(l0_a[l0_mask], l0_b[l0_mask], use_gpu=True)

    # Task-re-centered maps: unlabeled prompt-mean shift over the jointly valid bank-prompt distribution.
    bank_pids = sorted(
        set(per_model_extract[donor]["acts_layer"].keys())
        & set(per_model_extract[recip]["acts_layer"].keys())
    )
    x_task = np.asarray([per_model_extract[donor]["acts_layer"][p] for p in bank_pids], dtype=np.float64)
    y_task = np.asarray([per_model_extract[recip]["acts_layer"][p] for p in bank_pids], dtype=np.float64)
    full_rigid_rc = recenter_procrustes_map(full_rigid, x_task, y_task)
    pca_256_rc = recenter_pca_procrustes_map(pca_256, x_task, y_task)

    # Haar-5 rank-matched nulls (exact Haar orthogonal + random PCA-subspace).
    haar5_full = [random_orthogonal_map(full_rigid, seed=det_seed(args.seed, "haar5_full", s))
                  for s in range(5)]
    haar5_k256 = [random_pca_span_map(pca_256, seed=det_seed(args.seed, "haar5_k256", s))
                  for s in range(5)]

    return {
        "full_rigid": full_rigid,
        "full_rigid_rc": full_rigid_rc,
        "pca_256": pca_256,
        "pca_256_rc": pca_256_rc,
        "l0_map": l0_map,
        "haar5_full": haar5_full,
        "haar5_k256": haar5_k256,
        "n_map_fit_rows": len(shared_tr),
        "n_l0_map_fit_rows": int(l0_mask.sum()),
    }


def _run_entity_key_patched_eval(model, tokenizer, layers, layer_b, ssm_uncached,
                                 rec_tok_ids, rec_subj_idxs, patch_vecs, patch_mode,
                                 pairs_meta, batch_size, max_new_tokens):
    """Patched generation + mutually-exclusive EntityKey outcome scoring.
    patch_mode: 'layer' (hook on layers[layer_b]) or 'l0' (hook on the embedding module).
    patch_vecs: (n, d) numpy array, or None for unpatched.
    Returns (outcomes, hits, samples, seconds)."""
    import torch
    import numpy as np
    from pc06_alien_architectures import unified_greedy_generate

    pad_id = tokenizer.pad_token_id
    patch_state = {"cols": None, "vecs": None, "fired": False}
    handle = None
    if patch_vecs is not None:
        def hook_fn(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            if hidden.dim() == 3 and hidden.shape[1] > 1:
                h = hidden.clone()
                b_ar = torch.arange(h.shape[0], device=h.device)
                h[b_ar, patch_state["cols"], :] = patch_state["vecs"].to(dtype=h.dtype, device=h.device)
                patch_state["fired"] = True
                return (h,) + output[1:] if is_tuple else h
            return output
        if patch_mode == "l0":
            handle = model.get_input_embeddings().register_forward_hook(hook_fn)
        else:
            handle = layers[layer_b].register_forward_hook(hook_fn)

    outcomes, hits, gens, samples = [], [], [], []
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(rec_tok_ids), batch_size):
            b_idx = list(range(start, min(start + batch_size, len(rec_tok_ids))))
            max_len = max(len(rec_tok_ids[i]) for i in b_idx)
            bs = len(b_idx)
            input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((bs, max_len), dtype=torch.long)
            cols = torch.zeros(bs, dtype=torch.long)
            for bi, ri in enumerate(b_idx):
                ids = rec_tok_ids[ri]
                pad = max_len - len(ids)
                input_ids[bi, pad:] = torch.tensor(ids, dtype=torch.long)
                attn_mask[bi, pad:] = 1
                cols[bi] = pad + rec_subj_idxs[ri]
            input_ids = input_ids.to("cuda:0")
            attn_mask = attn_mask.to("cuda:0")
            if handle is not None:
                patch_state["cols"] = cols.to("cuda:0")
                patch_state["vecs"] = torch.from_numpy(
                    np.ascontiguousarray(np.asarray(patch_vecs[start:start + bs], dtype=np.float32)))
                patch_state["fired"] = False
            gen_ids = unified_greedy_generate(model, input_ids, attn_mask,
                                              max_new_tokens=max_new_tokens, ssm_uncached=ssm_uncached)
            if handle is not None:
                assert patch_state["fired"], "Patch hook did not fire during generation!"
            decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            for bi, ri in enumerate(b_idx):
                g = decoded[bi]
                meta = pairs_meta[ri]
                outcome = score_outcome(g, meta["a_expected"], meta["a_source"], meta["a_orig"])
                outcomes.append(outcome)
                hits.append(outcome == "entity_key_hit")
                gens.append(g)
                if len(samples) < 8:
                    samples.append({"pair_id": meta["pair_id"], "generated": g, "outcome": outcome})
    if handle is not None:
        handle.remove()
    return outcomes, hits, gens, samples, round(time.time() - t0, 1)


def _run_direction_eval(model, tokenizer, layers, layer_b, ssm_uncached, extract,
                        per_model_extract, maps, donor, recip, args):
    """Run the full condition battery over all slices/direction; score outcomes."""
    import hashlib
    import numpy as np
    from platos_core.platos_key_math import mcnemar_and_bootstrap, cluster_bootstrap_diff, holm_bonferroni
    from wf24_platos_key_phase1 import find_subject_final_token

    direction = f"{donor}->{recip}"
    valid_pairs = extract["valid_pairs"][direction]
    batch_size = getattr(args, "batch_size", 16) or 16
    donor_acts = per_model_extract[donor]["acts_layer"]
    donor_l0s = per_model_extract[donor]["acts_l0"]
    recip_acts = per_model_extract[recip]["acts_layer"]

    slice_results = {}
    for sl in SLICES:
        raw_pairs = [_pair_from_obj(o) for o in valid_pairs[sl]]
        kept_pairs, rec_tok_ids, rec_subj_idxs, pairs_meta = [], [], [], []
        for p in raw_pairs:
            rp = p.recipient_prompt()
            subj_start = rp.find(p.e_b)
            if subj_start < 0:
                continue
            ids, subj_final, ok = find_subject_final_token(tokenizer, rp, subj_start, subj_start + len(p.e_b))
            if not ok:
                continue
            d_pid = f"{p.e_a}|{p.r_1}|{p.donor_surface_idx}"
            if d_pid not in donor_acts or d_pid not in recip_acts or d_pid not in donor_l0s:
                continue
            kept_pairs.append(p)
            rec_tok_ids.append(ids)
            rec_subj_idxs.append(subj_final)
            pairs_meta.append({"pair_id": p.pair_id, "a_expected": p.a_expected,
                               "a_source": p.a_source, "a_orig": p.a_orig})

        n = len(kept_pairs)
        if n == 0:
            slice_results[sl] = {"n": 0, "conditions": {}, "description": SLICE_DESC.get(sl, "")}
            continue

        donor_vecs = np.asarray([donor_acts[f"{p.e_a}|{p.r_1}|{p.donor_surface_idx}"] for p in kept_pairs], dtype=np.float64)
        self_vecs = np.asarray([recip_acts[f"{p.e_a}|{p.r_1}|{p.donor_surface_idx}"] for p in kept_pairs], dtype=np.float64)
        wrong_default = np.zeros(donor_vecs.shape[1], dtype=np.float64)
        wrong_vecs = np.asarray([donor_acts.get(f"{p.e_c}|{p.r_1}|0", wrong_default) for p in kept_pairs], dtype=np.float64)
        l0_vecs = np.asarray([donor_l0s[f"{p.e_a}|{p.r_1}|{p.donor_surface_idx}"] for p in kept_pairs], dtype=np.float64)

        conditions = {}
        hits_store = {}
        ds_flags_store = {}

        def run_condition(name, patch_vecs, patch_mode="layer"):
            outcomes, hits, gens, samples, secs = _run_entity_key_patched_eval(
                model, tokenizer, layers, layer_b, ssm_uncached,
                rec_tok_ids, rec_subj_idxs, patch_vecs, patch_mode,
                pairs_meta, batch_size, args.max_new_tokens)
            oc = outcome_counts(outcomes)
            oc["seconds"] = secs
            oc["samples"] = samples
            if sl == "D":
                dm = compute_slice_d_pair_metrics(kept_pairs, outcomes, gens)
                oc["n_pairs"] = dm["n_pairs"]
                oc["double_switch_rate"] = dm["double_switch_rate"]
                oc["at_least_one_switch_rate"] = dm["at_least_one_switch_rate"]
                oc["same_output_collapse_rate"] = dm["same_output_collapse_rate"]
                oc["both_orig_retention_rate"] = dm["both_orig_retention_rate"]
                oc["per_category"] = dm["per_category"]
                if name in ("full_rigid_L7_L20", "full_rigid_L7_L20_rc", "pca_k256_L7_L20",
                            "self_swap_same_layer", "l0_embedding_only", "matched_wrong_donor",
                            "haar5_full_seed0"):
                    oc["pair_samples"] = dm["pair_samples"]
                ds_flags_store[name] = dm["both_switched_flags"]
            conditions[name] = oc
            hits_store[name] = hits
            return hits

        run_condition("unpatched", None)
        run_condition("self_swap_same_layer", self_vecs)
        run_condition("full_rigid_L7_L20", np.asarray([maps["full_rigid"].transform(v) for v in donor_vecs]))
        run_condition("full_rigid_L7_L20_rc", np.asarray([maps["full_rigid_rc"].transform(v) for v in donor_vecs]))
        run_condition("pca_k256_L7_L20", np.asarray([maps["pca_256"].transform(v) for v in donor_vecs]))
        run_condition("pca_k256_L7_L20_rc", np.asarray([maps["pca_256_rc"].transform(v) for v in donor_vecs]))
        run_condition("l0_embedding_only", np.asarray([maps["l0_map"].transform(v) for v in l0_vecs]), patch_mode="l0")
        run_condition("matched_wrong_donor", np.asarray([maps["full_rigid"].transform(v) for v in wrong_vecs]))

        haar_full_hits, haar_k_hits = [], []
        for s, hmap in enumerate(maps["haar5_full"]):
            haar_full_hits.append(run_condition(f"haar5_full_seed{s}", np.asarray([hmap.transform(v) for v in donor_vecs])))
        for s, hmap in enumerate(maps["haar5_k256"]):
            haar_k_hits.append(run_condition(f"haar5_k256_seed{s}", np.asarray([hmap.transform(v) for v in donor_vecs])))
        conditions["haar5_full"] = {"n": n,
                                     "entity_key_hit_rate": float(np.mean([np.mean(h) for h in haar_full_hits])),
                                     "per_seed_rates": [float(np.mean(h)) for h in haar_full_hits]}
        conditions["haar5_k256"] = {"n": n,
                                     "entity_key_hit_rate": float(np.mean([np.mean(h) for h in haar_k_hits])),
                                     "per_seed_rates": [float(np.mean(h)) for h in haar_k_hits]}
        if sl == "D":
            h_full_ds = [conditions[f"haar5_full_seed{s}"]["double_switch_rate"] for s in range(5)]
            h_k_ds = [conditions[f"haar5_k256_seed{s}"]["double_switch_rate"] for s in range(5)]
            h_full_sc = [conditions[f"haar5_full_seed{s}"]["same_output_collapse_rate"] for s in range(5)]
            conditions["haar5_full"]["n_pairs"] = conditions["haar5_full_seed0"]["n_pairs"]
            conditions["haar5_full"]["double_switch_rate"] = float(np.mean(h_full_ds))
            conditions["haar5_full"]["per_seed_double_switch_rates"] = [float(v) for v in h_full_ds]
            conditions["haar5_full"]["same_output_collapse_rate"] = float(np.mean(h_full_sc))
            conditions["haar5_k256"]["n_pairs"] = conditions["haar5_k256_seed0"]["n_pairs"]
            conditions["haar5_k256"]["double_switch_rate"] = float(np.mean(h_k_ds))
            conditions["haar5_k256"]["per_seed_double_switch_rates"] = [float(v) for v in h_k_ds]

        # McNemar blocks for BOTH raw full_rigid and task-re-centered full_rigid_rc.
        for cond_key, mc_prefix in (("full_rigid_L7_L20", "full_rigid"),
                                    ("full_rigid_L7_L20_rc", "full_rigid_rc")):
            c_hits = hits_store[cond_key]
            conditions[f"{mc_prefix}_vs_l0"] = mcnemar_and_bootstrap(
                c_hits, hits_store["l0_embedding_only"], seed=det_seed(args.seed, "mc", direction, sl, mc_prefix, "l0"))
            conditions[f"{mc_prefix}_vs_wrong_donor"] = mcnemar_and_bootstrap(
                c_hits, hits_store["matched_wrong_donor"], seed=det_seed(args.seed, "mc", direction, sl, mc_prefix, "wrong"))
            conditions[f"{mc_prefix}_vs_haar5"] = mcnemar_and_bootstrap(
                c_hits, haar_full_hits[0], seed=det_seed(args.seed, "mc", direction, sl, mc_prefix, "haar"))

        if sl == "D" and ds_flags_store.get("full_rigid_L7_L20"):
            for cond_key, ds_prefix in (("full_rigid_L7_L20", "double_switch"),
                                        ("full_rigid_L7_L20_rc", "double_switch_rc")):
                ds_c = ds_flags_store[cond_key]
                conditions[f"{ds_prefix}_vs_l0"] = mcnemar_and_bootstrap(
                    ds_c, ds_flags_store["l0_embedding_only"],
                    seed=det_seed(args.seed, "mc_ds", direction, ds_prefix, "l0"))
                conditions[f"{ds_prefix}_vs_haar5"] = mcnemar_and_bootstrap(
                    ds_c, ds_flags_store["haar5_full_seed0"],
                    seed=det_seed(args.seed, "mc_ds", direction, ds_prefix, "haar"))

        full_hits = hits_store["full_rigid_L7_L20"]
        # Cluster bootstrap + Holm (reporting; clustered on donor entity E_A).
        clusters = [int(hashlib.sha256(p.e_a.encode()).hexdigest()[:8], 16) for p in kept_pairs]
        cb = cluster_bootstrap_diff(
            np.asarray(full_hits, dtype=np.float64),
            np.asarray(haar_full_hits[0], dtype=np.float64),
            clusters, seed=det_seed(args.seed, "cb", direction, sl))
        sig = {
            "cluster_full_vs_haar5": cb,
            "mcnemar_p_full_vs_l0": conditions["full_rigid_vs_l0"]["mcnemar_p"],
            "mcnemar_p_full_vs_wrong_donor": conditions["full_rigid_vs_wrong_donor"]["mcnemar_p"],
            "mcnemar_p_full_vs_haar5": conditions["full_rigid_vs_haar5"]["mcnemar_p"],
        }
        if sl == "D" and "double_switch_vs_l0" in conditions:
            sig["mcnemar_p_double_switch_vs_l0"] = conditions["double_switch_vs_l0"]["mcnemar_p"]
            sig["mcnemar_p_double_switch_vs_haar5"] = conditions["double_switch_vs_haar5"]["mcnemar_p"]
        holm_in = {
            "full_vs_l0": sig["mcnemar_p_full_vs_l0"],
            "full_vs_wrong_donor": sig["mcnemar_p_full_vs_wrong_donor"],
            "full_vs_haar5": sig["mcnemar_p_full_vs_haar5"],
        }
        if sl == "D" and "mcnemar_p_double_switch_vs_l0" in sig:
            holm_in["ds_vs_l0"] = sig["mcnemar_p_double_switch_vs_l0"]
            holm_in["ds_vs_haar5"] = sig["mcnemar_p_double_switch_vs_haar5"]
        sig["holm"] = holm_bonferroni(holm_in)

        slice_results[sl] = {"n": n, "conditions": conditions, "significance": sig,
                              "description": SLICE_DESC.get(sl, "")}
        if sl == "D":
            slice_results[sl]["n_pairs"] = conditions["full_rigid_L7_L20"]["n_pairs"]

    return {"slices": slice_results, "direction": direction, "donor": donor, "recipient": recip,
            "n_map_fit_rows": maps["n_map_fit_rows"]}


# ---------------------------------------------------------------------------
# Stage: finalize  (CPU-only verdict + report)
# ---------------------------------------------------------------------------
def cmd_finalize(args) -> None:
    out_dir = Path(args.out_dir)
    eval_all = json.loads((out_dir / "eval_all.json").read_text())
    verdict = evaluate_entity_key_verdict(eval_all)
    report = {
        "phase": "PC-06b",
        "task": "Flagship Item #1 — Factual Entity-Key Mechanism",
        "pair": "llama31-8b(L7) <-> falcon-mamba-7b(L20)",
        "seed": args.seed,
        "verdict": verdict,
        "results": eval_all,
    }
    _atomic_write_json(out_dir / "pc06b_report.json", report)
    print(f"[finalize] verdict = {verdict['verdict']}")
    print(f"[finalize] wrote {out_dir/'pc06b_report.json'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PC-06b Factual Entity-Key Mechanism")
    ap.add_argument("--stage", required=True, choices=["extract", "eval", "finalize"])
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--counterfact-prepared", required=True, type=Path,
                    help="path to counterfact_prepared.jsonl (wf24 prepare-data output)")
    ap.add_argument("--pc06-dir", required=True, type=Path,
                    help="Phase-6 output dir (for the preflight SSM-uncached checkpoint)")
    ap.add_argument("--llama31-8b-dir", required=True, type=Path)
    ap.add_argument("--falcon-mamba-7b-dir", required=True, type=Path)
    ap.add_argument("--llama-activations", required=True, type=Path,
                    help="warm Llama L7 activation dir (./activations/llama31-8b)")
    ap.add_argument("--falcon-activations-pc06", required=True, type=Path,
                    help="warm Falcon-Mamba L20 activation dir (./activations_pc06/falcon-mamba-7b)")
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=6)
    ap.add_argument("--abort-gpu-temp-c", type=float, default=85.0)
    ap.add_argument("--cooldown-s", type=float, default=10.0)
    ap.add_argument("--git-hash", type=str, default="unknown")
    ap.add_argument("--resume", action="store_true")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.stage == "extract":
        cmd_extract(args)
    elif args.stage == "eval":
        cmd_eval(args)
    elif args.stage == "finalize":
        cmd_finalize(args)


if __name__ == "__main__":
    main()