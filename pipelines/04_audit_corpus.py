import re
import time
import sqlite3
from pathlib import Path
from collections import Counter
from spellchecker import SpellChecker

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "dnd_intel.db"
REPORT_PATH = BASE_DIR / "AUDIT_REPORT.txt"

def run_audit():
    t0 = time.perf_counter()
    spell = SpellChecker()
    vocab = set(spell.word_frequency.dictionary.keys())

    # Add valid D&D proper nouns, creatures, planes, and mechanics
    dnd_terms = {
        "tiefling", "dragonborn", "aasimar", "goliath", "halfling", "gnome", "orc", "elf", "dwarf",
        "drow", "githyanki", "githzerai", "kenku", "tabaxi", "tortle", "kobold", "goblin", "hobgoblin",
        "bugbear", "mindflayer", "illithid", "beholder", "owlbear", "tarrasque", "lich", "demilich",
        "paladin", "barbarian", "bard", "cleric", "druid", "fighter", "monk", "ranger", "rogue",
        "sorcerer", "warlock", "wizard", "artificer", "cantrip", "cantrips", "spellcasting", "subclasses",
        "subclass", "multiclassing", "darkvision", "blindsight", "truesight", "telepathy", "longsword",
        "longswords", "shortsword", "shortswords", "greatsword", "greatswords", "soulknife", "psi",
        "feywild", "shadowfell", "ravenloft", "greyhawk", "faerun", "eberron", "sigil", "outlands",
        "bytopia", "arcadia", "celestia", "mechanus", "limbo", "pandemonium", "carceri", "hades",
        "gehenna", "baator", "avernus", "acheron", "ysgard", "arborea", "beastlands", "elysium",
        "overheaven", "underworld", "celestials", "fiends", "fey", "aberrations", "monstrosities",
        "constructs", "undead", "oozes", "humanoids", "elementals", "archfey", "telekinetic",
        "npcs", "npc", "hp", "ac", "dc", "xp", "gp", "sp", "cp", "ep", "pp", "phb", "dmg", "dm", "pc",
        "d4", "d6", "d8", "d10", "d12", "d20", "d100", "save", "saves", "cantrip", "wildshape",
        "bastion", "bastions", "hireling", "hirelings", "trinket", "trinkets", "spellbook", "ritual"
    }
    vocab.update(dnd_terms)

    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    cur = conn.cursor()
    cur.execute("""
        SELECT s.book_id, b.title, s.page_num, s.chapter, s.narrative_text
        FROM sections s JOIN books b ON s.book_id = b.book_id
        ORDER BY s.book_id, s.page_num
    """)
    rows = cur.fetchall()
    conn.close()

    total_words = 0
    unknown_counts = Counter()
    hyphen_splits = []
    smudge_pages = []
    page_issues = []

    for bid, title, pnum, chap, narr in rows:
        if not narr:
            continue
        short_b = "2024 PHB" if "Players Handbook" in title else "2024 DMG"

        # 1. Check for lingering broken line-wrap hyphens ("dan- gerous")
        hyphs = re.findall(r'\b[a-zA-Z]{2,}-\s+[a-z]{2,}\b', narr)
        for h in hyphs:
            hyphen_splits.append((short_b, pnum, h))

        # 2. Check for lingering OCR symbol smudges
        smudges = re.findall(r'[~`^\\|\[\]]|[:;.,\-]{4,}', narr)
        if smudges:
            smudge_pages.append((short_b, pnum, smudges[:3]))

        # 3. Check for non-dictionary words (ignoring capitalized proper names mid-sentence)
        unknowns_on_page = []
        for tok in re.findall(r"\b[a-zA-Z]{3,}\b", narr):
            total_words += 1
            low = tok.lower()
            # Strip common possessive/plural endings before checking
            stem = re.sub(r"(s|es|ed|ing|ly)$", "", low)
            if low not in vocab and stem not in vocab:
                unknown_counts[low] += 1
                unknowns_on_page.append(tok)

        if len(unknowns_on_page) >= 6 or hyphs or smudges:
            page_issues.append((len(unknowns_on_page) + len(hyphs)*2 + len(smudges)*2, short_b, pnum, chap, unknowns_on_page[:6], hyphs[:3], smudges[:2]))

    page_issues.sort(key=lambda x: x[0], reverse=True)
    clean_ratio = ((total_words - sum(unknown_counts.values())) / total_words * 100) if total_words else 100.0
    elapsed = time.perf_counter() - t0

    report = [
        "========================================================================",
        "DND-INTEL — DETERMINISTIC CORPUS QUALITY AUDIT",
        "========================================================================",
        f"Pages Audited:         {len(rows)}",
        f"Total Words Scanned:   {total_words:,}",
        f"Dictionary Match Rate: {clean_ratio:.2f}%",
        f"Broken Hyphens Left:   {len(hyphen_splits)}",
        f"Pages w/ Symbol Noise: {len(smudge_pages)}",
        f"Audit Runtime:         {elapsed:.2f}s",
        "",
        "TOP 25 MOST FREQUENT UNKNOWN / NON-DICTIONARY TOKENS",
        "------------------------------------------------------------------------",
    ]
    for w, cnt in unknown_counts.most_common(25):
        sug = spell.correction(w) or "?"
        report.append(f"  {w:<22} (count: {cnt:<4}) -> suggested: {sug}")

    report.extend([
        "",
        "TOP 15 PAGES WITH MOST ANOMALIES (DIRECT LINKS)",
        "------------------------------------------------------------------------",
    ])
    for score, book, pnum, chap, unks, hyphs, sm in page_issues[:15]:
        bid = 1 if book == "2024 PHB" else 2
        report.append(f"  http://127.0.0{bid}&p={pnum}  ({book} p.{pnum} | {chap})")
        if unks:
            report.append(f"    Unknown tokens: {', '.join(unks)}")
        if hyphs:
            report.append(f"    Hyphen splits:  {', '.join(hyphs)}")
        if sm:
            report.append(f"    Symbol noise:   {', '.join(sm)}")

    out_txt = "\n".join(report)
    REPORT_PATH.write_text(out_txt, encoding="utf-8")
    print(out_txt)

if __name__ == "__main__":
    run_audit()
