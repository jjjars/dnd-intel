import re
import sqlite3
from pathlib import Path
from collections import Counter
from spellchecker import SpellChecker

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "dnd_intel.db"
REPORT_PATH = BASE_DIR / "HUMAN_SENSE_REPORT.txt"

VALID_2_LETTER = {"re", "ve", "ll", 
    "am", "an", "as", "at", "be", "by", "do", "go", "he", "if", "in", "is", "it",
    "me", "my", "no", "of", "on", "or", "ox", "so", "to", "up", "us", "we",
    "ac", "dc", "dm", "hp", "pc", "xp", "gp", "sp", "cp", "ep", "pp", "ft", "lb", "oz", "vs", "ex", "ie", "eg"
}

def run_human_sense_scan():
    spell = SpellChecker()
    vocab = set(spell.word_frequency.dictionary.keys())
    vocab.update({
        "tiefling", "dragonborn", "aasimar", "goliath", "halfling", "gnome", "orc", "elf", "dwarf",
        "paladin", "barbarian", "bard", "cleric", "druid", "fighter", "monk", "ranger", "rogue",
        "sorcerer", "warlock", "wizard", "artificer", "cantrip", "cantrips", "spellcasting", "subclasses",
        "subclass", "multiclassing", "darkvision", "blindsight", "truesight", "telepathy", "longsword",
        "longswords", "shortsword", "shortswords", "greatsword", "greatswords", "soulknife", "psi",
        "feywild", "shadowfell", "ravenloft", "greyhawk", "faerun", "eberron", "sigil", "outlands",
        "melee", "psionic", "multiverse", "teleport", "teleportation", "demiplane", "vecna", "tasha",
        "xanathar", "mordenkainen", "iggwilv", "zagig", "yragerne", "flanaess", "bastion", "bastions"
    })

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Step 1: Deterministic auto-fixes for systemic scan quirks ("Ist level" -> "1st level", decorative "= — >")
    cur.execute("SELECT section_id, book_id, page_num, narrative_text FROM sections")
    rows = cur.fetchall()
    auto_fixed = 0
    for sec_id, bid, pnum, narr in rows:
        if not narr:
            continue
        new_n = re.sub(r'\bIst\s+(level|tier|circle|slot|attack|turn|round|time|day|year)\b', r'1st \1', narr)
        new_n = re.sub(r'^[=\-—>\s]{3,}(?=[A-Z])', '', new_n, flags=re.M)
        if new_n != narr:
            cur.execute("UPDATE sections SET narrative_text = ? WHERE section_id = ?", (new_n, sec_id))
            auto_fixed += 1
    conn.commit()

    # Step 2: Re-scan all 969 pages for remaining "non-human" snippets
    cur.execute("""
        SELECT s.book_id, b.title, s.page_num, s.narrative_text
        FROM sections s JOIN books b ON s.book_id = b.book_id
        ORDER BY s.book_id, s.page_num
    """)
    updated_rows = cur.fetchall()
    conn.close()

    suspect_snippets = []
    orphan_2letter = Counter()

    for bid, title, pnum, narr in updated_rows:
        if not narr:
            continue
        short_b = "PHB" if "Players Handbook" in title else ("DMG" if "Dungeon Masters" in title else "Tasha")

        for para in narr.split("\n\n"):
            # Flag invalid 2-letter orphan words (like "ap" in "ap teeter")
            for m in re.finditer(r'\b([a-z]{2})\b', para):
                w2 = m.group(1)
                if w2 not in VALID_2_LETTER:
                    orphan_2letter[w2] += 1
                    start = max(0, m.start() - 25)
                    end = min(len(para), m.end() + 30)
                    ctx = para[start:end].replace("\n", " ")
                    suspect_snippets.append((short_b, pnum, f"Orphan 2-letter '{w2}'", ctx))

            # Flag digits mixed inside letters (like "1st" is fine, "l1J.cky" or "1w;et" is garble)
            for m in re.finditer(r'\b(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*[0-9])[A-Za-z0-9]{3,}\b', para):
                tok = m.group(0)
                if not re.match(r'^(\d+(st|nd|rd|th)|d\d+|\d+d\d+|\d+ft|\d+gp|\d+sp|\d+cp|\d+hp|5e|2024|10th|20th|1970s|1980s|1990s|2000s|2010s|2020s|d20s)$', tok, re.I):
                    start = max(0, m.start() - 20)
                    end = min(len(para), m.end() + 25)
                    suspect_snippets.append((short_b, pnum, f"Digit-letter mix '{tok}'", para[start:end]))

            # Flag non-dictionary words > 3 chars
            words = re.findall(r"\b[a-z]{4,}\b", para)
            bad_words = [w for w in words if w not in vocab and re.sub(r"(s|es|ed|ing|ly)$", "", w) not in vocab]
            if len(bad_words) >= 3:
                suspect_snippets.append((short_b, pnum, f"Cluster of {len(bad_words)} unknown words: {bad_words[:4]}", para[:110] + "..."))

    lines = [
        "========================================================================",
        "DND-INTEL — HUMAN-SENSE & GARBLE DETECTION REPORT",
        "========================================================================",
        f"Auto-Fixed ('Ist level' / border symbols): {auto_fixed} pages",
        f"Total Suspicious Snippets Found:           {len(suspect_snippets)}",
        "",
        "TOP SUSPICIOUS 2-LETTER ORPHANS (e.g., 'ap' in 'ap teeter'):",
        "------------------------------------------------------------------------",
    ]
    for w, cnt in orphan_2letter.most_common(15):
        lines.append(f"  '{w}' (count: {cnt})")

    lines.extend([
        "",
        "SAMPLE SUSPICIOUS SNIPPETS ACROSS ALL 969 PAGES (FIRST 40):",
        "------------------------------------------------------------------------",
    ])
    for b, p, reason, ctx in suspect_snippets[:40]:
        lines.append(f"  [{b} p.{p}] {reason}")
        lines.append(f"      Context: \"{ctx}\"")

    out = "\n".join(lines)
    REPORT_PATH.write_text(out, encoding="utf-8")
    print(out)

if __name__ == "__main__":
    run_human_sense_scan()
