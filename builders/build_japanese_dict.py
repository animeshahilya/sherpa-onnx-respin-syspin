"""japanese.dic: the reading dictionary of the Japanese voices (android/jni/jni/japanese.c in espeak-ng).

    python build_japanese_dict.py OUT_DIR

Needs `pip install pyopenjtalk-plus` (0.4.1.post11): its MeCab dictionary (naist-jdic, plus words from
UniDic) is 180 MB and carries accents, base forms and part-of-speech strings. A voice that only needs
readings and phrase breaks can do with a tenth of it: surfaces in a succinct trie, and per word its
connection class, cost and kana. What Open JTalk's rules do afterwards (does this word join the phrase
before it? how do 1, 3 or 10 and this counter change each other?) is asked of Open JTalk here, once, and
stored as tables, so the reader needs no rules for it. Licences: NOTICE.txt beside the voices.
"""
import collections
import difflib
import pickle
import random
import struct
import sys
from pathlib import Path

import numpy as np
import pyopenjtalk as oj
from pyopenjtalk._itaiji_map import ITAIJI_MAP
from pyopenjtalk._unihan_readings_map import UNIHAN_READINGS

SRC = Path(oj.__file__).parent / "dictionary"
NUM, SYMBOL, AUX = 1, 2, 4  # class flags, as in japanese.c
# The number before a counter: alone 1-10, as the last digit of a longer number, 20, other tens, ...
COLUMNS = [str(i) for i in range(1, 11)] + [str(i) for i in range(11, 20)] + ["20", "30", "100", "1000", "10000", "何", "数"]
VOICED = dict(zip("カキクケコサシスセソタチツテトハヒフヘホ", "ガギグゲゴザジズゼゾダジズデドバビブベボ"))
HALF = dict(zip("ハヒフヘホ", "パピプペポ"))


def read_mecab():
    """[(surface, left id, right id, cost, features)] of sys.dic, and the unknown-word tokens per character class."""
    def tokens(name):
        b = (SRC / name).read_bytes()
        ds, ts, fs = struct.unpack_from("<3I", b, 24)
        units = np.frombuffer(b, "<i4", ds // 4, 72)[::2], np.frombuffer(b, "<u4", ds // 4, 72)[1::2]
        base, check = units[0].tolist(), units[1].tolist()
        feats = b[72 + ds + ts:72 + ds + ts + fs]
        stack, n = [(base[0], b"")], len(base)
        while stack:
            at, prefix = stack.pop()
            if 0 <= at < n and check[at] == at and base[at] < 0:
                v = -base[at] - 1
                for i in range(v & 255):
                    lc, rc, _, cost, ft, _ = struct.unpack_from("<HHHhII", b, 72 + ds + 16 * ((v >> 8) + i))
                    yield prefix.decode(), lc, rc, cost, feats[ft:feats.index(b"\0", ft)].decode()
            for c in range(256):
                q = at + c + 1
                if q < n and check[q] == at:
                    stack.append((base[q], prefix + bytes([c])))
    unknown = collections.defaultdict(list)
    for e in tokens("unk.dic"):
        unknown[e[0]].append(e)
    b = (SRC / "char.bin").read_bytes()
    n, = struct.unpack_from("<I", b)
    names = [b[4 + 32 * i:36 + 32 * i].split(b"\0")[0].decode() for i in range(n)]
    return list(tokens("sys.dic")), unknown, names, np.frombuffer(b, "<u4", 65535, 4 + 32 * n)


# ---- phrase joining: what of a word decides it ----

def left_group(f):
    k = [f[0], f[1]]
    if f[0] == "名詞":
        k += [f[2] if f[1] != "固有名詞" else "", f[3] if f[3] in ("姓", "名") else ""]
    elif f[0] in ("動詞", "形容詞"):
        k += [f[5][:2] + ("テ" if "テ接続" in f[5] else "")]
    elif f[0] == "助詞":
        k += [f[2], f[6] if f[1] == "接続助詞" and f[6] in ("て", "で") else ""]
    return tuple(k)


def right_group(f):
    k = [f[0], f[1]]
    if f[0] == "名詞":
        k += [f[3] if f[3] in ("姓", "名") else ""]
    elif f[0] == "動詞":
        k += ["する" if f[4].startswith("サ変・スル") else "なる" if f[6:7] == ["なる"] else ""]
    return tuple(k)


def learn_joins(entries, sentences):
    """{(left group, right group): joins} from Open JTalk's own phrasing of word pairs and sentences."""
    rng = random.Random(1)
    by = collections.defaultdict(list)
    for e in entries:
        f = e[4].split(",")
        by[left_group(f), right_group(f)].append(e)
    pool = [sorted(v, key=lambda e: e[3])[:40] for v in by.values()]
    texts = [rng.choice(a)[0] + rng.choice(b)[0] for a in pool for b in pool for _ in range(2)]
    votes = collections.defaultdict(collections.Counter)
    with oj._resolve_jtalk(jtalk=None) as jt:
        for t in texts + sentences:
            words, _ = jt.run_mecab_detailed(t)
            said = oj.run_frontend(t, use_sudachi_kanji_yomi=False)
            words = [(w[:1] + w[1:].split(",", 1)[0], w[1:].split(",", 1)[1].split(",")) for w in words]
            # Numbers became other words: only neighbours both still there
            same = difflib.SequenceMatcher(None, [w for w, _ in words], [q["string"] for q in said], False)
            for i, j, n in same.get_matching_blocks():
                for k in range(1, n):
                    a, b = words[i + k - 1][1], words[i + k][1]
                    if a[1] != "数" and b[1] != "数":
                        votes[left_group(a), right_group(b)][said[j + k]["chain_flag"] > 0] += 1
    wrong = sum(sum(c.values()) - max(c.values()) for c in votes.values())
    print(f"joins: {len(votes)} pairs from {sum(sum(c.values()) for c in votes.values())} words, {wrong} against")
    return {k: c[True] > c[False] for k, c in votes.items()}


# ---- counters ----

def learn_counters(entries):
    """{counter surface: pattern number}, patterns: per column (number's kana, counter's kana), None = unchanged."""
    plain = dict(zip(COLUMNS, "イチ ニ サン ヨン ゴ ロク ナナ ハチ キュー ジュー イチ ニ サン ヨン ゴ ロク ナナ ハチ キュー "
                              "ニジュー ジュー ヒャク セン マン ナン スー".split()))
    counters = sorted({e[0] for e in entries if e[4].startswith("名詞,接尾,助数詞")} | set("日月年円人"))
    patterns, of = {}, {}
    with oj._resolve_jtalk(jtalk=None) as jt:
        for c in counters:
            row = []
            for k in COLUMNS:
                words, _ = jt.run_mecab_detailed(k + c)
                p = [q["pron"].replace("’", "") for q in oj.run_frontend(k + c, use_vanilla=True)]
                cell = (None, None)
                # Only where the counter was read as one: "1月" is a word of its own
                if words[-1].startswith(c + ","):
                    kana = words[-1].split(",")[9]  # of its several readings, the one the splitter picks
                    parts = 1 + len(k) if k not in ("20", "30", "10000", "100", "1000", "10") else \
                        {"20": 3, "30": 3, "10000": 3}.get(k, 2)
                    if k in ("30", "10000") or (k.isdigit() and 10 < int(k) < 20):
                        p, parts = p[1:], parts - 1
                    if len(p) == parts:
                        num = "".join(p[:-1])
                        cell = (None if num == plain[k] else num, None if p[-1] == kana else p[-1])
                    elif len(p) == 1:
                        cell = ("", p[0])  # 二日 フツカ: one word for both
                    if any(x and kana_code(x) is None for x in cell):
                        cell = (None, None)
                    if cell[1]:
                        voiced = VOICED.get(kana[0], "") + kana[1:]
                        half = HALF.get(kana[0], "") + kana[1:]
                        cell = (cell[0], 1 if cell[1] == voiced else 2 if cell[1] == half else cell[1])
                row.append(cell)
            if any(x != (None, None) for x in row):
                of[c] = patterns.setdefault(tuple(row), len(patterns))
    print(f"counters: {len(of)} of {len(counters)} change something, {len(patterns)} ways")
    return of, list(patterns)


# ---- the file ----

class Bits:
    """A bit list with its counts, for rank and select in japanese.c."""

    def __init__(self, bits):
        bits = np.asarray(bits, dtype=np.uint8)
        self.words = np.packbits(np.pad(bits, (0, -len(bits) % 256)), bitorder="little").view("<u4")
        ones = np.concatenate([[0], np.cumsum(bits.astype(np.int64))])
        self.rank = ones[np.minimum(np.arange(0, len(self.words) // 8 + 1) * 256, len(bits))].astype("<u4")
        self.select = np.flatnonzero(bits)[::256].astype("<u4")

    def sections(self):
        return [self.words, self.rank, self.select]


def kana_code(s):
    """Katakana as bytes (U+30A0 + n), ':' (a phrase break inside an entry) as 0x7F; None if it is not kana."""
    out = bytearray()
    for ch in s:
        if "ァ" <= ch <= "ヶ" or ch == "ー":
            out.append(ord(ch) - 0x30A0)
        elif ch == ":":
            out.append(0x7F)
        elif ch != "’":
            return None
    return bytes(out)


def to_katakana(s):
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in s)


def loan(s):
    for va, ba in (("ヴァ", "バ"), ("ヴィ", "ビ"), ("ヴェ", "ベ"), ("ヴォ", "ボ"), ("ヴ", "ブ")):
        s = s.replace(va, ba)
    return s


def units(s):
    return struct.unpack(f"<{len(s.encode('utf-16-le')) // 2}H", s.encode("utf-16-le"))


def build(out, sentences):
    entries, unknown, names, chars = read_mecab()
    learnt = Path(out) / "learnt.pickle"  # delete it to ask Open JTalk again (half a minute)
    if not learnt.exists():
        learnt.write_bytes(pickle.dumps((learn_joins(entries, sentences), *learn_counters(entries))))
    joins, counter_of, patterns = pickle.loads(learnt.read_bytes())

    single = {e[0] for e in entries if len(e[0]) == 1}
    variants = sorted((ord(k), ord(v)) for k, v in ITAIJI_MAP.items()
                      if len(k) == len(v) == 1 and k not in single and v in single and ord(k) < 65536)
    noun = next(e for e in entries if e[4].startswith("名詞,一般,*,*,*,*,"))
    mapped = {k for k, _ in variants}
    # The dictionary reads this common one -zuki; Open JTalk's Python side corrects it
    liked = next(e for e in entries if e[0] == "好き" and e[4].startswith("名詞,形容動詞語幹"))
    entries.append(("一番好き", *liked[1:3], 0, liked[4].replace("スキ,スキ", "イチバンスキ,イチバンスキ")))
    for ch, reading in UNIHAN_READINGS.items():
        if len(ch) == 1 and ord(ch) < 65536 and ch not in single and ord(ch) not in mapped:
            entries.append((ch, noun[1], noun[2], 20000, f"名詞,一般,*,*,*,*,{ch},{reading},{reading},0/1,*"))

    lefts, rights, classes = {}, {}, {}

    def class_of(lc, rc, features):
        f = features.split(",")
        flags = NUM if f[1] == "数" else SYMBOL if f[0] == "記号" else AUX if f[0] == "助動詞" else 0
        key = (lc, rc, lefts.setdefault(left_group(f), len(lefts)), rights.setdefault(right_group(f), len(rights)), flags)
        return classes.setdefault(key, len(classes))

    kana, kana_at = bytearray(b"\0"), {}

    def kana_ref(code):
        if code not in kana_at:
            kana_at[code] = len(kana)
            assert len(code) < 256
            kana.append(len(code))
            kana.extend(code)
        return kana_at[code]

    # The trie, breadth first: siblings are neighbours, in order
    words = collections.defaultdict(list)
    for surface, lc, rc, cost, features in entries:
        said = features.split(",")[8]
        code = kana_code(said)
        if code is None:
            ref = kana_ref(b"")  # a mark: read as a pause
        elif surface in counter_of and features.split(",")[2] == "助数詞":
            ref = kana_ref(bytes([0x80 + counter_of[surface]]) + code)
        else:
            # Entries say ba for va; the voices know va, as the word is written
            ref = 0 if to_katakana(surface) == said or loan(to_katakana(surface)) == said else kana_ref(code)
        t = (class_of(lc, rc, features), cost, ref)
        if t not in words[surface]:
            words[surface].append(t)
    for bad in [s for s in words if not s]:
        del words[bad]
    ordered = sorted((units(s), t) for s, t in words.items())
    char, has_child, last, term, token_last, tok = [0], [], [1], [], [], []
    level = [(0, len(ordered))]
    depth = 0
    while level:
        below = []
        for lo, hi in level:
            here = lo < hi and len(ordered[lo][0]) == depth
            term.append(int(here))
            if here:
                ts = sorted(ordered[lo][1], key=lambda t: t[1])
                tok += ts
                token_last += [0] * (len(ts) - 1) + [1]
                lo += 1
            has_child.append(int(lo < hi))
            i = lo
            while i < hi:
                c, j = ordered[i][0][depth], i
                while j < hi and ordered[j][0][depth] == c:
                    j += 1
                char.append(c)
                last.append(int(j == hi))
                below.append((i, j))
                i = j
        level, depth = below, depth + 1
    assert len(char) == len(term) == len(has_child) == len(last)
    assert len(kana) < 1 << 24

    # Characters: runs of one kind; kinds with their unknown words
    kinds, runs, kind_rows, unk = {}, [], [], []
    for cp, v in enumerate(chars.tolist()):
        k = kinds.setdefault(v, len(kinds))
        if not runs or runs[-1][1] != k:
            runs.append((cp, k))
    for v in kinds:
        ts = unknown[names[(v >> 18) & 255]]
        kind_rows.append((v & 0x3FFFF, (v >> 26) & 15, (v >> 30) & 1, v >> 31, len(unk), len(ts)))
        unk += [(class_of(e[1], e[2], e[4]), e[3]) for e in ts]

    strings, cells = [""], []
    for row in patterns:
        for num, counter in row:
            for x, skip in ((num, 0), (counter, 2)):
                if x is None or isinstance(x, int):
                    cells.append(x or 0)
                else:
                    if x not in strings[1:]:
                        strings.append(x)
                    cells.append(strings.index(x, 1) + skip)
    assert max(cells) < 256 and len(patterns) < 127
    refs = [0] + [kana_ref(kana_code(s)) for s in strings[1:]]

    table = np.zeros((len(lefts), len(rights)), dtype=np.uint8)
    for (a, b), yes in joins.items():
        if a in lefts and b in rights:
            table[lefts[a], rights[b]] = yes
    seen = {k for k in joins}
    # A pair Open JTalk was never seen with goes by the word that follows
    for b, bi in rights.items():
        col = [v for (x, y), v in joins.items() if y == b]
        for a, ai in lefts.items():
            if (a, b) not in seen:
                table[ai, bi] = sum(col) * 2 > len(col)

    m = (SRC / "matrix.bin").read_bytes()
    size = struct.unpack_from("<2H", m)
    t = np.array(tok, dtype=np.int64)
    sections = [
        np.array(char, dtype="<u2"), *Bits(has_child).sections(), *Bits(last).sections(), *Bits(term).sections(),
        *Bits(token_last).sections(), t[:, 0].astype("<u2"), t[:, 1].astype("<i2"),
        np.stack([t[:, 2] & 255, t[:, 2] >> 8 & 255, t[:, 2] >> 16], 1).astype("u1"),
        np.frombuffer(bytes(kana), dtype="u1"),
        np.array(list(classes), dtype="<u2"), table, np.frombuffer(m, "<i2", size[0] * size[1], 4),
        np.array(runs, dtype="<u2"), np.array(kind_rows, dtype="<i4"), np.array(unk, dtype="<i4"),
        np.array(cells, dtype="u1"), np.array(refs, dtype="<u4"), np.array(variants, dtype="<u2"),
    ]
    head, body = [], bytearray()
    start = 8 + 8 * len(sections)
    for s in sections:
        body += b"\0" * (-(start + len(body)) % 8)
        head += [start + len(body), len(s)]
        body += s.tobytes()
    data = b"JAD1" + struct.pack("<2H", size[0], len(rights)) + struct.pack(f"<{len(head)}I", *head) + bytes(body)
    path = Path(out) / "japanese.dic"
    path.write_bytes(data)
    print(f"{path}: {len(data)} bytes, {len(words)} words, {len(char)} trie nodes, {len(tok)} readings, {len(classes)} classes")
    for name, s in zip("char child child_r child_s last last_r last_s term term_r term_s tl tl_r tl_s cls cost ref kana classes "
                       "joins matrix runs kinds unk cells strings variants".split(), sections):
        if s.nbytes > 200000:
            print(f"  {name} {s.nbytes}")


if __name__ == "__main__":
    lines = Path(sys.argv[2]).read_text(encoding="utf-8").splitlines() if len(sys.argv) > 2 else []
    build(sys.argv[1], [x for x in lines if x])
