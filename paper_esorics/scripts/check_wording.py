"""Flag words and phrases in your own draft that reviewers often read as LLM style.

Usage:
  python paper_esorics/scripts/check_wording.py paper_esorics/main.tex

It only points at lines; it never rewrites anything. Skips LaTeX comments and the \FACTS notes.
"""
import re
import sys

WORDS = [
    'delve', 'delves', 'concede', 'underscore', 'underscores', 'pivotal', 'crucial', 'intricate', 'intricacies',
    'tapestry', 'realm', 'landscape', 'nuanced', 'multifaceted', 'showcase', 'showcases', 'leverage', 'leverages',
    'seamless', 'seamlessly', 'robust', 'comprehensive', 'notably', 'moreover', 'furthermore', 'additionally',
    'paramount', 'meticulous', 'meticulously', 'commendable', 'noteworthy', 'holistic', 'foster', 'fosters',
    'elevate', 'unveil', 'unveils', 'harness', 'navigate', 'navigating', 'embark', 'testament', 'vital',
    'groundbreaking', 'cutting-edge', 'game-changer', 'in conclusion', 'it is important to note',
    'it is worth noting', 'plays a crucial role', 'a wide range of', 'in today', 'ever-evolving', 'shed light',
    'sheds light', 'deep dive', 'stands as', 'serves as a', 'not only', 'boasts', 'invaluable', 'endeavor',
]
pat = re.compile(r'\b(' + '|'.join(re.escape(w) for w in WORDS) + r')\b', re.I)

text = open(sys.argv[1]).read()


def blank_facts(t):
    """Replace every \FACTS{...} block (brace-matched) with blank lines so line numbers stay right."""
    out, i = [], 0
    while True:
        j = t.find('\\FACTS{', i)
        if j < 0:
            out.append(t[i:]); return ''.join(out)
        out.append(t[i:j]); k, depth = j + len('\\FACTS{'), 1
        while k < len(t) and depth:
            depth += {'{': 1, '}': -1}.get(t[k], 0) if t[k - 1] != '\\' else 0
            k += 1
        out.append('\n' * t[j:k].count('\n')); i = k


hits = 0
for n, line in enumerate(blank_facts(text).splitlines(), 1):
    code = re.sub(r'(?<!\\)%.*', '', line)
    for m in pat.finditer(code):
        hits += 1
        print(f'line {n}: "{m.group(0)}"  ...{code[max(0, m.start() - 40):m.end() + 40].strip()}...')
    if '---' in code or '\u2014' in code:
        hits += 1
        print(f'line {n}: em dash (often read as LLM style)')
print(f'{hits} flag(s).')
