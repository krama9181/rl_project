"""사투리 사전 불러오기와 매칭.

전라도 사전 (resources/dialect_lexicon_v1.json, preprocess/build_lexicon.py가 만듦)
  매칭은 어절(문장부호를 뗀 것)이 사전 단어와 정확히 같을 때만 한다.
다른 지역 사전 (resources/other_region_lexicon.json)
  경상, 충청, 강원, 제주의 대표 어휘(word, 어절 전체 일치)와 어미(suffix, 어절 끝 일치).
  출력에 다른 지역 말이 섞였는지 기록하는 데만 쓴다(보상에는 넣지 않음).
"""
import json
import re

from . import paths
from .text import toks

_strip = re.compile(r'[^\w가-힣]')
_cache = {}


def tokens(text):
    """문장부호를 뗀 어절 목록."""
    out = []
    for w in text.split():
        w = _strip.sub('', w)
        if w:
            out.append(w)
    return out


def _load(path):
    if path not in _cache:
        _cache[path] = json.load(open(path, encoding='utf-8'))
    return _cache[path]


def load():
    return _load(paths.DIALECT_LEXICON)


def load_other():
    return _load(paths.OTHER_LEXICON)


def match(text, lex=None):
    """문장에서 전라도 사전 단어와 정확히 같은 어절 목록 (중복 포함, 등장 순서)."""
    words = (lex or load())['words']
    return [w for w in tokens(text) if w in words]


def count(text, lex=None):
    hits = match(text, lex)
    return dict(n_hits=len(hits), n_kinds=len(set(hits)), hits=hits)


def aligned(out, src, lex=None):
    """출력의 사전 단어 중, 그 단어의 표준어 값이 입력 어절에 있는 것의 종류 수.
    입력과 대응되는 사투리만 센다. 대응을 보지 않으면 원문 뒤에 사투리 단어를 덧붙인 출력이 점수를 받는다."""
    lex = lex or load()
    src_t = set(toks(src))
    return len({w for w in match(out, lex) if lex['words'][w].get('standard') in src_t})


def match_other(text, lex=None):
    """다른 지역 표현으로 걸린 어절 목록 [(어절, 지역, 근거)]."""
    lex = lex or load_other()
    hits = []
    for w in tokens(text):
        if w in lex['words']:
            hits.append((w, lex['words'][w]['region'], 'word:' + w))
            continue
        for L in (5, 4, 3, 2, 1):
            suf = w[-L:]
            if len(w) > L and suf in lex['suffixes']:
                hits.append((w, lex['suffixes'][suf]['region'], 'suffix:' + suf))
                break
    return hits
