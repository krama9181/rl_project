"""문장 비교 함수. 전처리(사투리 어절 세기), 보상, 평가가 모두 같은 함수를 쓴다."""
import difflib
import re

PUNCT = re.compile(r'[^\w\s#]')
# 입력에 없는데 출력에 나오면 "설명을 덧붙인 출력"으로 보는 낱말
META_WORDS = ('사투리', '전라도', '표준어', '변환', '바꾸')


def norm(s):
    """문장부호를 지운다(공백과 # 가림 표시는 남김)."""
    return PUNCT.sub('', s)


def toks(s):
    return norm(s).split()


def char_sim(a, b):
    """문장부호와 공백을 뺀 글자열의 difflib 유사도 (0~1)."""
    return difflib.SequenceMatcher(None, norm(a).replace(' ', ''), norm(b).replace(' ', '')).ratio()


def is_copy(out, src):
    """문장부호와 공백을 빼고 입력과 똑같은 출력."""
    return norm(out).replace(' ', '') == norm(src).replace(' ', '')


def is_abnormal(out, src):
    """출력 길이가 입력의 2배를 넘거나, 입력에 없는 설명 낱말(META_WORDS)이 나온 출력."""
    return len(out) > 2 * len(src) or any(m in out and m not in src for m in META_WORDS)


# ---------------------------------------------------------------------------
# 사투리 어절 찾기: 두 문장에서 다른 어절
#   먼저 어절 단위로 맞추고, 다른 구간 안에서만 글자 단위로 비교한다.
#   그래서 띄어쓰기만 다른 것("세 벌쓱허고"와 "세벌씩 하고")은 세지 않는다.
# ---------------------------------------------------------------------------
def words_with_spans(text):
    """문장부호를 뺀 어절 목록과, 공백 없는 글자열에서 각 어절의 [시작, 끝) 위치."""
    ws = PUNCT.sub(' ', text).split()
    spans, pos = [], 0
    for w in ws:
        spans.append((pos, pos + len(w)))
        pos += len(w)
    return ws, spans, ''.join(ws)


def word_index(spans, ci):
    for k, (a, b) in enumerate(spans):
        if a <= ci < b:
            return k
    return len(spans) - 1


def diff_words(a_text, b_text):
    """a 문장 어절 중 b와 다른 것. 반환: (개수, [(a 어절들, b 어절들)])"""
    aw, bw = PUNCT.sub(' ', a_text).split(), PUNCT.sub(' ', b_text).split()
    n, pairs = 0, []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, aw, bw, autojunk=False).get_opcodes():
        if tag == 'equal' or i2 == i1:
            continue
        if j2 == j1:
            n += i2 - i1
            pairs.append((' '.join(aw[i1:i2]), ''))
            continue
        k, p = _diff_chars(' '.join(aw[i1:i2]), ' '.join(bw[j1:j2]))
        n += k
        pairs += p
    return n, pairs


def _diff_chars(a_text, b_text):
    aw, asp, a = words_with_spans(a_text)
    bw, bsp, b = words_with_spans(b_text)
    if not aw:
        return 0, []
    groups = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == 'equal':
            continue
        ai = (word_index(asp, i1), word_index(asp, max(i1, i2 - 1))) if i2 > i1 else \
             (word_index(asp, min(i1, len(a) - 1)),) * 2
        bj = ((word_index(bsp, j1), word_index(bsp, max(j1, j2 - 1))) if j2 > j1 else
              (word_index(bsp, min(j1, len(b) - 1)),) * 2) if b else (0, -1)
        groups.append([ai[0], ai[1], bj[0], bj[1]])
    merged = []
    for g in groups:
        if merged and g[0] <= merged[-1][1]:
            m = merged[-1]
            m[1], m[2], m[3] = max(m[1], g[1]), min(m[2], g[2]), max(m[3], g[3])
        else:
            merged.append(g)
    marked = {k for g in merged for k in range(g[0], g[1] + 1)}
    pairs = [(' '.join(aw[g[0]:g[1] + 1]), ' '.join(bw[g[2]:g[3] + 1])) for g in merged]
    return len(marked), pairs


def dialect_tokens(text, src):
    """text 중 입력 표준어 src와 비교해 바뀐 어절 목록 (= 사투리 어절)."""
    _, pairs = diff_words(text, src)
    return [t for a, _ in pairs for t in a.split()]
