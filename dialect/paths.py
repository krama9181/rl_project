"""프로젝트 경로. 환경 변수로 바꿀 수 있다.

RAW_DIR   AI Hub 원본을 압축 해제한 폴더 (training/, validation/ 아래에 trans/, 질문에답하기/, 2인발화/)
DATA_DIR  전처리 결과 (v1_follow/, v1_qa/, v1_talk/, v1_convert/, parquet)
RUNS_DIR  학습, 평가 결과
BASE_MODEL  원천 모델 경로 (HyperCLOVAX-SEED-Text-Instruct-0.5B)
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.environ.get('RAW_DIR', os.path.join(ROOT, 'data', 'raw'))
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(ROOT, 'data', 'processed'))
RUNS_DIR = os.environ.get('RUNS_DIR', os.path.join(ROOT, 'runs'))
RES_DIR = os.path.join(ROOT, 'resources')

CONVERT_DIR = os.path.join(DATA_DIR, 'v1_convert')
EVAL_FILE = os.path.join(CONVERT_DIR, 'eval.jsonl')
PARQUET_DIR = os.path.join(DATA_DIR, 'parquet')

DIALECT_LEXICON = os.path.join(RES_DIR, 'dialect_lexicon_v1.json')
DIALECT_REVIEW = os.path.join(RES_DIR, 'dialect_lexicon_v1_review.json')
OTHER_LEXICON = os.path.join(RES_DIR, 'other_region_lexicon.json')
EVAL_REVIEW = os.path.join(RES_DIR, 'eval_review.jsonl')

BASE_MODEL = os.environ.get('BASE_MODEL', os.path.expanduser('~/models/HyperCLOVAX-SEED-Text-Instruct-0.5B'))
