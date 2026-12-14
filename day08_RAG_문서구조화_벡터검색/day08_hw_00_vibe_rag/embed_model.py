"""Solar Embedding 2 임베딩 객체를 만들고 질문 벡터를 확인합니다."""

import math

from dotenv import load_dotenv
from langchain_upstage import UpstageEmbeddings

MODEL_NAME = "solar-embedding-2"


def create_embeddings():
    """8일차 폴더의 환경 설정을 읽고 Solar Embedding 2 객체를 만듭니다."""
    load_dotenv()
    return UpstageEmbeddings(model=MODEL_NAME)


def main():
    embeddings = create_embeddings()
    question = "국민취업지원제도 Ⅰ유형에서 부양가족이 없는 참여자가 받는 구직촉진수당은 한 달에 얼마입니까?"
    vector = embeddings.embed_query(question)
    vector_norm = math.sqrt(sum(value * value for value in vector))

    print(f"모델: {MODEL_NAME}")
    print(f"벡터 앞 5개 값: {vector[:5]}")
    print(f"벡터 차원: {len(vector)}")
    print(f"벡터 길이(L2 norm): {vector_norm:.6f}")


if __name__ == "__main__":
    main()
