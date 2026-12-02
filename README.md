# AIRecommendationDecomposition
AI Recommendation System: Decomposition matrix (MovieLens 1M Matrix Factorization)

## 실행 방법

```powershell
# 1. 직접 스크립트 실행
.venv\Scripts\python.exe src\ai-recom-decom\main.py

# 2. 모듈 실행 (PYTHONPATH=src)
$env:PYTHONPATH="src"; .venv\Scripts\python.exe -m src.ai-recom-decom.main

# 3. 단위 테스트 실행
.venv\Scripts\python.exe -m unittest discover -s tests -v
```
