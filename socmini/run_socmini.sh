#!/usr/bin/env bash
# SOC-Mini: chạy toàn bộ thí nghiệm trên máy có Ollama. Dùng: bash run_socmini.sh
set -euo pipefail
cd "$(dirname "$0")"

MODELS=("qwen2.5:7b-instruct-q4_K_M" "llama3.1:8b-instruct-q4_K_M")
BASE_URL="http://localhost:11434/v1"
SEED=2027
REPS=3
TEMP=0.7
OUT="results_socmini"
mkdir -p "$OUT"

command -v ollama >/dev/null || { echo "Chưa cài Ollama: curl -fsSL https://ollama.com/install.sh | sh"; exit 1; }
python3 -c "import pandas" 2>/dev/null || { echo "Thiếu pandas: python3 -m pip install --user pandas"; exit 1; }

{ date -Is; uname -a; ollama --version; python3 --version
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>/dev/null || echo "nvidia-smi: không có (chạy CPU?)"
} > "$OUT/env.txt"

for m in "${MODELS[@]}"; do ollama pull "$m"; done
ollama list > "$OUT/ollama_list.txt"

echo "== Chạy thử 1 model, 2 sự cố mỗi nhóm =="
python3 -u socmini.py --backend openai --base-url "$BASE_URL" --model "${MODELS[0]}" \
  --reps 1 --limit 2 --seed "$SEED" --temperature "$TEMP" --out "$OUT/smoke_test.csv"

for m in "${MODELS[@]}"; do
  tag=$(echo "$m" | tr ':/.' '___')
  echo "== Chạy đầy đủ: $m (1.440 lượt; chạy lại lệnh này nếu bị ngắt, các lượt đã xong được giữ) =="
  python3 -u socmini.py --backend openai --base-url "$BASE_URL" --model "$m" \
    --reps "$REPS" --seed "$SEED" --temperature "$TEMP" --out "$OUT/socmini_${tag}.csv" \
    2>&1 | tee -a "$OUT/run_${tag}.log"
done

python3 analyze_socmini.py "$OUT"/socmini_*.csv | tee "$OUT/summary.txt"
mv -f socmini_summary.csv "$OUT/"
tar czf results_socmini.tar.gz "$OUT"
echo "Xong. Gửi lại tệp: $(pwd)/results_socmini.tar.gz"
