#!/usr/bin/env bash
# Clone (shallow) the GitHub finance projects with >25k stars into ./vendor/
# so their code is available locally next to Finance Hub (and to Claude).
# Usage: scripts/clone_finance_repos.sh [all|agents|quant|data]
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p vendor
group="${1:-all}"

agents=(TauricResearch/TradingAgents virattt/ai-hedge-fund ZhuLinsen/daily_stock_analysis
        HKUDS/Vibe-Trading virattt/dexter anthropics/financial-services)
quant=(microsoft/qlib freqtrade/freqtrade nautechsystems/nautilus_trader vnpy/vnpy
       shiyu-coder/Kronos wilsonfreitas/awesome-quant)
data=(openbq-org/OpenBB ccxt/ccxt ranaroussi/yfinance Fincept-Corporation/FinceptTerminal)

case "$group" in
  agents) repos=("${agents[@]}") ;;
  quant)  repos=("${quant[@]}") ;;
  data)   repos=("${data[@]}") ;;
  *)      repos=("${agents[@]}" "${quant[@]}" "${data[@]}") ;;
esac

for r in "${repos[@]}"; do
  dest="vendor/${r#*/}"
  if [ -d "$dest/.git" ]; then
    echo "↻ $r"; git -C "$dest" pull --ff-only --depth 1 || true
  else
    echo "⬇ $r"; git clone --depth 1 "https://github.com/$r.git" "$dest" || echo "  ✗ failed: $r"
  fi
done
echo "Done. Repos are in ./vendor (git-ignored)."
