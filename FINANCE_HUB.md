# Finance Hub — tous les outils finance GitHub > 25k ⭐ dans Claude + un dashboard

Finance Hub étend ce serveur MCP Yahoo Finance pour en faire un point d'entrée unique vers
les plus gros projets open source de finance, et ajoute un moteur de **calibration de
stratégies** (backtest, grid search, walk-forward, Monte Carlo) utilisable **depuis Claude**
et depuis une **interface web**.

## Projets GitHub > 25k étoiles (relevé du 29/11/2026)

| Projet | ⭐ | Rôle | Intégration |
|---|---:|---|---|
| [TauricResearch/TradingAgents](https://github.com/TauricResearch/TradingAgents) | 124k | Agents LLM « société de trading » | external |
| [OpenBB](https://github.com/openbq-org/OpenBB) | 75.9k | Plateforme de données (actions, macro, options, news…) | **optional** (`openbb_query`) |
| [ZhuLinsen/daily_stock_analysis](https://github.com/ZhuLinsen/daily_stock_analysis) | 75.3k | Analyse quotidienne par LLM | external |
| [virattt/ai-hedge-fund](https://github.com/virattt/ai-hedge-fund) | 64.9k | Hedge fund d'agents (Buffett, Munger…) | external |
| [freqtrade/freqtrade](https://github.com/freqtrade/freqtrade) | 57.4k | Bot crypto + hyperopt | **inspired** (optimisation de paramètres) |
| [microsoft/qlib](https://github.com/microsoft/qlib) | 50.7k | Plateforme quant IA, facteurs alpha | **inspired** (`rank_universe`) |
| [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) | 48.3k | Modèle de fondation pour chandeliers | external |
| [vnpy/vnpy](https://github.com/vnpy/vnpy) | 46.5k | Plateforme de trading quant | external |
| [ccxt/ccxt](https://github.com/ccxt/ccxt) | 45.0k | API unifiée 100+ exchanges crypto | **native** |
| [anthropics/financial-services](https://github.com/anthropics/financial-services) | 41.6k | Plugins/skills finance pour Claude | external |
| [HKUDS/Vibe-Trading](https://github.com/HKUDS/Vibe-Trading) | 39.3k | Agent de trading perso | external |
| [FinceptTerminal](https://github.com/Fincept-Corporation/FinceptTerminal) | 34.3k | Terminal type Bloomberg | external |
| [nautilus_trader](https://github.com/nautechsystems/nautilus_trader) | 31.9k | Moteur de backtest événementiel | external |
| [awesome-quant](https://github.com/wilsonfreitas/awesome-quant) | 31.0k | Liste de ressources quant | external |
| [virattt/dexter](https://github.com/virattt/dexter) | 28.0k | Agent de recherche financière | external |
| [ranaroussi/yfinance](https://github.com/ranaroussi/yfinance) | 26.0k | Données Yahoo Finance | **native** |

(Apps de budget perso > 25k aussi listées dans `list_finance_tools` : maybe, actual, firefly-iii.)

- **native** : dépendance Python utilisée directement.
- **optional** : `uv sync --extra openbb`.
- **inspired** : la méthode est réimplémentée ici (léger, sans leurs dépendances lourdes).
- **external** : `scripts/clone_finance_repos.sh` clone leur code dans `vendor/` (agents LLM,
  terminaux…) pour le lire / le lancer à côté.

## Installation

```bash
uv sync                    # yfinance + ccxt + dashboard
uv sync --extra openbb     # + OpenBB (recommandé : macro, fondamentaux, options, news)
scripts/clone_finance_repos.sh all   # optionnel : code source des projets dans ./vendor
```

### Dans Claude Desktop / Claude Code

`claude_desktop_config.json` :

```json
{
  "mcpServers": {
    "finance-hub": {
      "command": "uv",
      "args": ["--directory", "/CHEMIN/VERS/yahoo-finance-mcp", "run", "--extra", "openbb", "server.py"]
    }
  }
}
```

Claude Code : `claude mcp add finance-hub -- uv --directory /CHEMIN/VERS/yahoo-finance-mcp run --extra openbb server.py`

### Mettre à jour

```powershell
cd C:\Users\abenh\yahoo-finance-mcp
git pull
uv sync --extra openbb
```
Puis ouvrir une nouvelle session Claude (les serveurs MCP sont relancés au démarrage).

### Interface web

```bash
uv run finance-hub-dashboard      # http://127.0.0.1:8765
```

Onglets : Marché (prix, SMA, RSI, MACD, ATR), Stratégie & calibration, Univers / facteurs
(classement + corrélations), Crypto (ticker + carnet d'ordres ccxt), OpenBB (n'importe quelle
route), Outils GitHub 25k+.

## Outils MCP ajoutés

| Outil | Ce qu'il fait |
|---|---|
| `list_finance_tools` | Catalogue des projets > 25k ⭐ et leur état d'intégration |
| `list_strategies` | 8 stratégies + grilles de calibration par défaut |
| `get_technical_snapshot` | SMA50/200, RSI, MACD, Bollinger, ATR %, distance au plus haut 52s |
| `backtest_strategy` | Backtest avec frais, slippage, stop-loss, take-profit, ciblage de volatilité + Monte Carlo |
| `optimize_strategy` | Grid search des paramètres (objectif Sharpe/Sortino/Calmar/CAGR/rendement) |
| `walk_forward_strategy` | Optimisation glissante + test hors-échantillon → efficacité WF, stabilité, verdict robust/fragile |
| `compare_strategies` | Optimise et classe toutes les stratégies sur un actif |
| `robustness_scan` | Walk-forward d'une même stratégie sur plusieurs actifs : vrai avantage ou coup de chance ? |
| `backtest_rotation` | Rotation de portefeuille : chaque mois, détenir les N meilleurs actifs par momentum (cash si momentum < 0). Donne la détention actuelle |
| `walk_forward_rotation` | Validation hors-échantillon de la rotation (lookback, skip, top N) |
| `rank_universe` | Score multi-facteurs (momentum 3m/6m/12-1, Sharpe, vol, drawdown) |
| `correlation_matrix` | Corrélations pour la diversification |
| `get_crypto_ticker`, `get_crypto_order_book` | Données live de 100+ exchanges (ccxt) |
| `openbb_query` | N'importe quelle route OpenBB (`economy.cpi`, `equity.estimates.consensus`…) |

Sources de prix : `yahoo` (actions, ETF, indices, FX, `BTC-USD`), `crypto` (ccxt, `BTC/USDT`),
`openbb`.

## Calibrer une stratégie (méthode)

1. `compare_strategies` sur l'actif → quelles familles fonctionnent (tendance vs retour à la moyenne).
2. `optimize_strategy` → meilleurs paramètres **in-sample** (attention au sur-apprentissage).
3. `walk_forward_strategy` sur **10 ans**, avec les mêmes `stop_loss` / `vol_target` que tu
   comptes utiliser (ils sont alors validés hors-échantillon). Verdicts :
   - **robust** : efficacité OOS/IS ≥ 0,5, Sharpe OOS > 0 et ≥ buy & hold ;
   - **robust but does not beat buy & hold** : tient hors-échantillon mais ne bat pas la simple détention ;
   - **fragile (likely overfit)** : à rejeter.
4. `robustness_scan` → la même règle doit être robuste sur la plupart des actifs, pas sur un seul.
5. `backtest_strategy` avec les `recommended_params`, en ajoutant `stop_loss` / `vol_target`,
   puis lire le Monte Carlo (p5 du rendement, probabilité de perte).
6. Alternative multi-actifs : `walk_forward_rotation` puis `backtest_rotation` sur un panier
   (ex. `AAPL,MSFT,NVDA,AMZN,GOOGL,META,SPY,GLD,TLT,BTC-USD`) ; `rank_universe` et
   `correlation_matrix` aident à composer le panier.

Exemple de prompt : *« Compare les stratégies sur NVDA, fais un walk-forward de la meilleure,
puis backteste les paramètres recommandés avec un stop à 8 % et une vol cible de 15 %. »*

Les signaux sont calculés à la clôture et appliqués à la barre suivante (pas de look-ahead,
vérifié par test). Ceci est un outil de recherche, pas un conseil en investissement.

## Labo Desk : le labo sur ordinateur

```powershell
cd C:\Users\abenh\yahoo-finance-mcp
uv sync --extra openbb
uv run --extra openbb labo-desk      # http://127.0.0.1:8800, s'ouvre tout seul
```

Ou double-clic sur `scripts\Labo-Desk.bat` (un raccourci sur le Bureau marche aussi).

| Onglet | Contenu | Sources |
|---|---|---|
| Fiche action | cours + moyennes 50/200 j, valorisation, qualité, croissance, consensus et objectifs, révisions de BPA (à la Zacks), résultats vs attentes, changements d'avis des banques, finances annuelles et trimestrielles, options (volatilité implicite, mouvement attendu, put/call, max pain), vente à découvert, dirigeants et institutions, actualités | Yahoo (yfinance) |
| | dépôts SEC, formulaires 4, fails-to-deliver (et segments avec OpenBB 5) | OpenBB → SEC |
| | comité de 7 profils (Buffett, Graham, Lynch, Fisher, Druckenmiller, Burry, analystes) + gestionnaire de risque | règles inspirées d'ai-hedge-fund / TradingAgents |
| Labo | Goulot + Momentum mensuel (mêmes règles que l'artefact Labo trading), ordres du mois, Monte Carlo 12 mois, corrélations, walk-forward sur 72 réglages, comparaison des univers | Yahoo ; méthode freqtrade (hyperopt validé hors échantillon) |
| Marchés | indices, secteurs, taux, VIX, devises, matières premières, crypto, contexte de marché ; taux Fed, inflation, chômage, indicateur avancé OCDE | Yahoo ; OpenBB (Fed, OCDE) |
| Screener | classement multi-facteurs en rangs percentiles, poids réglables | méthode qlib |

Tout tourne en local, sans clé API. Port modifiable avec `LABO_DESK_PORT`.

### Sur le téléphone

Double-clic sur `scripts\Labo-Desk-telephone.bat` : la fenêtre affiche l'adresse à ouvrir sur le téléphone
(ex. `http://192.168.1.23:8800`, même Wi-Fi que le PC). Puis, dans le navigateur du téléphone,
« Ajouter à l'écran d'accueil ». Nom affiché modifiable : `set LABO_DESK_NAME=Mon Labo` avant le lancement.
