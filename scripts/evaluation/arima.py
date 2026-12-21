"""ARIMA baseline: a classical, locally fitted model.

For every sample an ARIMA(p, 1, q) with drift is fitted to the log closes of the
last `lookback` sessions on or before `as_of` (point-in-time, nothing is
pre-trained). The order is picked by AIC over p, q in 0..max_order. From the
fitted model `n_paths` future paths of `horizon` sessions are simulated, and
each path is classified with the same barriers as the labels file
(`p0 * (1 +/- k * sigma_h)`, both computed from closes up to `as_of`):

  p_buy / p_hold / p_sell   share of paths, by the `first_touch` rule
                            (`scripts/evaluation/labels.py`)
  direction, confidence     the most probable class and its probability
  mean_ret_end              mean simulated return at the end of the horizon

Only `p0` and `sigma_h` are read from the labels file; `label`, `ret_end` and the
touch date use prices after `as_of` and are not touched. Output has the same
format as `predictions_kronos_base.jsonl`, so the notebooks read it unchanged.

Prices come from the datalake CSV (no Postgres needed). Needs statsmodels
(`uv add statsmodels`):

    uv run python -m scripts.evaluation.arima --horizon 1M  # predictions_arima
    uv run python -m scripts.evaluation.arima --horizon 3M  # predictions_arima_3M
"""

import argparse
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from scripts.evaluation.io import EVALUATION_DIR, read_jsonl, write_jsonl
from src.agents.volatility import HORIZON_SESSIONS

PRICES_FILE = EVALUATION_DIR.parent / "raw_data" / "stock_prices_daily_from_2010.csv"
CLASSES = ("BUY", "HOLD", "SELL")


def load_closes(path: Path) -> pd.DataFrame:
    """Close prices, one column per ticker, DatetimeIndex (yfinance CSV layout)."""
    prices = pd.read_csv(path, header=[0, 1], index_col=0, skiprows=[2])
    closes = prices["Close"]
    closes.index = pd.to_datetime(closes.index)
    return closes.sort_index()


def fit_best(log_closes: np.ndarray, max_order: int):
    """ARIMA(p, 1, q) with drift, lowest AIC. Returns the fitted result."""
    best = None
    for p in range(max_order + 1):
        for q in range(max_order + 1):
            try:
                res = ARIMA(log_closes, order=(p, 1, q), trend="t").fit()
            except (ValueError, np.linalg.LinAlgError):
                continue
            if best is None or res.aic < best.aic:
                best = res
    return best


def classify_paths(
    paths: np.ndarray, p0: float, sigma_h: float, k: float
) -> np.ndarray:
    """First-touch class of each simulated path (rows = paths, cols = sessions)."""
    upper, lower = p0 * (1 + k * sigma_h), p0 * (1 - k * sigma_h)
    n_steps = paths.shape[1]
    up = np.where(
        (paths >= upper).any(axis=1), (paths >= upper).argmax(axis=1), n_steps
    )
    down = np.where(
        (paths <= lower).any(axis=1), (paths <= lower).argmax(axis=1), n_steps
    )
    return np.where(up < down, "BUY", np.where(down < up, "SELL", "HOLD"))


def predict(row: dict, closes: pd.Series, args: argparse.Namespace, seed: int) -> dict:
    n = HORIZON_SESSIONS[row["horizon"]]
    history = closes.loc[: row["as_of"]].dropna().iloc[-args.lookback :]
    out = {k: row[k] for k in ("ticker", "as_of", "horizon")}
    res = fit_best(np.log(history.to_numpy()), args.max_order)
    if res is None:
        return {**out, "direction": None, "error": "no ARIMA order converged"}

    sim_kw = {"nsimulations": n, "repetitions": args.n_paths, "anchor": "end"}
    try:  # statsmodels >= 0.15 seeds with `rng`, older versions with `random_state`
        sims = res.simulate(**sim_kw, rng=np.random.default_rng(seed))
    except TypeError:
        sims = res.simulate(**sim_kw, random_state=seed)
    paths = np.exp(np.asarray(sims).reshape(n, args.n_paths).T)  # (paths, sessions)
    p0 = row["p0"]
    if not np.isclose(history.iloc[-1], p0, rtol=1e-6):
        return {**out, "direction": None, "error": "p0 differs from the CSV close"}

    cls = classify_paths(paths, p0, row["sigma_h"], args.k)
    probs = {c: float((cls == c).mean()) for c in CLASSES}
    direction = max(CLASSES, key=lambda c: (probs[c], c == "HOLD"))  # ties -> HOLD
    return {
        **out,
        "direction": direction,
        "confidence": round(probs[direction], 2),
        "p_buy": round(probs["BUY"], 2),
        "p_hold": round(probs["HOLD"], 2),
        "p_sell": round(probs["SELL"], 2),
        "mean_ret_end": float(paths[:, -1].mean() / p0 - 1),
        "order": list(res.model.order),
        "error": None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", default="1M", choices=list(HORIZON_SESSIONS))
    ap.add_argument("--k", type=float, default=1.0, help="which labels file to use")
    ap.add_argument("--lookback", type=int, default=252, help="sessions to fit on")
    ap.add_argument("--max-order", type=int, default=2, help="max p and q")
    ap.add_argument("--n-paths", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prices", type=Path, default=PRICES_FILE)
    ap.add_argument(
        "--run-id",
        default=None,
        help="predictions_<run-id>.jsonl; default arima (1M), else arima_<horizon>",
    )
    args = ap.parse_args()

    labels_file = EVALUATION_DIR / f"labels_{args.horizon}_k{args.k:g}.jsonl"
    manifest = read_jsonl(labels_file)
    if not manifest:
        raise SystemExit(f"missing or empty {labels_file}")
    closes = load_closes(args.prices)

    rows = []
    warnings.filterwarnings("ignore")  # convergence chatter from the AIC grid
    for i, r in enumerate(manifest):
        rows.append(predict(r, closes[r["ticker"]], args, seed=args.seed + i))
        d = rows[-1]
        print(
            f"{i + 1:>4}/{len(manifest)} {r['ticker']:<5} {r['as_of']} "
            f"{d.get('direction')} {d.get('order', '')} {d.get('error') or ''}"
        )

    run_id = args.run_id or (
        "arima" if args.horizon == "1M" else f"arima_{args.horizon}"
    )
    out = EVALUATION_DIR / f"predictions_{run_id}.jsonl"
    write_jsonl(out, rows)
    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_version": f"ARIMA(p,1,q)+drift, p,q<={args.max_order}, AIC",
        "lookback": args.lookback,
        "n_paths": args.n_paths,
        "seed": args.seed,
        "k": args.k,
        "labels_file": str(labels_file),
        "prices_file": str(args.prices),
        "n_samples": sum(r["direction"] is not None for r in rows),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    dist = {c: sum(r["direction"] == c for r in rows) for c in CLASSES}
    print(f"{len(rows)} rows -> {out.name}   {dist}")


if __name__ == "__main__":
    main()
