"""
╔══════════════════════════════════════════════════════════════════════╗
║   WDO STRATEGY OPTIMIZER — VectorBT Edition                        ║
║   Stop/Win em pontos reais | 2 contratos | Walk-Forward robusto    ║
║                                                                      ║
║   RODAR:                                                            ║
║   python3.13 wdo_vectorbt.py                                        ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import os
import json
import warnings
import itertools
import numpy as np
import pandas as pd
from datetime import datetime

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────
# CONFIGURAÇÃO
# ──────────────────────────────────────────────────────────────────────

CSV_PATH   = "/workspace/strategy_composer/wdo_clean.csv"
OUT_DIR    = "/workspace/vbt_output"
CAPITAL    = 50_000.0
MULT_WDO   = 10.0        # R$ por ponto por contrato
CONTRATOS  = 2
COMISSAO   = 5.0         # por contrato por lado (R$)
SLIP       = 1.0         # slippage em pontos

# Parâmetros de otimização — stop e win em PONTOS
STOPS_PTS  = list(range(3, 11, 1))      # 3,4,5,6,7,8,9,10 pontos
WINS_PTS   = list(range(5, 31, 5))      # 5,10,15,20,25,30 pontos

# Filtros de qualidade
MIN_TRADES = 100
MIN_PF     = 1.2
MAX_DD_PCT = -15.0       # drawdown máximo em %
MIN_WR     = 30.0        # win rate mínimo %

# ──────────────────────────────────────────────────────────────────────
# SEÇÃO 1 — CARREGAR DADOS
# ──────────────────────────────────────────────────────────────────────

def carregar_dados(path: str) -> pd.DataFrame:
    print(f"[DATA] Carregando {path}...")
    df = pd.read_csv(path, parse_dates=["datetime"], index_col="datetime")
    df.columns = [c.lower().strip() for c in df.columns]
    df = df[["open", "high", "low", "close", "volume"]]
    df = df[df.index.dayofweek < 5]
    df = df[(df.index.hour >= 9) & (df.index.hour < 18)]
    df = df[~df.index.duplicated(keep="last")].sort_index().dropna()
    df = df[df["close"] > 0]
    ret = df["close"].pct_change().abs()
    df = df[ret < 0.05]
    print(f"[DATA] {len(df):,} candles | {df.index[0].date()} → {df.index[-1].date()}")
    return df

# ──────────────────────────────────────────────────────────────────────
# SEÇÃO 2 — INDICADORES
# ──────────────────────────────────────────────────────────────────────

def calc_ema(s, n):
    return s.ewm(span=n, adjust=False).mean()

def calc_atr(df, n=14):
    hi, lo, cl = df["high"], df["low"], df["close"]
    tr = pd.concat([hi - lo, (hi - cl.shift()).abs(), (lo - cl.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(span=n, adjust=False).mean()

def calc_rsi(s, n=14):
    d = s.diff()
    g = d.clip(lower=0).ewm(span=n, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(span=n, adjust=False).mean()
    return 100 - 100 / (1 + g / l.replace(0, np.nan))

def calc_macd(s, fast=12, slow=26, sig=9):
    m = calc_ema(s, fast) - calc_ema(s, slow)
    sg = calc_ema(m, sig)
    return m, sg, m - sg

def calc_adx(df, n=14):
    hi, lo, cl = df["high"], df["low"], df["close"]
    up = hi.diff()
    dn = -lo.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([hi - lo, (hi - cl.shift()).abs(), (lo - cl.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(span=n, adjust=False).mean()
    pdi = pd.Series(pdm, index=df.index).ewm(span=n, adjust=False).mean() / atr * 100
    ndi = pd.Series(ndm, index=df.index).ewm(span=n, adjust=False).mean() / atr * 100
    dx = (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan) * 100
    return dx.ewm(span=n, adjust=False).mean()

def calc_bb(s, n=20, std=2.0):
    m = s.rolling(n).mean()
    d = s.rolling(n).std()
    return m + std * d, m, m - std * d

def calc_supertrend(df, n=10, mult=3.0):
    atr = calc_atr(df, n)
    hl2 = (df["high"] + df["low"]) / 2
    up = hl2 - mult * atr
    dn = hl2 + mult * atr
    cl = df["close"]
    dir_st = pd.Series(1, index=df.index)
    up_f = up.copy()
    dn_f = dn.copy()
    for i in range(1, len(df)):
        up_f.iloc[i] = max(up.iloc[i], up_f.iloc[i-1]) if cl.iloc[i-1] > up_f.iloc[i-1] else up.iloc[i]
        dn_f.iloc[i] = min(dn.iloc[i], dn_f.iloc[i-1]) if cl.iloc[i-1] < dn_f.iloc[i-1] else dn.iloc[i]
        if cl.iloc[i] > dn_f.iloc[i-1]:
            dir_st.iloc[i] = 1
        elif cl.iloc[i] < up_f.iloc[i-1]:
            dir_st.iloc[i] = -1
        else:
            dir_st.iloc[i] = dir_st.iloc[i-1]
    return dir_st

def calc_choch_bos(df, swing_n=5):
    hi, lo = df["high"], df["low"]
    sh = hi.rolling(swing_n * 2 + 1, center=True).max() == hi
    sl = lo.rolling(swing_n * 2 + 1, center=True).min() == lo
    choch = pd.Series(0, index=df.index)
    bos   = pd.Series(0, index=df.index)
    last_sh = last_sl = None
    trend = 0
    for i in range(swing_n, len(df)):
        if sh.iloc[i]:
            if last_sl is not None and trend == -1:
                choch.iloc[i] = 1
            elif last_sh is not None and hi.iloc[i] > last_sh:
                bos.iloc[i] = 1
            last_sh = hi.iloc[i]
            trend = 1
        if sl.iloc[i]:
            if last_sh is not None and trend == 1:
                choch.iloc[i] = -1
            elif last_sl is not None and lo.iloc[i] < last_sl:
                bos.iloc[i] = -1
            last_sl = lo.iloc[i]
            trend = -1
    return choch, bos

def calc_fvg(df):
    fvg = pd.Series(0, index=df.index)
    for i in range(2, len(df)):
        if df["low"].iloc[i] > df["high"].iloc[i-2]:
            fvg.iloc[i] = 1
        elif df["high"].iloc[i] < df["low"].iloc[i-2]:
            fvg.iloc[i] = -1
    return fvg

def preparar_indicadores(df: pd.DataFrame) -> pd.DataFrame:
    print("[IND] Calculando indicadores...")
    d = df.copy()
    cl = d["close"]

    d["atr"]       = calc_atr(d, 14)
    d["atr_slow"]  = calc_atr(d, 50)
    d["ema_fast"]  = calc_ema(cl, 20)
    d["ema_slow"]  = calc_ema(cl, 50)
    d["ema_200"]   = calc_ema(cl, 200)
    d["rsi"]       = calc_rsi(cl, 14)
    d["macd"], d["macd_sig"], d["macd_hist"] = calc_macd(cl)
    d["adx"]       = calc_adx(d, 14)
    d["bb_up"], d["bb_mid"], d["bb_lo"] = calc_bb(cl, 20, 2.0)
    d["supertrend"] = calc_supertrend(d, 10, 3.0)
    d["choch"], d["bos"] = calc_choch_bos(d, 5)
    d["fvg"]       = calc_fvg(d)
    d["vol_ma"]    = d["volume"].rolling(20).mean()
    d["roc"]       = cl.pct_change(10) * 100
    d["hl2"]       = (d["high"] + d["low"]) / 2

    print(f"[IND] {len(d.columns)} colunas calculadas")
    return d.dropna()

# ──────────────────────────────────────────────────────────────────────
# SEÇÃO 3 — GERAÇÃO DE SINAIS (vetorizado)
# ──────────────────────────────────────────────────────────────────────

def gerar_sinais(df: pd.DataFrame, config: dict) -> pd.Series:
    """
    Retorna Series com: 1=compra, -1=venda, 0=neutro
    Completamente vetorizado com numpy/pandas.
    """
    gene_e  = config["gene_entrada"]
    gene_t  = config["gene_filtro_t"]
    gene_v  = config["gene_filtro_v"]
    sessao  = config["gene_sessao"]
    hour    = df.index.hour

    # ── SESSÃO ──────────────────────────────────────────────────────
    if sessao == "MANHA":
        mask_s = (hour >= 9) & (hour < 12)
    elif sessao == "TARDE":
        mask_s = (hour >= 13) & (hour < 17)
    elif sessao == "LONDON_OPEN":
        mask_s = (hour >= 9) & (hour < 11)
    elif sessao == "NY_OPEN":
        mask_s = (hour >= 11) & (hour < 14)
    elif sessao == "FECHAMENTO":
        mask_s = (hour >= 16) & (hour < 18)
    elif sessao == "SEM_ALMOCO":
        mask_s = ((hour >= 9) & (hour < 12)) | ((hour >= 13) & (hour < 18))
    else:
        mask_s = (hour >= 9) & (hour < 18)

    # ── SINAL DE ENTRADA ────────────────────────────────────────────
    cl = df["close"]

    if gene_e == "EMA_CROSS":
        bull = (df["ema_fast"].shift(1) <= df["ema_slow"].shift(1)) & (df["ema_fast"] > df["ema_slow"])
        bear = (df["ema_fast"].shift(1) >= df["ema_slow"].shift(1)) & (df["ema_fast"] < df["ema_slow"])

    elif gene_e == "MACD_SIGNAL":
        bull = (df["macd"].shift(1) <= df["macd_sig"].shift(1)) & (df["macd"] > df["macd_sig"])
        bear = (df["macd"].shift(1) >= df["macd_sig"].shift(1)) & (df["macd"] < df["macd_sig"])

    elif gene_e == "RSI_EXTREME":
        bull = df["rsi"] <= 30
        bear = df["rsi"] >= 70

    elif gene_e == "BB_REVERSAL":
        bull = cl <= df["bb_lo"]
        bear = cl >= df["bb_up"]

    elif gene_e == "BREAKOUT_VOL":
        high_20 = df["high"].rolling(20).max().shift(1)
        low_20  = df["low"].rolling(20).min().shift(1)
        vol_ok  = df["volume"] >= df["vol_ma"] * 1.5
        bull = (cl > high_20) & vol_ok
        bear = (cl < low_20) & vol_ok

    elif gene_e == "MOMENTUM_BREAK":
        bull = df["roc"] >= 0.5
        bear = df["roc"] <= -0.5

    elif gene_e == "CHoCH_FVG":
        bull = (df["choch"] == 1) & (df["fvg"] == 1)
        bear = (df["choch"] == -1) & (df["fvg"] == -1)

    elif gene_e == "CHoCH_OB":
        bull = (df["choch"] == 1) & (df["bos"] == 1)
        bear = (df["choch"] == -1) & (df["bos"] == -1)

    elif gene_e == "LIQ_SWEEP":
        swing_hi = df["high"].rolling(15).max().shift(1)
        swing_lo = df["low"].rolling(15).min().shift(1)
        bull = (df["low"].shift(1) < swing_lo.shift(1)) & (cl > swing_lo)
        bear = (df["high"].shift(1) > swing_hi.shift(1)) & (cl < swing_hi)

    elif gene_e == "DOJI_REVERSAL":
        corpo = (cl - df["open"]).abs()
        sombra = df["high"] - df["low"]
        is_doji = (sombra > 0) & (corpo / sombra.replace(0, np.nan) < 0.25)
        trend_up = cl > cl.shift(3)
        trend_dn = cl < cl.shift(3)
        bull = is_doji & trend_dn
        bear = is_doji & trend_up

    elif gene_e == "ENGULF_SMC":
        p_bear = df["close"].shift(1) < df["open"].shift(1)
        c_bull = cl > df["open"]
        engulf_bull = p_bear & c_bull & (cl > df["open"].shift(1)) & (df["open"] < df["close"].shift(1))
        p_bull = df["close"].shift(1) > df["open"].shift(1)
        c_bear = cl < df["open"]
        engulf_bear = p_bull & c_bear & (cl < df["open"].shift(1)) & (df["open"] > df["close"].shift(1))
        choch_bull = df["choch"].rolling(30).max() == 1
        choch_bear = df["choch"].rolling(30).min() == -1
        bull = engulf_bull & choch_bull
        bear = engulf_bear & choch_bear

    else:  # SUPERTREND como fallback
        bull = (df["supertrend"].shift(1) == -1) & (df["supertrend"] == 1)
        bear = (df["supertrend"].shift(1) == 1) & (df["supertrend"] == -1)

    # ── FILTRO DE TENDÊNCIA ─────────────────────────────────────────
    if gene_t == "EMA_FAST_SLOW":
        ft_bull = df["ema_fast"] > df["ema_slow"]
        ft_bear = df["ema_fast"] < df["ema_slow"]
    elif gene_t == "EMA_200":
        ft_bull = cl > df["ema_200"]
        ft_bear = cl < df["ema_200"]
    elif gene_t == "ADX_TREND":
        ft_bull = ft_bear = df["adx"] >= 25
    elif gene_t == "MACD_HIST":
        ft_bull = df["macd_hist"] > 0
        ft_bear = df["macd_hist"] < 0
    elif gene_t == "SUPERTREND":
        ft_bull = df["supertrend"] == 1
        ft_bear = df["supertrend"] == -1
    else:  # NENHUM
        ft_bull = ft_bear = pd.Series(True, index=df.index)

    # ── FILTRO DE VOLATILIDADE ──────────────────────────────────────
    if gene_v == "ATR_EXPANDING":
        fv = df["atr"] >= df["atr_slow"]
    elif gene_v == "ATR_CONTRACTING":
        fv = df["atr"] <= df["atr_slow"]
    elif gene_v == "BB_SQUEEZE":
        bw = (df["bb_up"] - df["bb_lo"]) / cl
        fv = bw <= bw.rolling(20).mean() * 0.8
    elif gene_v == "ATR_RANGE":
        fv = (df["atr"] >= 2.0) & (df["atr"] <= 15.0)
    elif gene_v == "VOLUME_ABOVE_MA":
        fv = df["volume"] >= df["vol_ma"] * 1.2
    else:  # NENHUM
        fv = pd.Series(True, index=df.index)

    # ── COMBINA TUDO ────────────────────────────────────────────────
    sinal = pd.Series(0, index=df.index)
    sinal[bull & ft_bull & fv & mask_s] = 1
    sinal[bear & ft_bear & fv & mask_s] = -1

    return sinal

# ──────────────────────────────────────────────────────────────────────
# SEÇÃO 4 — BACKTEST VETORIZADO (sem VectorBT lib, puro numpy)
# ──────────────────────────────────────────────────────────────────────

def backtest_vetorizado(df: pd.DataFrame, sinal: pd.Series,
                         stop_pts: float, win_pts: float) -> dict:
    """
    Backtest vetorizado com stop e win em PONTOS FIXOS.
    Retorna métricas completas.
    """
    n = len(df)
    hi  = df["high"].values
    lo  = df["low"].values
    cl  = df["close"].values
    sig = sinal.values

    capital   = CAPITAL
    equity    = [capital]
    trades    = []
    em_pos    = False
    entry     = sl = tp = direcao = 0.0
    entry_idx = 0

    for i in range(1, n):
        if em_pos:
            hit_sl = (direcao == 1 and lo[i] <= sl) or (direcao == -1 and hi[i] >= sl)
            hit_tp = (direcao == 1 and hi[i] >= tp) or (direcao == -1 and lo[i] <= tp)

            if hit_sl or hit_tp:
                saida = sl if hit_sl else tp
                pts   = (saida - entry) * direcao
                brl   = pts * MULT_WDO * CONTRATOS - COMISSAO * CONTRATOS * 2
                capital += brl
                trades.append({
                    "entry_idx": entry_idx,
                    "exit_idx": i,
                    "direcao": direcao,
                    "entry": entry,
                    "saida": saida,
                    "pts": round(pts, 2),
                    "brl": round(brl, 2),
                    "resultado": "WIN" if hit_tp else "LOSS",
                })
                equity.append(round(capital, 2))
                em_pos = False
            continue

        if sig[i] != 0 and not em_pos:
            direcao = sig[i]
            entry   = cl[i] + SLIP * direcao
            sl      = entry - direcao * stop_pts
            tp      = entry + direcao * win_pts
            em_pos  = True
            entry_idx = i

    # Fecha posição aberta no fim
    if em_pos:
        pts = (cl[-1] - entry) * direcao
        brl = pts * MULT_WDO * CONTRATOS - COMISSAO * CONTRATOS * 2
        capital += brl
        trades.append({
            "entry_idx": entry_idx,
            "exit_idx": n - 1,
            "direcao": direcao,
            "entry": entry,
            "saida": cl[-1],
            "pts": round(pts, 2),
            "brl": round(brl, 2),
            "resultado": "ABERTO",
        })
        equity.append(round(capital, 2))

    fechados = [t for t in trades if t["resultado"] != "ABERTO"]
    if len(fechados) < MIN_TRADES:
        return {}

    wins  = [t for t in fechados if t["resultado"] == "WIN"]
    loses = [t for t in fechados if t["resultado"] == "LOSS"]
    n_t   = len(fechados)
    wr    = len(wins) / n_t * 100
    pnl_w = sum(t["brl"] for t in wins)
    pnl_l = sum(t["brl"] for t in loses)
    pnl   = sum(t["brl"] for t in fechados)
    pf    = abs(pnl_w / pnl_l) if pnl_l != 0 else 9999.0

    if pf < MIN_PF or wr < MIN_WR:
        return {}

    eq   = pd.Series(equity)
    peak = eq.cummax()
    dd   = (eq - peak) / peak * 100
    mdd  = dd.min()

    if mdd < MAX_DD_PCT:
        return {}

    rets   = eq.pct_change().dropna()
    sharpe = rets.mean() / rets.std() * np.sqrt(252 * 540) if rets.std() > 0 else 0.0
    neg    = rets[rets < 0]
    sortino = rets.mean() / neg.std() * np.sqrt(252 * 540) if len(neg) > 0 else 0.0

    avg_pts_w = np.mean([t["pts"] for t in wins]) if wins else 0.0
    avg_pts_l = np.mean([t["pts"] for t in loses]) if loses else 0.0
    expectancia = (wr/100 * avg_pts_w) + ((1 - wr/100) * avg_pts_l)

    return {
        "total_trades": n_t,
        "wins": len(wins),
        "losses": len(loses),
        "win_rate": round(wr, 2),
        "profit_factor": round(pf, 3),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "avg_win_pts": round(avg_pts_w, 2),
        "avg_loss_pts": round(avg_pts_l, 2),
        "expectancia_pts": round(expectancia, 2),
        "total_pnl_brl": round(pnl, 2),
        "retorno_pct": round(pnl / CAPITAL * 100, 2),
        "max_drawdown_pct": round(mdd, 2),
        "capital_final": round(CAPITAL + pnl, 2),
        "equity": equity,
        "trades": fechados,
    }

# ──────────────────────────────────────────────────────────────────────
# SEÇÃO 5 — SCORE
# ──────────────────────────────────────────────────────────────────────

def calcular_score(m: dict) -> float:
    if not m:
        return -999.0
    pf      = min(m["profit_factor"], 10)
    sharpe  = min(max(m["sharpe"], 0), 8)
    wr      = m["win_rate"] / 100
    trades  = min(m["total_trades"], 500)
    dd      = abs(m["max_drawdown_pct"])
    ret     = min(max(m["retorno_pct"], -100), 200) / 200
    exp     = min(max(m["expectancia_pts"], -10), 20) / 20
    sortino = min(max(m["sortino"], 0), 10)

    score = (
        pf / 10      * 0.20
        + sharpe / 8 * 0.15
        + sortino/10 * 0.10
        + wr         * 0.15
        + trades/500 * 0.10
        + ret        * 0.10
        + exp        * 0.15
        - dd / 20    * 0.05
    )
    return round(score, 6)

# ──────────────────────────────────────────────────────────────────────
# SEÇÃO 6 — OTIMIZAÇÃO EM GRADE (Grid Search)
# ──────────────────────────────────────────────────────────────────────

GENE_ENTRADA_OPCOES = [
    "EMA_CROSS", "MACD_SIGNAL", "RSI_EXTREME", "BB_REVERSAL",
    "BREAKOUT_VOL", "MOMENTUM_BREAK", "CHoCH_FVG", "CHoCH_OB",
    "LIQ_SWEEP", "DOJI_REVERSAL", "ENGULF_SMC",
]
GENE_FILTRO_T_OPCOES = [
    "NENHUM", "EMA_FAST_SLOW", "EMA_200", "ADX_TREND",
    "MACD_HIST", "SUPERTREND",
]
GENE_FILTRO_V_OPCOES = [
    "NENHUM", "ATR_EXPANDING", "ATR_CONTRACTING",
    "ATR_RANGE", "VOLUME_ABOVE_MA",
]
GENE_SESSAO_OPCOES = [
    "DIA_INTEIRO", "MANHA", "TARDE", "LONDON_OPEN",
    "NY_OPEN", "FECHAMENTO", "SEM_ALMOCO",
]

def otimizar(df: pd.DataFrame) -> list:
    """
    Grid search completo:
    - Todos os genes × todas as sessões
    - Para cada combinação: todos os stops (3-10pts) × wins (5-30pts)
    """
    os.makedirs(OUT_DIR, exist_ok=True)

    combos_genes = list(itertools.product(
        GENE_ENTRADA_OPCOES,
        GENE_FILTRO_T_OPCOES,
        GENE_FILTRO_V_OPCOES,
        GENE_SESSAO_OPCOES,
    ))

    total_combos = len(combos_genes) * len(STOPS_PTS) * len(WINS_PTS)
    print(f"\n[OPT] {len(combos_genes)} combinações de genes")
    print(f"[OPT] {len(STOPS_PTS)} stops × {len(WINS_PTS)} wins = {len(STOPS_PTS)*len(WINS_PTS)} pares S/W")
    print(f"[OPT] Total: {total_combos:,} backtests")
    print(f"[OPT] Capital: R${CAPITAL:,.0f} | {CONTRATOS} contratos | Mult: R${MULT_WDO}/pt\n")

    resultados = []
    processados = 0
    validos = 0

    for ge, gt, gv, gs in combos_genes:
        config = {
            "gene_entrada": ge,
            "gene_filtro_t": gt,
            "gene_filtro_v": gv,
            "gene_sessao": gs,
        }

        # Gera sinal uma vez por configuração de genes
        try:
            sinal = gerar_sinais(df, config)
        except Exception:
            processados += len(STOPS_PTS) * len(WINS_PTS)
            continue

        n_sinais = (sinal != 0).sum()
        if n_sinais < MIN_TRADES:
            processados += len(STOPS_PTS) * len(WINS_PTS)
            continue

        # Testa todos os pares stop/win
        for stop in STOPS_PTS:
            for win in WINS_PTS:
                if win <= stop:  # win deve ser maior que stop
                    processados += 1
                    continue

                try:
                    m = backtest_vetorizado(df, sinal, stop, win)
                except Exception:
                    processados += 1
                    continue

                processados += 1
                if m:
                    s = calcular_score(m)
                    validos += 1
                    resultados.append({
                        "score": s,
                        "gene_entrada": ge,
                        "gene_filtro_t": gt,
                        "gene_filtro_v": gv,
                        "gene_sessao": gs,
                        "stop_pts": stop,
                        "win_pts": win,
                        "rr": round(win / stop, 2),
                        **{k: v for k, v in m.items() if k not in ("equity", "trades")},
                    })

        if processados % (len(STOPS_PTS) * len(WINS_PTS) * 10) == 0:
            pct = processados / total_combos * 100
            print(f"  [{pct:5.1f}%] {processados:,}/{total_combos:,} | válidos={validos}")

    resultados.sort(key=lambda x: -x["score"])
    print(f"\n[OPT] Concluído: {validos} válidos de {processados:,} testados")
    return resultados

# ──────────────────────────────────────────────────────────────────────
# SEÇÃO 7 — WALK-FORWARD
# ──────────────────────────────────────────────────────────────────────

def walk_forward(df: pd.DataFrame, melhor: dict, n_splits: int = 5) -> dict:
    print(f"\n[WF] Walk-Forward com {n_splits} splits...")
    step = len(df) // n_splits
    config = {k: melhor[k] for k in ["gene_entrada", "gene_filtro_t", "gene_filtro_v", "gene_sessao"]}
    stop = melhor["stop_pts"]
    win  = melhor["win_pts"]

    splits = []
    for i in range(n_splits - 1):
        inicio = i * step
        fim    = (i + 2) * step
        split  = inicio + int((fim - inicio) * 0.7)

        df_tr = df.iloc[inicio:split]
        df_te = df.iloc[split:fim]

        if len(df_tr) < 1000 or len(df_te) < 500:
            continue

        try:
            sig_tr = gerar_sinais(df_tr, config)
            sig_te = gerar_sinais(df_te, config)
            m_tr   = backtest_vetorizado(df_tr, sig_tr, stop, win)
            m_te   = backtest_vetorizado(df_te, sig_te, stop, win)
            s_tr   = calcular_score(m_tr)
            s_te   = calcular_score(m_te)
        except Exception as e:
            print(f"  Split {i+1} erro: {e}")
            continue

        print(f"  Split {i+1}: TRAIN score={s_tr:.4f} WR={m_tr.get('win_rate',0) if m_tr else 0:.1f}% "
              f"trades={m_tr.get('total_trades',0) if m_tr else 0} | "
              f"TEST  score={s_te:.4f} WR={m_te.get('win_rate',0) if m_te else 0:.1f}% "
              f"trades={m_te.get('total_trades',0) if m_te else 0}")

        splits.append({
            "split": i + 1,
            "score_train": s_tr,
            "score_test": s_te,
            "train": {k: v for k, v in (m_tr or {}).items() if k not in ("equity", "trades")},
            "test":  {k: v for k, v in (m_te or {}).items() if k not in ("equity", "trades")},
        })

    scores_oos = [s["score_test"] for s in splits if s["score_test"] > 0]
    lucrativos = [s for s in splits if s.get("test", {}).get("total_pnl_brl", 0) > 0]

    return {
        "splits": splits,
        "wf_score_medio": round(np.mean(scores_oos), 4) if scores_oos else -999,
        "splits_lucrativos": len(lucrativos),
        "total_splits": len(splits),
    }

# ──────────────────────────────────────────────────────────────────────
# SEÇÃO 8 — RELATÓRIO
# ──────────────────────────────────────────────────────────────────────

def exibir_resultado(resultados: list, wf: dict, m_full: dict):
    top = resultados[:10]

    print(f"\n{'═'*75}")
    print("  WDO OPTIMIZER — RESULTADO FINAL")
    print(f"{'═'*75}")
    print(f"\n  TOP 10 COMBINAÇÕES (stop 3-10pts | win 5-30pts | {CONTRATOS} contratos)")
    print(f"\n  {'#':>2} {'Entrada':<16} {'FiltT':<14} {'FiltV':<16} {'Sessão':<12} "
          f"{'SL':>3} {'TP':>3} {'RR':>4} {'Score':>7} {'PF':>6} {'WR%':>6} "
          f"{'Trades':>7} {'DD%':>6} {'PnL R$':>10}")
    print(f"  {'-'*130}")

    for i, r in enumerate(top, 1):
        print(f"  {i:>2} {r['gene_entrada']:<16} {r['gene_filtro_t']:<14} "
              f"{r['gene_filtro_v']:<16} {r['gene_sessao']:<12} "
              f"{r['stop_pts']:>3} {r['win_pts']:>3} {r['rr']:>4.1f} "
              f"{r['score']:>7.4f} {r['profit_factor']:>6.3f} {r['win_rate']:>6.1f} "
              f"{r['total_trades']:>7} {r['max_drawdown_pct']:>6.1f} "
              f"{r['total_pnl_brl']:>10,.0f}")

    if top:
        m = top[0]
        print(f"\n{'═'*75}")
        print("  ★ MELHOR ESTRATÉGIA DETALHADA")
        print(f"{'═'*75}")
        print(f"  Entrada      : {m['gene_entrada']}")
        print(f"  Filtro T     : {m['gene_filtro_t']}")
        print(f"  Filtro V     : {m['gene_filtro_v']}")
        print(f"  Sessão       : {m['gene_sessao']}")
        print(f"  Stop Loss    : {m['stop_pts']} pontos = R${m['stop_pts']*MULT_WDO*CONTRATOS:.0f}/trade")
        print(f"  Take Profit  : {m['win_pts']} pontos = R${m['win_pts']*MULT_WDO*CONTRATOS:.0f}/trade")
        print(f"  Risk/Reward  : 1:{m['rr']}")
        print(f"  Score        : {m['score']:.4f}")
        print(f"  Profit Factor: {m['profit_factor']}")
        print(f"  Win Rate     : {m['win_rate']}%")
        print(f"  Total Trades : {m['total_trades']}")
        print(f"  Avg Win      : {m['avg_win_pts']} pts = R${m['avg_win_pts']*MULT_WDO*CONTRATOS:.0f}")
        print(f"  Avg Loss     : {m['avg_loss_pts']} pts = R${m['avg_loss_pts']*MULT_WDO*CONTRATOS:.0f}")
        print(f"  Expectância  : {m['expectancia_pts']} pts por trade")
        print(f"  Sharpe Ratio : {m['sharpe']}")
        print(f"  Sortino      : {m['sortino']}")
        print(f"  Max Drawdown : {m['max_drawdown_pct']}%")
        print(f"  Retorno      : {m['retorno_pct']}%")
        print(f"  Capital Final: R${m['capital_final']:,.2f}")

    print(f"\n{'═'*75}")
    print("  WALK-FORWARD VALIDATION")
    print(f"{'═'*75}")
    print(f"  Score OOS médio  : {wf['wf_score_medio']}")
    print(f"  Splits lucrativos: {wf['splits_lucrativos']}/{wf['total_splits']}")

    if m_full:
        print(f"\n{'═'*75}")
        print("  BACKTEST COMPLETO (2 anos)")
        print(f"{'═'*75}")
        print(f"  Trades    : {m_full['total_trades']}")
        print(f"  Win Rate  : {m_full['win_rate']}%")
        print(f"  PF        : {m_full['profit_factor']}")
        print(f"  Sharpe    : {m_full['sharpe']}")
        print(f"  Drawdown  : {m_full['max_drawdown_pct']}%")
        print(f"  Retorno   : {m_full['retorno_pct']}%")
        print(f"  Capital   : R${m_full['capital_final']:,.2f}")

    print(f"\n  Outputs em: {OUT_DIR}/")
    print(f"{'═'*75}")

def salvar_resultados(resultados, wf, m_full, sinal_full, df):
    os.makedirs(OUT_DIR, exist_ok=True)

    # Ranking CSV
    rows = []
    for r in resultados[:100]:
        rows.append({k: v for k, v in r.items() if k not in ("equity", "trades")})
    pd.DataFrame(rows).to_csv(f"{OUT_DIR}/vbt_ranking.csv", index=False)

    # Trades da melhor
    if m_full and m_full.get("trades"):
        df_t = pd.DataFrame(m_full["trades"])
        df_t["datetime_entry"] = df.index[df_t["entry_idx"].astype(int)].strftime("%Y-%m-%d %H:%M")
        df_t["datetime_exit"]  = df.index[df_t["exit_idx"].astype(int)].strftime("%Y-%m-%d %H:%M")
        df_t.to_csv(f"{OUT_DIR}/vbt_trades.csv", index=False)

    # JSON completo
    melhor = resultados[0] if resultados else {}
    dashboard = {
        "melhor_estrategia": {k: v for k, v in melhor.items() if k not in ("equity", "trades")},
        "walk_forward": wf,
        "backtest_completo": {k: v for k, v in (m_full or {}).items() if k not in ("equity", "trades")},
        "equity_curve": m_full.get("equity", []) if m_full else [],
        "config": {
            "capital": CAPITAL,
            "contratos": CONTRATOS,
            "mult_wdo": MULT_WDO,
            "comissao": COMISSAO,
            "stops_testados": STOPS_PTS,
            "wins_testados": WINS_PTS,
        },
        "gerado_em": datetime.now().isoformat(),
    }
    with open(f"{OUT_DIR}/vbt_resultado.json", "w", encoding="utf-8") as f:
        json.dump(dashboard, f, ensure_ascii=False, indent=2, default=str)

    print(f"[OUT] vbt_ranking.csv, vbt_trades.csv, vbt_resultado.json")

# ──────────────────────────────────────────────────────────────────────
# SEÇÃO 9 — MAIN
# ──────────────────────────────────────────────────────────────────────

def main():
    import time
    t0 = time.time()

    print("╔" + "═"*68 + "╗")
    print("║  WDO STRATEGY OPTIMIZER — VectorBT Edition                      ║")
    print(f"║  Stop: {min(STOPS_PTS)}-{max(STOPS_PTS)}pts | Win: {min(WINS_PTS)}-{max(WINS_PTS)}pts | {CONTRATOS} contratos | Capital: R${CAPITAL:,.0f}  ║")
    print("╚" + "═"*68 + "╝\n")

    # 1. Carregar dados
    df = carregar_dados(CSV_PATH)
    split = int(len(df) * 0.70)
    df_ins = df.iloc[:split]
    df_oos = df.iloc[split:]
    print(f"  In-sample : {len(df_ins):,} candles ({df_ins.index[0].date()} → {df_ins.index[-1].date()})")
    print(f"  OOS       : {len(df_oos):,} candles ({df_oos.index[0].date()} → {df_oos.index[-1].date()})\n")

    # 2. Indicadores
    df_ins = preparar_indicadores(df_ins)
    df_full = preparar_indicadores(df)

    # 3. Otimização
    print("\n[1/4] Otimização em grade (stop/win em pontos)...")
    resultados = otimizar(df_ins)

    if not resultados:
        print("\n⚠ Nenhuma combinação válida encontrada.")
        print("  Tente relaxar os filtros MIN_TRADES, MIN_PF ou MAX_DD_PCT")
        return

    # 4. Walk-Forward
    print("\n[2/4] Walk-Forward Validation...")
    wf = walk_forward(df_ins, resultados[0])

    # 5. Backtest completo
    print("\n[3/4] Backtest completo (2 anos)...")
    melhor = resultados[0]
    config = {k: melhor[k] for k in ["gene_entrada", "gene_filtro_t", "gene_filtro_v", "gene_sessao"]}
    sinal_full = gerar_sinais(df_full, config)
    m_full = backtest_vetorizado(df_full, sinal_full, melhor["stop_pts"], melhor["win_pts"])

    # OOS separado
    print("\n[4/4] Out-of-Sample...")
    df_oos_prep = preparar_indicadores(df_oos)
    sinal_oos = gerar_sinais(df_oos_prep, config)
    m_oos = backtest_vetorizado(df_oos_prep, sinal_oos, melhor["stop_pts"], melhor["win_pts"])
    if m_oos:
        print(f"  OOS: PF={m_oos['profit_factor']} WR={m_oos['win_rate']}% "
              f"Trades={m_oos['total_trades']} PnL=R${m_oos['total_pnl_brl']:,.0f}")
    else:
        print("  OOS: sem resultado válido")

    # 6. Salvar e exibir
    salvar_resultados(resultados, wf, m_full, sinal_full, df_full)
    exibir_resultado(resultados, wf, m_full)

    elapsed = time.time() - t0
    print(f"\n  Tempo total: {elapsed/60:.1f} minutos")


if __name__ == "__main__":
    main()
