"""
╔══════════════════════════════════════════════════════════════════════╗
║           ORB STRATEGY — US100 & XAUUSD                            ║
║           Opening Range Breakout | 1-minutowy | CET                ║
╚══════════════════════════════════════════════════════════════════════╝

ZASADY STRATEGII:
─────────────────────────────────────────────────────────────────────
  Sesje (CET):
    Londyn   → ORB 09:00–09:05 | szukaj setupu do 12:00 | zamknij do 13:00
    Nowy Jork→ ORB 15:30–15:35 | szukaj setupu do 19:00 | zamknij do 20:00

  Wejście:
    1. Wyznacz High/Low pierwszych 5 minut (ORB)
    2. Czekaj na breakout: close poza ORB + ruch > 50% wysokości ORB
    3. EMA200: long tylko powyżej, short tylko poniżej
    4. Rysuj Fib od session open (1.0) do breakout extreme (0.0)
    5. Wejście na retrace do 0.5 Fib

  Poziomy:
    Entry : 0.5  Fib
    TP    : −0.1 Fib (extension 10% poza breakout extreme)
    SL    : 0.618 Fib (US100) | 0.786 Fib (Gold)
    R:R   : ~5.1 (US100)      | ~2.1 (Gold)

  Filtry US100:
    - London: brak dodatkowych filtrów
    - NY:     pomiń poniedziałki
    - NY:     tylko lon_counter (breakout przeciwny do ruchu Londynu)

  Filtry Gold:
    - Obie sesje: pomiń poniedziałki
    - Obie sesje: ORB musi być > 0.10% ceny (eliminuje niską zmienność)
    - NY:         pomiń piątki
    - NY:         cena breakoutu poniżej EMA50

  Wykonanie:
    - Czekaj aż cena dotknie entry (retrace do 0.5)
    - Jeśli SL i TP w tej samej świecy → SL wygrywa (pesymistyczne)
    - Brak retracu do końca okna → nie wchodzisz (setup odpada)

─────────────────────────────────────────────────────────────────────
UŻYCIE:
  python orb_strategy.py

  Wymaga plików CSV w tym samym folderze:
    US100_1m.csv  → kolumny: DateTime (UTC), Open, High, Low, Close
    XAUUSD_1m.csv → kolumny: time (ISO8601 UTC), open, high, low, close

  Lub podaj własne ścieżki w sekcji KONFIGURACJA PLIKÓW na dole.
─────────────────────────────────────────────────────────────────────
"""

import pandas as pd
import numpy as np
from zoneinfo import ZoneInfo
from datetime import datetime, timedelta
import sys
import os

# ══════════════════════════════════════════════════════════════════════
# PARAMETRY STRATEGII — tu możesz zmieniać
# ══════════════════════════════════════════════════════════════════════

ENTRY_FIB = 0.5    # poziom wejścia na retrace
TP_EXT    = 0.1    # extension TP poza breakout extreme (0.1 = 10%)
SL_FIB    = {
    'US100': 0.618,
    'Gold':  0.786,
}

MIN_BREAKOUT = 0.5   # breakout musi być > 50% wysokości ORB
MIN_ORB_PCT  = {     # minimalny rozmiar ORB jako % ceny
    'US100': 0.0,    # brak limitu
    'Gold':  0.10,   # min 0.10%
}

SESSIONS = {
    'London': {
        'orb_start': (9,  0),
        'orb_end':   (9,  5),
        'no_entry':  (12, 0),
        'sess_end':  (13, 0),
    },
    'NewYork': {
        'orb_start': (15, 30),
        'orb_end':   (15, 35),
        'no_entry':  (19, 0),
        'sess_end':  (20, 0),
    },
}

# ══════════════════════════════════════════════════════════════════════
# WCZYTAJ DANE
# ══════════════════════════════════════════════════════════════════════

def load_us100(path, cutoff):
    """
    Obsługuje format MT5/MT4:
    kolumny: DateTime (UTC), Open, High, Low, Close
    separator: tabulator
    """
    df = pd.read_csv(path, sep='\t')
    df.columns = [c.strip() for c in df.columns]
    df['dt'] = (pd.to_datetime(df['DateTime'])
                  .dt.tz_localize('UTC')
                  .dt.tz_convert('Europe/Warsaw'))
    df = df.rename(columns={'Open':'open','High':'high',
                             'Low':'low','Close':'close'})
    df = (df[['dt','open','high','low','close']]
            .sort_values('dt')
            .reset_index(drop=True))
    df = df[df['dt'] >= cutoff].reset_index(drop=True)
    return df


def load_gold(path, cutoff):
    """
    Obsługuje format ISO8601:
    kolumny: time, open, high, low, close
    """
    df = pd.read_csv(path)
    df['dt'] = (pd.to_datetime(df['time'], format='ISO8601', utc=True)
                  .dt.tz_convert('Europe/Warsaw'))
    df = (df[['dt','open','high','low','close']]
            .sort_values('dt')
            .reset_index(drop=True))
    df = df[df['dt'] >= cutoff].reset_index(drop=True)
    return df


def prepare(df):
    """Dodaj wskaźniki i kolumny pomocnicze."""
    df = df.copy()
    df['ema200'] = df['close'].ewm(span=200, adjust=False).mean()
    df['ema50']  = df['close'].ewm(span=50,  adjust=False).mean()
    df['date']   = df['dt'].dt.date
    df['weekday']= df['dt'].dt.day_name()
    df['hm']     = df['dt'].dt.hour * 60 + df['dt'].dt.minute
    return df

# ══════════════════════════════════════════════════════════════════════
# LOGIKA STRATEGII
# ══════════════════════════════════════════════════════════════════════

def run(df, inst):
    """
    Główna pętla — iteruje po dniach i sesjach.
    Zwraca DataFrame z wszystkimi transakcjami.
    """
    sl_fib  = SL_FIB[inst]
    min_orb = MIN_ORB_PCT[inst]
    trades  = []

    for day, day_df in df.groupby('date'):
        weekday = day_df['weekday'].iloc[0]

        # Kierunek Londynu — potrzebny do filtra NY dla US100
        lon_bars = day_df[(day_df['hm'] >= 9*60) & (day_df['hm'] < 13*60)]
        if len(lon_bars) > 1:
            london_bull = lon_bars['close'].iloc[-1] > lon_bars['close'].iloc[0]
        else:
            london_bull = None

        for sess_name, sess in SESSIONS.items():
            oh, om = sess['orb_start']
            eh, em = sess['orb_end']
            nh, nm = sess['no_entry']
            sh, sm = sess['sess_end']

            # ── 1. Filtry dni tygodnia ────────────────────────────
            if inst == 'Gold':
                if weekday == 'Monday':
                    continue                          # Gold: pomiń Pn zawsze
                if weekday == 'Friday' and sess_name == 'NewYork':
                    continue                          # Gold NY: pomiń Pt

            if inst == 'US100':
                if weekday == 'Monday' and sess_name == 'NewYork':
                    continue                          # US100 NY: pomiń Pn

            # ── 2. Opening Range ─────────────────────────────────
            orb = day_df[
                (day_df['hm'] >= oh*60+om) &
                (day_df['hm'] <  eh*60+em)
            ]
            if len(orb) < 5:
                continue

            orb_high   = orb['high'].max()
            orb_low    = orb['low'].min()
            orb_height = orb_high - orb_low
            sess_open  = orb.iloc[0]['open']

            if orb_height <= 0:
                continue

            # ── 3. Minimalny rozmiar ORB ─────────────────────────
            if orb_height / sess_open * 100 < min_orb:
                continue

            # ── 4. Szukaj czystego breakoutu ─────────────────────
            post = day_df[
                (day_df['hm'] >= eh*60+em) &
                (day_df['hm'] <  nh*60+nm)
            ]
            if len(post) == 0:
                continue

            bdir = bbar = bext = None
            for _, bar in post.iterrows():
                up   = bar['close'] - orb_high
                down = orb_low - bar['close']

                if up > MIN_BREAKOUT * orb_height:
                    bdir, bbar, bext = 'long',  bar, bar['high']
                    break
                if down > MIN_BREAKOUT * orb_height:
                    bdir, bbar, bext = 'short', bar, bar['low']
                    break

            if bdir is None:
                continue

            # ── 5. Filtr EMA200 ───────────────────────────────────
            ema200 = bbar['ema200']
            if bdir == 'long'  and bext <= ema200:
                continue
            if bdir == 'short' and bext >= ema200:
                continue

            # ── 6. Filtr NY lon_counter (US100) ──────────────────
            if inst == 'US100' and sess_name == 'NewYork':
                if london_bull is None:
                    continue
                # Wchodź TYLKO gdy breakout jest przeciwny do Londynu
                if bdir == 'long'  and london_bull:
                    continue    # London bull + long NY = zgodny → skip
                if bdir == 'short' and not london_bull:
                    continue    # London bear + short NY = zgodny → skip

            # ── 7. Filtr EMA50 NY (Gold) ──────────────────────────
            if inst == 'Gold' and sess_name == 'NewYork':
                if bext >= bbar['ema50']:
                    continue    # tylko gdy cena poniżej EMA50

            # ── 8. Poziomy Fibonacci ──────────────────────────────
            #
            #  LONG:
            #    eq_high = breakout extreme (High świecy breakoutu)  ← 0.0
            #    eq_low  = session open                               ← 1.0
            #    entry   = eq_high − 0.5   × eq_range               ← 0.5
            #    tp      = eq_high + 0.1   × eq_range               ← −0.1
            #    sl      = eq_high − 0.618 × eq_range (US100)       ← 0.618
            #           lub eq_high − 0.786 × eq_range (Gold)       ← 0.786
            #
            #  SHORT: symetrycznie od eq_low
            #
            if bdir == 'long':
                eq_high = bext
                eq_low  = sess_open
            else:
                eq_high = sess_open
                eq_low  = bext

            eq_r = eq_high - eq_low
            if eq_r <= 0:
                continue

            if bdir == 'long':
                entry = eq_high - ENTRY_FIB * eq_r
                tp    = eq_high + TP_EXT    * eq_r
                sl    = eq_high - sl_fib    * eq_r
            else:
                entry = eq_low  + ENTRY_FIB * eq_r
                tp    = eq_low  - TP_EXT    * eq_r
                sl    = eq_low  + sl_fib    * eq_r

            risk = abs(entry - sl)
            if risk <= 0:
                continue

            # Sprawdź czy poziomy są po właściwych stronach
            if bdir == 'long'  and not (tp > entry > sl):
                continue
            if bdir == 'short' and not (tp < entry < sl):
                continue

            rr = round(abs(tp - entry) / risk, 2)

            # ── 9. Czekaj na retrace do entry ─────────────────────
            exec_bars = day_df[
                (day_df['dt'] > bbar['dt']) &
                (day_df['hm'] <= sh*60+sm)
            ]

            entry_hit = False
            result    = None
            exit_p    = None

            for _, bar in exec_bars.iterrows():
                if not entry_hit:
                    if bdir == 'long'  and bar['low']  <= entry:
                        entry_hit = True
                    if bdir == 'short' and bar['high'] >= entry:
                        entry_hit = True
                else:
                    # PESYMISTYCZNA KOLEJNOŚĆ:
                    # jeśli ta sama świeca dotyka SL i TP → SL wygrywa
                    if bdir == 'long':
                        if bar['low']  <= sl:
                            result = 'SL'; exit_p = sl;  break
                        if bar['high'] >= tp:
                            result = 'TP'; exit_p = tp;  break
                    else:
                        if bar['high'] >= sl:
                            result = 'SL'; exit_p = sl;  break
                        if bar['low']  <= tp:
                            result = 'TP'; exit_p = tp;  break

            # EOD — brak TP/SL, zamknij na końcu sesji
            if entry_hit and result is None and len(exec_bars) > 0:
                result = 'EOD'
                exit_p = exec_bars.iloc[-1]['close']

            # Brak retracu — setup odpada
            if not entry_hit or result is None:
                continue

            # ── 10. Oblicz PnL w R ────────────────────────────────
            pnl_pts = (exit_p - entry) if bdir == 'long' else (entry - exit_p)
            pnl_r   = pnl_pts / risk

            trades.append({
                'date':      str(day),
                'weekday':   weekday,
                'session':   sess_name,
                'direction': bdir,
                'result':    result,
                'entry':     round(entry,  4),
                'tp':        round(tp,     4),
                'sl':        round(sl,     4),
                'exit':      round(exit_p, 4),
                'risk_pts':  round(risk,   4),
                'rr':        rr,
                'pnl_pts':   round(pnl_pts, 4),
                'pnl_r':     round(pnl_r,   3),
            })

    return pd.DataFrame(trades)

# ══════════════════════════════════════════════════════════════════════
# STATYSTYKI
# ══════════════════════════════════════════════════════════════════════

def stats(trades, inst):
    if len(trades) == 0:
        print(f"\n{inst}: brak transakcji")
        return

    total  = len(trades)
    wins   = (trades['result'] == 'TP').sum()
    losses = (trades['result'] == 'SL').sum()
    eods   = (trades['result'] == 'EOD').sum()
    wr     = wins / total * 100
    ev     = trades['pnl_r'].mean()

    gp = trades[trades['pnl_r'] > 0]['pnl_r'].sum()
    gl = abs(trades[trades['pnl_r'] < 0]['pnl_r'].sum())
    pf = round(gp / gl, 2) if gl > 0 else float('inf')

    cum  = trades['pnl_r'].cumsum()
    peak = max_dd = 0
    for v in cum:
        if v > peak: peak = v
        if peak - v > max_dd: max_dd = peak - v

    daily   = trades.groupby('date')['pnl_r'].sum()
    green_d = (daily > 0).mean() * 100

    print(f"""
╔══════════════════════════════════════════╗
║  {inst:<40}║
╠══════════════════════════════════════════╣
║  Transakcji   : {total:<5} (TP={wins} SL={losses} EOD={eods}){'':<5}║
║  Win Rate     : {wr:.1f}%{'':<31}║
║  R:R (śr.)    : {trades['rr'].mean():.2f}{'':<34}║
║  EV / trade   : {ev:+.3f} R{'':<31}║
║  Total R      : {trades['pnl_r'].sum():+.2f} R{'':<30}║
║  Max Drawdown : {max_dd:.2f} R{'':<31}║
║  Profit Factor: {pf}{'':<31}║
║  Zielone dni  : {green_d:.0f}%{'':<32}║
╚══════════════════════════════════════════╝""")

    print("\n  Breakdown sesja / kierunek:")
    print(f"  {'Sesja':<12} {'Kierunek':<8} {'n':>4} {'WR%':>6} {'EV':>8} {'Total R':>8}")
    print(f"  {'-'*52}")
    for sess in ['London', 'NewYork']:
        for direc in ['long', 'short']:
            sub = trades[(trades['session']==sess) & (trades['direction']==direc)]
            if len(sub) == 0: continue
            print(f"  {sess:<12} {direc:<8} {len(sub):>4} "
                  f"{(sub['result']=='TP').mean()*100:>5.0f}% "
                  f"{sub['pnl_r'].mean():>+7.3f}R "
                  f"{sub['pnl_r'].sum():>+7.1f}R")

# ══════════════════════════════════════════════════════════════════════
# KONFIGURACJA PLIKÓW — zmień ścieżki jeśli potrzeba
# ══════════════════════════════════════════════════════════════════════

US100_PATH = 'US100_1m.csv'    # format: DateTime (UTC) \t Open \t High \t Low \t Close
GOLD_PATH  = 'XAUUSD_1m.csv'  # format: time (ISO8601), open, high, low, close
DAYS_BACK  = 365               # ile dni wstecz

# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    cet    = ZoneInfo('Europe/Warsaw')
    cutoff = datetime.now(tz=cet) - timedelta(days=DAYS_BACK)

    print(f"\nORB Strategy — US100 & XAUUSD")
    print(f"Okres: ostatnie {DAYS_BACK} dni")
    print(f"Dane od: {cutoff.date()}\n")

    # ── US100 ────────────────────────────────────────────────────
    if not os.path.exists(US100_PATH):
        print(f"⚠️  Nie znaleziono pliku: {US100_PATH}")
    else:
        print(f"📥 Wczytywanie US100...")
        df_us = load_us100(US100_PATH, cutoff)
        df_us = prepare(df_us)
        print(f"   {len(df_us):,} świec | {df_us['dt'].min().date()} → {df_us['dt'].max().date()}")

        print("🔍 Backtest US100...")
        trades_us = run(df_us, 'US100')
        print(f"   {len(trades_us)} transakcji")
        stats(trades_us, 'US100')

        trades_us.to_csv('orb_trades_US100.csv', index=False)
        print("\n  💾 Zapisano: orb_trades_US100.csv")

    print()

    # ── GOLD ─────────────────────────────────────────────────────
    if not os.path.exists(GOLD_PATH):
        print(f"⚠️  Nie znaleziono pliku: {GOLD_PATH}")
    else:
        print(f"📥 Wczytywanie Gold...")
        df_au = load_gold(GOLD_PATH, cutoff)
        df_au = prepare(df_au)
        print(f"   {len(df_au):,} świec | {df_au['dt'].min().date()} → {df_au['dt'].max().date()}")

        print("🔍 Backtest Gold...")
        trades_au = run(df_au, 'Gold')
        print(f"   {len(trades_au)} transakcji")
        stats(trades_au, 'Gold')

        trades_au.to_csv('orb_trades_Gold.csv', index=False)
        print("\n  💾 Zapisano: orb_trades_Gold.csv")

    print("\n✅ Gotowe!")
