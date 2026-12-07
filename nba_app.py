"""
NBA Sim — nba_app.py
Simulate every NBA game, predict and track bets, and watch an animation of the
most common outcome. Same layout as the NFL / NHL / WHL apps.

Run on your PC (PowerShell, in the folder with this file):
    python -m streamlit run nba_app.py
Daily robot (what the GitHub Action runs):
    python nba_app.py --robot
"""
import sys, os, io, json, math, time, base64, random, datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st

ET = ZoneInfo("America/New_York")
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ROBOT_MODE = "--robot" in sys.argv

# ---------------------------------------------------------------------------
# Team info: abbr, name, conference, colours, arena lat/lon, fallback rating
# ---------------------------------------------------------------------------
TEAM_ROWS = [
    ("ATL", "Atlanta Hawks", "E", "#E03A3E", "#C1D32F", 33.757, -84.396, 0),
    ("BOS", "Boston Celtics", "E", "#007A33", "#BA9653", 42.366, -71.062, 4),
    ("BKN", "Brooklyn Nets", "E", "#000000", "#FFFFFF", 40.683, -73.975, -7),
    ("CHA", "Charlotte Hornets", "E", "#1D1160", "#00788C", 35.225, -80.839, -5),
    ("CHI", "Chicago Bulls", "E", "#CE1141", "#000000", 41.881, -87.674, -1),
    ("CLE", "Cleveland Cavaliers", "E", "#860038", "#FDBB30", 41.496, -81.688, 6),
    ("DAL", "Dallas Mavericks", "W", "#00538C", "#B8C4CA", 32.790, -96.810, -1),
    ("DEN", "Denver Nuggets", "W", "#0E2240", "#FEC524", 39.749, -105.008, 4),
    ("DET", "Detroit Pistons", "E", "#C8102E", "#1D42BA", 42.341, -83.055, 3),
    ("GS", "Golden State Warriors", "W", "#1D428A", "#FFC72C", 37.768, -122.388, 2),
    ("HOU", "Houston Rockets", "W", "#CE1141", "#C4CED4", 29.751, -95.362, 4),
    ("IND", "Indiana Pacers", "E", "#002D62", "#FDBB30", 39.764, -86.155, 0),
    ("LAC", "LA Clippers", "W", "#C8102E", "#1D428A", 33.945, -118.341, 3),
    ("LAL", "Los Angeles Lakers", "W", "#552583", "#FDB927", 34.043, -118.267, 2),
    ("MEM", "Memphis Grizzlies", "W", "#5D76A9", "#12173F", 35.138, -90.051, 0),
    ("MIA", "Miami Heat", "E", "#98002E", "#F9A01B", 25.781, -80.188, 0),
    ("MIL", "Milwaukee Bucks", "E", "#00471B", "#EEE1C6", 43.045, -87.917, 0),
    ("MIN", "Minnesota Timberwolves", "W", "#0C2340", "#78BE20", 44.979, -93.276, 3),
    ("NO", "New Orleans Pelicans", "W", "#0C2340", "#C8102E", 29.949, -90.082, -5),
    ("NY", "New York Knicks", "E", "#006BB6", "#F58426", 40.751, -73.993, 4),
    ("OKC", "Oklahoma City Thunder", "W", "#007AC1", "#EF3B24", 35.463, -97.515, 9),
    ("ORL", "Orlando Magic", "E", "#0077C0", "#C4CED4", 28.539, -81.384, 2),
    ("PHI", "Philadelphia 76ers", "E", "#006BB6", "#ED174C", 39.901, -75.172, -2),
    ("PHX", "Phoenix Suns", "W", "#1D1160", "#E56020", 33.446, -112.071, -1),
    ("POR", "Portland Trail Blazers", "W", "#E03A3E", "#000000", 45.532, -122.667, -2),
    ("SAC", "Sacramento Kings", "W", "#5A2D81", "#63727A", 38.580, -121.500, -2),
    ("SA", "San Antonio Spurs", "W", "#C4CED4", "#000000", 29.427, -98.437, 1),
    ("TOR", "Toronto Raptors", "E", "#CE1141", "#000000", 43.643, -79.379, -2),
    ("UTAH", "Utah Jazz", "W", "#002B5C", "#F9A01B", 40.768, -111.901, -8),
    ("WSH", "Washington Wizards", "E", "#002B5C", "#E31837", 38.898, -77.021, -9),
]
TEAMS = {r[0]: dict(abbr=r[0], name=r[1], conf=r[2], c1=r[3], c2=r[4], lat=r[5], lon=r[6], prior=r[7])
         for r in TEAM_ROWS}
ABBRS = list(TEAMS)
NICK = {v["name"].split()[-1].lower(): k for k, v in TEAMS.items()}   # "celtics" -> BOS
ALT_ABBR = {"GSW": "GS", "NYK": "NY", "NOP": "NO", "SAS": "SA", "UTA": "UTAH", "WAS": "WSH",
            "PHO": "PHX", "BRK": "BKN", "CHO": "CHA", "NJN": "BKN", "SEA": "OKC", "NOH": "NO"}

LEAGUE_ORTG = 114.5      # points per 100 possessions (fallback)
LEAGUE_PACE = 99.5       # possessions per team per 48 min (fallback)
HCA_PTS = 2.4            # home-court edge, points
ALTITUDE = {"DEN": 0.8, "UTAH": 0.6}
MARGIN_SD = 12.5         # used for quick win-probability maths


def team_abbr(raw_abbr=None, display_name=None):
    """Turn whatever ESPN / The Odds API gives us into our team code."""
    if raw_abbr:
        a = str(raw_abbr).upper()
        if a in TEAMS:
            return a
        if a in ALT_ABBR:
            return ALT_ABBR[a]
    if display_name:
        nick = str(display_name).split()[-1].lower()
        if nick in NICK:
            return NICK[nick]
    return None


def logo_url(abbr):
    return f"https://a.espncdn.com/i/teamlogos/nba/500/{abbr.lower()}.png"


def today_et():
    return dt.datetime.now(ET).date()


def season_for(d):
    """ESPN names a season by the year it ends: 2026-27 season = 2027."""
    return d.year + 1 if d.month >= 8 else d.year


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def american_to_prob(odds):
    odds = float(odds)
    return 100 / (odds + 100) if odds > 0 else -odds / (-odds + 100)


def prob_to_american(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return round(-100 * p / (1 - p)) if p >= 0.5 else round(100 * (1 - p) / p)


def american_to_decimal(odds):
    odds = float(odds)
    return 1 + (odds / 100 if odds > 0 else 100 / -odds)


def fmt_odds(o):
    o = int(round(o))
    return f"+{o}" if o > 0 else str(o)


def secret(key, default=None):
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key, default)


# ---------------------------------------------------------------------------
# Data: ESPN feeds (with a demo league if ESPN can't be reached)
# ---------------------------------------------------------------------------
def http_json(url, params=None, timeout=15):
    r = requests.get(url, params=params, timeout=timeout,
                     headers={"User-Agent": "Mozilla/5.0 (nba-sim app)"})
    r.raise_for_status()
    return r.json()


def _num(x):
    if x is None:
        return np.nan
    if isinstance(x, dict):
        x = x.get("value", x.get("displayValue"))
    try:
        return float(str(x).replace("+", ""))
    except Exception:
        return np.nan


def _int0(x):
    v = _num(x)
    return 0 if np.isnan(v) else int(v)


def _parse_odds(comp, home, away):
    out = dict(mkt_spread=np.nan, mkt_total=np.nan, ml_home=np.nan, ml_away=np.nan)
    odds = comp.get("odds") or []
    if not odds:
        return out
    o = odds[0]
    det = str(o.get("details") or "").strip()
    if det.upper() in ("EVEN", "PK", "PICK"):
        out["mkt_spread"] = 0.0
    elif det:
        parts = det.split()
        if len(parts) >= 2:
            fav = team_abbr(parts[0])
            val = _num(parts[-1])
            if fav and not np.isnan(val):
                out["mkt_spread"] = val if fav == home else -val   # home-team spread (neg = home favoured)
    if np.isnan(out["mkt_spread"]) and o.get("spread") is not None:
        out["mkt_spread"] = _num(o.get("spread"))
    out["mkt_total"] = _num(o.get("overUnder"))
    ho, ao = o.get("homeTeamOdds") or {}, o.get("awayTeamOdds") or {}
    out["ml_home"], out["ml_away"] = _num(ho.get("moneyLine")), _num(ao.get("moneyLine"))
    ml = o.get("moneyline") or {}
    if np.isnan(out["ml_home"]) and ml:
        for side, key in (("home", "ml_home"), ("away", "ml_away")):
            node = (ml.get(side) or {})
            node = node.get("close") or node.get("open") or {}
            out[key] = _num(node.get("odds"))
    return out


STAT_KEYS = {"fieldGoalsAttempted": "fga", "fieldGoalsMade": "fgm", "threePointFieldGoalsAttempted": "fg3a",
             "threePointFieldGoalsMade": "fg3m", "freeThrowsAttempted": "fta", "freeThrowsMade": "ftm",
             "rebounds": "reb", "assists": "ast"}


def parse_events(payload):
    rows = []
    for ev in payload.get("events", []):
        try:
            comp = ev["competitions"][0]
            cs = comp["competitors"]
            h = next(c for c in cs if c.get("homeAway") == "home")
            a = next(c for c in cs if c.get("homeAway") == "away")
            ht = team_abbr(h["team"].get("abbreviation"), h["team"].get("displayName"))
            at = team_abbr(a["team"].get("abbreviation"), a["team"].get("displayName"))
            if not ht or not at:
                continue
            stype_ = comp.get("status", {}).get("type", {}) or ev.get("status", {}).get("type", {})
            state = stype_.get("state")
            if any(w in str(stype_.get("description", "")) + str(stype_.get("name", ""))
                   for w in ("Postponed", "Canceled", "Cancelled", "POSTPONED", "CANCELED")):
                state = "postponed"
            when = pd.Timestamp(ev["date"]).tz_convert(ET)
            row = dict(event_id=str(ev["id"]), start=when, date=when.date(),
                       season_type=int((ev.get("season") or {}).get("type", 2)),
                       state=state, home=ht, away=at,
                       home_pts=_num(h.get("score")) if state != "pre" else np.nan,
                       away_pts=_num(a.get("score")) if state != "pre" else np.nan,
                       neutral=bool(comp.get("neutralSite", False)),
                       status_text=comp.get("status", {}).get("type", {}).get("shortDetail", ""),
                       period=_int0((comp.get("status") or {}).get("period")),
                       clock=str((comp.get("status") or {}).get("displayClock") or ""),
                       note=" ".join(str(n.get("headline") or "") for n in (comp.get("notes") or ev.get("notes") or [])).strip())
            for side, c in (("h", h), ("a", a)):
                stats = {s.get("name"): s.get("displayValue") for s in (c.get("statistics") or [])}
                for k, short in STAT_KEYS.items():
                    row[f"{side}_{short}"] = _num(stats.get(k))
                for rec in c.get("records") or []:
                    if rec.get("type") in ("total", None) or rec.get("name") == "overall":
                        row[f"{side}_record"] = rec.get("summary")
                        break
            row.update(_parse_odds(comp, ht, at))
            rows.append(row)
        except Exception:
            continue
    return rows


def _fetch_range(a, b, limit=True):
    params = {"dates": f"{a:%Y%m%d}-{b:%Y%m%d}"}
    if limit:
        params["limit"] = 1000
    return parse_events(http_json(f"{ESPN}/scoreboard", params))


def _fetch_days(days):
    """One request per day, several at a time (always works, just slower the first time)."""
    from concurrent.futures import ThreadPoolExecutor

    def one(d):
        for _ in range(3):
            try:
                return parse_events(http_json(f"{ESPN}/scoreboard", {"dates": f"{d:%Y%m%d}"}))
            except Exception:
                time.sleep(0.5)
        return []
    with ThreadPoolExecutor(max_workers=12) as ex:
        return [r for rows in ex.map(one, days) for r in rows]


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_season_events(season):
    """Every game of a season (played and still to come) from ESPN's scoreboard."""
    start, end = dt.date(season - 1, 10, 1), dt.date(season, 6, 30)
    months = []
    a = start
    while a <= end:
        b = (pd.Timestamp(a) + pd.DateOffset(months=1) - pd.Timedelta(days=1)).date()
        months.append((a, min(b, end)))
        a = b + dt.timedelta(days=1)
    rows = []
    # ESPN sometimes refuses date ranges (HTTP 400); try ranges first, then fall back to day-by-day.
    for use_limit in (True, False):
        try:
            rows = [r for a, b in months for r in _fetch_range(a, b, use_limit)]
            if rows:
                break
        except Exception:
            rows = []
    if not rows:
        days = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
        rows = _fetch_days(days)
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("ESPN returned no games")
    df = df.drop_duplicates("event_id").sort_values("start").reset_index(drop=True)
    return df[df.season_type.isin([2, 3, 5])].reset_index(drop=True)


@st.cache_data(ttl=600, show_spinner=False)
def fetch_day(d):
    """Fresh scoreboard for one day (live scores + latest lines)."""
    return pd.DataFrame(parse_events(http_json(f"{ESPN}/scoreboard", {"dates": f"{d:%Y%m%d}"})))


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_team_ids():
    out = {}
    js = http_json(f"{ESPN}/teams")
    for sp in js.get("sports", []):
        for lg in sp.get("leagues", []):
            for t in lg.get("teams", []):
                t = t.get("team", t)
                ab = team_abbr(t.get("abbreviation"), t.get("displayName"))
                if ab:
                    out[ab] = str(t.get("id"))
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_roster(abbr):
    ids = fetch_team_ids()
    js = http_json(f"{ESPN}/teams/{ids[abbr]}/roster")
    out = []
    aths = js.get("athletes", [])
    if aths and isinstance(aths[0], dict) and "items" in aths[0]:
        aths = [x for grp in aths for x in grp.get("items", [])]
    for p in aths:
        out.append(dict(player_id=str(p.get("id")), name=p.get("displayName"),
                        jersey=str(p.get("jersey") or ""),
                        pos=(p.get("position") or {}).get("abbreviation", ""),
                        exp=_int0((p.get("experience") or {}).get("years")) if isinstance(p.get("experience"), dict) else -1))
    return pd.DataFrame(out, columns=["player_id", "name", "jersey", "pos", "exp"])


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_injuries():
    js = http_json(f"{ESPN}/injuries")
    rows = []
    for t in js.get("injuries", []):
        ab = team_abbr(t.get("abbreviation"), t.get("displayName"))
        for inj in t.get("injuries", []):
            ath = inj.get("athlete") or {}
            rows.append(dict(team=ab, player_id=str(ath.get("id", "")), name=ath.get("displayName"),
                             status=inj.get("status") or (inj.get("type") or {}).get("description", ""),
                             note=inj.get("shortComment") or inj.get("longComment") or ""))
    return pd.DataFrame(rows, columns=["team", "player_id", "name", "status", "note"])


def _split_made(s):
    try:
        m, a = str(s).split("-")
        return float(m), float(a)
    except Exception:
        return np.nan, np.nan


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_summary(event_id):
    """ESPN's full game page data: box score, play-by-play, win probability."""
    return http_json(f"{ESPN}/summary", {"event": event_id})


@st.cache_data(ttl=86400 * 3, show_spinner=False)
def fetch_box(event_id):
    """Player box score for one finished game."""
    return parse_box(fetch_summary(event_id), event_id)


def parse_box(js, event_id):
    rows = []
    for tb in (js.get("boxscore") or {}).get("players", []):
        ab = team_abbr((tb.get("team") or {}).get("abbreviation"), (tb.get("team") or {}).get("displayName"))
        for grp in tb.get("statistics", []):
            labels = [l.upper() for l in grp.get("labels", [])]
            for ath in grp.get("athletes", []):
                st_ = ath.get("stats") or []
                if not st_ or ath.get("didNotPlay"):
                    continue
                d = dict(zip(labels, st_))
                info = ath.get("athlete") or {}
                fg3m, fg3a = _split_made(d.get("3PT"))
                fgm, fga = _split_made(d.get("FG"))
                ftm, fta = _split_made(d.get("FT"))
                rows.append(dict(event_id=str(event_id), team=ab, player_id=str(info.get("id")),
                                 name=info.get("displayName"), jersey=str(info.get("jersey") or ""),
                                 starter=bool(ath.get("starter")), min=_num(d.get("MIN")),
                                 pts=_num(d.get("PTS")), reb=_num(d.get("REB")), ast=_num(d.get("AST")),
                                 stl=_num(d.get("STL")), blk=_num(d.get("BLK")), tov=_num(d.get("TO")),
                                 fg3m=fg3m, fg3a=fg3a, fgm=fgm, fga=fga, ftm=ftm, fta=fta))
    return pd.DataFrame(rows)


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_team_schedule(abbr, season, stype):
    ids = fetch_team_ids()
    js = http_json(f"{ESPN}/teams/{ids[abbr]}/schedule", {"season": season, "seasontype": stype})
    return parse_events(js)


# ---------- demo league (used only when ESPN can't be reached) --------------
FIRST = ["Jalen", "Marcus", "Tyrese", "Darius", "Jaylen", "Devin", "Anthony", "Cade", "Evan", "Scottie",
         "Paolo", "Franz", "Amen", "Keegan", "Josh", "Desmond", "Mikal", "Derrick", "Coby", "Brandon"]
LAST = ["Walker", "Brooks", "Hayes", "Morris", "Carter", "Bridges", "Mitchell", "Grant", "Freeman", "Bell",
        "Ward", "Owens", "Reed", "Price", "Foster", "Murray", "Banks", "Holmes", "Sutton", "Wells"]


def demo_events(season):
    rng = np.random.default_rng(season)
    start, end = dt.date(season - 1, 10, 21), dt.date(season, 4, 12)
    today = today_et()
    rows, eid = [], 900000
    d = start
    while d <= end:
        teams = list(rng.permutation(ABBRS))
        for k in range(int(rng.integers(4, 9))):
            h, a = teams[2 * k], teams[2 * k + 1]
            eid += 1
            when = pd.Timestamp(dt.datetime(d.year, d.month, d.day, 19, 30), tz=ET)
            mu = (TEAMS[h]["prior"] - TEAMS[a]["prior"]) + HCA_PTS
            row = dict(event_id=str(eid), start=when, date=d, season_type=2, home=h, away=a, neutral=False,
                       mkt_spread=-round(mu * 2) / 2, mkt_total=round(rng.normal(228, 6) * 2) / 2,
                       ml_home=prob_to_american(phi(mu / MARGIN_SD)), ml_away=prob_to_american(1 - phi(mu / MARGIN_SD)))
            if d < today:
                tot = rng.normal(228, 15)
                mg = rng.normal(mu, 12.5)
                hp, ap = int(round((tot + mg) / 2)), int(round((tot - mg) / 2))
                if hp == ap:
                    hp += 1
                row.update(state="post", home_pts=hp, away_pts=ap, status_text="Final")
                for side, p in (("h", hp), ("a", ap)):
                    fga = rng.normal(88, 4); f3a = fga * rng.normal(0.42, 0.04); fta = rng.normal(22, 4)
                    row.update({f"{side}_fga": fga, f"{side}_fg3a": f3a, f"{side}_fta": fta,
                                f"{side}_fg3m": f3a * 0.36, f"{side}_ftm": fta * 0.78,
                                f"{side}_fgm": (p - fta * 0.78 - f3a * 0.36) / 2 + f3a * 0.36,
                                f"{side}_reb": rng.normal(44, 4), f"{side}_ast": rng.normal(26, 3)})
            else:
                row.update(state="pre", home_pts=np.nan, away_pts=np.nan, status_text="7:30 PM ET")
            rows.append(row)
        d += dt.timedelta(days=1)
    return pd.DataFrame(rows)


def demo_players(abbr):
    rng = np.random.default_rng(int.from_bytes(abbr.encode(), "little"))
    mins = np.array([35, 33, 32, 30, 28, 24, 20, 18, 12, 8], float)
    ppm = np.array([0.80, 0.62, 0.55, 0.45, 0.40, 0.42, 0.38, 0.35, 0.35, 0.33])
    rows = []
    used = set()
    for i in range(10):
        while True:
            nm = f"{FIRST[rng.integers(20)]} {LAST[rng.integers(20)]}"
            if nm not in used:
                used.add(nm); break
        rows.append(dict(player_id=f"{abbr}{i}", name=nm, jersey=str(int(rng.integers(0, 55))), team=abbr,
                         gp=12, min=mins[i], pts=mins[i] * ppm[i], reb=mins[i] * rng.uniform(0.12, 0.3),
                         ast=mins[i] * rng.uniform(0.05, 0.25), fg3m=mins[i] * rng.uniform(0.02, 0.09),
                         stl=mins[i] * 0.03, blk=mins[i] * rng.uniform(0.01, 0.05), tov=mins[i] * 0.05,
                         starter=i < 5, avail=1.0))
    return pd.DataFrame(rows)


def load_events(season, allow_demo=True):
    """Returns (events, is_demo)."""
    try:
        return fetch_season_events(season), False
    except Exception as e:
        if not allow_demo:
            raise
        st.session_state["espn_error"] = f"{e.__class__.__name__}: {e}"[:300]
        return demo_events(season), True


# ---------------------------------------------------------------------------
# Team ratings (opponent-adjusted offense/defense per 100 possessions + pace)
# ---------------------------------------------------------------------------
def _possessions(g):
    est = []
    for s in ("h", "a"):
        fga, fta = g.get(f"{s}_fga"), g.get(f"{s}_fta")
        if fga is None or fta is None:
            est.append(pd.Series(np.nan, index=g.index))
        else:
            est.append(fga + 0.44 * fta + 3.0)
    p = pd.concat(est, axis=1).mean(axis=1)
    fallback = (g.home_pts + g.away_pts) / 2 / 1.145
    p = p.where(p.between(80, 125), fallback)
    return p.fillna(fallback)


def compute_ratings(ev, prior_net, asof=None, half_life=45.0, K=8.0):
    """Opponent-adjusted ratings from games played before `asof` (blended with a prior early in the season)."""
    # only real, finished games (skips postponed/cancelled games that ESPN lists as "final" 0-0)
    g = ev[(ev.state == "post") & ev.home_pts.notna() & ev.away_pts.notna()
           & (ev.home_pts + ev.away_pts > 100)].copy()
    if asof is not None:
        g = g[g.date < asof]
    asof = asof or (g.date.max() + dt.timedelta(days=1) if len(g) else today_et())
    idx = {t: i for i, t in enumerate(ABBRS)}
    prior = np.array([prior_net.get(t, 0.0) for t in ABBRS], float)
    p_off, p_def = prior / 2, -prior / 2
    if len(g) == 0:
        r = pd.DataFrame(dict(off=p_off, de=p_def, net=prior, pace=LEAGUE_PACE, gp=0, w=0, l=0), index=ABBRS)
        return r, LEAGUE_ORTG, LEAGUE_PACE
    g["poss"] = _possessions(g)
    hi = g.home.map(idx).to_numpy(); ai = g.away.map(idx).to_numpy()
    poss = g.poss.to_numpy()
    oh = 100 * g.home_pts.to_numpy() / poss
    oa = 100 * g.away_pts.to_numpy() / poss
    L = float(np.average(np.r_[oh, oa]))
    P = float(poss.mean())
    days = np.array([(asof - d).days for d in g.date])
    w = 0.5 ** (days / half_life)
    hca = (HCA_PTS / 2) * 100 / P * (1.0 - g.neutral.fillna(False).astype(bool).to_numpy().astype(float))
    off, de = p_off.copy(), p_def.copy()
    den = np.bincount(hi, w, 30) + np.bincount(ai, w, 30) + K
    for _ in range(40):
        r_oh = oh - L - de[ai] - hca
        r_oa = oa - L - de[hi] + hca
        off = (np.bincount(hi, w * r_oh, 30) + np.bincount(ai, w * r_oa, 30) + K * p_off) / den
        r_dh = oa - L - off[ai] + hca
        r_da = oh - L - off[hi] - hca
        de = (np.bincount(hi, w * r_dh, 30) + np.bincount(ai, w * r_da, 30) + K * p_def) / den
        off -= off.mean(); de -= de.mean()
    pace = (np.bincount(hi, w * poss, 30) + np.bincount(ai, w * poss, 30) + K * P) / den
    reg = g[g.season_type == 2]
    hw = (reg.home_pts > reg.away_pts)
    wins = reg[hw].home.value_counts().add(reg[~hw].away.value_counts(), fill_value=0)
    losses = reg[~hw].home.value_counts().add(reg[hw].away.value_counts(), fill_value=0)
    r = pd.DataFrame(dict(off=off, de=de, net=off - de, pace=pace), index=ABBRS)
    r["w"] = wins.reindex(ABBRS).fillna(0).astype(int)
    r["l"] = losses.reindex(ABBRS).fillna(0).astype(int)
    r["gp"] = r.w + r.l
    return r, L, P


def team_styles(ev):
    g = ev[(ev.state == "post")]
    rows = []
    for t in ABBRS:
        parts = []
        for s, col in (("h", "home"), ("a", "away")):
            sub = g[g[col] == t]
            if f"{s}_fga" in sub:
                parts.append(pd.DataFrame({k: sub.get(f"{s}_{k}") for k in ("fga", "fg3a", "fg3m", "fta", "ftm", "reb", "ast")}))
        df = pd.concat(parts) if parts else pd.DataFrame()
        df = df.dropna() if len(df) else df
        if len(df) >= 3:
            rows.append(dict(team=t, three_rate=df.fg3a.sum() / df.fga.sum(), ft_rate=df.fta.sum() / df.fga.sum(),
                             fg3_pct=df.fg3m.sum() / max(df.fg3a.sum(), 1), ft_pct=df.ftm.sum() / max(df.fta.sum(), 1),
                             reb=df.reb.mean(), ast=df.ast.mean()))
        else:
            rows.append(dict(team=t, three_rate=0.42, ft_rate=0.25, fg3_pct=0.36, ft_pct=0.78, reb=44.0, ast=26.5))
    return pd.DataFrame(rows).set_index("team")


@st.cache_data(ttl=86400, show_spinner=False)
def last_season_prior(season):
    """Last season's ratings, pulled 1/3 back toward average, used as this season's starting point."""
    try:
        ev = fetch_season_events(season - 1)
        r, _, _ = compute_ratings(ev, {t: 0.0 for t in ABBRS}, asof=dt.date(season - 1, 7, 1), half_life=9999, K=2)
        return {t: float(0.67 * r.loc[t, "net"]) for t in ABBRS}, True
    except Exception:
        return {t: float(TEAMS[t]["prior"]) for t in ABBRS}, False


@st.cache_data(ttl=1800, show_spinner="Loading the NBA season…")
def build_model(season):
    ev, demo = load_events(season)
    prior, _ = (last_season_prior(season) if not demo else ({t: float(TEAMS[t]["prior"]) for t in ABBRS}, False))
    prior = {t: (float(v) if np.isfinite(v) else float(TEAMS[t]["prior"])) for t, v in prior.items()}
    ratings, L, P = compute_ratings(ev, prior)
    if not (np.isfinite(L) and np.isfinite(P) and np.isfinite(ratings[["off", "de", "pace"]].to_numpy()).all()):
        ratings, L, P = compute_ratings(ev.iloc[0:0], prior)      # safety net: start-of-season ratings
    return dict(ev=ev, demo=demo, ratings=ratings, L=L, P=P, styles=team_styles(ev), prior=prior, season=season)


# ---------------------------------------------------------------------------
# Rest, travel & fatigue
# ---------------------------------------------------------------------------
def fatigue(ev, team, event_id):
    g = ev[(ev.home == team) | (ev.away == team)].sort_values("start").reset_index(drop=True)
    hit = g.index[g.event_id == str(event_id)]
    out = dict(rest_days=3, b2b=False, three_in_four=False, travel_km=0.0, road_trip=0, pts=0.0, notes=[])
    if len(hit) == 0:
        return out
    i = int(hit[0]); cur = g.loc[i]
    if i > 0:
        prev = g.loc[i - 1]
        out["rest_days"] = max((cur.date - prev.date).days - 1, 0)
        out["b2b"] = out["rest_days"] == 0
        loc_prev, loc_cur = TEAMS[prev.home], TEAMS[cur.home]
        out["travel_km"] = haversine_km(loc_prev["lat"], loc_prev["lon"], loc_cur["lat"], loc_cur["lon"])
        recent = g[(g.date > cur.date - dt.timedelta(days=4)) & (g.date <= cur.date)]
        out["three_in_four"] = len(recent) >= 3
    k = i
    while k >= 0 and g.loc[k, "away"] == team:
        out["road_trip"] += 1; k -= 1
    p = 0.0
    if out["b2b"]:
        p -= 1.8; out["notes"].append("back-to-back")
    if out["three_in_four"]:
        p -= 0.8; out["notes"].append("3 games in 4 nights")
    if out["rest_days"] >= 2:
        p += 0.4; out["notes"].append(f"{out['rest_days']} days rest")
    if out["travel_km"] > 400:
        p -= min(out["travel_km"] / 1000 * 0.35, 1.2); out["notes"].append(f"{out['travel_km']:,.0f} km travel")
    if out["road_trip"] >= 4:
        p -= 0.5; out["notes"].append(f"game {out['road_trip']} of road trip")
    out["pts"] = round(p, 2)
    return out


# ---------------------------------------------------------------------------
# Injuries -> rating hit (uses season player stats when we have them)
# ---------------------------------------------------------------------------
def player_value_per_game(row):
    return row.pts + 0.5 * row.reb + 0.8 * row.ast + row.stl + row.blk - row.tov


def injury_penalty(pool, out_ids):
    """Points of margin a team loses when these players sit (beyond what the ratings already know)."""
    if pool is None or len(pool) == 0 or not out_ids:
        return 0.0
    pen = 0.0
    for _, r in pool[pool.player_id.isin(out_ids)].iterrows():
        if r["min"] <= 0:
            continue
        per_min = player_value_per_game(r) / r["min"]
        pen += max(per_min - 0.45, 0) * r["min"] * 0.28 * min(r.get("avail", 1.0), 1.0)
    return round(pen, 2)


# ---------------------------------------------------------------------------
# Game projection + fast Monte Carlo sim
# ---------------------------------------------------------------------------
def project(model, h, a, fat_h=0.0, fat_a=0.0, neutral=False, inj_h=0.0, inj_a=0.0, boost_h=0.0, boost_a=0.0,
            pace_adj=0.0):
    r, L, P = model["ratings"], model["L"], model["P"]
    pace = r.loc[h, "pace"] + r.loc[a, "pace"] - P + pace_adj
    hca = 0.0 if neutral else HCA_PTS + ALTITUDE.get(h, 0.0)
    edge_h = hca + (fat_h - inj_h) - (fat_a - inj_a)       # points to home team
    h_ortg = L + r.loc[h, "off"] + r.loc[a, "de"] + (edge_h / 2) * 100 / pace + boost_h
    a_ortg = L + r.loc[a, "off"] + r.loc[h, "de"] - (edge_h / 2) * 100 / pace + boost_a
    mu = (h_ortg - a_ortg) * pace / 100
    tot = (h_ortg + a_ortg) * pace / 100
    return dict(h_ortg=h_ortg, a_ortg=a_ortg, pace=pace, margin=mu, total=tot,
                win=phi(mu / MARGIN_SD), h_pts=(tot + mu) / 2, a_pts=(tot - mu) / 2)


VAR_PP = 1.05     # scoring variance per possession (tuned so margins/totals spread like real NBA games)
CATCH_UP = 0.16   # trailing teams play harder / leaders ease off (per 100 poss, per point of lead)
PACE_SD = 3.5


def sim_game(h_ortg, a_ortg, pace, n=10000, seed=None):
    rng = np.random.default_rng(seed)
    gp = np.clip(pace + rng.normal(0, PACE_SD, n), 80, 125)
    hq, aq = np.zeros((n, 4), int), np.zeros((n, 4), int)
    lead = np.zeros(n)
    for q in range(4):
        poss = gp / 4
        k = CATCH_UP * (1.6 if q == 3 else 1.0)
        exp_lead = (h_ortg - a_ortg) * gp / 100 * q / 4
        adj = -k * np.clip(lead - exp_lead, -30, 30) if q > 0 else 0.0
        mh = poss * (h_ortg + adj) / 100
        ma = poss * (a_ortg - adj) / 100
        sd = np.sqrt(poss * VAR_PP)
        hq[:, q] = np.clip(np.rint(rng.normal(mh, sd)), 4, None)
        aq[:, q] = np.clip(np.rint(rng.normal(ma, sd)), 4, None)
        lead = hq[:, :q + 1].sum(1) - aq[:, :q + 1].sum(1)
    hs, as_ = hq.sum(1), aq.sum(1)
    ot_h, ot_a, n_ot = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
    tied = hs + ot_h == as_ + ot_a
    while tied.any():
        m = tied.sum()
        poss = gp[tied] / 9.6
        ot_h[tied] += np.clip(np.rint(rng.normal(poss * h_ortg / 100, np.sqrt(poss * VAR_PP))), 0, None).astype(int)
        ot_a[tied] += np.clip(np.rint(rng.normal(poss * a_ortg / 100, np.sqrt(poss * VAR_PP))), 0, None).astype(int)
        n_ot[tied] += 1
        tied = hs + ot_h == as_ + ot_a
    return dict(hq=hq, aq=aq, ot_h=ot_h, ot_a=ot_a, n_ot=n_ot, h=hs + ot_h, a=as_ + ot_a, pace=gp)


def most_common_score(sim):
    """Most frequent exact final score; ties go to the one nearest the average margin."""
    pairs = pd.DataFrame(dict(h=sim["h"], a=sim["a"]))
    counts = pairs.value_counts()
    top = counts[counts == counts.iloc[0]].index
    mean_m = (sim["h"] - sim["a"]).mean(); mean_t = (sim["h"] + sim["a"]).mean()
    best = min(top, key=lambda p: abs((p[0] - p[1]) - mean_m) + 0.3 * abs((p[0] + p[1]) - mean_t))
    idx = int(np.flatnonzero((sim["h"] == best[0]) & (sim["a"] == best[1]))[0])
    return best, idx, int(counts.iloc[0])


# ---------------------------------------------------------------------------
# Players: recent box scores -> minutes & per-minute rates -> simulated stats
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def player_pool(season, team, ev_ids):
    """Recency-weighted player rates from the team's last 10 finished games, limited to today's roster."""
    frames = []
    for k, eid in enumerate(ev_ids):
        try:
            b = fetch_box(eid)
        except Exception:
            continue
        b = b[b.team == team].copy()
        b["wt"] = 0.9 ** k
        frames.append(b)
    if not frames:
        return pd.DataFrame()
    box = pd.concat(frames)
    box = box[box["min"].fillna(0) > 0]
    n_games = len(frames)
    stats = ["pts", "reb", "ast", "fg3m", "stl", "blk", "tov"]
    rows = []
    for pid, g in box.groupby("player_id"):
        w = g.wt.to_numpy(); mins = g["min"].fillna(0).to_numpy()
        row = dict(player_id=pid, name=g.name.iloc[0], jersey=g.jersey.iloc[0], team=team,
                   gp=len(g), min=float(np.average(mins, weights=w)), avail=len(g) / n_games,
                   starter=g.starter.mean() >= 0.5)
        for s in stats:
            row[s] = float(np.average(g[s].fillna(0), weights=w))
        rows.append(row)
    pool = pd.DataFrame(rows)
    try:
        roster = fetch_roster(team)
        if len(roster):
            pool = pool[pool.player_id.isin(roster.player_id)]
            jer = roster.set_index("player_id").jersey
            pool["jersey"] = pool.player_id.map(jer).fillna(pool.jersey)
    except Exception:
        pass
    return pool.sort_values("min", ascending=False).reset_index(drop=True)


def get_pool(model, team):
    if model["demo"]:
        return demo_players(team)
    ev = model["ev"]
    done = ev[((ev.home == team) | (ev.away == team)) & (ev.state == "post")].sort_values("start", ascending=False)
    ids = tuple(done.event_id.head(10))
    return player_pool(model["season"], team, ids)


def allot_minutes(pool, out_ids):
    p = pool.copy()
    base = p["min"] * np.where(p.avail < 0.35, p.avail, 1.0)
    base[p.player_id.isin(out_ids)] = 0.0
    m = base.to_numpy(float)
    if m.sum() <= 0:
        p["exp_min"] = 0.0
        return p
    for _ in range(12):
        m = m * 240 / m.sum()
        m = np.minimum(m, np.maximum(base.to_numpy() * 1.25 + 4, 0) * (base.to_numpy() > 0))
        m = np.minimum(m, 40)
    m = m * 240 / m.sum()
    p["exp_min"] = m
    return p.sort_values("exp_min", ascending=False).reset_index(drop=True)


def _dirichlet(rng, alpha, n, conc):
    a = np.maximum(alpha * conc, 1e-3)
    g = rng.gamma(a, size=(n, len(alpha)))
    return g / g.sum(1, keepdims=True)


def sim_players(p, team_pts, seed=None):
    """Split each simulated team score into player stat lines."""
    rng = np.random.default_rng(seed)
    p = p[p.exp_min > 0.5].reset_index(drop=True)
    n = len(team_pts)
    m = p.exp_min.to_numpy()
    rate = {s: (p[s] / p["min"].clip(lower=1)).to_numpy() for s in ["pts", "reb", "ast", "fg3m", "stl", "blk"]}
    exp = {s: m * rate[s] for s in rate}
    out = {}
    tp = np.asarray(team_pts, float)
    scale = tp / max(tp.mean(), 1)
    sh = exp["pts"] / max(exp["pts"].sum(), 1e-6)
    out["pts"] = np.rint(tp[:, None] * _dirichlet(rng, sh, n, 45))
    treb = exp["reb"].sum() * rng.normal(1, 0.09, n)
    out["reb"] = np.rint(treb[:, None] * _dirichlet(rng, exp["reb"] / max(exp["reb"].sum(), 1e-6), n, 35))
    tast = exp["ast"].sum() * scale ** 0.9 * rng.normal(1, 0.08, n)
    out["ast"] = np.rint(tast[:, None] * _dirichlet(rng, exp["ast"] / max(exp["ast"].sum(), 1e-6), n, 30))
    t3 = exp["fg3m"].sum() * scale ** 0.8 * rng.normal(1, 0.15, n)
    out["fg3m"] = np.rint(np.clip(t3, 0, None)[:, None] * _dirichlet(rng, exp["fg3m"] / max(exp["fg3m"].sum(), 1e-6), n, 20))
    out["stl"] = rng.poisson(np.tile(exp["stl"], (n, 1)))
    out["blk"] = rng.poisson(np.tile(exp["blk"], (n, 1)))
    out["pra"] = out["pts"] + out["reb"] + out["ast"]
    return p, out


def projected_box(p, stats):
    df = p[["name", "jersey", "exp_min"]].copy()
    for s in ["pts", "reb", "ast", "fg3m", "stl", "blk"]:
        df[s] = stats[s].mean(0)
    return df.rename(columns=dict(exp_min="MIN", pts="PTS", reb="REB", ast="AST", fg3m="3PM", stl="STL", blk="BLK",
                                  name="Player", jersey="#"))


# ---------------------------------------------------------------------------
# Play-by-play for the animation (built to land exactly on the chosen score)
# ---------------------------------------------------------------------------
OUTCOMES = {"tov": 0, "miss2": 0, "miss3": 0, "ft1": 1, "ft2": 2, "make2": 2, "make3": 3, "and1": 3}
UP = [("miss2", "make2"), ("miss3", "make3"), ("miss2", "ft2"), ("miss2", "ft1"), ("ft1", "ft2"),
      ("make2", "and1"), ("make2", "make3"), ("tov", "make2"), ("tov", "ft1")]
DOWN = [(b, a) for a, b in UP]


def _outcome_probs(three_rate):
    s = three_rate / 0.42
    base = dict(tov=0.13, miss2=0.26 * (2 - s) / 1, miss3=0.19 * s, ft1=0.03, ft2=0.07,
                make2=0.20 * (2 - s) / 1, make3=0.12 * s, and1=0.015)
    tot = sum(base.values())
    return {k: v / tot for k, v in base.items()}


def _quarter_outcomes(rng, n, target, probs):
    keys = list(probs)
    n = max(n, math.ceil(target / 3) + 1)
    res = list(rng.choice(keys, size=n, p=[probs[k] for k in keys]))
    for _ in range(500):
        diff = target - sum(OUTCOMES[x] for x in res)
        if diff == 0:
            break
        moves = UP if diff > 0 else DOWN
        ok = [(i, b) for i, x in enumerate(res) for a, b in moves
              if x == a and 0 < abs(OUTCOMES[b] - OUTCOMES[a]) <= abs(diff)]
        if not ok:
            if diff > 0:
                res.append("make2" if diff >= 2 else "ft1")
            else:
                i = next((i for i, x in enumerate(res) if OUTCOMES[x] > 0), None)
                if i is None:
                    break
                res[i] = "miss2"
            continue
        big = max(abs(OUTCOMES[b] - OUTCOMES[res[i]]) for i, b in ok)
        pick = [(i, b) for i, b in ok if abs(OUTCOMES[b] - OUTCOMES[res[i]]) == big] if abs(diff) >= 2 else ok
        i, b = pick[rng.integers(len(pick))]
        res[i] = b
    return res


SHOT_TEXT = {
    "make3": ["{s} drills a three from the wing!", "{s} pulls up from deep… SPLASH!", "Corner three by {s} — good!",
              "{s} with the step-back three!"],
    "make2": ["{s} drives and lays it in.", "{s} THROWS IT DOWN!", "Pull-up jumper by {s}, good.",
              "{s} spins in the paint and scores.", "{s} with the floater — good!"],
    "and1": ["{s} scores through the contact — AND ONE!"],
    "miss3": ["{s} fires from three… off the rim.", "{s} misses the long three."],
    "miss2": ["{s} misses in the lane.", "{s}'s jumper rims out.", "{s} can't finish at the rim."],
    "ft2": ["{s} gets fouled and hits both free throws."], "ft1": ["{s} splits a pair at the line."],
    "tov": ["Turnover by {s}!", "{s} throws it away.", "Stolen from {s}!"],
}


def build_pbp(sim, idx, pool_h, pool_a, style_h, style_a, mu_margin, seed=7):
    """A full possession-by-possession game whose quarter scores match simulation #idx."""
    rng = np.random.default_rng(seed)
    q_h = list(sim["hq"][idx]); q_a = list(sim["aq"][idx])
    n_ot = int(sim["n_ot"][idx])
    if n_ot:
        # spread OT points across OT periods
        oh, oa = int(sim["ot_h"][idx]), int(sim["ot_a"][idx])
        for k in range(n_ot):
            last = k == n_ot - 1
            if last:
                q_h.append(oh); q_a.append(oa)
            else:
                v = int(rng.integers(8, 14)); q_h.append(v); q_a.append(v); oh -= v; oa -= v
    pace = float(sim["pace"][idx])
    teams = {"H": pool_h[pool_h.exp_min > 0].reset_index(drop=True),
             "A": pool_a[pool_a.exp_min > 0].reset_index(drop=True)}
    probs = {"H": _outcome_probs(style_h["three_rate"]), "A": _outcome_probs(style_a["three_rate"])}

    def five(side, q, frac, margin):
        t = teams[side]; ids = list(range(min(len(t), 10)))
        st5, bench = ids[:5], ids[5:]
        if q == 3 and frac > 0.55 and abs(margin) >= 22 and len(bench) >= 5:
            return bench[:5]
        if len(bench) >= 3 and (0.5 < frac < 0.85 and q in (0, 2) or q == 1 and frac < 0.5):
            return st5[:3] + bench[:2] if q != 1 else st5[:2] + bench[:3]
        return st5

    def pick(side, on, col, excl=None):
        t = teams[side]
        w = np.array([max(t.loc[i, col] / max(t.loc[i, "min"], 1), 1e-3) for i in on])
        if excl is not None and excl in on:
            w[on.index(excl)] = 0
        w = w / w.sum()
        return on[int(rng.choice(len(on), p=w))]

    events = []
    sh = sa = 0
    tip_winner = "H" if rng.random() < 0.5 else "A"
    other = {"H": "A", "A": "H"}
    total_q = len(q_h)
    for q in range(total_q):
        qlen = 720 if q < 4 else 300
        n_base = max(int(round(pace / (4 if q < 4 else 9.6))), 6)
        first = tip_winner if q in (0, 3) else other[tip_winner]
        if q >= 4:
            first = "H" if rng.random() < 0.5 else "A"
        n_first = n_base; n_second = n_base - int(rng.random() < 0.5)
        outs = {first: _quarter_outcomes(rng, n_first, int((q_h if first == "H" else q_a)[q]), probs[first])}
        sec = other[first]
        outs[sec] = _quarter_outcomes(rng, n_second, int((q_h if sec == "H" else q_a)[q]), probs[sec])
        order = []
        a_, b_ = list(outs[first]), list(outs[sec])
        while a_ or b_:
            if a_:
                order.append((first, a_.pop(0)))
            if b_:
                order.append((sec, b_.pop(0)))
        dur = rng.dirichlet(np.full(len(order), 6.0)) * qlen
        clock = float(qlen)
        for k, (side, oc) in enumerate(order):
            clock = max(clock - dur[k], 0.0)
            frac = 1 - clock / qlen
            on_h, on_a = five("H", q, frac, sh - sa), five("A", q, frac, sh - sa)
            on = on_h if side == "H" else on_a
            don = on_a if side == "H" else on_h
            dside = other[side]
            shooter = pick(side, on, "pts" if oc != "tov" else "tov")
            ast = pick(side, on, "ast", excl=shooter) if oc in ("make2", "make3", "and1") and rng.random() < 0.62 and len(on) > 1 else None
            reb = None; reb_side = None; stl = None; blk = None
            if oc in ("miss2", "miss3"):
                if rng.random() < 0.24:
                    reb_side = side; reb = pick(side, on, "reb")
                else:
                    reb_side = dside; reb = pick(dside, don, "reb")
                if oc == "miss2" and rng.random() < 0.12:
                    blk = pick(dside, don, "blk")
            if oc == "tov" and rng.random() < 0.55:
                stl = pick(dside, don, "stl")
            pts = OUTCOMES[oc]
            lead_before = sh - sa
            if side == "H":
                sh += pts
            else:
                sa += pts
            t = teams[side]; s_name = t.loc[shooter, "name"]
            text = random.Random(int(rng.integers(1e9))).choice(SHOT_TEXT[oc]).format(s=s_name)
            if ast is not None:
                text += f" (assist {t.loc[ast, 'name'].split()[-1]})"
            if blk is not None:
                text = f"{s_name} gets STUFFED by {teams[dside].loc[blk, 'name']}!"
            if stl is not None:
                text = f"{s_name} loses it — {teams[dside].loc[stl, 'name']} with the steal!"
            dunk = oc in ("make2", "and1") and "DOWN" in text or "AND ONE" in text
            remaining = sum(720 if j < 4 else 300 for j in range(q + 1, total_q)) + clock
            frac_left = remaining / 2880
            if q == total_q - 1 and k == len(order) - 1:
                wp = 1.0 if sh > sa else 0.0
            else:
                wp = phi(((sh - sa) + mu_margin * frac_left) / (MARGIN_SD * math.sqrt(max(frac_left, 1e-4)) + 0.5))
            lead_after = sh - sa
            big = (oc == "make3" and q >= 3 and np.sign(lead_after) != np.sign(lead_before) and lead_after != 0) or \
                  (q >= 3 and clock < 30 and pts > 0 and abs(lead_after) <= 3)
            events.append(dict(q=q + 1, clock=round(clock, 1), side=side, type=oc, pts=pts,
                               shooter=int(shooter), ast=None if ast is None else int(ast),
                               reb=None if reb is None else int(reb), reb_side=reb_side,
                               stl=None if stl is None else int(stl), blk=None if blk is None else int(blk),
                               sh=sh, sa=sa, wp=round(wp, 4), text=text,
                               on_h=[int(x) for x in on_h], on_a=[int(x) for x in on_a],
                               dunk=bool(dunk), big=bool(big)))
    return events, teams


def pbp_box(events, teams):
    rows = []
    for side in ("H", "A"):
        t = teams[side]
        for i in range(len(t)):
            rows.append(dict(side=side, idx=i, Player=t.loc[i, "name"], **{"#": t.loc[i, "jersey"]},
                             PTS=0, REB=0, AST=0, **{"3PM": 0}, STL=0, BLK=0))
    box = pd.DataFrame(rows).set_index(["side", "idx"])
    for e in events:
        box.loc[(e["side"], e["shooter"]), "PTS"] += e["pts"]
        if e["type"] == "make3":
            box.loc[(e["side"], e["shooter"]), "3PM"] += 1
        if e["ast"] is not None:
            box.loc[(e["side"], e["ast"]), "AST"] += 1
        if e["reb"] is not None:
            box.loc[(e["reb_side"], e["reb"]), "REB"] += 1
        d = "A" if e["side"] == "H" else "H"
        if e["stl"] is not None:
            box.loc[(d, e["stl"]), "STL"] += 1
        if e["blk"] is not None:
            box.loc[(d, e["blk"]), "BLK"] += 1
    box["GS"] = box.PTS + 0.7 * box.REB + 0.9 * box.AST + 1.2 * box.STL + 1.0 * box.BLK
    return box.reset_index()


# ---------------------------------------------------------------------------
# Season + playoff simulator (with the play-in)
# ---------------------------------------------------------------------------
def game_prob(model, h, a, neutral=False):
    r = model["ratings"]
    pace = r.loc[h, "pace"] + r.loc[a, "pace"] - model["P"]
    mu = (r.loc[h, "net"] - r.loc[a, "net"]) * pace / 100 + (0 if neutral else HCA_PTS + ALTITUDE.get(h, 0))
    return phi(mu / MARGIN_SD)


def series_prob(p_home, p_away, need=4):
    """Higher seed has home court in games 1,2,5,7 (2-2-1-1-1)."""
    home_games = [1, 1, 0, 0, 1, 0, 1]
    from functools import lru_cache

    @lru_cache(None)
    def f(w, l):
        if w == need:
            return 1.0
        if l == need:
            return 0.0
        g = w + l
        p = p_home if home_games[g] else p_away
        return p * f(w + 1, l) + (1 - p) * f(w, l + 1)
    return f(0, 0)


@st.cache_data(ttl=1800, show_spinner="Simulating the rest of the season…")
def season_sim(_model, n=2000, seed=11, key=None):
    model = _model
    ev = model["ev"]; r = model["ratings"]
    rng = np.random.default_rng(seed)
    idx = {t: i for i, t in enumerate(ABBRS)}
    rem = ev[(ev.season_type == 2) & (ev.state != "post")]
    wins0 = r.w.reindex(ABBRS).to_numpy(float)
    if len(rem):
        p = np.array([game_prob(model, h, a) for h, a in zip(rem.home, rem.away)])
        hw = rng.random((n, len(rem))) < p
        H = np.zeros((len(rem), 30)); A = np.zeros((len(rem), 30))
        H[np.arange(len(rem)), rem.home.map(idx)] = 1
        A[np.arange(len(rem)), rem.away.map(idx)] = 1
        wins = wins0 + hw @ H + (~hw) @ A
    else:
        wins = np.tile(wins0, (n, 1))
    wins = wins + rng.random(wins.shape) * 0.01
    confs = {c: [t for t in ABBRS if TEAMS[t]["conf"] == c] for c in ("E", "W")}
    cnt = {k: np.zeros(30) for k in ("playoffs", "playin", "top_seed", "r2", "cf", "finals", "title", "top6")}
    seed_sum = np.zeros(30)
    sp_cache = {}

    def sp(hi_t, lo_t):
        key_ = (hi_t, lo_t)
        if key_ not in sp_cache:
            sp_cache[key_] = series_prob(game_prob(model, hi_t, lo_t), 1 - game_prob(model, lo_t, hi_t))
        return sp_cache[key_]

    for s in range(n):
        finalists = []
        for c, teams in confs.items():
            ci = [idx[t] for t in teams]
            order = [teams[j] for j in np.argsort(-wins[s, ci])]
            for k, t in enumerate(order):
                seed_sum[idx[t]] += k + 1
            cnt["top_seed"][idx[order[0]]] += 1
            for t in order[:6]:
                cnt["top6"][idx[t]] += 1
            for t in order[6:10]:
                cnt["playin"][idx[t]] += 1
            s7, s8, s9, s10 = order[6:10]
            w78 = s7 if rng.random() < game_prob(model, s7, s8) else s8
            l78 = s8 if w78 == s7 else s7
            w910 = s9 if rng.random() < game_prob(model, s9, s10) else s10
            seed8 = l78 if rng.random() < game_prob(model, l78, w910) else w910
            seeds = order[:6] + [w78, seed8]
            for t in seeds:
                cnt["playoffs"][idx[t]] += 1
            rank = {t: k for k, t in enumerate(seeds)}

            def play(x, y):
                hi_t, lo_t = (x, y) if rank[x] < rank[y] else (y, x)
                return hi_t if rng.random() < sp(hi_t, lo_t) else lo_t
            r1 = [play(seeds[0], seeds[7]), play(seeds[3], seeds[4]), play(seeds[1], seeds[6]), play(seeds[2], seeds[5])]
            for t in r1:
                cnt["r2"][idx[t]] += 1
            r2 = [play(r1[0], r1[1]), play(r1[2], r1[3])]
            for t in r2:
                cnt["cf"][idx[t]] += 1
            champ = play(r2[0], r2[1])
            cnt["finals"][idx[champ]] += 1
            finalists.append(champ)
        a, b = finalists
        hi_t, lo_t = (a, b) if wins[s, idx[a]] >= wins[s, idx[b]] else (b, a)
        cnt["title"][idx[hi_t if rng.random() < sp(hi_t, lo_t) else lo_t]] += 1
    out = pd.DataFrame({k: v / n * 100 for k, v in cnt.items()}, index=ABBRS)
    out["proj_w"] = wins.mean(0).round(1)
    out["proj_l"] = (82 - wins.mean(0)).round(1)
    out["avg_seed"] = seed_sum / n
    out["w"] = r.w; out["l"] = r.l
    out["conf"] = [TEAMS[t]["conf"] for t in ABBRS]
    out["net"] = r.net.round(1)
    return out


# ---------------------------------------------------------------------------
# Saving data (predictions, bets, pick'em): GitHub repo if secrets set, else local files
# ---------------------------------------------------------------------------
TABLES = {
    "predictions.csv": ["date", "event_id", "home", "away", "home_win", "proj_home", "proj_away", "model_margin",
                        "model_total", "mkt_spread", "mkt_total", "pick", "saved_at"],
    "bets.csv": ["id", "placed", "date", "event_id", "game", "kind", "pick", "line", "odds", "stake", "model_prob", "detail",
                 "status", "profit"],
    "pickem.csv": ["date", "event_id", "name", "pick", "time"],
    "odds_history.csv": ["date", "team", "playoffs", "top_seed", "title"],
    "player_games.csv": ["event_id", "date", "team", "player_id", "name", "min", "pts", "reb", "ast", "fg3m", "stl",
                         "blk", "tov", "starter", "fgm", "fga", "fg3a", "ftm", "fta"],
    "shots.csv": ["event_id", "date", "team", "opp", "player_id", "x", "y", "made", "value", "per", "left", "clutch"],
    "lineups.csv": ["event_id", "date", "team", "lineup", "secs", "pf", "pa"],
    "player_preds.csv": ["date", "event_id", "player_id", "name", "team", "stat", "proj", "line", "p_over"],
    "parlays.csv": ["date", "legs", "prob", "dec_odds", "status", "profit"],
}
STR_COLS = {"event_id": str, "player_id": str, "id": str, "date": str, "detail": str}


def _gh():
    tok, repo = secret("GH_TOKEN"), secret("GH_REPO")
    return (tok, repo) if tok and repo and not ROBOT_MODE else None


def _gh_headers(tok):
    return {"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"}


def load_table(name):
    cfg = _gh()
    if cfg:
        try:
            tok, repo = cfg
            r = requests.get(f"https://api.github.com/repos/{repo}/contents/data/{name}",
                             headers={**_gh_headers(tok), "Accept": "application/vnd.github.raw"}, timeout=10)
            if r.status_code == 200:
                return pd.read_csv(io.StringIO(r.text), dtype=STR_COLS)
            if r.status_code == 404:
                return pd.DataFrame(columns=TABLES[name])
        except Exception:
            pass
    path = os.path.join(DATA_DIR, name)
    if os.path.exists(path):
        try:
            return pd.read_csv(path, dtype=STR_COLS)
        except Exception:
            pass
    return pd.DataFrame(columns=TABLES[name])


def save_table(name, df, msg="update data"):
    os.makedirs(DATA_DIR, exist_ok=True)
    text = df.to_csv(index=False)
    with open(os.path.join(DATA_DIR, name), "w", encoding="utf-8", newline="") as f:
        f.write(text)
    cfg = _gh()
    if not cfg:
        return "local"
    tok, repo = cfg
    url = f"https://api.github.com/repos/{repo}/contents/data/{name}"
    try:
        r = requests.get(url, headers=_gh_headers(tok), timeout=10)
        sha = r.json().get("sha") if r.status_code == 200 else None
        body = {"message": msg, "content": base64.b64encode(text.encode()).decode()}
        if sha:
            body["sha"] = sha
        r = requests.put(url, headers=_gh_headers(tok), json=body, timeout=15)
        return "github" if r.status_code in (200, 201) else f"local (GitHub said {r.status_code})"
    except Exception as e:
        return f"local ({e.__class__.__name__})"


# ---------------------------------------------------------------------------
# Season player stats (built by the robot from box scores; used for injuries + races)
# ---------------------------------------------------------------------------
def season_player_table(pg, team=None):
    if pg is None or len(pg) == 0:
        return pd.DataFrame()
    d = pg.copy()
    for c in ["min", "pts", "reb", "ast", "fg3m", "stl", "blk", "tov"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
    if team:
        d = d[d.team == team]
    g = d.groupby(["player_id", "name", "team"])
    out = g[["min", "pts", "reb", "ast", "fg3m", "stl", "blk", "tov"]].mean()
    out["gp"] = g.size()
    out = out.reset_index()
    tg = d.groupby("team").event_id.nunique()
    out["avail"] = out.gp / out.team.map(tg).clip(lower=1)
    return out


def slate_injury_penalties(model, inj, pg):
    """Margin hit per team from players listed OUT (needs season player stats)."""
    pen = {t: 0.0 for t in ABBRS}
    if inj is None or len(inj) == 0 or pg is None or len(pg) == 0:
        return pen
    table = season_player_table(pg)
    outs = inj[inj.status.str.lower().str.contains("out", na=False)]
    for t in ABBRS:
        ids = list(outs[outs.team == t].player_id)
        pen[t] = injury_penalty(table[table.team == t], ids)
    return pen


# ---------------------------------------------------------------------------
# Game predictions for a day's slate
# ---------------------------------------------------------------------------
def predict_slate(model, games, inj_pen=None):
    rows = []
    for _, g in games.iterrows():
        fh, fa = fatigue(model["ev"], g.home, g.event_id), fatigue(model["ev"], g.away, g.event_id)
        ih = (inj_pen or {}).get(g.home, 0.0); ia = (inj_pen or {}).get(g.away, 0.0)
        pr = project(model, g.home, g.away, fh["pts"], fa["pts"], bool(g.get("neutral", False)), ih, ia)
        row = dict(g)
        row.update(home_win=pr["win"], proj_home=pr["h_pts"], proj_away=pr["a_pts"], model_margin=pr["margin"],
                   model_total=pr["total"], fat_h=fh, fat_a=fa, inj_h=ih, inj_a=ia,
                   pick=g.home if pr["win"] >= 0.5 else g.away)
        rows.append(row)
    return pd.DataFrame(rows)


def picks_of_day(pred):
    """Lock, upset alert and coin flip."""
    if pred is None or len(pred) == 0:
        return {}
    p = pred[pred.home_win.notna()].copy()
    if len(p) == 0:
        return {}
    p["fav_prob"] = np.maximum(p.home_win, 1 - p.home_win)
    out = {"lock": p.loc[p.fav_prob.idxmax()]}
    p["mkt_home"] = p.apply(lambda r: american_to_prob(r.ml_home) / (american_to_prob(r.ml_home) + american_to_prob(r.ml_away))
                            if pd.notna(r.get("ml_home")) and pd.notna(r.get("ml_away"))
                            else (phi(-r.mkt_spread / MARGIN_SD) if pd.notna(r.get("mkt_spread")) else np.nan), axis=1)
    dog = []
    for i, r in p.iterrows():
        if pd.isna(r.mkt_home):
            continue
        if r.mkt_home < 0.5 and r.home_win > r.mkt_home:
            dog.append((r.home_win - r.mkt_home, i, r.home, r.home_win))
        if r.mkt_home > 0.5 and (1 - r.home_win) > (1 - r.mkt_home):
            dog.append(((1 - r.home_win) - (1 - r.mkt_home), i, r.away, 1 - r.home_win))
    if dog:
        d = max(dog)
        if d[3] >= 0.35:
            out["upset"] = (p.loc[d[1]], d[2], d[3])
    out["coin"] = p.loc[(p.home_win - 0.5).abs().idxmin()]
    return out


def grade_predictions(preds, ev):
    if len(preds) == 0:
        return preds
    res = ev[ev.state == "post"].set_index("event_id")[["home_pts", "away_pts"]]
    p = preds.copy()
    p["event_id"] = p.event_id.astype(str)
    p = p.join(res, on="event_id")
    for c in ["home_win", "model_margin", "model_total", "mkt_spread", "mkt_total"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p["final"] = p.home_pts.notna()
    p["winner"] = np.where(p.home_pts > p.away_pts, p.home, p.away)
    p["correct"] = np.where(p.final, p.pick == p.winner, np.nan)
    margin = p.home_pts - p.away_pts
    edge = p.model_margin + p.mkt_spread          # >0 -> model likes home vs the spread
    cover = margin + p.mkt_spread
    p["ats"] = np.where(~p.final | p.mkt_spread.isna(), None,
                        np.where(cover == 0, "push", np.where((edge > 0) == (cover > 0), "win", "loss")))
    p["brier"] = (p.home_win - (margin > 0).astype(float)) ** 2
    p.loc[~p.final, "brier"] = np.nan
    return p


# ---------------------------------------------------------------------------
# The Odds API (optional key) – best lines + player props
# ---------------------------------------------------------------------------
@st.cache_data(ttl=900, show_spinner=False)
def odds_api_games(key):
    js = http_json("https://api.the-odds-api.com/v4/sports/basketball_nba/odds",
                   {"apiKey": key, "regions": "us", "markets": "h2h,spreads,totals", "oddsFormat": "american"})
    rows = []
    for g in js:
        h, a = team_abbr(None, g["home_team"]), team_abbr(None, g["away_team"])
        for bk in g.get("bookmakers", []):
            row = dict(odds_id=g["id"], home=h, away=a, book=bk["title"],
                       date=pd.Timestamp(g["commence_time"]).tz_convert(ET).date())
            for m in bk.get("markets", []):
                for o in m.get("outcomes", []):
                    side = "h" if o["name"] == g["home_team"] else ("a" if o["name"] == g["away_team"] else o["name"].lower())
                    if m["key"] == "h2h":
                        row[f"ml_{side}"] = o["price"]
                    elif m["key"] == "spreads":
                        row[f"sp_{side}"] = o.get("point"); row[f"sp_{side}_price"] = o["price"]
                    elif m["key"] == "totals":
                        row["total"] = o.get("point"); row[f"{side}_price"] = o["price"]
            rows.append(row)
    return pd.DataFrame(rows)


@st.cache_data(ttl=900, show_spinner=False)
def odds_api_props(key, odds_id):
    js = http_json(f"https://api.the-odds-api.com/v4/sports/basketball_nba/events/{odds_id}/odds",
                   {"apiKey": key, "regions": "us", "oddsFormat": "american",
                    "markets": "player_points,player_rebounds,player_assists,player_threes"})
    rows = []
    for bk in js.get("bookmakers", []):
        for m in bk.get("markets", []):
            for o in m.get("outcomes", []):
                rows.append(dict(book=bk["title"], market=m["key"], player=o.get("description"), side=o["name"],
                                 line=o.get("point"), price=o["price"]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Game animation (HTML canvas)
# ---------------------------------------------------------------------------
ANIM_HTML = r"""
<div id="wrap" style="font-family:Inter,system-ui,sans-serif;color:#e8eaf0;background:#0b0f17;border-radius:14px;padding:8px;">
  <canvas id="cv" width="1000" height="600" style="width:100%;height:auto;border-radius:10px;display:block;"></canvas>
  <div style="display:flex;flex-wrap:wrap;gap:6px;margin:8px 0;align-items:center;">
    <button id="play" class="b">⏸ Pause</button><button id="restart" class="b">⟲ Restart</button>
    <span style="margin-left:4px">Speed</span>
    <select id="speed" class="b"><option>0.5</option><option selected>1</option><option>2</option><option>4</option><option>8</option></select>
    <span id="qbtns"></span><button id="next" class="b">⏩ Next highlight</button><button id="end" class="b">⏭ Final</button>
  </div>
  <div id="log" style="height:118px;overflow:auto;font-size:14px;line-height:1.5;background:#121826;border-radius:8px;padding:6px 10px;"></div>
</div>
<style>.b{background:#1b2333;color:#e8eaf0;border:1px solid #2c3850;border-radius:8px;padding:5px 10px;font-size:13px;cursor:pointer}
.b:hover{background:#26314a}</style>
<script>
const D = __DATA__;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const W = 1000, CT = 70, CB = 550, CL = 50, CR = 950, PPF = 900/94, MIDY = (CT+CB)/2;
const BASK = {L: CL + 5.25*PPF, R: CR - 5.25*PPF};
const imgs = {};
for (const s of ['H','A']) { const im = new Image(); im.src = D[s].logo; imgs[s] = im; }
let idx = 0, t = 0, playing = true, speed = 1, last = performance.now(), pause = 0, banner = '';
let score = {H:0, A:0}, conf = [], floaters = [], flash = 0;
const BASE = 2300;
function dirOf(side, q){ const home = (q<=2 || q>=5) ? 'R' : 'L'; return side==='H' ? home : (home==='R'?'L':'R'); }
const OFF = [[27,0],[21,-15],[21,15],[3,-21],[8,7]];
function spot(basket, dx, dy){ const bx = BASK[basket]; const s = basket==='R'?-1:1; return [bx + s*dx*PPF, MIDY + dy*PPF]; }
function forms(e){
  const b = dirOf(e.side, e.q); const pos = {H:[],A:[]};
  const off = e.side, def = off==='H'?'A':'H';
  const onOff = off==='H'?e.on_h:e.on_a, onDef = off==='H'?e.on_a:e.on_h;
  onOff.forEach((p,i)=>{ const [dx,dy]=OFF[i%5]; pos[off][i]=spot(b,dx+Math.sin(e.clock+i)*1.5,dy+Math.cos(e.clock*1.3+i)*1.5); });
  onDef.forEach((p,i)=>{ const [dx,dy]=OFF[i%5]; pos[def][i]=spot(b,dx*0.72,dy*0.8); });
  return pos;
}
function holderPos(e, pos, side, pid){ const on = side==='H'?e.on_h:e.on_a; let i = on.indexOf(pid); if(i<0) i=0; return pos[side][i]; }
function shotSpot(e){
  const b = dirOf(e.side, e.q); const ang = ((e.clock*37)%140-70)*Math.PI/180;
  if (e.type==='make3'||e.type==='miss3') return spot(b, 24*Math.cos(ang)+1, 24*Math.sin(ang));
  if (e.type==='ft1'||e.type==='ft2') return spot(b, 13.75, 0);
  if (e.dunk) return spot(b, 2, (e.clock%3)-1.5);
  return spot(b, 6 + (e.clock%9), ((e.clock*7)%20)-10);
}
function lerp(a,b,k){ return [a[0]+(b[0]-a[0])*k, a[1]+(b[1]-a[1])*k]; }
function ease(k){ return k<.5 ? 2*k*k : 1-Math.pow(-2*k+2,2)/2; }
let prevPos = null;
function fmtClock(s){ s=Math.max(0,s); const m=Math.floor(s/60), r=Math.floor(s%60); return m+':'+(r<10?'0':'')+r; }
function qname(q){ return q<=4 ? 'Q'+q : (q===5?'OT':'OT'+(q-4)); }
function drawCourt(){
  const g = ctx.createLinearGradient(0,CT,0,CB); g.addColorStop(0,'#c8995c'); g.addColorStop(1,'#b8874b');
  ctx.fillStyle = g; ctx.fillRect(CL,CT,CR-CL,CB-CT);
  ctx.strokeStyle='rgba(255,255,255,.85)'; ctx.lineWidth=2; ctx.strokeRect(CL,CT,CR-CL,CB-CT);
  ctx.beginPath(); ctx.moveTo(W/2,CT); ctx.lineTo(W/2,CB); ctx.stroke();
  ctx.beginPath(); ctx.arc(W/2,MIDY,6*PPF,0,2*Math.PI); ctx.stroke();
  if (imgs.H.complete && imgs.H.naturalWidth){ ctx.globalAlpha=.35; ctx.drawImage(imgs.H, W/2-50, MIDY-50, 100, 100); ctx.globalAlpha=1; }
  for (const b of ['L','R']){
    const s = b==='L'?1:-1, x0 = b==='L'?CL:CR, bx = BASK[b];
    ctx.fillStyle = b==='L' ? hexA(D.H.c1,.35) : hexA(D.H.c1,.35);
    ctx.fillRect(b==='L'?CL:CR-19*PPF, MIDY-8*PPF, 19*PPF, 16*PPF);
    ctx.strokeRect(b==='L'?CL:CR-19*PPF, MIDY-8*PPF, 19*PPF, 16*PPF);
    ctx.beginPath(); ctx.arc(x0+s*19*PPF, MIDY, 6*PPF, b==='L'?-Math.PI/2:Math.PI/2, b==='L'?Math.PI/2:3*Math.PI/2); ctx.stroke();
    const ang = Math.asin(22/23.75);
    ctx.beginPath(); ctx.moveTo(x0, MIDY-22*PPF); ctx.lineTo(bx+s*8.95*PPF, MIDY-22*PPF);
    if (b==='L') ctx.arc(bx, MIDY, 23.75*PPF, -ang, ang, false); else ctx.arc(bx, MIDY, 23.75*PPF, Math.PI+ang, Math.PI-ang, true);
    ctx.lineTo(x0, MIDY+22*PPF); ctx.stroke();
    ctx.strokeStyle='#ff6a00'; ctx.lineWidth=3; ctx.beginPath(); ctx.arc(bx, MIDY, 0.75*PPF+2, 0, 2*Math.PI); ctx.stroke();
    ctx.strokeStyle='#fff'; ctx.beginPath(); ctx.moveTo(x0+s*4*PPF, MIDY-3*PPF); ctx.lineTo(x0+s*4*PPF, MIDY+3*PPF); ctx.stroke();
    ctx.lineWidth=2; ctx.strokeStyle='rgba(255,255,255,.85)';
  }
}
function hexA(h,a){ h=h.replace('#',''); if(h.length===3) h=h.split('').map(c=>c+c).join(''); const n=parseInt(h,16); return `rgba(${n>>16&255},${n>>8&255},${n&255},${a})`; }
function drawPlayer(p, side, pid, hasBall){
  const T = D[side];
  ctx.beginPath(); ctx.arc(p[0],p[1],14,0,2*Math.PI); ctx.fillStyle=T.c1; ctx.fill();
  ctx.lineWidth=3; ctx.strokeStyle= hasBall ? '#ffd34d' : T.c2; ctx.stroke(); ctx.lineWidth=2;
  ctx.fillStyle = lum(T.c1) > 0.6 ? '#111' : '#fff'; ctx.font='bold 12px system-ui'; ctx.textAlign='center'; ctx.textBaseline='middle';
  ctx.fillText(T.players[pid] ? T.players[pid].j : '', p[0], p[1]+1);
}
function lum(h){ h=h.replace('#',''); if(h.length===3) h=h.split('').map(c=>c+c).join(''); const n=parseInt(h,16); return (0.299*(n>>16&255)+0.587*(n>>8&255)+0.114*(n&255))/255; }
function drawBoard(e){
  ctx.fillStyle='#0f1522'; ctx.fillRect(0,0,W,62);
  for (const [s,x,al] of [['A',20,'left'],['H',W-20,'right']]){
    const T = D[s]; const lx = s==='A'? x : x-44;
    if (imgs[s].complete && imgs[s].naturalWidth) ctx.drawImage(imgs[s], lx, 9, 44, 44);
    ctx.fillStyle='#fff'; ctx.font='bold 22px system-ui'; ctx.textAlign=al; ctx.textBaseline='middle';
    ctx.fillText(T.abbr, s==='A'? x+54 : x-54, 22);
    ctx.font='12px system-ui'; ctx.fillStyle='#9aa6bf'; ctx.fillText(s==='A'?'AWAY':'HOME', s==='A'? x+54 : x-54, 44);
    ctx.font='bold 38px system-ui'; ctx.fillStyle = T.c1==='#000000'? '#fff' : '#fff';
    ctx.fillText(score[s], s==='A'? x+150 : x-150, 32);
  }
  ctx.textAlign='center'; ctx.fillStyle='#ffd34d'; ctx.font='bold 22px system-ui';
  ctx.fillText(e ? qname(e.q)+'  '+fmtClock(e.clock) : 'TIP-OFF', W/2, 24);
  ctx.font='13px system-ui'; ctx.fillStyle='#9aa6bf'; ctx.fillText(D.sub, W/2, 48);
}
function drawWP(e){
  const y=562, h=22, wp = e ? e.wp : D.wp0;
  ctx.fillStyle='#0f1522'; ctx.fillRect(0,552,W,48);
  ctx.fillStyle=D.A.c1; ctx.fillRect(CL,y,(CR-CL)*(1-wp),h);
  ctx.fillStyle=D.H.c1; ctx.fillRect(CL+(CR-CL)*(1-wp),y,(CR-CL)*wp,h);
  ctx.strokeStyle='#2c3850'; ctx.strokeRect(CL,y,CR-CL,h);
  ctx.fillStyle='#fff'; ctx.font='bold 13px system-ui'; ctx.textBaseline='middle';
  ctx.textAlign='left'; ctx.fillText(D.A.abbr+' '+Math.round((1-wp)*100)+'%', CL+6, y+h/2);
  ctx.textAlign='right'; ctx.fillText(Math.round(wp*100)+'% '+D.H.abbr, CR-6, y+h/2);
  ctx.textAlign='center'; ctx.fillStyle='#9aa6bf'; ctx.font='11px system-ui'; ctx.fillText('WIN PROBABILITY', W/2, y+h/2);
}
function burst(x,y,n,cols){ for(let i=0;i<n;i++) conf.push({x,y,vx:(Math.random()-.5)*9,vy:-Math.random()*9-2,c:cols[i%cols.length],life:90}); }
function logLine(e){
  const el = document.getElementById('log'); const T = D[e.side];
  const d = document.createElement('div');
  d.innerHTML = `<span style="color:#9aa6bf">${qname(e.q)} ${fmtClock(e.clock)}</span> <b style="color:${lum(T.c1)<0.15?T.c2:T.c1}">${T.abbr}</b> ${e.text} <span style="float:right;color:#9aa6bf">${D.A.abbr} ${e.sa} – ${e.sh} ${D.H.abbr}</span>`;
  el.prepend(d);
}
function setTo(i){
  idx = i; t = 0; conf=[]; floaters=[]; banner='';
  const p = D.events[i-1]; score = {H: p?p.sh:0, A: p?p.sa:0};
  document.getElementById('log').innerHTML=''; prevPos=null;
  for (let k=Math.max(0,i-6); k<i; k++) logLine(D.events[k]);
}
function frame(now){
  let dtm = Math.min(now-last, 60); last = now;
  if (playing) { if (pause>0) pause -= dtm*speed; else t += dtm*speed; }
  ctx.clearRect(0,0,W,600); drawCourt();
  const e = D.events[Math.min(idx, D.events.length-1)];
  const done = idx >= D.events.length;
  const pos = forms(e);
  if (!prevPos) prevPos = pos;
  const k = Math.min(t/BASE, 1);
  const move = ease(Math.min(k/0.3,1));
  const cur = {H: pos.H.map((p,i)=> lerp(prevPos.H[i]||p, p, move)), A: pos.A.map((p,i)=> lerp(prevPos.A[i]||p, p, move))};
  const off = e.side, def = off==='H'?'A':'H';
  const holders = [];
  const onOff = off==='H'?e.on_h:e.on_a;
  const starter = onOff[(Math.floor(e.clock)%onOff.length)];
  holders.push(starter); if (e.ast!==null && e.ast!==starter) holders.push(e.ast); if (holders[holders.length-1]!==e.shooter) holders.push(e.shooter);
  const sIdx = onOff.indexOf(e.shooter); const sSpot = shotSpot(e);
  if (k>0.42 && sIdx>=0) cur[off][sIdx] = lerp(cur[off][sIdx], sSpot, ease(Math.min((k-0.42)/0.12,1)));
  let ball; const rim = [BASK[dirOf(e.side,e.q)], MIDY];
  if (done) { ball = [W/2, MIDY]; }
  else if (k < 0.42) {
    const seg = (k/0.42)*(holders.length-1); const j = Math.min(Math.floor(seg), holders.length-2);
    if (holders.length===1) ball = holderPos(e,cur,off,holders[0]);
    else ball = lerp(holderPos(e,cur,off,holders[Math.max(j,0)]), holderPos(e,cur,off,holders[Math.max(j,0)+1]), ease(seg-Math.max(j,0)));
  } else if (k < 0.56) { ball = holderPos(e,cur,off,e.shooter); }
  else if (e.type==='tov') {
    const thief = e.stl!==null ? holderPos(e,cur,def,e.stl) : [W/2, CT+10];
    ball = lerp(holderPos(e,cur,off,e.shooter), thief, ease(Math.min((k-0.56)/0.3,1)));
  } else if (k < 0.84) {
    const kk = (k-0.56)/0.28; const from = holderPos(e,cur,off,e.shooter);
    const p = lerp(from, rim, kk); const h = Math.hypot(rim[0]-from[0], rim[1]-from[1]);
    ball = [p[0], p[1] - Math.sin(kk*Math.PI)*Math.max(40, h*0.45)];
  } else {
    const kk = Math.min((k-0.84)/0.16,1);
    if (e.pts>0) ball = [rim[0], rim[1]+kk*18];
    else if (e.reb!==null) ball = lerp(rim, holderPos(e,cur,e.reb_side,e.reb), ease(kk));
    else ball = rim;
  }
  if (!done && k>=0.84 && !e._scored) {
    e._scored = true; score = {H:e.sh, A:e.sa};
    if (e.pts>0) { floaters.push({x:rim[0], y:rim[1]-30, txt:'+'+e.pts, c:D[e.side].c2==='#000000'?'#fff':D[e.side].c2, life:60}); flash = 12; }
    if (e.dunk) burst(rim[0], rim[1], 25, [D[e.side].c1, D[e.side].c2, '#fff']);
    if (e.big) burst(rim[0], rim[1], 70, [D[e.side].c1, D[e.side].c2, '#ffd34d']);
  }
  for (const s of ['H','A']) { const on = s==='H'?e.on_h:e.on_a; cur[s].forEach((p,i)=> drawPlayer(p, s, on[i], !done && s===off && on[i]===(k<0.56? holders[Math.min(Math.floor((k/0.42)*(holders.length-1)), holders.length-1)] : -1))); }
  if (flash>0) { ctx.strokeStyle='rgba(255,211,77,'+(flash/12)+')'; ctx.lineWidth=6; ctx.beginPath(); ctx.arc(rim[0],rim[1],18,0,2*Math.PI); ctx.stroke(); ctx.lineWidth=2; flash--; }
  ctx.beginPath(); ctx.arc(ball[0],ball[1],7,0,2*Math.PI); ctx.fillStyle='#f28a1e'; ctx.fill(); ctx.strokeStyle='#5a2c00'; ctx.lineWidth=1.5; ctx.stroke(); ctx.lineWidth=2;
  floaters = floaters.filter(f=>f.life>0); for (const f of floaters){ ctx.globalAlpha=f.life/60; ctx.fillStyle=f.c; ctx.font='bold 28px system-ui'; ctx.textAlign='center'; ctx.fillText(f.txt,f.x,f.y-(60-f.life)); f.life--; } ctx.globalAlpha=1;
  conf = conf.filter(c=>c.life>0); for (const c of conf){ c.x+=c.vx; c.y+=c.vy; c.vy+=0.25; c.life--; ctx.fillStyle=c.c; ctx.fillRect(c.x,c.y,6,6); }
  drawBoard(done ? D.events[D.events.length-1] : e); drawWP(done ? D.events[D.events.length-1] : e);
  if (banner) { ctx.fillStyle='rgba(10,14,22,.8)'; ctx.fillRect(W/2-260, MIDY-60, 520, 120); ctx.fillStyle='#ffd34d'; ctx.font='bold 34px system-ui'; ctx.textAlign='center'; ctx.fillText(banner.split('|')[0], W/2, MIDY-18); ctx.fillStyle='#e8eaf0'; ctx.font='16px system-ui'; ctx.fillText(banner.split('|')[1]||'', W/2, MIDY+22); }
  if (!done && k >= 1) {
    prevPos = cur; idx++;
    if (idx >= D.events.length) { finalBanner(); } else {
      const n = D.events[idx]; t = 0; banner = '';
      if (n.q !== e.q) { banner = 'End of '+qname(e.q)+'|'+D.A.abbr+' '+e.sa+' – '+e.sh+' '+D.H.abbr; pause = 1600; prevPos = null; }
      logLine(n);
    }
  }
  requestAnimationFrame(frame);
}
function finalBanner(){
  const L = D.events[D.events.length-1]; const win = L.sh > L.sa ? 'H':'A';
  banner = 'FINAL: ' + D.A.abbr+' '+L.sa+' – '+L.sh+' '+D.H.abbr + '|⭐ ' + D.stars.join('   ⭐ ');
  burst(W/2, MIDY, 160, [D[win].c1, D[win].c2, '#ffd34d', '#fff']);
}
document.getElementById('play').onclick = ()=>{ playing=!playing; document.getElementById('play').textContent = playing?'⏸ Pause':'▶ Play'; };
document.getElementById('restart').onclick = ()=>{ D.events.forEach(e=>e._scored=false); setTo(0); logLine(D.events[0]); };
document.getElementById('speed').onchange = (ev)=>{ speed = parseFloat(ev.target.value); };
document.getElementById('next').onclick = ()=>{ const i = D.events.findIndex((e,j)=> j>idx && (e.big || e.dunk || e.type==='make3' || e.type==='and1'));
  if (i>=0) { D.events.forEach((e,j)=>e._scored=j<i); setTo(i); logLine(D.events[i]); } };
document.getElementById('end').onclick = ()=>{ D.events.forEach(e=>e._scored=true); setTo(D.events.length); finalBanner(); };
const qs = [...new Set(D.events.map(e=>e.q))]; const qb = document.getElementById('qbtns');
qs.forEach(q=>{ const b=document.createElement('button'); b.className='b'; b.textContent=qname(q); b.onclick=()=>{ const i=D.events.findIndex(e=>e.q===q); D.events.forEach((e,j)=>e._scored=j<i); setTo(i); logLine(D.events[i]); }; qb.appendChild(b); });
if (D.start > 0 && D.start < D.events.length) { D.events.forEach((e,j)=>e._scored=j<D.start); setTo(D.start); logLine(D.events[D.start]); }
else logLine(D.events[0]);
requestAnimationFrame(frame);
</script>
"""


def render_animation(events, teams, h, a, wp0, stars, nsims, sub=None, start=0):
    def side(abbr, s):
        t = teams[s]
        return dict(abbr=abbr, c1=TEAMS[abbr]["c1"], c2=TEAMS[abbr]["c2"], logo=logo_url(abbr),
                    players={int(i): dict(j=str(t.loc[i, "jersey"]), n=str(t.loc[i, "name"])) for i in range(len(t))})
    data = dict(events=events, H=side(h, "H"), A=side(a, "A"), wp0=wp0, stars=stars, nsims=f"{nsims:,}",
                sub=sub or f"Most common outcome of {nsims:,} sims", start=int(start))
    blob = json.dumps(data, default=lambda o: o.item() if hasattr(o, "item") else str(o)).replace("</", "<\\/")
    html = ANIM_HTML.replace("__DATA__", blob)
    if hasattr(st, "iframe"):
        st.iframe(html, height=790)
    else:
        import streamlit.components.v1 as components
        components.html(html, height=790, scrolling=False)


# ---------------------------------------------------------------------------
# Season data built from every finished game: box scores, shot locations, lineups
# (the daily robot runs this; a "Build now" button can too)
# ---------------------------------------------------------------------------
def _play_rows(js):
    """Plays from ESPN's summary in a light, uniform shape."""
    comp = ((js.get("header") or {}).get("competitions") or [{}])[0]
    cs = comp.get("competitors") or []
    tid, home, away = {}, None, None
    for c in cs:
        ab = team_abbr((c.get("team") or {}).get("abbreviation"), (c.get("team") or {}).get("displayName"))
        tid[str((c.get("team") or {}).get("id"))] = ab
        if c.get("homeAway") == "home":
            home = ab
        else:
            away = ab
    rows = []
    for p in js.get("plays") or []:
        per = _int0((p.get("period") or {}).get("number")) or 1
        left = _clock_left((p.get("clock") or {}).get("displayValue"))
        co = p.get("coordinate") or {}
        rows.append(dict(per=per, left=left, t=_elapsed_s(per, left), team=tid.get(str((p.get("team") or {}).get("id"))),
                         text=str(p.get("text") or ""), typ=str((p.get("type") or {}).get("text") or ""),
                         hs=_int0(p.get("homeScore")), as_=_int0(p.get("awayScore")), scoring=bool(p.get("scoringPlay")),
                         value=_int0(p.get("scoreValue")), shooting=bool(p.get("shootingPlay")),
                         parts=[str((x.get("athlete") or {}).get("id")) for x in (p.get("participants") or [])],
                         x=_num(co.get("x")), y=_num(co.get("y"))))
    return home, away, rows


def _clock_left(s):
    s = str(s or "0")
    try:
        if ":" in s:
            m, sec = s.split(":")
            return int(m) * 60 + float(sec)
        return float(s)
    except ValueError:
        return 0.0


def _elapsed_s(per, left):
    return sum(720 if k <= 4 else 300 for k in range(1, per)) + ((720 if per <= 4 else 300) - left)


def game_extras(js, eid, date):
    """Shot locations (plus every free throw, for clutch stats) and five-man lineup minutes for one game."""
    home, away, plays = _play_rows(js)
    if not home or not away:
        return [], []
    shots, lineups = [], {}
    box = parse_box(js, eid)
    on = {t: set(box[(box.team == t) & (box.starter)].player_id.astype(str)) for t in (home, away)} if len(box) else {home: set(), away: set()}
    last_t, last_h, last_a = 0.0, 0, 0
    opp = {home: away, away: home}

    def credit(dt_, ph, pa):
        for t in (home, away):
            if len(on[t]) != 5:
                continue
            key = "-".join(sorted(on[t]))
            rec = lineups.setdefault((t, key), [0.0, 0, 0])
            rec[0] += dt_
            rec[1] += ph if t == home else pa
            rec[2] += pa if t == home else ph

    for p in plays:
        dt_ = max(p["t"] - last_t, 0)
        dh, da = max(p["hs"] - last_h, 0), max(p["as_"] - last_a, 0)
        credit(dt_, dh, da)
        last_t, last_h, last_a = p["t"], max(p["hs"], last_h), max(p["as_"], last_a)
        t = p["team"]
        low = (p["typ"] + " " + p["text"]).lower()
        if t in on and ("substitution" in low or "enters the game" in low) and len(p["parts"]) >= 2:
            on[t].discard(p["parts"][1])
            on[t].add(p["parts"][0])
            continue
        if t in (home, away) and p["parts"] and (p["shooting"] or "free throw" in low):
            ft = "free throw" in low
            three = ("three point" in low or "3-pt" in low or "three-point" in low or p["value"] == 3) and not ft
            value = 1 if ft else (3 if three else 2)
            margin_before = (p["hs"] - p["as_"]) - ((p["value"] if p["scoring"] else 0) * (1 if t == home else -1))
            ok_xy = not ft and np.isfinite(p["x"]) and np.isfinite(p["y"]) and abs(p["x"]) < 200 and abs(p["y"]) < 200
            shots.append(dict(event_id=str(eid), date=str(date), team=t, opp=opp[t], player_id=p["parts"][0],
                              x=round(p["x"], 1) if ok_xy else np.nan, y=round(p["y"], 1) if ok_xy else np.nan,
                              made=int(p["scoring"]), value=value, per=p["per"], left=round(p["left"]),
                              clutch=int(p["per"] >= 4 and p["left"] <= 300 and abs(margin_before) <= 5)))
    lrows = [dict(event_id=str(eid), date=str(date), team=t, lineup=k, secs=round(v[0]), pf=v[1], pa=v[2])
             for (t, k), v in lineups.items() if v[0] > 0]
    return shots, lrows


def update_game_data(ev, max_new=400, progress=None):
    """Adds box scores, shots and lineups for every finished regular-season game not saved yet."""
    pg = load_table("player_games.csv")
    sh = load_table("shots.csv")
    lu = load_table("lineups.csv")
    have_pg = set(pg.event_id.astype(str)) if len(pg) else set()
    have_x = (set(sh.event_id.astype(str)) if len(sh) else set()) | (set(lu.event_id.astype(str)) if len(lu) else set())
    done = ev[(ev.state == "post") & (ev.season_type == 2)]
    todo = done[~done.event_id.isin(have_pg) | ~done.event_id.isin(have_x)].sort_values("start").head(max_new)
    new_pg, new_sh, new_lu = [], [], []
    for k, (eid, d) in enumerate(zip(todo.event_id, todo.date)):
        try:
            js = fetch_summary(eid)
            if eid not in have_pg:
                b = parse_box(js, eid)
                if len(b):
                    b["date"] = str(d)
                    new_pg.append(b.reindex(columns=TABLES["player_games.csv"]))
            if eid not in have_x:
                s_, l_ = game_extras(js, eid, d)
                new_sh += s_
                new_lu += l_ or [dict(event_id=str(eid), date=str(d), team="", lineup="", secs=0, pf=0, pa=0)]
        except Exception:
            pass
        if progress:
            progress((k + 1) / max(len(todo), 1))
    if new_pg:
        pg = pd.concat([pg] + new_pg, ignore_index=True)
        save_table("player_games.csv", pg, "player box scores")
    if new_sh:
        sh = pd.concat([sh, pd.DataFrame(new_sh)], ignore_index=True)
        save_table("shots.csv", sh, "shot locations")
    if new_lu:
        lu = pd.concat([lu, pd.DataFrame(new_lu)], ignore_index=True)
        save_table("lineups.csv", lu, "lineups")
    try:
        load_cached.clear()
    except Exception:
        pass
    return pg, len(new_pg)


update_player_games = update_game_data


@st.cache_data(ttl=900, show_spinner=False)
def load_cached(name):
    return load_table(name)


def season_data(model, name):
    """Season tables (from the robot or the Build button). Demo league gets made-up versions."""
    if model["demo"]:
        key = f"demo_{name}"
        if key not in st.session_state:
            st.session_state[key] = demo_table(model, name)
        return st.session_state[key]
    if name == "player_games.csv" and "pg" in st.session_state:
        return st.session_state.pg
    return load_cached(name)


def demo_table(model, name):
    if name == "player_games.csv":
        return demo_player_games(model)
    rng = np.random.default_rng(9)
    ev = model["ev"]; post = ev[ev.state == "post"]
    if name == "shots.csv":
        rows = []
        for _, g in post.tail(150).iterrows():
            for t, o in ((g.home, g.away), (g.away, g.home)):
                pl = demo_players(t)
                for _ in range(85):
                    pid = pl.player_id.iloc[min(int(rng.exponential(3)), 9)]
                    three = rng.random() < 0.42
                    ang = rng.uniform(-80, 80) * np.pi / 180
                    d = rng.uniform(23.8, 27) if three else (rng.uniform(0, 4) if rng.random() < .4 else rng.uniform(4, 21))
                    x, y = 25 + d * np.sin(ang), 5.25 + d * np.cos(ang)
                    made = rng.random() < (0.36 if three else (0.65 if d < 4 else 0.43))
                    late = rng.random() < 0.06
                    rows.append(dict(event_id=g.event_id, date=str(g.date), team=t, opp=o, player_id=pid, x=round(x, 1),
                                     y=round(y, 1), made=int(made), value=3 if three else 2, per=4 if late else 2,
                                     left=120 if late else 400, clutch=int(late)))
        return pd.DataFrame(rows)
    if name == "lineups.csv":
        rows = []
        for _, g in post.tail(150).iterrows():
            for t in (g.home, g.away):
                ids = list(demo_players(t).player_id)
                for k in range(6):
                    five = sorted(rng.choice(ids[:8], 5, replace=False))
                    secs = int(rng.uniform(60, 900)); pf = int(secs / 60 * rng.uniform(1.8, 2.8)); pa = int(secs / 60 * rng.uniform(1.8, 2.8))
                    rows.append(dict(event_id=g.event_id, date=str(g.date), team=t, lineup="-".join(five), secs=secs, pf=pf, pa=pa))
        return pd.DataFrame(rows)
    return load_table(name)


def player_names(pg):
    if pg is None or len(pg) == 0:
        return {}
    return dict(zip(pg.player_id.astype(str), pg.name))


# ---------------------------------------------------------------------------
# Shot charts
# ---------------------------------------------------------------------------
ZONES = ["Restricted area", "Paint", "Mid-range left", "Mid-range middle", "Mid-range right",
         "Left corner 3", "Right corner 3", "Left wing 3", "Top of the key 3", "Right wing 3"]
ZONE_XY = {0: (0, 6), 1: (0, 13), 2: (-15, 9), 3: (0, 20), 4: (15, 9), 5: (-23, 4), 6: (23, 4), 7: (-17, 25), 8: (0, 30), 9: (17, 25)}


def _to_court(x, y, how):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if how == "half":                      # 0-50 across, 0-47 from the baseline
        return x - 25, y
    if how == "half_rim":                  # 0-50 across, distance measured from the rim
        return x - 25, y + 5.25
    if how == "center":                    # centered full court (x -47..47, y -25..25)
        flip = x < 0
        return np.where(flip, -y, y), 47 - np.abs(x)
    flip = x > 47                          # full court 0-94 x 0-50
    return np.where(flip, -(y - 25), y - 25), np.where(flip, 94 - x, x)


@st.cache_data(ttl=3600, show_spinner=False)
def court_frame(shots):
    """Puts every field-goal attempt on one half court in feet (h: left/right of the rim, v: from the baseline).
    ESPN's coordinate system isn't documented, so this tries the likely layouts and keeps the one where threes land beyond the arc."""
    s = shots[(shots.value.isin([2, 3])) & shots.x.notna() & shots.y.notna()].copy()
    if len(s) == 0:
        return s.assign(h=[], v=[], zone=[]), "none"
    best, best_how = -1, "half"
    for how in ("half", "half_rim", "center", "full"):
        h, v = _to_court(s.x, s.y, how)
        d = np.hypot(h, v - 5.25)
        inb = (np.abs(h) <= 25.5) & (v >= -1) & (v <= 48)
        if inb.mean() < 0.8:
            continue
        acc = ((d >= 22) == (s.value.to_numpy() == 3))[inb].mean()
        if acc > best:
            best, best_how = acc, how
    s["h"], s["v"] = _to_court(s.x, s.y, best_how)
    s = s[(s.h.abs() <= 25.5) & (s.v >= -1) & (s.v <= 47)]
    s["zone"] = [_zone(h, v, val == 3) for h, v, val in zip(s.h, s.v, s.value)]
    return s, best_how


def _zone(h, v, is3):
    d = math.hypot(h, v - 5.25)
    ang = math.degrees(math.atan2(h, v - 5.25))
    if not is3:
        if d < 4:
            return 0
        if abs(h) <= 8 and v <= 19:
            return 1
        return 2 if ang < -35 else (4 if ang > 35 else 3)
    if v <= 14:
        return 5 if h < 0 else 6
    return 7 if ang < -25 else (9 if ang > 25 else 8)


def court_shapes(color="rgba(255,255,255,.55)"):
    L = dict(color=color, width=2)
    sh = [dict(type="rect", x0=-25, y0=0, x1=25, y1=47, line=L),
          dict(type="rect", x0=-8, y0=0, x1=8, y1=19, line=L),
          dict(type="circle", x0=-6, y0=13, x1=6, y1=25, line=L),
          dict(type="circle", x0=-0.75, y0=4.5, x1=0.75, y1=6, line=dict(color="#ff7a1a", width=3)),
          dict(type="line", x0=-3, y0=4, x1=3, y1=4, line=L),
          dict(type="line", x0=-22, y0=0, x1=-22, y1=14, line=L),
          dict(type="line", x0=22, y0=0, x1=22, y1=14, line=L)]
    ang = np.linspace(math.asin(-22 / 23.75), math.asin(22 / 23.75), 60)
    path = "M " + " L ".join(f"{23.75 * math.sin(a):.2f},{5.25 + 23.75 * math.cos(a):.2f}" for a in ang)
    sh.append(dict(type="path", path=path, line=L))
    ra = np.linspace(-math.pi / 2, math.pi / 2, 30)
    sh.append(dict(type="path", path="M " + " L ".join(f"{4 * math.sin(a):.2f},{5.25 + 4 * math.cos(a):.2f}" for a in ra), line=L))
    return sh


def shot_chart(s, league_s, title):
    """Every shot (made = green dot, missed = red x) plus each zone's FG% vs league average."""
    fig = go.Figure()
    if len(s):
        pts = s.sample(4000, random_state=1) if len(s) > 4000 else s        # draw at most 4,000 dots; zone numbers use every shot
        miss, make = pts[pts.made == 0], pts[pts.made == 1]
        fig.add_trace(go.Scatter(x=miss.h, y=miss.v, mode="markers", name="Missed",
                                 marker=dict(symbol="x", size=6, color="rgba(255,90,90,.55)")))
        fig.add_trace(go.Scatter(x=make.h, y=make.v, mode="markers", name="Made",
                                 marker=dict(size=6, color="rgba(60,220,130,.75)")))
        lg = league_s.groupby("zone").made.mean() if len(league_s) else pd.Series(dtype=float)
        z = s.groupby("zone").made.agg(["mean", "size"])
        for k, r in z.iterrows():
            if r["size"] < 3:
                continue
            diff = r["mean"] - lg.get(k, r["mean"])
            col = "#2ecc71" if diff > 0.03 else ("#ff5a5a" if diff < -0.03 else "#ffd34d")
            x, y = ZONE_XY[int(k)]
            fig.add_annotation(x=x, y=y, text=f"<b>{100 * r['mean']:.0f}%</b><br>{int(r['size'])} att", showarrow=False,
                               font=dict(color="#0b0f17", size=11), bgcolor=col, opacity=0.9, borderpad=3)
    fig.update_layout(shapes=court_shapes(), title=title, height=470, showlegend=True,
                      xaxis=dict(range=[-26, 26], visible=False, scaleanchor="y"), yaxis=dict(range=[-2, 40], visible=False),
                      legend=dict(orientation="h", y=-0.02), **{k: v for k, v in PLOT.items() if k != "margin"},
                      margin=dict(l=5, r=5, t=40, b=5))
    return fig


def zone_table(s, league_s):
    if len(s) == 0:
        return pd.DataFrame()
    lg = league_s.groupby("zone").made.mean() if len(league_s) else pd.Series(dtype=float)
    z = s.groupby("zone").made.agg(["sum", "size", "mean"]).reset_index()
    z["Zone"] = z.zone.map(lambda k: ZONES[int(k)])
    z["League"] = z.zone.map(lg)
    return pd.DataFrame({"Zone": z.Zone, "Made": z["sum"].astype(int), "Att": z["size"].astype(int),
                         "FG%": (100 * z["mean"]).round(1), "vs league": (100 * (z["mean"] - z.League)).round(1),
                         "Share of shots %": (100 * z["size"] / z["size"].sum()).round(1)})


# ---------------------------------------------------------------------------
# Clutch & lineups
# ---------------------------------------------------------------------------
def clutch_players(shots, names, team=None):
    c = shots[shots.clutch.astype(int) == 1].copy()
    if team:
        c = c[c.team == team]
    if len(c) == 0:
        return pd.DataFrame()
    c["pts"] = c.made.astype(int) * c.value.astype(int)
    fg = c[c.value.isin([2, 3])]
    g = c.groupby(["player_id", "team"])
    out = pd.DataFrame({"pts": g.pts.sum(), "games": g.event_id.nunique()}).reset_index()
    fgg = fg.groupby("player_id").made.agg(["sum", "size"])
    out["FG"] = out.player_id.map(lambda p: f"{int(fgg.loc[p, 'sum'])}-{int(fgg.loc[p, 'size'])}" if p in fgg.index else "0-0")
    out["FG%"] = out.player_id.map(lambda p: round(100 * fgg.loc[p, "sum"] / fgg.loc[p, "size"], 1) if p in fgg.index and fgg.loc[p, "size"] else np.nan)
    t3 = c[c.value == 3].groupby("player_id").made.sum()
    out["3PM"] = out.player_id.map(t3).fillna(0).astype(int)
    out["Player"] = out.player_id.map(names).fillna(out.player_id)
    return out.sort_values("pts", ascending=False)


def clutch_teams(shots, ev):
    c = shots[shots.clutch.astype(int) == 1]
    if len(c) == 0:
        return pd.DataFrame()
    res = ev[ev.state == "post"].set_index("event_id")
    rows = []
    for t in ABBRS:
        ids = set(c[c.team == t].event_id) | set(c[c.opp == t].event_id)
        w = l = 0
        for e in ids:
            if e in res.index:
                r = res.loc[e]
                won = (r.home == t and r.home_pts > r.away_pts) or (r.away == t and r.away_pts > r.home_pts)
                w += won; l += not won
        mine = c[c.team == t]
        pts = int((mine.made.astype(int) * mine.value.astype(int)).sum())
        allowed = int((c[c.opp == t].made.astype(int) * c[c.opp == t].value.astype(int)).sum())
        rows.append(dict(Team=t, W=w, L=l, **{"Clutch pts": pts, "Allowed": allowed, "Net": pts - allowed}))
    return pd.DataFrame(rows).sort_values(["W", "Net"], ascending=False)


def lineup_table(lu, names, team=None, min_minutes=20):
    d = lu[(lu.lineup.astype(str) != "") & (lu.team.astype(str) != "")].copy()
    if team:
        d = d[d.team == team]
    if len(d) == 0:
        return pd.DataFrame()
    for c in ("secs", "pf", "pa"):
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
    g = d.groupby(["team", "lineup"]).agg(secs=("secs", "sum"), pf=("pf", "sum"), pa=("pa", "sum"), games=("event_id", "nunique")).reset_index()
    g["MIN"] = g.secs / 60
    g = g[g.MIN >= min_minutes]
    if len(g) == 0:
        return pd.DataFrame()
    g["Net/48"] = (g.pf - g.pa) / g.secs * 2880
    g["Lineup"] = g.lineup.map(lambda k: " · ".join(_short(names.get(p, p)) for p in str(k).split("-")))
    return pd.DataFrame({"Team": g.team, "Lineup": g.Lineup, "MIN": g.MIN.round(0), "Games": g.games, "Pts for": g.pf.astype(int),
                         "Pts against": g.pa.astype(int), "+/-": (g.pf - g.pa).astype(int), "Net/48": g["Net/48"].round(1)}) \
        .sort_values("Net/48", ascending=False)


def _short(n):
    parts = str(n).split()
    return f"{parts[0][0]}. {' '.join(parts[1:])}" if len(parts) > 1 else str(n)


# ---------------------------------------------------------------------------
# Strength of schedule, playoff picture, NBA Cup
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def strength_of_schedule(_model, key=None):
    model = _model
    ev, r = model["ev"], model["ratings"]
    rem = ev[(ev.season_type == 2) & (ev.state == "pre")]
    rows = []
    for t in ABBRS:
        g = rem[(rem.home == t) | (rem.away == t)]
        opps = [a if h == t else h for h, a in zip(g.home, g.away)]
        b2b = rest_edge = 0
        for _, x in g.iterrows():
            f_me = fatigue(ev, t, x.event_id)
            f_op = fatigue(ev, x.away if x.home == t else x.home, x.event_id)
            b2b += f_me["b2b"]
            rest_edge += (f_me["rest_days"] > f_op["rest_days"]) - (f_me["rest_days"] < f_op["rest_days"])
        rows.append(dict(Team=t, Left=len(g), **{"Opp net rtg": round(float(np.mean([r.loc[o, "net"] for o in opps])), 2) if opps else 0.0,
                                                 "Road games": int((g.away == t).sum()), "Back-to-backs": int(b2b),
                                                 "Rest edge": int(rest_edge)}))
    df = pd.DataFrame(rows)
    df["Rank (1 = hardest)"] = df["Opp net rtg"].rank(ascending=False, method="min").astype(int)
    return df.sort_values("Rank (1 = hardest)")


def clinch_status(model):
    """Math-only clinch/elimination marks (ignores tiebreakers, so it's a little conservative)."""
    ev, r = model["ev"], model["ratings"]
    rem = ev[(ev.season_type == 2) & (ev.state != "post")]
    left = {t: int(((rem.home == t) | (rem.away == t)).sum()) for t in ABBRS}
    out = {}
    for c in ("E", "W"):
        teams = [t for t in ABBRS if TEAMS[t]["conf"] == c]
        for t in teams:
            w, maxw = r.loc[t, "w"], r.loc[t, "w"] + left[t]
            others = [o for o in teams if o != t]
            can_pass = sum(1 for o in others if r.loc[o, "w"] + left[o] >= w)
            already_above = sum(1 for o in others if r.loc[o, "w"] > maxw)
            mark = ""
            if can_pass < 1:
                mark = "z (clinched #1 seed)"
            elif can_pass < 6:
                mark = "x (clinched playoffs)"
            elif can_pass < 10:
                mark = "pi (clinched play-in)"
            if already_above >= 10:
                mark = "e (eliminated)"
            elif already_above >= 6 and not mark:
                mark = "— can't finish top 6"
            out[t] = mark
    return out


def cup_games(ev):
    if "note" not in ev:
        return ev.iloc[0:0]
    return ev[ev.note.fillna("").str.contains("Cup", case=False)]


def cup_tables(model):
    cg = cup_games(model["ev"])
    if len(cg) == 0:
        return None, None
    grp = cg[cg.note.str.contains("Group", case=False)]
    rows = []
    for _, g in grp.iterrows():
        label = g.note.split("-")[-1].strip() if "-" in g.note else g.note
        for t, o, pf, pa in ((g.home, g.away, g.home_pts, g.away_pts), (g.away, g.home, g.away_pts, g.home_pts)):
            rows.append(dict(group=label, team=t, played=g.state == "post", w=int(g.state == "post" and pf > pa),
                             l=int(g.state == "post" and pf < pa), diff=(pf - pa) if g.state == "post" else 0))
    st_ = pd.DataFrame(rows)
    if len(st_):
        st_ = st_.groupby(["group", "team"]).agg(W=("w", "sum"), L=("l", "sum"), Diff=("diff", "sum")).reset_index() \
            .sort_values(["group", "W", "Diff"], ascending=[True, False, False])
    ko = cg[~cg.note.str.contains("Group", case=False)]
    return st_, ko


# ---------------------------------------------------------------------------
# Player props: daily projections (robot) + grading
# ---------------------------------------------------------------------------
PROP_STATS = ["pts", "reb", "ast", "fg3m"]


def prop_projections(model, games, inj, n=4000):
    rows = []
    lab = dict(neutral=False, rest_a="Auto", rest_h="Auto", boost_a=0.0, boost_h=0.0, pace=0.0)
    for _, g in games[games.state == "pre"].iterrows():
        outs = {}
        for t in (g.home, g.away):
            ti = inj[inj.team == t] if inj is not None and len(inj) else pd.DataFrame(columns=["player_id", "status"])
            outs[t] = list(ti[ti.status.str.lower().str.contains("out", na=False)].player_id)
        try:
            res = run_game(model, g, outs[g.home], outs[g.away], lab, n)
        except Exception:
            continue
        for side, p, stt, team in (("H", res["ph"], res["sh"], g.home), ("A", res["pa"], res["sa"], g.away)):
            for i, r in p.iterrows():
                if r.exp_min < 12:
                    continue
                for s_ in PROP_STATS:
                    v = stt[s_][:, i]
                    line = math.floor(np.median(v)) + 0.5
                    rows.append(dict(date=str(g.date), event_id=str(g.event_id), player_id=str(r.player_id), name=r["name"],
                                     team=team, stat=s_, proj=round(float(v.mean()), 2), line=line, p_over=round(float((v > line).mean()), 4)))
    return pd.DataFrame(rows, columns=TABLES["player_preds.csv"])


def save_prop_projections(model, games, inj):
    new = prop_projections(model, games, inj)
    if len(new) == 0:
        return 0
    old = load_table("player_preds.csv")
    old = old[~old.event_id.astype(str).isin(new.event_id)] if len(old) else old
    save_table("player_preds.csv", pd.concat([old, new], ignore_index=True), "prop projections")
    return len(new)


def grade_props(pp, pg):
    if len(pp) == 0 or pg is None or len(pg) == 0:
        return pd.DataFrame()
    d = pp.copy()
    act = pg.copy()
    act["key"] = act.event_id.astype(str) + "|" + act.player_id.astype(str)
    act = act.drop_duplicates("key").set_index("key")
    d["key"] = d.event_id.astype(str) + "|" + d.player_id.astype(str)
    d = d[d.key.isin(act.index)].copy()
    if len(d) == 0:
        return d
    d["actual"] = [pd.to_numeric(act.loc[k, s_], errors="coerce") for k, s_ in zip(d.key, d.stat)]
    for c in ("proj", "line", "p_over"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d.actual.notna()]
    d["pick"] = np.where(d.p_over >= 0.5, "Over", "Under")
    d["conf"] = np.maximum(d.p_over, 1 - d.p_over)
    d["hit"] = np.where(d.pick == "Over", d.actual > d.line, d.actual < d.line)
    d["err"] = (d.proj - d.actual).abs()
    return d


# ---------------------------------------------------------------------------
# Parlay of the day
# ---------------------------------------------------------------------------
def build_parlay(pred):
    sug = suggested_bets(pred, False)
    if len(sug) < 2:
        sug = suggested_bets(pred, True)
    if len(sug) < 2:
        return None
    sug = sug.sort_values("_p", ascending=False)
    legs, used = [], set()
    for _, r in sug.iterrows():
        if r._eid in used or r._p < 0.55:
            continue
        legs.append(dict(date=str(r._date), event_id=r._eid, game=r.Game, kind=r.Bet, pick=r._pick,
                         line=None if pd.isna(r._line) else float(r._line), odds=float(r.Odds), p=round(float(r._p), 4)))
        used.add(r._eid)
        if len(legs) == 3:
            break
    if len(legs) < 2:
        return None
    prob = float(np.prod([l["p"] for l in legs]))
    dec = float(np.prod([american_to_decimal(l["odds"]) for l in legs]))
    return dict(date=legs[0]["date"], legs=json.dumps(legs), prob=round(prob, 4), dec_odds=round(dec, 3), status="open", profit=0.0)


def grade_parlays(pl, ev):
    if len(pl) == 0:
        return pl, False
    out, changed = pl.copy(), False
    for i, r in out.iterrows():
        if r.status != "open":
            continue
        legs = pd.DataFrame(json.loads(r.legs))
        legs = legs.assign(stake=10.0, status="open", profit=0.0, line=legs.line.fillna(""))
        g, _ = grade_bets(legs, ev)
        if (g.status == "open").any():
            continue
        if (g.status == "lost").any():
            out.at[i, "status"], out.at[i, "profit"] = "lost", -10.0
        else:
            live = g[g.status == "won"]
            dec = float(np.prod([american_to_decimal(o) for o in live.odds])) if len(live) else 1.0
            out.at[i, "status"] = "won" if len(live) else "push"
            out.at[i, "profit"] = round(10 * (dec - 1), 2)
        changed = True
    return out, changed


# ---------------------------------------------------------------------------
# Rest-day predictor
# ---------------------------------------------------------------------------
def rest_risks(model, pg, team, event_id, inj=None):
    """Stars who might sit tonight: second night of a back-to-back, their own history, and the injury report."""
    if pg is None or len(pg) == 0:
        return []
    ev = model["ev"]
    f = fatigue(ev, team, event_id)
    tbl = season_player_table(pg, team)
    if len(tbl) == 0:
        return []
    stars = tbl[(tbl.gp >= 3)].sort_values("min", ascending=False).head(4)
    tg = ev[((ev.home == team) | (ev.away == team)) & (ev.state == "post")].sort_values("start")
    played = pg[pg.team == team].groupby("player_id").event_id.apply(set).to_dict()
    b2b_ids = [e for e in tg.event_id if fatigue(ev, team, e)["b2b"]]
    out = []
    status = {}
    if inj is not None and len(inj):
        for _, r in inj[inj.team == team].iterrows():
            status[str(r.player_id)] = str(r.status)
    for _, s_ in stars.iterrows():
        pid = str(s_.player_id)
        mine = played.get(pid, set())
        n = sum(1 for e in b2b_ids if e in set(pg.event_id) and len(mine) > 0)
        missed = sum(1 for e in b2b_ids if e in set(pg.event_id) and e not in mine)
        base = (missed + 0.12 * 2) / (n + 2)
        stat = status.get(pid, "")
        p = 0.0
        why = []
        if f["b2b"]:
            p = base + (0.05 if s_["min"] >= 34 else 0)
            why.append(f"2nd night of a back-to-back (sat {missed} of {n} this season)")
        if stat:
            low = stat.lower()
            if "out" in low:
                continue                                       # already ruled out
            bump = 0.5 if "doubt" in low else (0.25 if "question" in low else 0.15 if "day" in low else 0.1)
            p = max(p, 0.1) + bump
            why.append(f"listed {stat}")
        if p >= 0.15:
            out.append(dict(player=s_["name"], team=team, prob=min(p, 0.95), why="; ".join(why), min=s_["min"]))
    return out


# ---------------------------------------------------------------------------
# Awards (fun model from real season stats)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=86400, show_spinner=False)
def rookie_ids():
    ids = set()
    for t in ABBRS:
        try:
            ids |= set(fetch_roster(t).query("exp == 0").player_id)
        except Exception:
            pass
    return ids


def awards_tables(model, pg):
    tab = season_player_table(pg)
    if len(tab) == 0:
        return {}
    r = model["ratings"]
    gp_team = r.gp.clip(lower=1)
    progress = float(min(gp_team.mean() / 82, 1))
    tab["win%"] = tab.team.map(r.w / gp_team)
    tab["team_def"] = tab.team.map(-r.de)
    d = pg.copy()
    if "starter" in d:
        d["starter"] = d.starter.astype(str).str.lower().isin(["true", "1", "1.0"])
        tab["start_rate"] = tab.player_id.map(d.groupby("player_id").starter.mean()).fillna(1.0)
    else:
        tab["start_rate"] = 1.0
    min_gp = max(3, int(0.4 * gp_team.mean()))
    el = tab[tab.gp >= min_gp].copy()
    out = {}

    def odds(df, score_col, temp):
        z = (df[score_col] - df[score_col].max()) / temp
        p = np.exp(z); p = p / p.sum()
        return (100 * p).round(1)
    temp = 2.0 + 6.0 * (1 - progress)
    m = el.copy()
    m["score"] = (m.pts + 1.1 * m.reb + 1.5 * m.ast + 2 * (m.stl + m.blk) - m.tov) * (0.6 + 0.8 * m["win%"])
    m = m.sort_values("score", ascending=False).head(12)
    m["Odds %"] = odds(m, "score", temp)
    out["MVP"] = m
    dp = el.copy()
    dp["score"] = 2.2 * (dp.stl + dp.blk) + 0.35 * dp.reb + 0.9 * dp.team_def + 0.05 * dp["min"]
    dp = dp.sort_values("score", ascending=False).head(12)
    dp["Odds %"] = odds(dp, "score", temp * 0.5)
    out["Defensive Player"] = dp
    sm = el[el.start_rate < 0.4].copy()
    if len(sm):
        sm["score"] = sm.pts + 0.5 * sm.reb + 0.7 * sm.ast + 3 * sm["win%"]
        sm = sm.sort_values("score", ascending=False).head(12)
        sm["Odds %"] = odds(sm, "score", temp * 0.6)
        out["Sixth Man"] = sm
    try:
        rk = rookie_ids() if not model["demo"] else set(tab.sort_values("min").player_id.head(40))
    except Exception:
        rk = set()
    ro = el[el.player_id.isin(rk)].copy()
    if len(ro):
        ro["score"] = ro.pts + 1.0 * ro.reb + 1.3 * ro.ast + 1.5 * (ro.stl + ro.blk) - 0.8 * ro.tov
        ro = ro.sort_values("score", ascending=False).head(12)
        ro["Odds %"] = odds(ro, "score", temp * 0.7)
        out["Rookie of the Year"] = ro
    return out


# ---------------------------------------------------------------------------
# Trade machine
# ---------------------------------------------------------------------------
def player_impact(row):
    """Points of margin per game a player is worth above a replacement player."""
    if row["min"] <= 0:
        return 0.0
    per_min = player_value_per_game(row) / row["min"]
    return max(per_min - 0.45, 0) * row["min"] * 0.28


def traded_model(model, moves):
    """moves: list of (player_row, from_team, to_team). Returns a model copy with adjusted ratings."""
    m = dict(model)
    r = model["ratings"].copy()
    for row, a, b in moves:
        val = player_impact(row)
        r.loc[a, "off"] -= val * 100 / r.loc[a, "pace"]
        r.loc[b, "off"] += 0.85 * val * 100 / r.loc[b, "pace"]
    r["net"] = r.off - r.de
    m["ratings"] = r
    return m


# ---------------------------------------------------------------------------
# Live games
# ---------------------------------------------------------------------------
@st.cache_data(ttl=15, show_spinner=False)
def fetch_live(d):
    return pd.DataFrame(parse_events(http_json(f"{ESPN}/scoreboard", {"dates": f"{d:%Y%m%d}"})))


def frac_left(period, clock):
    per = int(period or 1)
    left = _clock_left(clock)
    if per > 4:
        return max(left / 2880, 0.001)
    return max(((4 - per) * 720 + left) / 2880, 0.0)


def live_probs(margin, total, fl, mu, exp_total):
    """Home win chance + spread/total models from the live score and time left."""
    sd_m = MARGIN_SD * math.sqrt(max(fl, 1e-4)) + 1.5      # late-game fouling & threes keep it a bit more open
    sd_t = 17.5 * math.sqrt(max(fl, 1e-4)) + 2.0
    mean_m = margin + mu * fl
    mean_t = total + exp_total * fl
    return dict(win=phi(mean_m / sd_m), mean_m=mean_m, sd_m=sd_m, mean_t=mean_t, sd_t=sd_t)


# ---------------------------------------------------------------------------
# Game preview text
# ---------------------------------------------------------------------------
def rank_of(series, team, ascending=False):
    return int(series.rank(ascending=ascending, method="min")[team])


def preview_paragraphs(model, g, pr, fh, fa, pool_h, pool_a, out_h, out_a, inj):
    r = model["ratings"]; h, a = g.home, g.away
    paras = []
    fav = h if pr["win"] >= 0.5 else a
    pf = max(pr["win"], 1 - pr["win"])
    paras.append(f"The {TEAMS[a]['name']} ({r.loc[a, 'w']}-{r.loc[a, 'l']}) visit the {TEAMS[h]['name']} ({r.loc[h, 'w']}-{r.loc[h, 'l']}). "
                 f"The model makes the {nick(fav)} {pf:.0%} favorites and projects {a} {pr['a_pts']:.0f}–{pr['h_pts']:.0f} {h}.")
    oh, oa = rank_of(r.off, h), rank_of(r.off, a)
    dh, da = rank_of(r.de, h, True), rank_of(r.de, a, True)
    ph, pa = rank_of(r.pace, h), rank_of(r.pace, a)
    paras.append(f"Matchup: {nick(h)} offense ranks #{oh} vs the {nick(a)} defense at #{da}; {nick(a)} offense #{oa} vs {nick(h)} defense #{dh}. "
                 f"Pace: {nick(h)} #{ph}, {nick(a)} #{pa} — expect about {pr['pace']:.0f} possessions each and {pr['total']:.0f} total points.")
    sched = []
    for t, f in ((a, fa), (h, fh)):
        if f["notes"]:
            sched.append(f"{nick(t)}: {', '.join(f['notes'])}")
    if sched:
        paras.append("Schedule spot — " + "; ".join(sched) + ".")
    inj_txt = []
    for t, pool, outs in ((a, pool_a, out_a), (h, pool_h, out_h)):
        names = list(pool[pool.player_id.isin(outs)].name) if len(pool) else []
        if names:
            inj_txt.append(f"{nick(t)} without {', '.join(names)}")
    if inj_txt:
        paras.append("Injuries: " + "; ".join(inj_txt) + ".")
    watch = []
    for t, pool in ((a, pool_a), (h, pool_h)):
        if len(pool):
            top = pool.sort_values("pts", ascending=False).iloc[0]
            watch.append(f"{top['name']} ({top.pts:.1f} pts lately) for {nick(t)}")
    if watch:
        paras.append("Players to watch: " + " and ".join(watch) + ".")
    if pd.notna(g.mkt_spread):
        e = pr["margin"] + g.mkt_spread
        side = h if e > 0 else a
        line = g.mkt_spread if side == h else -g.mkt_spread
        ang = f"Betting angle: the market has {h} {g.mkt_spread:+g}; the model has it {h} {-pr['margin']:+.1f}"
        ang += f", so it leans {side} {line:+g} ({abs(e):.1f} pts of value)." if abs(e) >= 1 else ", basically the same — no strong lean."
        if pd.notna(g.mkt_total):
            d = pr["total"] - g.mkt_total
            ang += f" Total {g.mkt_total:g}: model {pr['total']:.1f} ({'Over' if d > 0 else 'Under'} lean)." if abs(d) >= 2 else ""
        paras.append(ang)
    return paras


# ===========================================================================
#                                   THE APP
# ===========================================================================
import plotly.graph_objects as go
import plotly.express as px

CSS = """
<style>
.block-container{padding-top:1.2rem;max-width:1250px}
.card{background:#141b2a;border:1px solid #232d42;border-radius:14px;padding:12px 14px;margin-bottom:10px}
.gcard{border-radius:14px;padding:12px 14px;margin-bottom:6px;border:1px solid #232d42;background:#121826}
.trow{display:flex;align-items:center;gap:10px;margin:3px 0}
.trow img{width:34px;height:34px}
.tname{font-weight:700;font-size:1.05rem}
.muted{color:#93a0ba;font-size:.85rem}
.pill{display:inline-block;padding:2px 8px;border-radius:999px;font-size:.75rem;margin:2px 4px 2px 0;background:#232d42;color:#cfd6e6}
.pill.good{background:#123d2a;color:#7ff0b0}.pill.bad{background:#40171c;color:#ff9aa5}.pill.gold{background:#3d3112;color:#ffd34d}
.big{font-size:1.6rem;font-weight:800}
.bar{height:8px;border-radius:6px;background:#232d42;overflow:hidden;display:flex}
.pick{border-left:5px solid #ffd34d}
@media (max-width:640px){.big{font-size:1.25rem}.trow img{width:28px;height:28px}}
</style>
"""

PLOT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=40, b=10))


def model_now():
    return build_model(season_for(today_et()))


def demo_banner(model):
    if model["demo"]:
        st.warning("⚠️ Couldn't load ESPN data, so this is a **demo league** with made-up results and players.", icon="🛰️")
        err = st.session_state.get("espn_error")
        if err:
            st.caption(f"What went wrong: `{err}`")
        if st.button("🔄 Try ESPN again"):
            st.cache_data.clear()
            st.session_state.pop("espn_error", None)
            st.rerun()


def tlogo(abbr, size=34):
    return f'<img src="{logo_url(abbr)}" width="{size}" height="{size}" style="vertical-align:middle">'


def team_line(abbr, extra=""):
    return f'<div class="trow">{tlogo(abbr)}<span class="tname">{TEAMS[abbr]["name"]}</span>{extra}</div>'


def prob_bar(p_away, a, h):
    return (f'<div class="bar"><div style="width:{p_away*100:.1f}%;background:{TEAMS[a]["c1"]}"></div>'
            f'<div style="width:{(1-p_away)*100:.1f}%;background:{TEAMS[h]["c1"]}"></div></div>')


def games_on(model, d):
    ev = model["ev"]
    g = ev[ev.date == d].copy()
    if not model["demo"] and abs((d - today_et()).days) <= 1:
        try:
            fresh = fetch_day(d)
            if len(fresh):
                fresh = fresh.set_index("event_id")
                for c in ["state", "home_pts", "away_pts", "status_text", "mkt_spread", "mkt_total", "ml_home",
                          "ml_away", "h_record", "a_record"]:
                    if c in fresh:
                        upd = g.event_id.map(fresh[c])
                        g[c] = upd.where(upd.notna(), g[c] if c in g else None)
        except Exception:
            pass
    return g.sort_values("start").reset_index(drop=True)


@st.cache_data(ttl=1800, show_spinner=False)
def _injuries_safe(demo):
    if demo:
        return pd.DataFrame(columns=["team", "player_id", "name", "status", "note"])
    try:
        return fetch_injuries()
    except Exception:
        return pd.DataFrame(columns=["team", "player_id", "name", "status", "note"])


def demo_player_games(model):
    rows = []
    ev = model["ev"]
    rng = np.random.default_rng(5)
    for _, g in ev[ev.state == "post"].iterrows():
        for t in (g.home, g.away):
            for _, p in demo_players(t).iterrows():
                f = rng.normal(1, 0.25)
                rows.append(dict(event_id=g.event_id, date=str(g.date), team=t, player_id=p.player_id, name=p["name"],
                                 min=p["min"], pts=max(0, round(p.pts * f)), reb=max(0, round(p.reb * rng.normal(1, .3))),
                                 ast=max(0, round(p.ast * rng.normal(1, .3))), fg3m=max(0, round(p.fg3m * rng.normal(1, .5))),
                                 stl=rng.poisson(p.stl), blk=rng.poisson(p.blk), tov=rng.poisson(p.tov)))
    return pd.DataFrame(rows)


def get_player_games(model):
    return season_data(model, "player_games.csv")


def slate_predictions(model, d):
    games = games_on(model, d)
    if len(games) == 0:
        return games
    inj = _injuries_safe(model["demo"]) if d >= today_et() else None
    pen = slate_injury_penalties(model, inj, get_player_games(model)) if inj is not None else None
    return predict_slate(model, games, pen)


def date_picker(key, label="Date"):
    return st.date_input(label, value=st.session_state.get(key + "_v", today_et()), key=key)


# ------------------------------- Tonight's slate ---------------------------
def page_slate():
    model = model_now(); demo_banner(model)
    st.title("🏀 Tonight's Slate")
    d = date_picker("slate_date")
    pred = slate_predictions(model, d)
    if len(pred) == 0:
        st.info("No NBA games on this date. Try another day.")
        return

    pk = picks_of_day(pred[pred.state == "pre"] if (pred.state == "pre").any() else pred)
    st.subheader("⭐ Picks of the day")
    c1, c2, c3 = st.columns(3)
    if "lock" in pk:
        r = pk["lock"]; t = r.pick; p = max(r.home_win, 1 - r.home_win)
        c1.markdown(f'<div class="card pick"><div class="muted">🔒 LOCK</div>{team_line(t)}'
                    f'<div class="big">{p:.0%}</div><div class="muted">{r.away} @ {r.home}</div></div>', unsafe_allow_html=True)
    if "upset" in pk:
        r, t, p = pk["upset"]
        c2.markdown(f'<div class="card pick"><div class="muted">🚨 UPSET ALERT</div>{team_line(t)}'
                    f'<div class="big">{p:.0%}</div><div class="muted">Model likes the underdog more than the market</div></div>',
                    unsafe_allow_html=True)
    else:
        c2.markdown('<div class="card"><div class="muted">🚨 UPSET ALERT</div>No underdog the model really likes today.</div>',
                    unsafe_allow_html=True)
    if "coin" in pk:
        r = pk["coin"]
        c3.markdown(f'<div class="card pick"><div class="muted">🪙 COIN FLIP</div>'
                    f'<div class="trow">{tlogo(r.away)} vs {tlogo(r.home)}</div>'
                    f'<div class="big">{r.home_win:.0%} {r.home}</div><div class="muted">Closest game on the board</div></div>',
                    unsafe_allow_html=True)

    preds = grade_predictions(load_table("predictions.csv"), model["ev"])
    if len(preds) and preds.final.any():
        f = preds[preds.final]
        ats = f.ats.value_counts()
        st.caption(f"📈 Model record: **{int(f.correct.sum())}-{int((~f.correct.astype(bool)).sum())}** straight up "
                   f"({f.correct.mean():.0%}) · ATS **{ats.get('win', 0)}-{ats.get('loss', 0)}-{ats.get('push', 0)}**")

    pg_slate = season_data(model, "player_games.csv")
    inj_slate = _injuries_safe(model["demo"])
    st.subheader(f"Games · {d:%a %b %d}")
    cols = st.columns(2)
    for i, r in pred.iterrows():
        h, a = r.home, r.away
        status = r.status_text or ""
        if r.state != "pre" and pd.notna(r.home_pts):
            score = f" <b>{int(r.away_pts)}</b>", f" <b>{int(r.home_pts)}</b>"
        else:
            score = ("", "")
        mk = []
        if pd.notna(r.mkt_spread):
            mk.append(f"Line {h} {r.mkt_spread:+.1f}")
        if pd.notna(r.mkt_total):
            mk.append(f"O/U {r.mkt_total:.1f}")
        edge = ""
        if pd.notna(r.mkt_spread):
            e = r.model_margin + r.mkt_spread
            if abs(e) >= 2:
                edge = f'<span class="pill good">Value: {(h if e > 0 else a)} ATS ({abs(e):.1f} pts)</span>'
        notes = "".join(f'<span class="pill bad">{a}: {n}</span>' for n in r.fat_a["notes"] if "back" in n or "3 games" in n or "road" in n)
        notes += "".join(f'<span class="pill bad">{h}: {n}</span>' for n in r.fat_h["notes"] if "back" in n or "3 games" in n or "road" in n)
        for t, v in ((a, r.inj_a), (h, r.inj_h)):
            if v >= 1:
                notes += f'<span class="pill bad">{t} injuries −{v:.1f}</span>'
        if r.state == "pre":
            for rk in rest_risks(model, pg_slate, a, r.event_id, inj_slate) + rest_risks(model, pg_slate, h, r.event_id, inj_slate):
                notes += f'<span class="pill gold">😴 {esc(_short(rk["player"]))} {rk["prob"]:.0%} to sit</span>'
        rec_a = f' <span class="muted">{r.get("a_record") or ""}</span>' if isinstance(r.get("a_record"), str) else ""
        rec_h = f' <span class="muted">{r.get("h_record") or ""}</span>' if isinstance(r.get("h_record"), str) else ""
        html = (f'<div class="gcard" style="border-top:4px solid {TEAMS[h]["c1"]}">'
                f'<div class="muted">{status}</div>'
                f'{team_line(a, rec_a + score[0] + f"<span style=margin-left:auto class=big>{1-r.home_win:.0%}</span>")}'
                f'{team_line(h, rec_h + score[1] + f"<span style=margin-left:auto class=big>{r.home_win:.0%}</span>")}'
                f'{prob_bar(1-r.home_win, a, h)}'
                f'<div class="muted" style="margin-top:6px">Sim: {a} {r.proj_away:.0f} – {r.proj_home:.0f} {h} · '
                f'Model {h} {-r.model_margin:+.1f}, total {r.model_total:.1f}'
                f'{" · " + " · ".join(mk) if mk else ""}</div>{edge}{notes}</div>')
        with cols[i % 2]:
            st.markdown(html, unsafe_allow_html=True)
            if r.state == "post" and not model["demo"]:
                if st.button("📰 Read the recap", key=f"rc_{r.event_id}", width="stretch", type="primary"):
                    open_recap(r.event_id, d)
            elif st.button("Open in Game Center →", key=f"gc_{r.event_id}", width="stretch"):
                st.session_state.gc_event = r.event_id
                st.session_state.gc_date_v = d
                st.switch_page(PAGES["gc"])

    if (pred.state == "pre").any() and st.button("💾 Save today's predictions to the tracker"):
        n = save_predictions(pred)
        st.success(f"Saved {n} predictions.")


def save_predictions(pred):
    pre = pred[pred.state == "pre"]
    if len(pre) == 0:
        return 0
    old = load_table("predictions.csv")
    new = pd.DataFrame(dict(date=pre.date.astype(str), event_id=pre.event_id.astype(str), home=pre.home, away=pre.away,
                            home_win=pre.home_win.round(4), proj_home=pre.proj_home.round(1), proj_away=pre.proj_away.round(1),
                            model_margin=pre.model_margin.round(2), model_total=pre.model_total.round(1),
                            mkt_spread=pre.mkt_spread, mkt_total=pre.mkt_total, pick=pre.pick,
                            saved_at=dt.datetime.now(ET).strftime("%Y-%m-%d %H:%M")))
    old = old[~old.event_id.astype(str).isin(new.event_id)] if len(old) else old
    save_table("predictions.csv", pd.concat([old, new], ignore_index=True), "save predictions")
    return len(new)


# ------------------------------- Game Center --------------------------------
def run_game(model, g, out_h, out_a, lab, n):
    h, a = g.home, g.away
    fh, fa = fatigue(model["ev"], h, g.event_id), fatigue(model["ev"], a, g.event_id)
    for f, key in ((fh, "rest_h"), (fa, "rest_a")):
        if lab[key] == "Back-to-back":
            f["pts"] = -1.8
        elif lab[key] == "Fully rested":
            f["pts"] = 0.4
    pool_h, pool_a = get_pool(model, h), get_pool(model, a)
    if len(pool_h) == 0:
        pool_h = demo_players(h)
    if len(pool_a) == 0:
        pool_a = demo_players(a)
    ih, ia = injury_penalty(pool_h, out_h), injury_penalty(pool_a, out_a)
    pr = project(model, h, a, fh["pts"], fa["pts"], lab["neutral"] or bool(g.get("neutral", False)), ih, ia,
                 lab["boost_h"], lab["boost_a"], lab["pace"])
    seed = int(str(g.event_id)[-6:]) if str(g.event_id)[-6:].isdigit() else 1
    sim = sim_game(pr["h_ortg"], pr["a_ortg"], pr["pace"], n=n, seed=seed)
    ph, stats_h = sim_players(allot_minutes(pool_h, out_h), sim["h"], seed + 1)
    pa, stats_a = sim_players(allot_minutes(pool_a, out_a), sim["a"], seed + 2)
    return dict(pr=pr, sim=sim, fh=fh, fa=fa, ih=ih, ia=ia, ph=ph, pa=pa, sh=stats_h, sa=stats_a, pool_h=pool_h, pool_a=pool_a)


def page_game_center():
    model = model_now(); demo_banner(model)
    st.title("🎮 Game Center")
    c1, c2 = st.columns([1, 2])
    with c1:
        d = date_picker("gc_date")
    games = games_on(model, d)
    if len(games) == 0:
        st.info("No games on this date.")
        return
    labels = {r.event_id: f"{r.away} @ {r.home} · {r.status_text}" for _, r in games.iterrows()}
    ids = list(labels)
    default = ids.index(st.session_state.get("gc_event")) if st.session_state.get("gc_event") in ids else 0
    with c2:
        eid = st.selectbox("Game", ids, index=default, format_func=lambda x: labels[x])
    st.session_state.gc_event = eid
    g = games[games.event_id == eid].iloc[0]
    h, a = g.home, g.away

    inj = _injuries_safe(model["demo"])
    pool_h, pool_a = get_pool(model, h), get_pool(model, a)
    with st.expander("🧪 What-if lab · lineups, injuries, rest & more", expanded=False):
        cc = st.columns(2)
        outs = {}
        for col, t, pool in ((cc[0], a, pool_a), (cc[1], h, pool_h)):
            with col:
                st.markdown(team_line(t), unsafe_allow_html=True)
                ti = inj[inj.team == t]
                if len(ti):
                    st.caption(" · ".join(f"**{r['name']}** ({r.status})" for _, r in ti.iterrows()))
                names = dict(zip(pool.player_id, pool.name)) if len(pool) else {}
                default_out = [pid for pid in names if pid in set(ti[ti.status.str.lower().str.contains("out", na=False)].player_id)]
                outs[t] = st.multiselect(f"{t} players OUT", list(names), default=default_out,
                                         format_func=lambda x, n=names: n.get(x, x), key=f"out_{eid}_{t}")
        l1, l2, l3 = st.columns(3)
        lab = dict(
            neutral=l1.checkbox("Neutral court", False, key=f"neu_{eid}"),
            rest_a=l1.selectbox(f"{a} rest", ["Auto", "Back-to-back", "Fully rested"], key=f"ra_{eid}"),
            rest_h=l1.selectbox(f"{h} rest", ["Auto", "Back-to-back", "Fully rested"], key=f"rh_{eid}"),
            boost_a=l2.slider(f"{a} hot/cold (pts per 100)", -8.0, 8.0, 0.0, 0.5, key=f"ba_{eid}"),
            boost_h=l2.slider(f"{h} hot/cold (pts per 100)", -8.0, 8.0, 0.0, 0.5, key=f"bh_{eid}"),
            pace=l3.slider("Pace change (possessions)", -8.0, 8.0, 0.0, 0.5, key=f"pc_{eid}"))
        n = l3.select_slider("Simulations", [2000, 5000, 10000, 20000], value=10000, key=f"n_{eid}")
    res = run_game(model, g, outs[h], outs[a], lab, n)
    pr, sim = res["pr"], res["sim"]
    hw = float((sim["h"] > sim["a"]).mean())
    best, idx, cnt = most_common_score(sim)

    st.markdown(
        f'<div class="card" style="border-top:4px solid {TEAMS[h]["c1"]}">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">'
        f'<div style="text-align:center">{tlogo(a,64)}<div class="tname">{a}</div><div class="big">{1-hw:.0%}</div></div>'
        f'<div style="text-align:center"><div class="muted">{g.status_text}</div>'
        f'<div class="big">{a} {best[1]} – {best[0]} {h}</div><div class="muted">most common final score</div></div>'
        f'<div style="text-align:center">{tlogo(h,64)}<div class="tname">{h}</div><div class="big">{hw:.0%}</div></div>'
        f'</div><div style="margin-top:8px">{prob_bar(1-hw, a, h)}</div></div>', unsafe_allow_html=True)

    t0, t1, t2, t3, t4 = st.tabs(["📝 Preview", "📊 Prediction", "🏀 Animation", "📋 Box score", "🎯 Props & Parlay"])
    with t0:
        for ptxt in preview_paragraphs(model, g, pr, res["fh"], res["fa"], res["pool_h"], res["pool_a"], outs[h], outs[a], inj):
            st.markdown(ptxt)
        pg_ = season_data(model, "player_games.csv")
        risks = rest_risks(model, pg_, a, g.event_id, inj) + rest_risks(model, pg_, h, g.event_id, inj)
        if risks and g.state == "pre":
            st.markdown("**😴 Might sit tonight**")
            for rk in risks:
                st.markdown(f"- **{rk['player']}** ({rk['team']}) — {rk['prob']:.0%} chance to sit · {rk['why']}")
            st.caption("Rest odds come from each star's own history on back-to-backs this season plus the injury report. "
                       "Untick them in the What-if lab above to see the line without them.")
    with t1:
        m = sim["h"] - sim["a"]; tot = sim["h"] + sim["a"]
        k = st.columns(4)
        k[0].metric("Model spread", f"{h} {-m.mean():+.1f}", None if pd.isna(g.mkt_spread) else f"market {g.mkt_spread:+.1f}", delta_color="off")
        k[1].metric("Model total", f"{tot.mean():.1f}", None if pd.isna(g.mkt_total) else f"market {g.mkt_total:.1f}", delta_color="off")
        k[2].metric("Avg score", f"{sim['a'].mean():.0f}–{sim['h'].mean():.0f}")
        k[3].metric("Overtime chance", f"{(sim['n_ot'] > 0).mean():.1%}")
        vc = pd.Series(m).value_counts().sort_index()
        fig = go.Figure(go.Bar(x=vc.index, y=vc.values / len(m) * 100,
                               marker_color=[TEAMS[h]["c1"] if x > 0 else TEAMS[a]["c1"] for x in vc.index]))
        if pd.notna(g.mkt_spread):
            fig.add_vline(x=-g.mkt_spread, line_dash="dash", line_color="#ffd34d", annotation_text="market line")
        fig.update_layout(title=f"Final margin ({h} minus {a})", xaxis_title="points", yaxis_title="% of sims", **PLOT, height=320)
        st.plotly_chart(fig, width="stretch")
        qd = pd.DataFrame({"Q1": [sim["aq"][:, 0].mean(), sim["hq"][:, 0].mean()], "Q2": [sim["aq"][:, 1].mean(), sim["hq"][:, 1].mean()],
                           "Q3": [sim["aq"][:, 2].mean(), sim["hq"][:, 2].mean()], "Q4": [sim["aq"][:, 3].mean(), sim["hq"][:, 3].mean()],
                           "Final": [sim["a"].mean(), sim["h"].mean()]}, index=[a, h]).round(1)
        st.markdown("**Average points by quarter**")
        st.dataframe(qd, width="stretch")
        c = st.columns(2)
        for col, t, f, inj_pts in ((c[0], a, res["fa"], res["ia"]), (c[1], h, res["fh"], res["ih"])):
            col.markdown(f"**{t} schedule spot:** " + (", ".join(f["notes"]) or "normal rest") +
                         f" → {f['pts']:+.1f} pts" + (f" · injuries −{inj_pts:.1f} pts" if inj_pts else ""))
        r = model["ratings"]
        st.caption(f"Ratings — {a}: off {r.loc[a,'off']:+.1f}, def {r.loc[a,'de']:+.1f}, pace {r.loc[a,'pace']:.1f} · "
                   f"{h}: off {r.loc[h,'off']:+.1f}, def {r.loc[h,'de']:+.1f}, pace {r.loc[h,'pace']:.1f} "
                   f"(per 100 possessions vs league average; lower defense is better)")
    with t2:
        st.caption(f"This is the single most common final score across {n:,} sims (it came up {cnt} times). "
                   "Press a quarter button to jump ahead.")
        events, teams = build_pbp(sim, idx, res["ph"], res["pa"], model["styles"].loc[h], model["styles"].loc[a], pr["margin"],
                                  seed=idx + 3)
        box = pbp_box(events, teams)
        top = box.sort_values("GS", ascending=False).head(3)
        stars = [f"{(h if s == 'H' else a)} {p}: {pt} pts, {rb} reb, {asst} ast" for s, p, pt, rb, asst in
                 zip(top.side, top.Player, top.PTS, top.REB, top.AST)]
        render_animation(events, teams, h, a, pr["win"], stars, n)
        wp = pd.DataFrame([dict(t=(min(e["q"], 4) - 1) * 12 + (12 - e["clock"] / 60) if e["q"] <= 4 else 48 + (e["q"] - 4) * 5 - e["clock"] / 60,
                                wp=e["wp"]) for e in events])
        fig = go.Figure(go.Scatter(x=wp.t, y=wp.wp * 100, mode="lines", line=dict(color=TEAMS[h]["c1"] if TEAMS[h]["c1"] != "#000000" else "#ccc", width=3),
                                   fill="tozeroy"))
        fig.update_layout(title=f"{h} win probability during the game", xaxis_title="minute", yaxis=dict(range=[0, 100], title="%"),
                          **PLOT, height=280)
        st.plotly_chart(fig, width="stretch")
        c = st.columns(2)
        for col, s, t in ((c[0], "A", a), (c[1], "H", h)):
            b = box[(box.side == s) & ((box.PTS + box.REB + box.AST) > 0)].drop(columns=["side", "idx", "GS"])
            col.markdown(f"**{t} box score (animated game)**")
            col.dataframe(b.sort_values("PTS", ascending=False), hide_index=True, width="stretch")
    with t3:
        st.caption("Average stats across every simulation (minutes adjust for who's out).")
        c = st.columns(2)
        for col, t, p, stt in ((c[0], a, res["pa"], res["sa"]), (c[1], h, res["ph"], res["sh"])):
            col.markdown(team_line(t), unsafe_allow_html=True)
            col.dataframe(projected_box(p, stt).round(1), hide_index=True, width="stretch")
    with t4:
        props_and_parlay(model, g, res)


STAT_NAMES = {"pts": "Points", "reb": "Rebounds", "ast": "Assists", "fg3m": "3-pointers", "pra": "Pts+Reb+Ast"}
ODDS_MARKET = {"player_points": "pts", "player_rebounds": "reb", "player_assists": "ast", "player_threes": "fg3m"}


def props_and_parlay(model, g, res):
    h, a = g.home, g.away
    players = [("H", i, r["name"]) for i, r in res["ph"].iterrows()] + [("A", i, r["name"]) for i, r in res["pa"].iterrows()]

    def arr(side, i, stat):
        return (res["sh"] if side == "H" else res["sa"])[stat][:, i]

    st.markdown("#### 🎯 Player props")
    st.caption("Tick **Log** on any prop you like, change the side, line or odds if your sportsbook is different, then press the button.")
    pid = {("H", i): r.player_id for i, r in res["ph"].iterrows()}
    pid.update({("A", i): r.player_id for i, r in res["pa"].iterrows()})
    rows = []
    for side, i, nm in players:
        for s_ in ["pts", "reb", "ast", "fg3m"]:
            v = arr(side, i, s_)
            line = math.floor(np.median(v)) + 0.5
            po = (v > line).mean()
            rows.append(dict(Log=False, Player=nm, Team=h if side == "H" else a, Stat=STAT_NAMES[s_], Avg=round(v.mean(), 1),
                             Side="Over" if po >= 0.5 else "Under", Line=line, Odds=-110,
                             **{"Model %": round(max(po, 1 - po) * 100)}, _side=side, _i=i, _stat=s_))
    pt = pd.DataFrame(rows)
    stat_f = st.segmented_control("Stat", list(STAT_NAMES.values())[:4], default="Points", key="propstat") or "Points"
    view = pt[pt.Stat == stat_f].sort_values("Avg", ascending=False)
    ed = st.data_editor(view, hide_index=True, width="stretch", key=f"props_{g.event_id}_{stat_f}",
                        column_order=["Log", "Player", "Team", "Avg", "Side", "Line", "Odds", "Model %"],
                        disabled=["Player", "Team", "Avg", "Model %"],
                        column_config={"Log": st.column_config.CheckboxColumn(width="small"),
                                       "Side": st.column_config.SelectboxColumn(options=["Over", "Under"]),
                                       "Line": st.column_config.NumberColumn(step=0.5),
                                       "Odds": st.column_config.NumberColumn(step=5, format="%d"),
                                       "Model %": st.column_config.NumberColumn(format="%d%%")})
    pick_props = []
    for _, r in ed[ed.Log].iterrows():
        v = arr(r._side, r._i, r._stat)
        pr_ = float((v > r.Line).mean() if r.Side == "Over" else (v < r.Line).mean())
        pick_props.append(dict(date=str(g.date), event_id=str(g.event_id), game=f"{a} @ {h}", kind="Player prop",
                               pick=f"{r.Player} {r.Side} {r.Line:g} {STAT_NAMES[r._stat].lower()}", line=r.Line,
                               odds=float(r.Odds), model_prob=round(pr_, 4),
                               detail=f"{pid[(r._side, r._i)]}|{r._stat}|{r.Side}"))
    quick_log_button(pick_props, "props")

    key = st.session_state.get("odds_key") or secret("ODDS_API_KEY")
    if key and not model["demo"]:
        skey = f"book_props_{g.event_id}"
        if st.button("📥 Load sportsbook prop lines (uses Odds API credits)"):
            try:
                og = odds_api_games(key)
                og = og[(og.home == h) & (og.away == a)]
                st.session_state[skey] = odds_api_props(key, og.odds_id.iloc[0]) if len(og) else pd.DataFrame()
                if len(og) == 0:
                    st.warning("The Odds API doesn't list this game yet.")
            except Exception as e:
                st.error(f"Couldn't load props: {e}")
        pp = st.session_state.get(skey)
        if pp is not None and len(pp):
            name_map = {nm.lower(): (side, i) for side, i, nm in players}
            out = []
            for _, r in pp.iterrows():
                hit = name_map.get(str(r.player).lower())
                stat = ODDS_MARKET.get(r.market)
                if not hit or not stat or pd.isna(r.line):
                    continue
                v = arr(hit[0], hit[1], stat)
                p = float((v > r.line).mean() if r.side == "Over" else (v < r.line).mean())
                ev_ = p * american_to_decimal(r.price) - 1
                out.append(dict(Log=False, Player=r.player, Stat=STAT_NAMES[stat], Side=r.side, Line=r.line, Book=r.book,
                                Odds=int(r.price), **{"Model %": round(p * 100), "EV %": round(ev_ * 100, 1)},
                                _pid=pid[hit], _stat=stat, _p=p))
            if out:
                st.markdown("**Sportsbook props vs the model** (best value first)")
                bdf = pd.DataFrame(out).sort_values("EV %", ascending=False)
                bed = st.data_editor(bdf, hide_index=True, width="stretch", key=f"bookprops_{g.event_id}",
                                     column_order=["Log", "Player", "Stat", "Side", "Line", "Book", "Odds", "Model %", "EV %"],
                                     disabled=["Player", "Stat", "Side", "Line", "Book", "Odds", "Model %", "EV %"],
                                     column_config={"Log": st.column_config.CheckboxColumn(width="small"),
                                                    "Model %": st.column_config.NumberColumn(format="%d%%"),
                                                    "EV %": st.column_config.NumberColumn(format="%+.1f%%")})
                quick_log_button([dict(date=str(g.date), event_id=str(g.event_id), game=f"{a} @ {h}", kind="Player prop",
                                       pick=f"{r.Player} {r.Side} {r.Line:g} {r.Stat.lower()} ({r.Book})", line=r.Line,
                                       odds=float(r.Odds), model_prob=round(r._p, 4), detail=f"{r._pid}|{r._stat}|{r.Side}")
                                  for _, r in bed[bed.Log].iterrows()], "bookprops")
            else:
                st.info("No prop lines matched these players yet.")
    else:
        st.caption("Add a free The Odds API key on the Betting page to pull real sportsbook prop lines here.")

    st.markdown("#### 🧩 Same-game parlay builder")
    st.caption("Every leg is checked against the **same** simulated games, so legs that go together (a star going off + his team covering) are priced correctly.")
    sim = res["sim"]
    n_legs = st.number_input("Number of legs", 1, 6, 2, key="sgp_n")
    mask = np.ones(len(sim["h"]), bool)
    indep = 1.0
    desc = []
    for k in range(int(n_legs)):
        c = st.columns([1.2, 1.6, 1, 1])
        kind = c[0].selectbox("Leg", ["Moneyline", "Spread", "Total", "Player prop"], key=f"sgp_k{k}")
        if kind == "Moneyline":
            t = c[1].selectbox("Team", [a, h], key=f"sgp_t{k}")
            leg = sim["h"] > sim["a"] if t == h else sim["a"] > sim["h"]
            desc.append(f"{t} ML")
        elif kind == "Spread":
            t = c[1].selectbox("Team", [a, h], key=f"sgp_t{k}")
            dflt = float(g.mkt_spread if t == h else -g.mkt_spread) if pd.notna(g.mkt_spread) else -3.5
            line = c[2].number_input("Line", value=dflt, step=0.5, key=f"sgp_l{k}")
            mg = (sim["h"] - sim["a"]) if t == h else (sim["a"] - sim["h"])
            leg = mg + line > 0
            desc.append(f"{t} {line:+.1f}")
        elif kind == "Total":
            side = c[1].selectbox("Side", ["Over", "Under"], key=f"sgp_t{k}")
            line = c[2].number_input("Line", value=float(g.mkt_total) if pd.notna(g.mkt_total) else 225.5, step=0.5, key=f"sgp_l{k}")
            tot = sim["h"] + sim["a"]
            leg = tot > line if side == "Over" else tot < line
            desc.append(f"{side} {line}")
        else:
            pi = c[1].selectbox("Player", range(len(players)), format_func=lambda j: players[j][2], key=f"sgp_p{k}")
            stat = c[2].selectbox("Stat", list(STAT_NAMES), format_func=STAT_NAMES.get, key=f"sgp_s{k}")
            side, i, nm = players[pi]
            v = arr(side, i, stat)
            line = c[3].number_input("Over line", value=float(math.floor(np.median(v)) + 0.5), step=1.0, key=f"sgp_l{k}")
            leg = v > line
            desc.append(f"{nm} {line}+ {STAT_NAMES[stat].lower()}")
        indep *= leg.mean()
        mask &= leg
    p = mask.mean()
    c = st.columns(4)
    c[0].metric("Chance all legs hit", f"{p:.1%}")
    c[1].metric("Fair odds", fmt_odds(prob_to_american(p)) if p > 0 else "—")
    c[2].metric("If legs were unrelated", f"{indep:.1%}")
    book = c[3].text_input("Book's parlay odds", "", placeholder="+450", key="sgp_book")
    if book.strip():
        try:
            ev_ = p * american_to_decimal(book) - 1
            (st.success if ev_ > 0 else st.error)(f"Expected value: {ev_:+.1%} per $1 bet")
            if st.button("➕ Add this parlay to my bet tracker"):
                add_bet(dict(date=str(g.date), event_id=str(g.event_id), game=f"{a} @ {h}", kind="Parlay",
                             pick=" + ".join(desc), line="", odds=float(book), stake=10.0, model_prob=round(p, 4)))
                st.success("Added (stake $10 — change it on the Betting page).")
        except Exception:
            st.warning("Type odds like +450 or -120.")


# ------------------------------- Betting -----------------------------------
def add_bets(new_bets, stake=None):
    """Log several bets in one save. Skips any bet that's already logged. Returns (added, skipped)."""
    bets = load_table("bets.csv")
    def norm(x):
        try:
            x = float(x)
            return f"{x:g}" if np.isfinite(x) else ""
        except (TypeError, ValueError):
            return str(x or "").strip()
    have = set(zip(bets.event_id.astype(str), bets.kind.astype(str), bets.pick.astype(str), bets.line.map(norm))) if len(bets) else set()
    now = dt.datetime.now(ET).strftime("%Y-%m-%d %H:%M")
    rows, skipped = [], 0
    for k, b in enumerate(new_bets):
        b = dict(b)
        sig = (str(b["event_id"]), str(b["kind"]), str(b["pick"]), norm(b.get("line", "")))
        if sig in have:
            skipped += 1
            continue
        have.add(sig)
        if stake is not None:
            b["stake"] = stake
        b.update(id=f"{int(time.time() * 1000)}{k}", placed=now, status="open", profit=0.0)
        rows.append(b)
    if rows:
        save_table("bets.csv", pd.concat([bets, pd.DataFrame(rows)], ignore_index=True), f"log {len(rows)} bets")
    return len(rows), skipped


def add_bet(b):
    add_bets([b])


def quick_log_button(selected, key):
    """Stake box + one button that logs every ticked bet."""
    if not selected:
        return
    c = st.columns([1, 2])
    stake = c[0].number_input("Stake per bet ($)", 1.0, 100000.0, float(st.session_state.get("default_stake", 10.0)),
                              step=5.0, key=f"stake_{key}")
    st.session_state.default_stake = stake
    ev_total = sum(stake * (b["model_prob"] * american_to_decimal(b["odds"]) - 1) for b in selected if b.get("model_prob") not in ("", None))
    if c[1].button(f"➕ Log {len(selected)} selected bet{'s' if len(selected) > 1 else ''} · ${stake * len(selected):,.0f} total · "
                   f"model expects {ev_total:+,.2f}", type="primary", key=f"log_{key}", width="stretch"):
        added, skipped = add_bets(selected, stake)
        st.toast(f"✅ Logged {added} bet{'s' if added != 1 else ''}" + (f" ({skipped} already logged)" if skipped else ""))
        st.session_state.bet_log_msg = f"Logged {added} bet(s)" + (f", skipped {skipped} already in your tracker." if skipped else ".")


def grade_bets(bets, ev):
    if len(bets) == 0:
        return bets, False
    res = ev[ev.state == "post"].set_index("event_id")
    changed = False
    b = bets.copy()
    for i, r in b.iterrows():
        if r.status != "open" or str(r.event_id) not in res.index:
            continue
        if r.kind == "Player prop" and isinstance(r.get("detail"), str) and r.detail.count("|") == 2:
            try:
                pid_, stat_, side_ = r.detail.split("|")
                box = fetch_box(str(r.event_id))
                row = box[box.player_id.astype(str) == pid_]
                if len(row) == 0:
                    out = "void"                      # player didn't play
                else:
                    row = row.iloc[0]
                    val = row.pts + row.reb + row.ast if stat_ == "pra" else row[stat_]
                    line = float(r.line)
                    out = "push" if val == line else ("won" if (val > line) == (side_ == "Over") else "lost")
                stake = float(r.stake)
                b.at[i, "status"] = out
                b.at[i, "profit"] = round(stake * (american_to_decimal(r.odds) - 1), 2) if out == "won" else (-stake if out == "lost" else 0.0)
                changed = True
            except Exception:
                pass
            continue
        if r.kind not in ("Moneyline", "Spread", "Total"):
            continue
        g = res.loc[str(r.event_id)]
        hp, ap = g.home_pts, g.away_pts
        try:
            line = float(r.line) if str(r.line) not in ("", "nan") else 0.0
        except Exception:
            line = 0.0
        if r.kind == "Moneyline":
            won = (hp > ap) == (r.pick == g.home); out = "won" if won else "lost"
        elif r.kind == "Spread":
            mg = (hp - ap) if r.pick == g.home else (ap - hp)
            out = "push" if mg + line == 0 else ("won" if mg + line > 0 else "lost")
        else:
            tot = hp + ap
            out = "push" if tot == line else ("won" if (tot > line) == (r.pick == "Over") else "lost")
        stake = float(r.stake)
        b.at[i, "status"] = out
        b.at[i, "profit"] = round(stake * (american_to_decimal(r.odds) - 1), 2) if out == "won" else (-stake if out == "lost" else 0.0)
        changed = True
    return b, changed


TOTAL_SD = 17.5


def suggested_bets(pred, show_all=False):
    """Spread, total and moneyline bets the model likes for games that haven't started."""
    rows = []
    for _, r in pred[pred.state == "pre"].iterrows():
        game = f"{r.away} @ {r.home}"
        base = dict(Log=False, Game=game, _eid=str(r.event_id), _date=r.date)
        if pd.notna(r.mkt_spread):
            e = r.model_margin + r.mkt_spread                    # >0: model likes home vs the spread
            team, line = (r.home, r.mkt_spread) if e > 0 else (r.away, -r.mkt_spread)
            p = phi(abs(e) / MARGIN_SD)
            if show_all or abs(e) >= 2:
                rows.append(dict(base, Bet="Spread", Pick=f"{team} {line:+g}", Odds=-110, _pick=team, _line=line, _p=p,
                                 Why=f"Model has {team} {abs(e):.1f} pts better than the line"))
        if pd.notna(r.mkt_total):
            diff = r.model_total - r.mkt_total
            side = "Over" if diff > 0 else "Under"
            p = phi(abs(diff) / TOTAL_SD)
            if show_all or abs(diff) >= 4:
                rows.append(dict(base, Bet="Total", Pick=f"{side} {r.mkt_total:g}", Odds=-110, _pick=side, _line=r.mkt_total, _p=p,
                                 Why=f"Model total {r.model_total:.1f} vs {r.mkt_total:g}"))
        if pd.notna(r.ml_home) and pd.notna(r.ml_away):
            ih, ia = american_to_prob(r.ml_home), american_to_prob(r.ml_away)
            nh = ih / (ih + ia)
            for team, p, ml, mk in ((r.home, r.home_win, r.ml_home, nh), (r.away, 1 - r.home_win, r.ml_away, 1 - nh)):
                if (show_all and p >= 0.5) or p - mk >= 0.03:
                    rows.append(dict(base, Bet="Moneyline", Pick=f"{team} {fmt_odds(ml)}", Odds=int(ml), _pick=team, _line=np.nan, _p=p,
                                     Why=f"Model {p:.0%} vs market {mk:.0%}"))
    df = pd.DataFrame(rows)
    if len(df):
        df["Model %"] = (df._p * 100).round()
        df["EV %"] = [round((p * american_to_decimal(o) - 1) * 100, 1) for p, o in zip(df._p, df.Odds)]
        df = df.sort_values("EV %", ascending=False).reset_index(drop=True)
    return df


def betting_core():
    model = model_now()
    with st.expander("🔑 Sportsbook odds (optional)"):
        st.caption("Lines from ESPN load automatically. Add a free key from the-odds-api.com to compare every sportsbook "
                   "and pull player props. Best place for it: Streamlit secrets as ODDS_API_KEY.")
        k = st.text_input("The Odds API key", type="password", value=st.session_state.get("odds_key", ""))
        if k:
            st.session_state.odds_key = k
    d = date_picker("bet_date")
    pred = slate_predictions(model, d)
    st.markdown("#### ⚡ Model bets — tick the ones you like, then log them with one click")
    if st.session_state.get("bet_log_msg"):
        st.success(st.session_state.pop("bet_log_msg"))
    show_all = st.toggle("Show every model pick (not just value bets)", False)
    sug = suggested_bets(pred, show_all) if len(pred) else pd.DataFrame()
    if len(sug) == 0:
        st.info("No value bets right now (or no games left to bet on this date). Flip the toggle to see every model pick.")
    else:
        ed = st.data_editor(sug, hide_index=True, width="stretch", key=f"sug_{d}_{show_all}",
                            column_order=["Log", "Game", "Bet", "Pick", "Odds", "Model %", "EV %", "Why"],
                            disabled=["Game", "Bet", "Pick", "Model %", "EV %", "Why"],
                            column_config={"Log": st.column_config.CheckboxColumn(width="small"),
                                           "Odds": st.column_config.NumberColumn(step=5, format="%d", help="Change if your sportsbook's price is different"),
                                           "Model %": st.column_config.NumberColumn(format="%d%%"),
                                           "EV %": st.column_config.NumberColumn(format="%+.1f%%")})
        chosen = [dict(date=str(r._date), event_id=r._eid, game=r.Game, kind=r.Bet, pick=r._pick, line=r._line,
                       odds=float(r.Odds), model_prob=round(r._p, 4), detail="")
                  for _, r in ed[ed.Log].iterrows()]
        quick_log_button(chosen, "games")
        st.caption("Value = model beats the market by 2+ pts on the spread, 4+ on the total, or 3%+ on the moneyline. "
                   "Spreads and totals assume -110 unless you change the odds. Player props can be logged the same way in Game Center → Props.")

    key = st.session_state.get("odds_key") or secret("ODDS_API_KEY")
    if key and not model["demo"] and len(pred):
        try:
            og = odds_api_games(key)
            st.markdown("#### 📚 Best moneyline across sportsbooks")
            out = []
            for _, r in pred.iterrows():
                o = og[(og.home == r.home) & (og.away == r.away)]
                for side, t, p in (("h", r.home, r.home_win), ("a", r.away, 1 - r.home_win)):
                    col = f"ml_{side}"
                    if col in o and o[col].notna().any():
                        best = o.loc[o[col].astype(float).idxmax()]
                        out.append(dict(Team=t, Book=best.book, Odds=fmt_odds(best[col]), Model=f"{p:.0%}",
                                        EV=f"{p * american_to_decimal(best[col]) - 1:+.1%}"))
            if out:
                st.dataframe(pd.DataFrame(out), hide_index=True, width="stretch")
        except Exception as e:
            st.caption(f"Couldn't reach The Odds API ({e}).")

    st.markdown("#### 🧮 Odds value check")
    c = st.columns(3)
    p = c[0].number_input("Your/model win chance (%)", 1.0, 99.0, 55.0, 0.5) / 100
    o = c[1].text_input("Sportsbook odds", "-110")
    try:
        dec = american_to_decimal(o)
        ev_ = p * dec - 1
        kelly = max((p * dec - 1) / (dec - 1), 0)
        c[2].metric("Expected value", f"{ev_:+.1%}", f"Kelly stake {kelly / 4:.1%} of bankroll (¼ Kelly)", delta_color="off")
        st.caption(f"Break-even win chance at {o}: {american_to_prob(o):.1%} · fair odds for {p:.0%}: {fmt_odds(prob_to_american(p))}")
    except Exception:
        c[2].write("Type odds like -110 or +150")

    st.markdown("#### 📒 My bet tracker")
    bets = load_table("bets.csv")
    bets, changed = grade_bets(bets, model["ev"])
    if changed:
        save_table("bets.csv", bets, "grade bets")
    with st.expander("✍️ Log a bet by hand"), st.form("addbet", clear_on_submit=True):
        allg = games_on(model, d)
        opts = {r.event_id: f"{r.away} @ {r.home}" for _, r in allg.iterrows()}
        c = st.columns([2, 1.2, 1.3, 1, 1, 1])
        eid = c[0].selectbox("Game", list(opts) or [""], format_func=lambda x: opts.get(x, "—"))
        kind = c[1].selectbox("Bet", ["Moneyline", "Spread", "Total", "Player prop", "Parlay"])
        pick = c[2].text_input("Pick", placeholder="BOS / Over / Tatum 25+")
        line = c[3].text_input("Line", placeholder="-4.5")
        odds = c[4].text_input("Odds", "-110")
        stake = c[5].number_input("Stake $", 1.0, 100000.0, 10.0)
        if st.form_submit_button("➕ Log bet") and eid:
            gg = allg[allg.event_id == eid].iloc[0]
            pk_ = team_abbr(pick) or pick.strip().title()
            try:
                add_bet(dict(date=str(d), event_id=eid, game=opts[eid], kind=kind, pick=pk_, line=line, odds=float(odds),
                             stake=stake, model_prob=""))
                st.success("Bet logged.")
                bets = load_table("bets.csv")
            except ValueError:
                st.error("Odds must look like -110 or +150.")
    if len(bets):
        b = bets.copy()
        b["profit"] = pd.to_numeric(b.profit, errors="coerce").fillna(0)
        b["stake"] = pd.to_numeric(b.stake, errors="coerce").fillna(0)
        settled = b[b.status.isin(["won", "lost", "push"])]
        k = st.columns(4)
        k[0].metric("Record", f"{(settled.status == 'won').sum()}-{(settled.status == 'lost').sum()}-{(settled.status == 'push').sum()}")
        k[1].metric("Profit", f"${settled.profit.sum():,.2f}")
        k[2].metric("ROI", f"{settled.profit.sum() / max(settled.stake.sum(), 1):+.1%}")
        k[3].metric("Open bets", int((b.status == "open").sum()))
        if len(settled):
            s = settled.sort_values("placed")
            fig = go.Figure(go.Scatter(y=s.profit.cumsum(), mode="lines+markers", line=dict(color="#2ecc71", width=3)))
            fig.update_layout(title="Profit over time ($)", **PLOT, height=250)
            st.plotly_chart(fig, width="stretch")
        edited = st.data_editor(b[["id", "date", "game", "kind", "pick", "line", "odds", "stake", "status", "profit"]],
                                hide_index=True, width="stretch", key="bet_editor",
                                column_config={"status": st.column_config.SelectboxColumn(options=["open", "won", "lost", "push", "void"]),
                                               "id": None})
        cbtn = st.columns(2)
        if cbtn[0].button("💾 Save changes (props & parlays are graded by hand here)"):
            e = edited.copy()
            for i, r in e.iterrows():
                st_, stake = r.status, float(r.stake)
                if st_ == "won":
                    e.at[i, "profit"] = round(stake * (american_to_decimal(r.odds) - 1), 2)
                elif st_ == "lost":
                    e.at[i, "profit"] = -stake
                elif st_ in ("push", "void", "open"):
                    e.at[i, "profit"] = 0.0
            merged = bets.set_index("id")
            merged.update(e.set_index("id"))
            save_table("bets.csv", merged.reset_index(), "edit bets")
            st.success("Saved.")
        if cbtn[1].button("🗑️ Delete open bets with stake 0"):
            keep = bets[~((bets.status == "open") & (pd.to_numeric(bets.stake, errors="coerce") == 0))]
            save_table("bets.csv", keep, "delete bets")
            st.rerun()
    else:
        st.caption("No bets logged yet.")


# ------------------------------- Season & playoffs -------------------------
def season_core():
    model = model_now()
    n = st.select_slider("Season simulations", [500, 1000, 2000, 5000], value=2000)
    ss = season_sim(model, n=n, key=(model["season"], n, round(float(model["ratings"].net.sum()), 4), len(model["ev"])))
    t = ss.sort_values("title", ascending=False).head(12)
    fig = go.Figure(go.Bar(x=t.index, y=t.title, marker_color=[TEAMS[x]["c1"] for x in t.index],
                           text=[f"{v:.1f}%" for v in t.title], textposition="outside"))
    fig.update_layout(title="Championship odds", yaxis_title="%", **PLOT, height=330)
    st.plotly_chart(fig, width="stretch")
    for conf, name in (("E", "Eastern Conference"), ("W", "Western Conference")):
        st.subheader(name)
        c = ss[ss.conf == conf].sort_values("avg_seed")
        df = pd.DataFrame({"Team": [TEAMS[x]["name"] for x in c.index], "W-L": [f"{w}-{l}" for w, l in zip(c.w, c.l)],
                           "Proj W-L": [f"{w:.0f}-{l:.0f}" for w, l in zip(c.proj_w, c.proj_l)], "Net rtg": c.net,
                           "Top-6 %": c.top6.round(0), "Play-in %": c.playin.round(0), "Playoffs %": c.playoffs.round(0),
                           "#1 seed %": c.top_seed.round(1), "Conf finals %": c.cf.round(1), "Finals %": c.finals.round(1),
                           "Title %": c.title.round(1)})
        df.insert(0, "Seed", range(1, len(df) + 1))
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"Playoffs %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%"),
                                    "Title %": st.column_config.ProgressColumn(min_value=0, max_value=max(ss.title.max(), 1), format="%.1f%%")})
    st.subheader("📏 Power ratings")
    r = model["ratings"].sort_values("net", ascending=False)
    st.dataframe(pd.DataFrame({"Team": [TEAMS[x]["name"] for x in r.index], "Net": r.net.round(1), "Offense": r.off.round(1),
                               "Defense (lower = better)": r.de.round(1), "Pace": r.pace.round(1), "W": r.w, "L": r.l}),
                 hide_index=True, width="stretch")


# ------------------------------- Races --------------------------------------
def races_core():
    model = model_now()
    pg = get_player_games(model)
    if len(pg) == 0:
        st.info("Season player stats haven't been built yet. The daily robot builds them automatically, or you can do it now (about 1–3 minutes).")
        if st.button("Build player stats now"):
            bar = st.progress(0.0)
            pg, k = update_player_games(model["ev"], max_new=1300, progress=bar.progress)
            st.session_state.pg = pg
            st.success(f"Added {k} games.")
            st.rerun()
    else:
        d = pg.copy()
        for c in ["min", "pts", "reb", "ast", "fg3m", "stl", "blk", "tov"]:
            d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
        d["date"] = pd.to_datetime(d.date)
        stat = st.segmented_control("Race", ["pts", "reb", "ast", "fg3m"], default="pts", format_func=STAT_NAMES.get, key="race_stat") or "pts"
        tab = season_player_table(d)
        team_gp = d.groupby("team").event_id.nunique()
        tab["team_gp"] = tab.team.map(team_gp)
        tab = tab[tab.gp >= tab.team_gp * 0.5]
        lead = tab.sort_values(stat, ascending=False).head(15).reset_index(drop=True)
        rng = np.random.default_rng(3)
        n = 3000
        g_left = (82 - lead.team_gp).clip(lower=0).to_numpy()
        avail = (lead.gp / lead.team_gp.clip(lower=1)).clip(upper=1).to_numpy()
        fut = rng.binomial(np.tile(g_left.astype(int), (n, 1)), np.tile(avail, (n, 1)))
        tot_now = (lead[stat] * lead.gp).to_numpy()
        sd_game = {"pts": 7.0, "reb": 3.0, "ast": 2.5, "fg3m": 1.4}[stat]
        talent = rng.normal(lead[stat].to_numpy() * 0.95 + tab[stat].mean() * 0.05, sd_game / np.sqrt(lead.gp.to_numpy() + 10), (n, len(lead)))
        fut_tot = talent * fut + rng.normal(0, sd_game, (n, len(lead))) * np.sqrt(fut)
        final_gp = lead.gp.to_numpy() + fut
        final = (tot_now + fut_tot) / np.maximum(final_gp, 1)
        final[final_gp < 58] = -1
        win = np.bincount(final.argmax(1), minlength=len(lead)) / n
        out = pd.DataFrame({"Player": lead.name, "Team": lead.team, "GP": lead.gp, STAT_NAMES[stat] + "/game": lead[stat].round(1),
                            "Proj. final": np.where((final > 0).mean(0) > 0, np.nanmean(np.where(final > 0, final, np.nan), 0), np.nan).round(1),
                            "Title odds %": (win * 100).round(1)})
        st.dataframe(out, hide_index=True, width="stretch",
                     column_config={"Title odds %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%")})
        st.caption("Stat titles need 58+ games (70% of the season); the sim drops anyone who falls short.")

        top = lead.player_id.head(10).tolist()
        weeks = pd.date_range(d.date.min(), d.date.max() + pd.Timedelta(days=6), freq="W")
        frames = []
        for wk in weeks:
            sub = d[(d.date <= wk) & d.player_id.isin(top)]
            if len(sub) == 0:
                continue
            avg = sub.groupby(["player_id", "name", "team"])[stat].mean().reset_index()
            avg["week"] = wk.strftime("%b %d")
            frames.append(avg)
        if frames:
            race = pd.concat(frames)
            race["label"] = race.name.str.split().str[-1] + " (" + race.team + ")"
            fig = px.bar(race, x=stat, y="label", animation_frame="week", orientation="h", color="team",
                         color_discrete_map={t: TEAMS[t]["c1"] if TEAMS[t]["c1"] != "#000000" else "#888" for t in ABBRS},
                         range_x=[0, race[stat].max() * 1.1])
            fig.update_layout(title=f"{STAT_NAMES[stat]} per game race — press ▶", yaxis=dict(categoryorder="total ascending", title=""),
                              showlegend=False, **PLOT, height=460)
            st.plotly_chart(fig, width="stretch")

        st.subheader("🏅 MVP ladder (just for fun)")
        r = model["ratings"]
        tab2 = season_player_table(d)
        tab2 = tab2[tab2.gp >= 5]
        tab2["win%"] = tab2.team.map((r.w / r.gp.clip(lower=1)))
        tab2["score"] = (tab2.pts + 1.1 * tab2.reb + 1.5 * tab2.ast + 2 * (tab2.stl + tab2.blk) - tab2.tov) * (0.6 + 0.8 * tab2["win%"])
        lad = tab2.sort_values("score", ascending=False).head(10)
        st.dataframe(pd.DataFrame({"Player": lad.name, "Team": lad.team, "PTS": lad.pts.round(1), "REB": lad.reb.round(1),
                                   "AST": lad.ast.round(1), "Team win %": (lad["win%"] * 100).round(0), "Ladder score": lad.score.round(1)}),
                     hide_index=True, width="stretch")
        st.caption("Ladder score = all-around production × team success. Not an official MVP model.")

    st.subheader("📈 Title & #1 seed odds over time")
    hist = load_table("odds_history.csv")
    if len(hist) == 0:
        st.caption("The daily robot saves a snapshot every day, so this chart fills in over time.")
    else:
        hist["title"] = pd.to_numeric(hist.title, errors="coerce")
        hist["top_seed"] = pd.to_numeric(hist.top_seed, errors="coerce")
        which = st.radio("Show", ["title", "top_seed"], horizontal=True, format_func={"title": "Title odds", "top_seed": "#1 seed odds"}.get)
        latest = hist[hist.date == hist.date.max()].sort_values(which, ascending=False).team.head(8)
        hh = hist[hist.team.isin(latest)]
        fig = px.line(hh, x="date", y=which, color="team", markers=True,
                      color_discrete_map={t: TEAMS[t]["c1"] if TEAMS[t]["c1"] != "#000000" else "#888" for t in ABBRS})
        fig.update_layout(yaxis_title="%", **PLOT, height=360)
        st.plotly_chart(fig, width="stretch")


# ------------------------------- Rivalries ----------------------------------
@st.cache_data(ttl=86400, show_spinner=False)
def meetings(a, b, seasons):
    rows = []
    for s in seasons:
        for stype in (2, 3):
            try:
                rows += fetch_team_schedule(a, s, stype)
            except Exception:
                pass
    df = pd.DataFrame(rows)
    if len(df) == 0:
        return df
    df = df.drop_duplicates("event_id")
    df = df[(df.state == "post") & (((df.home == a) & (df.away == b)) | ((df.home == b) & (df.away == a)))]
    return df.sort_values("start")


def page_rivalries():
    model = model_now(); demo_banner(model)
    st.title("⚔️ Rivalries")
    c = st.columns(3)
    a = c[0].selectbox("Team 1", ABBRS, index=ABBRS.index("LAL"), format_func=lambda t: TEAMS[t]["name"])
    b = c[1].selectbox("Team 2", ABBRS, index=ABBRS.index("BOS"), format_func=lambda t: TEAMS[t]["name"])
    yrs = c[2].slider("Seasons back", 1, 10, 10)
    if a == b:
        st.warning("Pick two different teams.")
        return
    season = model["season"]
    if model["demo"]:
        m = model["ev"]
        m = m[(m.state == "post") & (((m.home == a) & (m.away == b)) | ((m.home == b) & (m.away == a)))]
    else:
        with st.spinner("Pulling every meeting…"):
            m = meetings(a, b, tuple(range(season - yrs + 1, season + 1)))
    if len(m) == 0:
        st.info("No meetings found in that span.")
    else:
        m = m.copy()
        m["a_pts"] = np.where(m.home == a, m.home_pts, m.away_pts)
        m["b_pts"] = np.where(m.home == a, m.away_pts, m.home_pts)
        m["margin"] = m.a_pts - m.b_pts
        m["playoffs"] = m.season_type == 3
        aw = int((m.margin > 0).sum()); bw = len(m) - aw
        streak_team = a if m.margin.iloc[-1] > 0 else b
        sgn = np.sign(m.margin.to_numpy())[::-1]
        streak = int(np.argmax(sgn != sgn[0])) if (sgn != sgn[0]).any() else len(sgn)
        k = st.columns(4)
        k[0].markdown(f'<div class="card">{tlogo(a,48)}<div class="big">{aw}</div><div class="muted">{a} wins</div></div>', unsafe_allow_html=True)
        k[1].markdown(f'<div class="card">{tlogo(b,48)}<div class="big">{bw}</div><div class="muted">{b} wins</div></div>', unsafe_allow_html=True)
        k[2].metric("Average score", f"{m.a_pts.mean():.0f}–{m.b_pts.mean():.0f}", f"{a} margin {m.margin.mean():+.1f}", delta_color="off")
        k[3].metric("Current streak", f"{streak_team} {streak}", f"{int(m.playoffs.sum())} playoff games", delta_color="off")
        fig = go.Figure(go.Bar(x=m.date.astype(str), y=m.margin,
                               marker_color=[TEAMS[a]["c1"] if x > 0 else TEAMS[b]["c1"] for x in m.margin]))
        fig.update_layout(title=f"Every meeting (bars up = {a} won)", **PLOT, height=300, yaxis_title=f"{a} margin")
        st.plotly_chart(fig, width="stretch")
        big = m.loc[m.margin.abs().sort_values(ascending=False).index].head(3)
        st.markdown("**Biggest blowouts:** " + " · ".join(
            f"{r.date}: {a} {int(r.a_pts)}–{int(r.b_pts)} {b}" for _, r in big.iterrows()))
        show = m.sort_values("start", ascending=False).head(15)
        st.dataframe(pd.DataFrame({"Date": show.date, "Home": show.home, "Score": [f"{a} {int(x)}–{int(y)} {b}" for x, y in zip(show.a_pts, show.b_pts)],
                                   "Playoffs": np.where(show.playoffs, "🏆", "")}), hide_index=True, width="stretch")
    nxt = model["ev"]
    nxt = nxt[(nxt.state == "pre") & (((nxt.home == a) & (nxt.away == b)) | ((nxt.home == b) & (nxt.away == a)))].head(1)
    if len(nxt):
        g = nxt.iloc[0]
        pr = project(model, g.home, g.away)
        st.markdown(f"**Next meeting:** {g.date:%b %d} — {g.away} @ {g.home}. Model: {g.home} {pr['win']:.0%} to win, "
                    f"projected {g.away} {pr['a_pts']:.0f}–{pr['h_pts']:.0f} {g.home}.")


# ------------------------------- Beat the Bot -------------------------------
BOT = "🤖 Bot"


def pickem_board(pk, ev):
    res = ev[ev.state == "post"].set_index("event_id")
    p = pk.copy()
    p = p[p.event_id.isin(res.index)]
    if len(p) == 0:
        return pd.DataFrame(), p
    p["winner"] = p.event_id.map(lambda e: res.loc[e, "home"] if res.loc[e, "home_pts"] > res.loc[e, "away_pts"] else res.loc[e, "away"])
    p["right"] = p.pick == p.winner
    bot = p[p.name == BOT].set_index("event_id").pick
    p["bot_pick"] = p.event_id.map(bot)
    rows = []
    for name, g in p.groupby("name"):
        g = g.sort_values(["date", "event_id"])
        r = g.right.to_numpy()
        streak = 0
        for x in r[::-1]:
            if x == r[-1]:
                streak += 1
            else:
                break
        badges = []
        if r[-1] and streak >= 5:
            badges.append("🔥 Hot streak")
        if len(g) >= 20 and g.right.mean() >= 0.65:
            badges.append("🎯 Sharpshooter")
        if ((g.pick != g.bot_pick) & g.right & g.bot_pick.notna()).sum() >= 5:
            badges.append("🐶 Bot fader")
        if len(g) >= 50:
            badges.append("🏅 Grinder")
        if not r[-1] and streak >= 4:
            badges.append("🧊 Ice cold")
        if len(g) >= 10 and g.right.mean() < 0.45:
            badges.append("🤡 Fade me")
        upsets = ((g.pick != g.bot_pick) & g.right & g.bot_pick.notna()).sum()
        if upsets >= 3 and name != BOT:
            badges.append(f"🎯 {upsets} upset calls")
        rows.append(dict(Player=name, W=int(g.right.sum()), L=int((~g.right).sum()), Pct=g.right.mean(),
                         Streak=("W" if r[-1] else "L") + str(streak), Badges=" ".join(badges)))
    board = pd.DataFrame(rows).sort_values(["W", "Pct"], ascending=False).reset_index(drop=True)
    if (board.Player == BOT).any():
        bw = board.loc[board.Player == BOT, "W"].iloc[0]
        board.loc[(board.Player != BOT) & (board.W > bw), "Badges"] += " 🤖 Bot beater"
    board.insert(0, "#", range(1, len(board) + 1))
    return board, p


def weekly_champs(pk, ev):
    if len(pk) == 0:
        return pd.DataFrame()
    d = pk.copy()
    d["wk"] = pd.to_datetime(d.date, errors="coerce").dt.to_period("W-SUN")
    rows = []
    this_wk = pd.Timestamp(today_et()).to_period("W-SUN")
    for wk, g in d.groupby("wk"):
        if wk == this_wk:
            continue
        b, _ = pickem_board(g, ev)
        b = b[b.Player != BOT] if len(b) else b
        if len(b):
            top = b.iloc[0]
            rows.append({"Week of": str(wk.start_time.date()), "Champion": top.Player, "Record": f"{top.W}-{top.L}"})
    return pd.DataFrame(rows[::-1])


def page_pickem():
    model = model_now(); demo_banner(model)
    st.title("🤖 Beat the Bot")
    st.caption("Pick the winner of every game. The Bot picks too. Climb the leaderboard with your friends.")
    pk = load_table("pickem.csv")
    c = st.columns([2, 1])
    name = c[0].text_input("Your name", value=st.session_state.get("pick_name", ""), max_chars=20)
    code_needed = secret("PICKEM_CODE")
    code = c[1].text_input("Group code", type="password") if code_needed else ""
    if name:
        st.session_state.pick_name = name.strip()
    d = date_picker("pick_date", "Games on")
    pred = slate_predictions(model, d)
    open_g = pred[pred.state == "pre"] if len(pred) else pred
    if len(open_g) == 0:
        st.info("No games left to pick on this date.")
    else:
        mine = pk[(pk.name == name.strip()) & pk.event_id.isin(open_g.event_id)].set_index("event_id").pick if name else pd.Series(dtype=str)
        bot_picks = {r.event_id: r.pick for _, r in open_g.iterrows()}
        with st.form("picks"):
            choices = {}
            for _, r in open_g.iterrows():
                opts = [r.away, r.home]
                cur = mine.get(r.event_id)
                choices[r.event_id] = st.radio(f"{r.away} @ {r.home} · {r.status_text} · Bot: {bot_picks[r.event_id]} "
                                               f"({max(r.home_win, 1 - r.home_win):.0%})", opts,
                                               index=opts.index(cur) if cur in opts else None, horizontal=True,
                                               format_func=lambda t: TEAMS[t]["name"], key=f"pk_{r.event_id}")
            go_ = st.form_submit_button("✅ Lock in my picks", width="stretch")
        if go_:
            if not name.strip():
                st.error("Type your name first.")
            elif name.strip() == BOT:
                st.error("Nice try 🤖")
            elif code_needed and code != code_needed:
                st.error("Wrong group code.")
            else:
                new = pd.DataFrame([dict(date=str(d), event_id=e, name=name.strip(), pick=p,
                                         time=dt.datetime.now(ET).strftime("%H:%M")) for e, p in choices.items() if p])
                keep = pk[~((pk.name == name.strip()) & pk.event_id.isin(new.event_id))] if len(pk) else pk
                botrows = pd.DataFrame([dict(date=str(d), event_id=e, name=BOT, pick=p, time="") for e, p in bot_picks.items()
                                        if not ((pk.name == BOT) & (pk.event_id == e)).any()]) if len(new) else pd.DataFrame()
                save_table("pickem.csv", pd.concat([keep, new, botrows], ignore_index=True), f"picks by {name.strip()}")
                st.success(f"Locked in {len(new)} picks. Good luck!")
                st.balloons()
                pk = load_table("pickem.csv")
        today_p = pk[pk.event_id.isin(open_g.event_id) & (pk.name != BOT)]
        if len(today_p):
            st.markdown("**How everyone picked**")
            share = today_p.groupby(["event_id", "pick"]).size().unstack(fill_value=0)
            for e, row in share.iterrows():
                gm = open_g[open_g.event_id == e].iloc[0]
                tot = row.sum()
                st.markdown(f'{gm.away} {row.get(gm.away, 0)} {prob_bar(row.get(gm.away, 0) / tot, gm.away, gm.home)} {row.get(gm.home, 0)} {gm.home}',
                            unsafe_allow_html=True)

    st.subheader("🏆 Leaderboard")
    period = st.segmented_control("League", ["This week", "This month", "Season"], default="This week", key="pk_period") or "Season"
    today_ = today_et()
    pk_all = pk.copy()
    if len(pk_all):
        dts = pd.to_datetime(pk_all.date, errors="coerce").dt.date
        if period == "This week":
            start = today_ - dt.timedelta(days=today_.weekday())
            pk = pk_all[dts >= start]
        elif period == "This month":
            pk = pk_all[dts >= today_.replace(day=1)]
    board, graded = pickem_board(pk, model["ev"])
    champs = weekly_champs(pk_all, model["ev"])
    if len(champs):
        with st.expander(f"👑 Past weekly champions ({len(champs)})"):
            st.dataframe(champs, hide_index=True, width="stretch")
    if len(board) == 0:
        st.caption("No graded picks yet — check back after tonight's games.")
    else:
        st.dataframe(board, hide_index=True, width="stretch",
                     column_config={"Pct": st.column_config.NumberColumn(format="percent")})
        if name and (board.Player == name.strip()).any() and board.loc[board.Player == name.strip(), "#"].iloc[0] == 1:
            st.success(f"👑 {name.strip()} is #1!")
            if st.session_state.get("crowned") != name.strip():
                st.session_state.crowned = name.strip()
                st.snow()


# ------------------------------- Tracker & backtest -------------------------
@st.cache_data(ttl=86400, show_spinner="Running the backtest (re-rating every team before every game day)…")
def backtest(season):
    ev, demo = load_events(season)
    if demo:
        prior = {t: float(TEAMS[t]["prior"]) for t in ABBRS}
    else:
        prior, _ = last_season_prior(season)
    played = ev[(ev.state == "post") & (ev.season_type == 2)]
    rows = []
    for d in sorted(played.date.unique()):
        r, L, P = compute_ratings(ev, prior, asof=d)
        m = dict(ratings=r, L=L, P=P, ev=ev)
        for _, g in played[played.date == d].iterrows():
            fh, fa = fatigue(ev, g.home, g.event_id), fatigue(ev, g.away, g.event_id)
            pr = project(m, g.home, g.away, fh["pts"], fa["pts"], bool(g.neutral))
            rows.append(dict(date=d, home=g.home, away=g.away, p=pr["win"], mm=pr["margin"], mt=pr["total"],
                             margin=g.home_pts - g.away_pts, total=g.home_pts + g.away_pts,
                             spread=g.mkt_spread, ou=g.mkt_total))
    return pd.DataFrame(rows)


def report(df, label):
    hit = ((df.p >= 0.5) == (df.margin > 0)).mean()
    brier = ((df.p - (df.margin > 0)) ** 2).mean()
    mae = (df.mm - df.margin).abs().mean()
    k = st.columns(4)
    k[0].metric(f"{label}: picks right", f"{hit:.1%}", f"{len(df)} games", delta_color="off")
    k[1].metric("Brier score", f"{brier:.3f}", "lower is better (0.25 = coin flip)", delta_color="off")
    k[2].metric("Avg miss on margin", f"{mae:.1f} pts")
    s = df.dropna(subset=["spread"])
    s = s[(s.mm + s.spread).abs() >= 2]
    if len(s):
        cover = s.margin + s.spread
        win = ((s.mm + s.spread > 0) == (cover > 0)) & (cover != 0)
        loss = ((s.mm + s.spread > 0) != (cover > 0)) & (cover != 0)
        roi = (win.sum() * 0.909 - loss.sum()) / max(win.sum() + loss.sum(), 1)
        k[3].metric("ATS (edge ≥ 2 pts)", f"{win.sum()}-{loss.sum()}", f"ROI {roi:+.1%} at -110", delta_color="off")
    df = df.copy()
    df["bin"] = (df.p * 10).clip(0, 9.99).astype(int)
    cal = df.groupby("bin").agg(pred=("p", "mean"), actual=("margin", lambda x: (x > 0).mean()), n=("p", "size")).reset_index()
    fig = go.Figure([go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#666"), name="perfect"),
                     go.Scatter(x=cal.pred, y=cal.actual, mode="markers+lines", marker=dict(size=np.sqrt(cal.n) * 3 + 4, color="#ffd34d"),
                                name="model")])
    fig.update_layout(title="Calibration: when the model says X%, does the home team win X%?", xaxis_title="model home win %",
                      yaxis_title="actual", **PLOT, height=330)
    st.plotly_chart(fig, width="stretch")


def tracker_core():
    model = model_now()
    preds = grade_predictions(load_table("predictions.csv"), model["ev"])
    st.subheader("Saved predictions")
    if len(preds) == 0 or not preds.final.any():
        st.caption("Nothing graded yet. The daily robot saves predictions before tip-off (or use the button on Tonight's Slate).")
    else:
        f = preds[preds.final].copy()
        df = pd.DataFrame(dict(p=f.home_win, mm=f.model_margin, mt=f.model_total, margin=f.home_pts - f.away_pts,
                               total=f.home_pts + f.away_pts, spread=f.mkt_spread, ou=f.mkt_total))
        report(df, "Live")
        show = f.sort_values("date", ascending=False).head(40)
        st.dataframe(pd.DataFrame({"Date": show.date, "Game": show.away + " @ " + show.home, "Pick": show.pick,
                                   "Win %": (np.maximum(show.home_win, 1 - show.home_win) * 100).round(0),
                                   "Final": show.away_pts.astype(int).astype(str) + "–" + show.home_pts.astype(int).astype(str),
                                   "Right?": np.where(show.correct.astype(bool), "✅", "❌"), "ATS": show.ats}),
                     hide_index=True, width="stretch")
    st.subheader("🔬 Backtest")
    st.caption("Replays a season game by game, using only what the model would have known that morning.")
    which = st.radio("Season", ["This season so far", "Last season"], horizontal=True)
    s = model["season"] if which.startswith("This") else model["season"] - 1
    if st.button("Run backtest"):
        st.session_state.bt = s
    if st.session_state.get("bt") == s:
        try:
            bt = backtest(s)
            if len(bt):
                report(bt, "Backtest")
            else:
                st.info("No finished games to test yet.")
        except Exception as e:
            st.error(f"Backtest failed: {e}")


# ===========================================================================
# PAGE: Recaps — a story for every finished game, built from the real game data
# ===========================================================================
from html import escape as esc

RECAP_CSS = """<style>
.rc-hero { border-radius: 16px; padding: 14px 16px 12px; margin: 4px 0 10px;
           background: linear-gradient(135deg, var(--ca) 0%, rgba(20,27,42,.94) 38%, rgba(20,27,42,.94) 62%, var(--ch) 100%); }
.rc-sc { display: flex; align-items: center; justify-content: center; gap: 14px; color: #fff; }
.rc-sc img { width: 56px; height: 56px; filter: drop-shadow(0 2px 4px #0008); }
.rc-sc .t { font-size: 1.05rem; font-weight: 800; text-align: center; line-height: 1.1; }
.rc-sc .g { font-size: 2.5rem; font-weight: 900; font-variant-numeric: tabular-nums; min-width: 60px; text-align: center; }
.rc-sc .g.lose { opacity: .55; }
.rc-sc .mid { font-size: .78rem; font-weight: 800; letter-spacing: .6px; opacity: .85; text-align: center; }
.rc-head { color: #fff; text-align: center; font-size: 1.32rem; font-weight: 900; margin: 8px 0 2px; line-height: 1.25; }
.rc-sub { color: #fff; text-align: center; font-size: .8rem; opacity: .75; }
.rc-story p { font-size: 1.0rem; line-height: 1.55; margin: 0 0 .6rem; }
.rc-bars { margin: 4px 0 8px; }
.rc-bar { display: grid; grid-template-columns: 64px 1fr 130px 1fr 64px; align-items: center; gap: 6px; margin: 5px 0; font-size: .86rem; }
.rc-bar .v { font-weight: 800; font-variant-numeric: tabular-nums; }
.rc-bar .v.r { text-align: right; }
.rc-bar .l { text-align: center; opacity: .8; font-size: .78rem; }
.rc-bar .tr { height: 8px; border-radius: 4px; background: rgba(128,128,128,.18); overflow: hidden; display: flex; }
.rc-bar .tr.a { justify-content: flex-end; }
.rc-star { border-radius: 14px; padding: 10px 12px; background: rgba(128,128,128,.09); text-align: center; height: 100%; }
.rc-star .n { font-size: .95rem; font-weight: 800; color: #ffd84d; }
.rc-star img { width: 72px; height: 72px; border-radius: 50%; background: rgba(128,128,128,.15); object-fit: cover; }
.rc-star .p { font-weight: 800; margin-top: 4px; }
.rc-star .s { font-size: .8rem; opacity: .75; }
.rc-play { display: flex; gap: 10px; align-items: center; padding: 6px 4px; border-bottom: 1px solid rgba(128,128,128,.15); }
.rc-play img { width: 26px; height: 26px; }
.rc-play .tm { font-size: .75rem; opacity: .7; min-width: 70px; font-variant-numeric: tabular-nums; }
.rc-play .w { flex: 1; font-size: .92rem; }
.rc-play .sc { font-weight: 800; font-variant-numeric: tabular-nums; white-space: nowrap; }
.rc-tag { display: inline-block; font-size: .66rem; font-weight: 800; padding: 0 6px; border-radius: 6px; margin-left: 4px;
          background: rgba(255,176,32,.2); color: #ffb020; vertical-align: 1px; }
.rc-tag.gw { background: rgba(0,210,106,.18); color: #00d26a; }
@media (max-width: 640px) {
  .rc-sc img { width: 40px; height: 40px; } .rc-sc .g { font-size: 2rem; min-width: 44px; } .rc-head { font-size: 1.08rem; }
  .rc-bar { grid-template-columns: 48px 1fr 96px 1fr 48px; font-size: .8rem; }
}
</style>"""

MULTI_NICK = ("Trail Blazers",)


def nick(t):
    full = TEAMS.get(t, {}).get("name", t)
    for m in MULTI_NICK:
        if full.endswith(m):
            return m
    return full.split()[-1]


def headshot(pid):
    return f"https://a.espncdn.com/i/headshots/nba/players/full/{pid}.png"


def _clock(s):
    """'11:42' -> 702 seconds left, '45.2' -> 45.2."""
    s = str(s or "0")
    try:
        if ":" in s:
            m, sec = s.split(":")
            return int(m) * 60 + float(sec)
        return float(s)
    except ValueError:
        return 0.0


def _i(x):
    v = _num(x)
    return 0 if v is None or (isinstance(v, float) and np.isnan(v)) else int(v)


def _plen(p):
    return 720 if p <= 4 else 300


def _elapsed(per, left):
    return sum(_plen(k) for k in range(1, per)) + (_plen(per) - left)


def _qlabel(per):
    return f"Q{per}" if per <= 4 else ("OT" if per == 5 else f"{per - 4}OT")


def _when(per, left):
    """'with 2:14 left in the third' style."""
    word = {1: "first quarter", 2: "second quarter", 3: "third quarter", 4: "fourth quarter"}.get(per, "overtime" if per == 5 else f"{_qlabel(per)}")
    m, s_ = int(left // 60), int(left % 60)
    if left < 60:
        return f"with {left:.1f} seconds left in the {word}"
    return f"with {m}:{s_:02d} left in the {word}"


def _plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def _box_players(js, tid_map):
    out = {}
    for tb in (js.get("boxscore") or {}).get("players", []):
        tm = tid_map.get(str((tb.get("team") or {}).get("id"))) or team_abbr((tb.get("team") or {}).get("abbreviation"),
                                                                            (tb.get("team") or {}).get("displayName"))
        for grp in tb.get("statistics", []):
            labels = [l.upper() for l in grp.get("labels", [])]
            for ath in grp.get("athletes", []):
                info = ath.get("athlete") or {}
                pid = str(info.get("id"))
                d = dict(zip(labels, ath.get("stats") or []))
                fgm, fga = _split_made(d.get("FG")); tpm, tpa = _split_made(d.get("3PT")); ftm, fta = _split_made(d.get("FT"))
                v = dict(pid=pid, team=tm, name=info.get("displayName") or info.get("shortName") or pid,
                         jersey=str(info.get("jersey") or ""), starter=bool(ath.get("starter")), dnp=bool(ath.get("didNotPlay")),
                         MIN=_num(d.get("MIN")), PTS=_num(d.get("PTS")), REB=_num(d.get("REB")), AST=_num(d.get("AST")),
                         STL=_num(d.get("STL")), BLK=_num(d.get("BLK")), TO=_num(d.get("TO")), PF=_num(d.get("PF")),
                         OREB=_num(d.get("OREB")), DREB=_num(d.get("DREB")), PM=d.get("+/-", ""),
                         FGM=fgm, FGA=fga, TPM=tpm, TPA=tpa, FTM=ftm, FTA=fta)
                for k in ("MIN", "PTS", "REB", "AST", "STL", "BLK", "TO", "PF", "OREB", "DREB", "FGM", "FGA", "TPM", "TPA", "FTM", "FTA"):
                    if v[k] is None or (isinstance(v[k], float) and np.isnan(v[k])):
                        v[k] = 0
                    v[k] = int(v[k])
                v["GS"] = (v["PTS"] + 0.4 * v["FGM"] - 0.7 * v["FGA"] - 0.4 * (v["FTA"] - v["FTM"]) + 0.7 * v["OREB"]
                           + 0.3 * v["DREB"] + v["STL"] + 0.7 * v["AST"] + 0.7 * v["BLK"] - 0.4 * v["PF"] - v["TO"])
                out[pid] = v
    return out


def _team_stats(js, tid_map):
    ts = {}
    for tb in (js.get("boxscore") or {}).get("teams", []):
        tm = tid_map.get(str((tb.get("team") or {}).get("id"))) or team_abbr((tb.get("team") or {}).get("abbreviation"),
                                                                            (tb.get("team") or {}).get("displayName"))
        d = {}
        for s_ in tb.get("statistics", []):
            d[s_.get("name")] = s_.get("displayValue")
            if s_.get("label"):
                d[s_.get("label")] = s_.get("displayValue")
        ts[tm] = d
    return ts


def _pred_for(event_id):
    try:
        p = load_table("predictions.csv")
        hit = p[p.event_id.astype(str) == str(event_id)]
        if len(hit):
            r = hit.iloc[-1].to_dict()
            for k in ("home_win", "proj_home", "proj_away", "model_margin", "model_total", "mkt_spread", "mkt_total"):
                r[k] = pd.to_numeric(r.get(k), errors="coerce")
            return r
    except Exception:
        pass
    return None


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def build_recap(event_id):
    """Everything the recap needs, from ESPN's real play-by-play, box score and win probability."""
    js = fetch_summary(event_id)
    comp = ((js.get("header") or {}).get("competitions") or [{}])[0]
    cs = comp.get("competitors") or []
    if len(cs) < 2:
        return None
    H = next(c for c in cs if c.get("homeAway") == "home")
    A = next(c for c in cs if c.get("homeAway") == "away")
    home = team_abbr(H["team"].get("abbreviation"), H["team"].get("displayName"))
    away = team_abbr(A["team"].get("abbreviation"), A["team"].get("displayName"))
    tid = {str(H["team"].get("id")): home, str(A["team"].get("id")): away}
    fh, fa = _i(H.get("score")), _i(A.get("score"))
    status = ((comp.get("status") or {}).get("type") or {})
    if status.get("state") not in (None, "post") or fh + fa == 0:
        return None
    lines = {}
    for c, t in ((H, home), (A, away)):
        lines[t] = [_i(x.get("displayValue", x.get("value"))) for x in (c.get("linescores") or [])]
    winner, loser = (home, away) if fh > fa else (away, home)
    players = _box_players(js, tid)
    tstats = _team_stats(js, tid)
    venue = ((js.get("gameInfo") or {}).get("venue") or {}).get("fullName", "")
    date = comp.get("date") or ""

    # ---- play-by-play
    plays = []
    for p in js.get("plays") or []:
        per = int(((p.get("period") or {}).get("number")) or 1)
        left = _clock((p.get("clock") or {}).get("displayValue"))
        team = tid.get(str((p.get("team") or {}).get("id")))
        parts = [str((x.get("athlete") or {}).get("id")) for x in (p.get("participants") or [])]
        plays.append(dict(id=str(p.get("id")), per=per, left=left, t=_elapsed(per, left), team=team,
                          text=str(p.get("text") or ""), typ=str((p.get("type") or {}).get("text") or ""),
                          hs=_i(p.get("homeScore")), as_=_i(p.get("awayScore")),
                          scoring=bool(p.get("scoringPlay")), value=_i(p.get("scoreValue")),
                          shooting=bool(p.get("shootingPlay")), parts=parts))
    n_per = max([len(lines[home]), len(lines[away])] + [p["per"] for p in plays] + [4])
    outcome = "REG" if n_per <= 4 else ("OT" if n_per == 5 else f"{n_per - 4}OT")
    if not any(lines.values()) and plays:
        for t in (home, away):
            lines[t] = [0] * n_per
        prev = (0, 0)
        for p in plays:
            dh, da = p["hs"] - prev[0], p["as_"] - prev[1]
            if dh > 0:
                lines[home][p["per"] - 1] += dh
            if da > 0:
                lines[away][p["per"] - 1] += da
            prev = (p["hs"], p["as_"])

    # ---- lead changes, ties, biggest leads, comeback, runs, the go-ahead-for-good basket
    lead_changes = ties = 0
    prev_sign = 0
    big_lead = {home: 0, away: 0}
    big_lead_at = {home: None, away: None}
    run_team, run_pts, run_start = None, 0, None
    runs = []
    scoring = [p for p in plays if p["scoring"] and p["team"]]
    last_hs = last_as = 0
    for p in scoring:
        m = p["hs"] - p["as_"]
        sign = (m > 0) - (m < 0)
        if sign == 0 and (last_hs != last_as):
            ties += 1
        elif sign != 0 and prev_sign != 0 and sign != prev_sign:
            lead_changes += 1
        if sign != 0:
            prev_sign = sign
        if m > big_lead[home]:
            big_lead[home], big_lead_at[home] = m, p
        if -m > big_lead[away]:
            big_lead[away], big_lead_at[away] = -m, p
        pts = (p["hs"] - last_hs) + (p["as_"] - last_as)
        if p["team"] == run_team:
            run_pts += pts
        else:
            if run_team and run_pts >= 8:
                runs.append(dict(team=run_team, pts=run_pts, start=run_start, end=prev_p))
            run_team, run_pts, run_start = p["team"], pts, p
        prev_p = p
        last_hs, last_as = p["hs"], p["as_"]
    if run_team and run_pts >= 8:
        runs.append(dict(team=run_team, pts=run_pts, start=run_start, end=scoring[-1]))
    runs.sort(key=lambda r: -r["pts"])
    max_def = big_lead[loser]
    dagger = None
    for p in scoring:
        wl = (p["hs"] - p["as_"]) if winner == home else (p["as_"] - p["hs"])
        if wl <= 0:
            dagger = "reset"
        elif dagger in (None, "reset") and p["team"] == winner:
            dagger = p
    if not isinstance(dagger, dict):
        dagger = None
    if dagger is not None:
        # make sure the winner never trailed or was tied after it
        after = [p for p in scoring if p["t"] >= dagger["t"]]
        if any(((p["hs"] - p["as_"]) if winner == home else (p["as_"] - p["hs"])) <= 0 for p in after):
            dagger = None

    # ---- win probability (ESPN's when it's there, otherwise from score + time left)
    pred = _pred_for(event_id)
    mu = float(pred["model_margin"]) if pred and pd.notna(pred.get("model_margin")) else HCA_PTS
    espn_wp = {str(w.get("playId")): float(w.get("homeWinPercentage")) for w in (js.get("winprobability") or [])
               if w.get("homeWinPercentage") is not None}
    tot_len = sum(_plen(k) for k in range(1, n_per + 1))

    def wp_formula(t, m):
        left = max(2880 - t, 0) / 2880 if t < 2880 else 0.0
        if t >= tot_len:
            return 1.0 if m > 0 else 0.0
        if left <= 0:
            return phi(m / 3.0)                     # in overtime: lean on the current margin
        return phi((m + mu * left) / (MARGIN_SD * math.sqrt(left) + 0.5))

    wp_t, wp_v = [0.0], [phi(mu / MARGIN_SD)]
    last_espn = None
    for p in plays:
        v = espn_wp.get(p["id"])
        if v is not None:
            last_espn = v
        elif espn_wp and last_espn is not None:
            v = last_espn                               # ESPN skips some plays: carry its last number forward
        else:
            v = wp_formula(p["t"], p["hs"] - p["as_"])
        p["wp"] = v
        wp_t.append(p["t"] / 60); wp_v.append(v)
    if plays:
        wp_v[-1] = 1.0 if fh > fa else 0.0
    swing = None
    prev_wp = wp_v[0]
    for p in plays:
        if p["scoring"] and p["team"]:
            d = (p["wp"] - prev_wp) * (1 if p["team"] == home else -1)
            if swing is None or d > swing[0]:
                swing = (d, p, prev_wp, p["wp"])
        prev_wp = p["wp"]

    # ---- top performers
    ranked = sorted(players.values(), key=lambda v: -(v["GS"] + (1.5 if v["team"] == winner else 0)))
    stars = [v for v in ranked if v["MIN"] > 0][:3]
    return dict(eid=str(event_id), home=home, away=away, fh=fh, fa=fa, winner=winner, loser=loser, outcome=outcome,
                n_per=n_per, lines=lines, players=players, tstats=tstats, venue=venue, date=date, plays=plays,
                lead_changes=lead_changes, ties=ties, big_lead=big_lead, big_lead_at=big_lead_at, max_def=max_def,
                runs=runs, dagger=dagger, pred=pred, wp=dict(t=wp_t, v=wp_v), swing=swing, stars=stars,
                espn_wp=bool(espn_wp), playoff=(js.get("header") or {}).get("season", {}).get("type") == 3)


def _pname(R, pid):
    v = R["players"].get(str(pid))
    return v["name"] if v else ""


def _last(n):
    return str(n).split(" ")[-1] if n else ""


def _shot_word(p):
    t = p["text"].lower()
    if "three point" in t or "3-pt" in t or "three-point" in t:
        return "three"
    if "dunk" in t:
        return "dunk"
    if "layup" in t:
        return "layup"
    if "free throw" in t:
        return "free throw"
    return "basket"


def recap_headline(R):
    W, L, ws, ls = R["winner"], R["loser"], max(R["fh"], R["fa"]), min(R["fh"], R["fa"])
    wn, ln = nick(W), nick(L)
    wp = [v for v in R["players"].values() if v["team"] == W]
    td = [v for v in wp if sum(x >= 10 for x in (v["PTS"], v["REB"], v["AST"], v["STL"], v["BLK"])) >= 3]
    top = max(wp, key=lambda v: v["PTS"]) if wp else None
    d = R["dagger"]
    pred = R["pred"]
    p_w = None
    if pred and pd.notna(pred.get("home_win")):
        p_w = float(pred["home_win"]) if W == R["home"] else 1 - float(pred["home_win"])
    if d and d["per"] >= 4 and d["left"] <= 3 and (d["per"] == R["n_per"]):
        return f"{_last(_pname(R, d['parts'][0] if d['parts'] else ''))} beats the buzzer as {wn} stun {ln} {ws}–{ls}"
    if R["max_def"] >= 15:
        return f"{wn} erase {R['max_def']}-point deficit to beat {ln} {ws}–{ls}"
    if top and top["PTS"] >= 40:
        return f"{_last(top['name'])} pours in {top['PTS']} as {wn} beat {ln} {ws}–{ls}"
    if td:
        return f"{_last(td[0]['name'])}'s triple-double leads {wn} past {ln} {ws}–{ls}"
    if R["outcome"] != "REG":
        word = "overtime" if R["outcome"] == "OT" else R["outcome"].replace("OT", " overtimes").replace("2 ", "double ").replace("3 ", "triple ")
        return f"{wn} outlast {ln} in {word}, {ws}–{ls}"
    if d and d["per"] >= 4 and d["left"] <= 60:
        who = _last(_pname(R, d["parts"][0])) if d["parts"] else wn
        return f"{who}'s late {_shot_word(d)} lifts {wn} over {ln} {ws}–{ls}"
    if ws - ls >= 25:
        return f"{wn} blow out {ln} {ws}–{ls}"
    if p_w is not None and p_w < 0.35:
        return f"{wn} upset {ln} {ws}–{ls}"
    if ws - ls >= 15:
        return f"{wn} roll past {ln} {ws}–{ls}"
    if top and top["PTS"] >= 30:
        return f"{_last(top['name'])} scores {top['PTS']}, {wn} beat {ln} {ws}–{ls}"
    return f"{wn} beat {ln} {ws}–{ls}"


def _statline(v):
    parts = [f"{v['PTS']} points"]
    if v["REB"] >= 5:
        parts.append(f"{v['REB']} rebounds")
    if v["AST"] >= 5:
        parts.append(f"{v['AST']} assists")
    if v["BLK"] >= 3:
        parts.append(f"{v['BLK']} blocks")
    if v["STL"] >= 3:
        parts.append(f"{v['STL']} steals")
    return ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]


def recap_story(R):
    W, L, home, away = R["winner"], R["loser"], R["home"], R["away"]
    ws, ls = max(R["fh"], R["fa"]), min(R["fh"], R["fa"])
    how = "" if R["outcome"] == "REG" else (" in overtime" if R["outcome"] == "OT" else f" in {R['outcome'].replace('OT', ' overtimes')}")
    try:
        when = " on " + pd.Timestamp(R["date"]).tz_convert(ET).strftime("%A")
    except Exception:
        when = ""
    where = f" at {R['venue']}" if R["venue"] else ""
    paras = []
    wtop = sorted([v for v in R["players"].values() if v["team"] == W], key=lambda v: -v["PTS"])
    ltop = sorted([v for v in R["players"].values() if v["team"] == L], key=lambda v: -v["PTS"])
    lead = f"The {TEAMS[W]['name']} beat the {TEAMS[L]['name']} {ws}–{ls}{how}{when}{where}."
    if wtop:
        lead += f" {wtop[0]['name']} led the way with {_statline(wtop[0])}"
        if len(wtop) > 1 and wtop[1]["PTS"] >= 15:
            lead += f", and {wtop[1]['name']} added {wtop[1]['PTS']}"
        lead += "."
    if ltop:
        lead += f" {ltop[0]['name']} had {_statline(ltop[0])} for the {nick(L)}."
    paras.append(lead)

    ln = R["lines"]
    story = []
    if ln[home] and ln[away] and len(ln[home]) >= 2:
        def thru(k):
            return sum(ln[away][:k]), sum(ln[home][:k])
        a1, h1 = thru(1); a2, h2 = thru(2); a3, h3 = thru(3)
        story.append(f"It was {away} {a1}–{h1} {home} after one, {a2}–{h2} at the half and {a3}–{h3} through three.")
        qs = [(ln[W][k] - ln[L][k], k) for k in range(min(len(ln[W]), len(ln[L]), 4))]
        best = max(qs) if qs else None
        if best and best[0] >= 8:
            story.append(f"The {nick(W)} won the {['first', 'second', 'third', 'fourth'][best[1]]} quarter {ln[W][best[1]]}–{ln[L][best[1]]}.")
    if R["max_def"] >= 10:
        story.append(f"The {nick(W)} trailed by as many as {R['max_def']} before coming back.")
    if R["lead_changes"] >= 5:
        story.append(f"The lead changed hands {R['lead_changes']} times and the game was tied {R['ties']} times.")
    if R["runs"]:
        r = R["runs"][0]
        story.append(f"The biggest burst was a {r['pts']}-0 {nick(r['team'])} run {_when(r['start']['per'], r['start']['left'])}.")
    if story:
        paras.append(" ".join(story))

    dec = []
    d = R["dagger"]
    if d and d["t"] <= 180 and R["big_lead"][L] == 0:
        dec.append(f"The {nick(W)} led wire to wire.")
    elif d and d["parts"]:
        sw = _shot_word(d)
        dec.append(f"{_pname(R, d['parts'][0])}'s {sw} {_when(d['per'], d['left'])} put the {nick(W)} ahead for good "
                   f"at {away} {d['as_']}–{d['hs']} {home}.")
    sw_ = R["swing"]
    if sw_ and sw_[0] >= 0.10 and (not d or sw_[1]["id"] != d["id"]):
        p = sw_[1]
        t0 = sw_[2] if p["team"] == home else 1 - sw_[2]
        t1 = sw_[3] if p["team"] == home else 1 - sw_[3]
        who = _pname(R, p["parts"][0]) if p["parts"] else nick(p["team"])
        dec.append(f"The biggest swing was {who}'s {_shot_word(p)} {_when(p['per'], p['left'])}, which moved the "
                   f"{nick(p['team'])}' win chance from {100 * t0:.0f}% to {100 * t1:.0f}%.")
    if dec:
        paras.append(" ".join(dec))

    ts = R["tstats"]
    nums = []
    try:
        fgw, fgl = ts[W].get("fieldGoalPct"), ts[L].get("fieldGoalPct")
        if fgw and fgl:
            nums.append(f"The {nick(W)} shot {fgw}% from the field to the {nick(L)}' {fgl}%")
        t3w = ts[W].get("threePointFieldGoalsMade-threePointFieldGoalsAttempted") or ts[W].get("3PT")
        t3l = ts[L].get("threePointFieldGoalsMade-threePointFieldGoalsAttempted") or ts[L].get("3PT")
        if t3w and t3l:
            nums.append(f"went {t3w.replace('-', '-for-')} from three (vs {t3l.replace('-', '-for-')})")
        rw, rl = ts[W].get("totalRebounds") or ts[W].get("REB"), ts[L].get("totalRebounds") or ts[L].get("REB")
        if rw and rl:
            nums.append(f"{'won' if int(rw) > int(rl) else 'lost' if int(rw) < int(rl) else 'split'} the boards {rw}–{rl}")
        tw, tl = ts[W].get("turnovers") or ts[W].get("TO"), ts[L].get("turnovers") or ts[L].get("TO")
        if tw and tl:
            nums.append(f"and had {tw} turnovers to {tl}")
    except Exception:
        pass
    if nums:
        paras.append(nums[0] + ((", " + ", ".join(nums[1:])) if len(nums) > 1 else "") + ".")

    pred = R["pred"]
    if pred and pd.notna(pred.get("home_win")):
        pw = float(pred["home_win"]) if W == home else 1 - float(pred["home_win"])
        verdict = "The model saw it coming" if pw >= 0.5 else "By the model's numbers this was an upset"
        proj = f" and projected {away} {pred['proj_away']:.0f}–{pred['proj_home']:.0f} {home}" if pd.notna(pred.get("proj_home")) else ""
        paras.append(f"🤖 {verdict}: it gave the {nick(W)} a {100 * pw:.0f}% chance before tip-off{proj}.")
    try:
        r = model_now()["ratings"]
        paras.append(f"The {nick(W)} are now {r.loc[W, 'w']}-{r.loc[W, 'l']}; the {nick(L)} are {r.loc[L, 'w']}-{r.loc[L, 'l']}.")
    except Exception:
        pass
    return paras


def recap_hero(R):
    home, away = R["home"], R["away"]
    ch, ca = TEAMS[home]["c1"], TEAMS[away]["c1"]
    tag = "FINAL" + ("" if R["outcome"] == "REG" else f" / {R['outcome']}")
    try:
        when = pd.Timestamp(R["date"]).tz_convert(ET).strftime("%a %b %d, %Y")
    except Exception:
        when = R["date"]
    st.markdown(
        f'<div class="rc-hero" style="--ch:{ch};--ca:{ca}"><div class="rc-sc">'
        f'<div class="t"><img src="{logo_url(away)}"><br>{away}</div>'
        f'<div class="g{" lose" if R["fa"] < R["fh"] else ""}">{R["fa"]}</div><div class="mid">{tag}</div>'
        f'<div class="g{" lose" if R["fh"] < R["fa"] else ""}">{R["fh"]}</div>'
        f'<div class="t"><img src="{logo_url(home)}"><br>{home}</div></div>'
        f'<div class="rc-head">{esc(recap_headline(R))}</div>'
        f'<div class="rc-sub">{esc(when)}{" · " + esc(R["venue"]) if R["venue"] else ""}</div></div>',
        unsafe_allow_html=True)


def stat_bars(R):
    home, away = R["home"], R["away"]
    ch, ca = TEAMS[home]["c1"], TEAMS[away]["c1"]
    ch = ch if ch != "#000000" else "#888"; ca = ca if ca != "#000000" else "#888"
    want = [("FG %", "fieldGoalPct"), ("3PT made", "threePointFieldGoalsMade-threePointFieldGoalsAttempted"),
            ("FT made", "freeThrowsMade-freeThrowsAttempted"), ("Rebounds", "totalRebounds"), ("Assists", "assists"),
            ("Turnovers", "turnovers"), ("Steals", "steals"), ("Blocks", "blocks"), ("Points in paint", "pointsInPaint"),
            ("Fast break pts", "fastBreakPoints"), ("Largest lead", "largestLead")]
    rows = []
    ta, th = R["tstats"].get(away, {}), R["tstats"].get(home, {})
    for label, key in want:
        a, h = ta.get(key), th.get(key)
        if a in (None, "") or h in (None, ""):
            continue
        try:
            av, hv = float(str(a).split("-")[0]), float(str(h).split("-")[0])
        except ValueError:
            continue
        tot = max(av + hv, 1e-9)
        rows.append(f'<div class="rc-bar"><span class="v">{esc(str(a))}</span>'
                    f'<span class="tr a"><span style="width:{100 * av / tot:.0f}%;background:{ca}"></span></span>'
                    f'<span class="l">{esc(label)}</span>'
                    f'<span class="tr"><span style="width:{100 * hv / tot:.0f}%;background:{ch}"></span></span>'
                    f'<span class="v r">{esc(str(h))}</span></div>')
    if rows:
        st.markdown(f'<div class="rc-bars"><div class="rc-bar"><b>{away}</b><span></span><span></span><span></span>'
                    f'<b style="text-align:right">{home}</b></div>{"".join(rows)}</div>', unsafe_allow_html=True)


def real_events(R):
    """The real game turned into the court animation's format: every shot, free-throw trip and turnover at its real time."""
    home, away = R["home"], R["away"]
    teams, idx = {}, {}
    for side, t in (("H", home), ("A", away)):
        ps = sorted([v for v in R["players"].values() if v["team"] == t and not v["dnp"]],
                    key=lambda v: (not v["starter"], -v["MIN"]))
        teams[side] = pd.DataFrame([dict(name=v["name"], jersey=v["jersey"], min=v["MIN"], player_id=v["pid"]) for v in ps]) \
            if ps else pd.DataFrame([dict(name=nick(t), jersey="", min=48, player_id="0")])
        for i, v in enumerate(ps):
            idx[v["pid"]] = (side, i)
    on = {s: list(range(min(5, len(teams[s])))) for s in ("H", "A")}
    side_of = {home: "H", away: "A"}

    def put_on(side, i, keep=()):
        """Make sure player i is on the court (swap out the lowest-minutes player we don't need right now)."""
        if i is None or i in on[side]:
            return
        if len(on[side]) < 5:
            on[side].append(i)
            return
        t = teams[side]
        cand = [j for j in on[side] if j not in keep] or on[side]
        out = min(cand, key=lambda j: t.loc[j, "min"] if j < len(t) else 0)
        on[side][on[side].index(out)] = i

    def who(pid, side):
        hit = idx.get(pid)
        return hit[1] if hit and hit[0] == side else None

    events = []
    plays = R["plays"]
    k = 0
    while k < len(plays):
        p = plays[k]
        side = side_of.get(p["team"])
        typ, text = p["typ"].lower(), p["text"].lower()
        if side is None:
            k += 1
            continue
        if "substitution" in typ or "enters the game" in text:
            if len(p["parts"]) >= 2:
                i_in, i_out = who(p["parts"][0], side), who(p["parts"][1], side)
                if i_in is not None:
                    if i_out is not None and i_out in on[side]:
                        on[side][on[side].index(i_out)] = i_in
                    else:
                        put_on(side, i_in)
            k += 1
            continue
        shooter = who(p["parts"][0], side) if p["parts"] else None
        ev = None
        if "free throw" in typ or "free throw" in text:
            made, j = 0, k
            while j < len(plays) and ("free throw" in plays[j]["typ"].lower() or "free throw" in plays[j]["text"].lower()) \
                    and plays[j]["team"] == p["team"] and plays[j]["parts"][:1] == p["parts"][:1]:
                made += plays[j]["value"] if plays[j]["scoring"] else 0
                j += 1
            q = plays[j - 1]
            ev = dict(type="ft2" if made >= 2 else "ft1", pts=int(made), text=f"{_pname(R, p['parts'][0]) if p['parts'] else nick(p['team'])} "
                      f"makes {made} at the line", src=q)
            k = j
        elif p["shooting"] or "jump shot" in text or "layup" in text or "dunk" in text or "three point" in text:
            three = "three point" in text or "3-pt" in text or "three-point" in text or p["value"] == 3
            made = p["scoring"]
            ev = dict(type=("make3" if three else "make2") if made else ("miss3" if three else "miss2"),
                      pts=p["value"] if made else 0, text=p["text"], src=p,
                      ast=who(p["parts"][1], side) if made and len(p["parts"]) > 1 else None,
                      blk=(who(p["parts"][1], "A" if side == "H" else "H") if (not made and "block" in text and len(p["parts"]) > 1) else None),
                      dunk="dunk" in text)
            k += 1
            if not made and k < len(plays) and "rebound" in (plays[k]["typ"] + plays[k]["text"]).lower():
                rp = plays[k]
                rs = side_of.get(rp["team"])
                if rs and rp["parts"]:
                    ev["reb"], ev["reb_side"] = who(rp["parts"][0], rs), rs
                k += 1
        elif "turnover" in typ or "turnover" in text or "bad pass" in text or "traveling" in text:
            ev = dict(type="tov", pts=0, text=p["text"], src=p,
                      stl=who(p["parts"][1], "A" if side == "H" else "H") if "steal" in text and len(p["parts"]) > 1 else None)
            k += 1
        else:
            k += 1
            continue
        src = ev.pop("src")
        if shooter is None:
            shooter = on[side][0] if on[side] else 0
        put_on(side, shooter)
        opp = "A" if side == "H" else "H"
        keep = {side: {shooter}, opp: set()}
        for key_, s2 in (("ast", side), ("stl", opp), ("blk", opp), ("reb", ev.get("reb_side"))):
            if ev.get(key_) is not None and s2:
                put_on(s2, ev[key_], keep[s2])
                keep[s2].add(ev[key_])
        prev_m = (events[-1]["sh"] - events[-1]["sa"]) if events else 0
        m = src["hs"] - src["as_"]
        late = src["per"] >= 4 and src["left"] <= 120
        events.append(dict(q=src["per"], clock=round(src["left"], 1), side=side, type=ev["type"], pts=int(ev["pts"]),
                           shooter=int(shooter), ast=ev.get("ast"), reb=ev.get("reb"), reb_side=ev.get("reb_side"),
                           stl=ev.get("stl"), blk=ev.get("blk"), sh=src["hs"], sa=src["as_"], wp=round(src.get("wp", 0.5), 4),
                           text=ev["text"], on_h=list(on["H"]), on_a=list(on["A"]), dunk=bool(ev.get("dunk")),
                           big=bool(late and ev["pts"] > 0 and (np.sign(m) != np.sign(prev_m) or abs(m) <= 3)
                                    or (R["dagger"] is not None and src["id"] == R["dagger"]["id"]))))
    if events:
        events[-1]["sh"], events[-1]["sa"] = R["fh"], R["fa"]
        events[-1]["wp"] = 1.0 if R["fh"] > R["fa"] else 0.0
    return events, teams


def show_recap(eid):
    try:
        R = build_recap(str(eid))
    except Exception as e:
        st.warning(f"Couldn't load this game from ESPN ({e.__class__.__name__}). Try again in a few minutes.")
        return
    if R is None:
        st.warning("This game's final data isn't available yet. Try again in a few minutes.")
        return
    home, away = R["home"], R["away"]
    recap_hero(R)
    st.markdown('<div class="rc-story">' + "".join(f"<p>{esc(p)}</p>" for p in recap_story(R)) + "</div>", unsafe_allow_html=True)
    why = why_they_won(R)
    if why:
        st.markdown("**🔑 Why they won**")
        for w_ in why:
            st.markdown(f"- {w_}")
    png = share_picture(R)
    if png:
        st.download_button("📸 Download share picture", png, file_name=f"{away}-at-{home}-{R['date'][:10]}.png", mime="image/png",
                           key=f"rc_png_{eid}")
    wkey = f"rc_watch_{eid}"
    if R["plays"]:
        if st.button("🎬 Hide the replay" if st.session_state.get(wkey) else "🎬 Watch this game on the court",
                     key=f"rc_wbtn_{eid}", type="primary", width="stretch"):
            st.session_state[wkey] = not st.session_state.get(wkey)
            st.rerun()
        if st.session_state.get(wkey):
            st.caption("Every real shot, free-throw trip and turnover from this game, in order, with the real score, clock and "
                       "players. Use ⏩ Next highlight or the quarter buttons to skip ahead.")
            events, teams = real_events(R)
            if events:
                stars = [f"{v['team']} {v['name']}: {v['PTS']} pts, {v['REB']} reb, {v['AST']} ast" for v in R["stars"]]
                t0 = st.session_state.pop(f"rc_start_{eid}", None)
                start = 0
                if t0 is not None:
                    el = [_elapsed(e["q"], e["clock"]) for e in events]
                    start = next((i for i, x in enumerate(el) if x >= t0), 0)
                render_animation(events, teams, home, away, R["wp"]["v"][0], stars, 0, sub="Real game replay · ESPN play-by-play",
                                 start=start)
            else:
                st.info("Not enough play-by-play detail to replay this one.")
    stat_bars(R)
    t_sc, t_pl, t_fl, t_md, t_bet = st.tabs(["📋 Scoring", "⭐ Players", "📈 Game flow", "🤖 Model vs reality", "💰 Your bets"])
    with t_sc:
        cols = [_qlabel(k) for k in range(1, R["n_per"] + 1)]
        rows = []
        for t in (away, home):
            r = {"Team": t}
            for k, c in enumerate(cols):
                r[c] = R["lines"][t][k] if k < len(R["lines"][t]) else None
            r["Final"] = R["fa"] if t == away else R["fh"]
            rows.append(r)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown("**🔥 Key moments**")
        moments = []
        if R["runs"]:
            for r in R["runs"][:3]:
                moments.append((r["start"]["t"], r["team"], f"{r['pts']}-0 {nick(r['team'])} run", f"{_qlabel(r['start']['per'])} "
                                f"{int(r['start']['left'] // 60)}:{int(r['start']['left'] % 60):02d}", r["end"]))
        for t in (home, away):
            p = R["big_lead_at"][t]
            if p and R["big_lead"][t] >= 5:
                moments.append((p["t"], t, f"{nick(t)} biggest lead: {R['big_lead'][t]}",
                                f"{_qlabel(p['per'])} {int(p['left'] // 60)}:{int(p['left'] % 60):02d}", p))
        d = R["dagger"]
        if d:
            moments.append((d["t"], R["winner"], f"Ahead for good: {_pname(R, d['parts'][0]) if d['parts'] else nick(R['winner'])}'s {_shot_word(d)}",
                            f"{_qlabel(d['per'])} {int(d['left'] // 60)}:{int(d['left'] % 60):02d}", d))
        if not moments:
            st.caption("No play-by-play for this game.")
        for k_, (t_, team, txt, tm, p) in enumerate(sorted(moments, key=lambda m: m[0])):
            gw = '<span class="rc-tag gw">DAGGER</span>' if d and p is d else ""
            c1, c2 = st.columns([6, 1], vertical_alignment="center")
            c1.markdown(f'<div class="rc-play"><span class="tm">{esc(tm)}</span><img src="{logo_url(team)}">'
                        f'<span class="w"><b>{esc(txt)}</b>{gw}<br><span style="opacity:.75;font-size:.82rem">{esc(p["text"])}</span></span>'
                        f'<span class="sc">{away} {p["as_"]}–{p["hs"]} {home}</span></div>', unsafe_allow_html=True)
            if c2.button("▶ Watch", key=f"rc_play_{eid}_{k_}", help="Replay this moment on the court"):
                st.session_state[f"rc_watch_{eid}"] = True
                st.session_state[f"rc_start_{eid}"] = float(p["t"]) - 25
                st.rerun()
        crunch = [p for p in R["plays"] if p["scoring"] and p["per"] >= 4 and p["left"] <= 300 and p["per"] == R["n_per"]]
        if crunch:
            with st.expander(f"⏱️ Every basket in the last 5 minutes ({len(crunch)})"):
                st.dataframe(pd.DataFrame([{"Time": f"{_qlabel(p['per'])} {int(p['left'] // 60)}:{int(p['left'] % 60):02d}",
                                            "Team": p["team"], "Play": p["text"], "Score": f"{away} {p['as_']}–{p['hs']} {home}"}
                                           for p in crunch]), hide_index=True, width="stretch")
    with t_pl:
        st.markdown("**⭐ Top performers**")
        cols = st.columns(3)
        for k, (c, v) in enumerate(zip(cols, R["stars"])):
            c.markdown(f'<div class="rc-star"><div class="n">⭐ {["1st", "2nd", "3rd"][k]} star</div>'
                       f'<img src="{headshot(v["pid"])}" onerror="this.src=\'{logo_url(v["team"])}\'" alt="">'
                       f'<div class="p">{esc(v["name"])}</div><div class="s">{v["team"]} · {v["PTS"]} pts · {v["REB"]} reb · '
                       f'{v["AST"]} ast</div></div>', unsafe_allow_html=True)
        for t in (away, home):
            st.markdown(team_line(t), unsafe_allow_html=True)
            df = pd.DataFrame([{"Player": v["name"], "": "⭐" if v["starter"] else "", "MIN": v["MIN"], "PTS": v["PTS"], "REB": v["REB"],
                                "AST": v["AST"], "STL": v["STL"], "BLK": v["BLK"], "TO": v["TO"], "FG": f"{v['FGM']}-{v['FGA']}",
                                "3PT": f"{v['TPM']}-{v['TPA']}", "FT": f"{v['FTM']}-{v['FTA']}", "+/-": v["PM"]}
                               for v in R["players"].values() if v["team"] == t and not v["dnp"] and v["MIN"] > 0])
            if len(df):
                st.dataframe(df.sort_values("MIN", ascending=False), hide_index=True, width="stretch")
    with t_fl:
        wp = R["wp"]
        hc = TEAMS[home]["c1"] if TEAMS[home]["c1"] != "#000000" else "#cccccc"
        fig = go.Figure(go.Scatter(x=wp["t"], y=[100 * v for v in wp["v"]], mode="lines", line=dict(color=hc, width=3),
                                   fill="tozeroy", name=f"{home} win %"))
        if R["swing"]:
            p = R["swing"][1]
            fig.add_annotation(x=p["t"] / 60, y=100 * p["wp"], text="Biggest swing", showarrow=True, arrowhead=2, ay=-36)
        for k in range(1, R["n_per"]):
            fig.add_vline(x=sum(_plen(j) for j in range(1, k + 1)) / 60, line_dash="dot", line_color="#555")
        fig.update_layout(title=f"{home} win probability through the real game", xaxis_title="minute",
                          yaxis=dict(range=[0, 100], title="%"), **PLOT, height=300)
        st.plotly_chart(fig, width="stretch", key=f"rc_wp_{eid}")
        st.caption("From ESPN's win-probability feed." if R["espn_wp"] else
                   "Worked out from the real score and time left, starting from the model's pre-game spread.")
        sp = [p for p in R["plays"] if p["scoring"]]
        if sp:
            mg = [p["hs"] - p["as_"] for p in sp]
            fig2 = go.Figure(go.Bar(x=[p["t"] / 60 for p in sp], y=mg,
                                    marker_color=[hc if m > 0 else (TEAMS[away]["c1"] if TEAMS[away]["c1"] != "#000000" else "#888") for m in mg]))
            fig2.update_layout(title=f"Score margin (up = {home} leading)", xaxis_title="minute", **PLOT, height=260, bargap=0)
            st.plotly_chart(fig2, width="stretch", key=f"rc_mg_{eid}")
        st.caption(f"{R['lead_changes']} lead changes · {R['ties']} ties · biggest leads: {home} {R['big_lead'][home]}, {away} {R['big_lead'][away]}")
    with t_md:
        pred = R["pred"]
        if not pred or pd.isna(pred.get("home_win")):
            st.info("This game wasn't saved before tip-off, so there's no prediction to compare. The daily robot saves every game automatically.")
        else:
            ph = float(pred["home_win"])
            pick = home if ph >= 0.5 else away
            right = pick == R["winner"]
            margin, tot = R["fh"] - R["fa"], R["fh"] + R["fa"]
            k = st.columns(4)
            k[0].metric("Model's pick", f"{pick} {'✅' if right else '❌'}", f"{100 * max(ph, 1 - ph):.0f}% to win", delta_color="off")
            k[1].metric("Projected score", f"{pred['proj_away']:.0f}–{pred['proj_home']:.0f}", f"real {R['fa']}–{R['fh']}", delta_color="off")
            k[2].metric("Total points", f"{tot}", f"projected {pred['model_total']:.0f}", delta_color="off")
            k[3].metric("Margin miss", f"{abs(margin - pred['model_margin']):.1f} pts", f"model {home} {-pred['model_margin']:+.1f}", delta_color="off")
            if pd.notna(pred.get("mkt_spread")):
                e = pred["model_margin"] + pred["mkt_spread"]
                side_t = home if e > 0 else away
                cover = margin + pred["mkt_spread"]
                res_ = "➖ push" if cover == 0 else ("✅ covered" if (cover > 0) == (e > 0) else "❌ didn't cover")
                st.markdown(f"Against the spread ({home} {pred['mkt_spread']:+g}): the model leaned **{side_t}** — {res_}.")
            if pd.notna(pred.get("mkt_total")):
                side_o = "Over" if pred["model_total"] > pred["mkt_total"] else "Under"
                hit_ = (tot > pred["mkt_total"]) if side_o == "Over" else (tot < pred["mkt_total"])
                st.markdown(f"Total ({pred['mkt_total']:g}): the model leaned **{side_o}** — "
                            f"{'➖ push' if tot == pred['mkt_total'] else ('✅ hit' if hit_ else '❌ missed')} with {tot} points.")
        pp = load_cached("player_preds.csv")
        pp = pp[pp.event_id.astype(str) == str(eid)] if len(pp) else pp
        if len(pp):
            box = pd.DataFrame([dict(event_id=str(eid), player_id=v["pid"], pts=v["PTS"], reb=v["REB"], ast=v["AST"], fg3m=v["TPM"])
                                for v in R["players"].values()])
            gp_ = grade_props(pp, box)
            if len(gp_):
                st.markdown(f"**🎯 Model's player props: {int(gp_.hit.sum())}-{int((~gp_.hit.astype(bool)).sum())}** "
                            f"({gp_.hit.mean():.0%})")
                best = gp_.sort_values("conf", ascending=False).head(12)
                st.dataframe(pd.DataFrame({"Player": best.name, "Stat": best.stat.map(STAT_NAMES), "Pick": best.pick + " " + best.line.astype(str),
                                           "Model": (100 * best.conf).round(0).astype(int).astype(str) + "%", "Actual": best.actual,
                                           "Result": np.where(best.hit, "✅", "❌")}), hide_index=True, width="stretch")
    with t_bet:
        bets = load_table("bets.csv")
        mine = bets[bets.event_id.astype(str) == str(eid)] if len(bets) else bets
        if not len(mine):
            st.info("You didn't log any bets on this game.")
        else:
            b, _ = grade_bets(mine, model_now()["ev"])
            prof = pd.to_numeric(b.profit, errors="coerce").fillna(0).sum()
            k = st.columns(2)
            k[0].metric("Bets", len(b), f"{int((b.status == 'won').sum())} won", delta_color="off")
            k[1].metric("Profit", f"${prof:,.2f}", "on this game", delta_color="normal" if prof else "off")
            st.dataframe(pd.DataFrame({"Bet": b.kind + ": " + b.pick.astype(str), "Odds": b.odds, "Stake": b.stake,
                                       "Result": b.status, "Profit": b.profit}), hide_index=True, width="stretch")


def page_recaps():
    model = model_now()
    st.markdown(RECAP_CSS, unsafe_allow_html=True)
    top = st.columns([3, 2], vertical_alignment="bottom")
    top[0].markdown("## 📰 Recaps")
    if model["demo"]:
        demo_banner(model)
        st.info("Recaps are built from ESPN's real play-by-play, so they show up once ESPN data loads.")
        return
    qp = st.query_params
    if "recap_day" not in st.session_state:
        try:
            st.session_state["recap_day"] = dt.date.fromisoformat(qp.get("day", ""))
        except ValueError:
            d = today_et()
            done = games_on(model, d)
            st.session_state["recap_day"] = d if (len(done) and (done.state == "post").any()) else d - dt.timedelta(days=1)
        if qp.get("game"):
            st.session_state["recap_eid"] = str(qp["game"])
    day = top[1].date_input("Date", key="recap_day", label_visibility="collapsed")
    games = games_on(model, day)
    games = games[games.state == "post"] if len(games) else games
    if not len(games):
        st.info(f"No finished NBA games on {day:%A, %B %d} yet. Recaps show up as soon as a game ends.")
        return
    labels = {r.event_id: f"{r.away} {int(r.away_pts)} – {int(r.home_pts)} {r.home}" for _, r in games.iterrows()}
    want = st.session_state.pop("recap_eid", None)
    if want in labels:
        st.session_state["_rc_pick"] = want
    if st.session_state.get("_rc_pick") not in labels:
        st.session_state["_rc_pick"] = list(labels)[0]
    st.pills("Game", list(labels), format_func=lambda i: labels[i], key="_rc_pick", label_visibility="collapsed")
    eid = st.session_state.get("_rc_pick") or list(labels)[0]
    st.query_params.update(day=day.isoformat(), game=str(eid))     # the page address is a shareable link to this recap
    with st.spinner("Writing the recap…"):
        show_recap(eid)


def open_recap(eid, day):
    st.session_state["recap_eid"] = str(eid)
    st.session_state["recap_day"] = day
    st.switch_page(PAGES["recaps"])


WHY_STATS = [("fieldGoalPct", "shooting", 4.5, False, "%"), ("threePointFieldGoalsMade-threePointFieldGoalsAttempted", "threes", 3.5, False, " made"),
             ("totalRebounds", "rebounding", 5.0, False, ""), ("turnovers", "turnovers", 3.0, True, ""),
             ("assists", "ball movement (assists)", 4.0, False, ""), ("freeThrowsMade-freeThrowsAttempted", "free throws", 4.0, False, " made"),
             ("pointsInPaint", "points in the paint", 8.0, False, ""), ("fastBreakPoints", "fast-break points", 5.0, False, ""),
             ("turnoverPoints", "points off turnovers", 5.0, False, "")]


def why_they_won(R):
    """The stats where the winner beat the loser by the most (relative to a normal game)."""
    W, L = R["winner"], R["loser"]
    tw, tl = R["tstats"].get(W, {}), R["tstats"].get(L, {})
    out = []
    for key, word, sd, lower_better, unit in WHY_STATS:
        a, b = tw.get(key), tl.get(key)
        if a in (None, "") or b in (None, ""):
            continue
        try:
            av, bv = float(str(a).split("-")[0]), float(str(b).split("-")[0])
        except ValueError:
            continue
        z = (av - bv) / sd * (-1 if lower_better else 1)
        if z >= 0.6:
            if lower_better:
                txt = f"**Fewer {word}:** {nick(W)} {int(av)} to {int(bv)}"
            else:
                txt = f"**Won the {word}:** {nick(W)} {a}{unit} to {b}{unit}"
            out.append((z, txt))
    bench = {}
    for t in (W, L):
        bench[t] = sum(v["PTS"] for v in R["players"].values() if v["team"] == t and not v["starter"])
    if bench[W] - bench[L] >= 10:
        out.append(((bench[W] - bench[L]) / 10, f"**Bench:** {nick(W)} reserves outscored {nick(L)}'s {bench[W]}–{bench[L]}"))
    if R["runs"] and R["runs"][0]["team"] == W and R["runs"][0]["pts"] >= 12:
        out.append((1.0, f"**The big run:** a {R['runs'][0]['pts']}-0 burst {_when(R['runs'][0]['start']['per'], R['runs'][0]['start']['left'])}"))
    return [t for _, t in sorted(out, key=lambda x: -x[0])[:4]]


@st.cache_data(ttl=86400, show_spinner=False)
def _logo_img(abbr):
    from PIL import Image
    try:
        r = requests.get(logo_url(abbr), timeout=8)
        return Image.open(io.BytesIO(r.content)).convert("RGBA")
    except Exception:
        return None


def share_picture(R):
    """A square picture of the final: logos, score, headline and top performers."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return None
    W_, H_ = 1080, 1080
    img = Image.new("RGB", (W_, H_), "#0b0f17")
    d = ImageDraw.Draw(img)
    ca, ch = TEAMS[R["away"]]["c1"], TEAMS[R["home"]]["c1"]
    for x in range(W_):
        k = x / W_
        c1 = tuple(int(ca[i:i + 2], 16) for i in (1, 3, 5)); c2 = tuple(int(ch[i:i + 2], 16) for i in (1, 3, 5))
        mid = (20, 27, 42)
        col = tuple(int(c1[j] * (1 - k * 2.5) + mid[j] * k * 2.5) if k < 0.4 else
                    (int(mid[j] * (1 - (k - 0.6) * 2.5) + c2[j] * (k - 0.6) * 2.5) if k > 0.6 else mid[j]) for j in range(3))
        d.line([(x, 0), (x, 420)], fill=col)

    def font(size, bold=True):
        for name in (["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]):
            try:
                return ImageFont.truetype(name, size)
            except Exception:
                continue
        return ImageFont.load_default()
    for t, x in ((R["away"], 150), (R["home"], 930)):
        lg = _logo_img(t)
        if lg is not None:
            lg = lg.resize((190, 190))
            img.paste(lg, (x - 95, 60), lg)
        d.text((x, 290), t, font=font(48), fill="white", anchor="mm")
    d.text((362, 170), str(R["fa"]), font=font(108), fill="white" if R["fa"] > R["fh"] else "#9aa6bf", anchor="mm")
    d.text((540, 170), "–", font=font(80), fill="#9aa6bf", anchor="mm")
    d.text((718, 170), str(R["fh"]), font=font(108), fill="white" if R["fh"] > R["fa"] else "#9aa6bf", anchor="mm")
    d.text((540, 300), "FINAL" + ("" if R["outcome"] == "REG" else f" / {R['outcome']}"), font=font(34), fill="#ffd34d", anchor="mm")
    head = recap_headline(R)
    words, lines, cur = head.split(), [], ""
    for w in words:
        if len(cur + " " + w) > 30:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    y = 500
    for ln in lines[:3]:
        d.text((540, y), ln, font=font(52), fill="white", anchor="mm"); y += 66
    y += 30
    for k, v in enumerate(R["stars"][:3]):
        d.text((540, y), f"{'⭐' if False else ['1st', '2nd', '3rd'][k]} star  {v['name']} ({v['team']})", font=font(36), fill="#ffd34d", anchor="mm")
        d.text((540, y + 44), f"{v['PTS']} pts · {v['REB']} reb · {v['AST']} ast", font=font(32, False), fill="#cfd6e6", anchor="mm")
        y += 108
    d.text((540, 1040), "NBA Sim · recap", font=font(28, False), fill="#6b7895", anchor="mm")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


# ===========================================================================
#  v2 pages: Today, My Team, Players, Live, Stats Lab + upgraded Betting / Season / Races / Tracker
# ===========================================================================
LIGHT_CSS = """<style>
.stApp, [data-testid="stHeader"] {background:#f5f7fb !important; color:#141b2a !important}
.stApp p, .stApp span, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp li, .stApp div {color:#141b2a}
.card, .gcard {background:#ffffff !important; border-color:#d9dfeb !important}
.muted {color:#5b6680 !important} .pill {background:#e7ebf3; color:#2b3550}
.rc-hero .rc-head, .rc-hero .rc-sub, .rc-hero .t, .rc-hero .g, .rc-hero .mid {color:#fff !important}
</style>"""

MY_TEAM_DEFAULT = "MIN"


def search_box(model, key):
    """Search any team or player and jump to its page."""
    pg = season_data(model, "player_games.csv")
    opts = [f"🏀 {TEAMS[t]['name']}" for t in ABBRS]
    if len(pg):
        players = pg.drop_duplicates("player_id")[["player_id", "name", "team"]]
        opts += [f"👤 {n} ({t})" for n, t in zip(players.name, players.team)]
    pick = st.selectbox("🔎 Search teams & players", [""] + opts, index=0, key=key, placeholder="Type a team or player…",
                        label_visibility="collapsed")
    if pick:
        if pick.startswith("🏀"):
            nm = pick[2:].strip()
            st.session_state.my_team = next(t for t in ABBRS if TEAMS[t]["name"] == nm)
            st.session_state[key] = ""
            st.switch_page(PAGES["team"])
        else:
            nm = pick[2:pick.rfind("(")].strip()
            st.session_state.player_pick = nm
            st.session_state[key] = ""
            st.switch_page(PAGES["players"])


def _open_bets_html(bets, ev):
    if len(bets) == 0:
        return ""
    o = bets[bets.status == "open"]
    return f"{len(o)} open bet{'s' if len(o) != 1 else ''} · ${pd.to_numeric(o.stake, errors='coerce').fillna(0).sum():,.0f} at stake" if len(o) else ""


# ------------------------------- Today --------------------------------------
def page_today():
    model = model_now(); demo_banner(model)
    c = st.columns([3, 2], vertical_alignment="bottom")
    c[0].title("📅 Today")
    with c[1]:
        search_box(model, "srch_today")
    d = today_et()
    pred = slate_predictions(model, d)
    ev = model["ev"]

    # top cards: my team, model record, bankroll, parlay
    bets = load_table("bets.csv")
    bets_g, _ = grade_bets(bets, ev)
    preds = grade_predictions(load_table("predictions.csv"), ev)
    k = st.columns(4)
    mt = st.session_state.get("my_team", MY_TEAM_DEFAULT)
    nxt = ev[((ev.home == mt) | (ev.away == mt)) & (ev.state != "post")].head(1)
    if len(nxt):
        g = nxt.iloc[0]
        p = project(model, g.home, g.away)
        pw = p["win"] if g.home == mt else 1 - p["win"]
        opp = g.away if g.home == mt else g.home
        k[0].markdown(f'<div class="card"><div class="muted">MY TEAM · next game</div>{team_line(mt)}'
                      f'<div>{"vs" if g.home == mt else "@"} {opp} · {g.date:%a %b %d}</div><div class="big">{pw:.0%}</div></div>',
                      unsafe_allow_html=True)
    if len(preds) and preds.final.any():
        f = preds[preds.final]
        y = f[pd.to_datetime(f.date).dt.date == d - dt.timedelta(days=1)]
        k[1].markdown(f'<div class="card"><div class="muted">MODEL RECORD</div><div class="big">{int(f.correct.sum())}-{int((~f.correct.astype(bool)).sum())}</div>'
                      f'<div class="muted">last night {int(y.correct.sum())}-{int((~y.correct.astype(bool)).sum())}</div></div>', unsafe_allow_html=True)
    if len(bets_g):
        pr_ = pd.to_numeric(bets_g.profit, errors="coerce").fillna(0).sum()
        k[2].markdown(f'<div class="card"><div class="muted">MY BETS</div><div class="big" style="color:{"#2ecc71" if pr_ >= 0 else "#ff5a5a"}">'
                      f'{"+" if pr_ >= 0 else "−"}${abs(pr_):,.0f}</div><div class="muted">{_open_bets_html(bets_g, ev)}</div></div>', unsafe_allow_html=True)
    par = todays_parlay(model, pred, d)
    if par is not None:
        legs = json.loads(par["legs"])
        k[3].markdown(f'<div class="card pick"><div class="muted">🎰 PARLAY OF THE DAY</div><div class="big">{fmt_odds(prob_to_american(1 / par["dec_odds"]) if par["dec_odds"] > 1 else 100)}</div>'
                      f'<div class="muted">{len(legs)} legs · model {par["prob"]:.0%}</div></div>', unsafe_allow_html=True)

    st.subheader("Tonight")
    if len(pred) == 0:
        st.info("No NBA games today.")
    else:
        for _, r in pred.iterrows():
            live = r.state == "in"
            score = f"{int(r.away_pts)}–{int(r.home_pts)}" if r.state != "pre" and pd.notna(r.home_pts) else f"{1 - r.home_win:.0%} – {r.home_win:.0%}"
            c = st.columns([5, 2, 2], vertical_alignment="center")
            c[0].markdown(f'<div class="trow">{tlogo(r.away, 28)} <b>{r.away}</b> @ {tlogo(r.home, 28)} <b>{r.home}</b> '
                          f'<span class="muted">{"🔴 " if live else ""}{esc(str(r.status_text))}</span></div>', unsafe_allow_html=True)
            c[1].markdown(f"**{score}**")
            if r.state == "post" and not model["demo"]:
                if c[2].button("📰 Recap", key=f"td_rc_{r.event_id}", width="stretch"):
                    open_recap(r.event_id, d)
            elif live:
                if c[2].button("🔴 Live", key=f"td_lv_{r.event_id}", width="stretch"):
                    st.switch_page(PAGES["live"])
            elif c[2].button("Preview", key=f"td_gc_{r.event_id}", width="stretch"):
                st.session_state.gc_event = r.event_id
                st.session_state.gc_date_v = d
                st.switch_page(PAGES["gc"])

    pk = picks_of_day(pred[pred.state == "pre"]) if len(pred) and (pred.state == "pre").any() else {}
    if pk:
        st.subheader("🤖 The Bot's picks")
        rows = [f"🔒 **Lock:** {pk['lock'].pick} ({max(pk['lock'].home_win, 1 - pk['lock'].home_win):.0%})"]
        if "upset" in pk:
            rows.append(f"🚨 **Upset alert:** {pk['upset'][1]} ({pk['upset'][2]:.0%})")
        rows.append(f"🪙 **Coin flip:** {pk['coin'].away} @ {pk['coin'].home} ({pk['coin'].home_win:.0%} {pk['coin'].home})")
        st.markdown(" · ".join(rows))
    if par is not None:
        with st.expander("🎰 Parlay of the day — legs"):
            for l in json.loads(par["legs"]):
                st.markdown(f"- {l['game']}: **{leg_text(l)}** ({fmt_odds(l['odds'])}, model {l['p']:.0%})")
            st.caption(f"Pays {fmt_odds(prob_to_american(1 / par['dec_odds']))} · model chance {par['prob']:.0%}")
            if st.button("➕ Log this parlay ($10)", key="td_log_parlay"):
                legs = json.loads(par["legs"])
                add_bets([dict(date=str(d), event_id=legs[0]["event_id"], game=" + ".join(l["game"] for l in legs), kind="Parlay",
                               pick=" + ".join(leg_text(l) for l in legs), line="",
                               odds=float(prob_to_american(1 / par["dec_odds"])), model_prob=par["prob"], detail="")], 10.0)
                st.toast("✅ Parlay logged")

    y_ = d - dt.timedelta(days=1)
    last = ev[(ev.date == y_) & (ev.state == "post")]
    if len(last):
        st.subheader(f"Last night · {y_:%a %b %d}")
        cols = st.columns(3)
        for i, (_, r) in enumerate(last.iterrows()):
            w = r.home if r.home_pts > r.away_pts else r.away
            with cols[i % 3]:
                st.markdown(f'<div class="card"><div class="trow">{tlogo(r.away, 26)} {r.away} <b>{int(r.away_pts)}</b> – '
                            f'<b>{int(r.home_pts)}</b> {r.home} {tlogo(r.home, 26)}</div><div class="muted">{nick(w)} win</div></div>',
                            unsafe_allow_html=True)
                if not model["demo"] and st.button("📰 Recap", key=f"td_lrc_{r.event_id}", width="stretch"):
                    open_recap(r.event_id, y_)

    with st.expander("⚙️ Settings"):
        st.selectbox("My team", ABBRS, index=ABBRS.index(st.session_state.get("my_team", MY_TEAM_DEFAULT)),
                     format_func=lambda t: TEAMS[t]["name"], key="my_team_pick",
                     on_change=lambda: st.session_state.update(my_team=st.session_state.my_team_pick))
        st.toggle("☀️ Light mode", value=bool(st.session_state.get("light_on")), key="light_toggle",
                  on_change=lambda: st.session_state.update(light_on=st.session_state.light_toggle))


def leg_text(l):
    if l["kind"] == "Spread":
        return f"{l['pick']} {float(l['line']):+g}"
    if l["kind"] == "Total":
        return f"{l['pick']} {float(l['line']):g}"
    return f"{l['pick']} ML"


def todays_parlay(model, pred, d):
    pl = load_cached("parlays.csv")
    if len(pl):
        hit = pl[pl.date.astype(str) == str(d)]
        if len(hit):
            return hit.iloc[-1].to_dict()
    if len(pred) and (pred.state == "pre").any():
        return build_parlay(pred[pred.state == "pre"])
    return None


# ------------------------------- My Team -------------------------------------
def page_team():
    model = model_now(); demo_banner(model)
    ev, r = model["ev"], model["ratings"]
    c = st.columns([3, 2], vertical_alignment="bottom")
    t = c[1].selectbox("Team", ABBRS, index=ABBRS.index(st.session_state.get("my_team", MY_TEAM_DEFAULT)),
                       format_func=lambda x: TEAMS[x]["name"], key="team_page_pick")
    st.session_state.my_team = t
    c[0].markdown(f'<h1 style="margin:0">{tlogo(t, 56)} {TEAMS[t]["name"]}</h1>', unsafe_allow_html=True)
    conf = [x for x in ABBRS if TEAMS[x]["conf"] == TEAMS[t]["conf"]]
    seed = sorted(conf, key=lambda x: (-r.loc[x, "w"], r.loc[x, "l"])).index(t) + 1
    k = st.columns(5)
    k[0].metric("Record", f"{r.loc[t, 'w']}-{r.loc[t, 'l']}", f"#{seed} in the {'East' if TEAMS[t]['conf'] == 'E' else 'West'}", delta_color="off")
    k[1].metric("Net rating", f"{r.loc[t, 'net']:+.1f}", f"#{rank_of(r.net, t)} in NBA", delta_color="off")
    k[2].metric("Offense", f"#{rank_of(r.off, t)}", f"{r.loc[t, 'off']:+.1f} per 100", delta_color="off")
    k[3].metric("Defense", f"#{rank_of(r.de, t, True)}", f"{r.loc[t, 'de']:+.1f} per 100", delta_color="off")
    k[4].metric("Pace", f"#{rank_of(r.pace, t)}", f"{r.loc[t, 'pace']:.1f} poss", delta_color="off")

    tabs = st.tabs(["📅 Schedule", "📈 Odds trend", "🩼 Injuries", "⭐ Players", "🎯 Shots", "⏱️ Clutch & lineups", "📰 Recent recaps"])
    games = ev[(ev.home == t) | (ev.away == t)].sort_values("start")
    with tabs[0]:
        up = games[games.state != "post"].head(10)
        rows = []
        for _, g in up.iterrows():
            p = project(model, g.home, g.away, fatigue(ev, g.home, g.event_id)["pts"], fatigue(ev, g.away, g.event_id)["pts"])
            pw = p["win"] if g.home == t else 1 - p["win"]
            rows.append({"Date": g.date.strftime("%a %b %d"), "Opponent": ("vs " if g.home == t else "@ ") + (g.away if g.home == t else g.home),
                         "Win %": round(100 * pw), "Proj": f"{p['h_pts'] if g.home == t else p['a_pts']:.0f}–{p['a_pts'] if g.home == t else p['h_pts']:.0f}",
                         "Rest": ", ".join(fatigue(ev, t, g.event_id)["notes"]) or "normal"})
        st.markdown("**Next 10 games**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"Win %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%")})
        done = games[games.state == "post"].tail(10).iloc[::-1]
        st.markdown("**Last 10 games**")
        st.dataframe(pd.DataFrame({"Date": done.date.map(lambda x: x.strftime("%a %b %d")),
                                   "Opponent": np.where(done.home == t, "vs " + done.away, "@ " + done.home),
                                   "Result": [("W " if (h == t) == (hp > ap) else "L ") + f"{int(max(hp, ap))}–{int(min(hp, ap))}"
                                              for h, hp, ap in zip(done.home, done.home_pts, done.away_pts)]}),
                     hide_index=True, width="stretch")
    with tabs[1]:
        hist = load_cached("odds_history.csv")
        h_ = hist[hist.team == t].copy() if len(hist) else hist
        if len(h_):
            for col in ("playoffs", "top_seed", "title"):
                h_[col] = pd.to_numeric(h_[col], errors="coerce")
            fig = go.Figure([go.Scatter(x=h_.date, y=h_.playoffs, name="Playoffs %", line=dict(width=3, color=TEAMS[t]["c1"] if TEAMS[t]["c1"] != "#000000" else "#ccc")),
                             go.Scatter(x=h_.date, y=h_.title, name="Title %", line=dict(width=3, color="#ffd34d"))])
            fig.update_layout(title="Odds over time", yaxis_title="%", **PLOT, height=320)
            st.plotly_chart(fig, width="stretch")
        else:
            st.caption("The daily robot saves a snapshot every day, so this chart fills in over time.")
        ss_ = season_sim(model, n=1000, key=(model["season"], "team", round(float(model["ratings"].net.sum()), 4), len(ev)))
        k = st.columns(4)
        k[0].metric("Projected record", f"{ss_.loc[t, 'proj_w']:.0f}-{ss_.loc[t, 'proj_l']:.0f}")
        k[1].metric("Playoffs", f"{ss_.loc[t, 'playoffs']:.0f}%")
        k[2].metric("Conf finals", f"{ss_.loc[t, 'cf']:.1f}%")
        k[3].metric("Title", f"{ss_.loc[t, 'title']:.1f}%")
        sos = strength_of_schedule(model, key=(model["season"], len(ev), round(float(model["ratings"].net.sum()), 3)))
        srow = sos[sos.Team == t]
        if len(srow):
            s_ = srow.iloc[0]
            st.caption(f"Rest of schedule: #{s_['Rank (1 = hardest)']} hardest of 30 · {s_['Road games']} road games · "
                       f"{s_['Back-to-backs']} back-to-backs · rest edge {s_['Rest edge']:+d}")
    with tabs[2]:
        inj = _injuries_safe(model["demo"])
        ti = inj[inj.team == t]
        if len(ti):
            st.dataframe(pd.DataFrame({"Player": ti.name, "Status": ti.status, "Note": ti.note}), hide_index=True, width="stretch")
        else:
            st.caption("No one on the injury report.")
    pg = season_data(model, "player_games.csv")
    with tabs[3]:
        tab = season_player_table(pg, t)
        if len(tab):
            tab = tab.sort_values("min", ascending=False)
            st.dataframe(pd.DataFrame({"Player": tab.name, "GP": tab.gp, "MIN": tab["min"].round(1), "PTS": tab.pts.round(1),
                                       "REB": tab.reb.round(1), "AST": tab.ast.round(1), "3PM": tab.fg3m.round(1),
                                       "STL": tab.stl.round(1), "BLK": tab.blk.round(1)}), hide_index=True, width="stretch")
            pick = st.selectbox("Open a player page", [""] + list(tab.name), key="team_player_open")
            if pick:
                st.session_state.player_pick = pick
                st.switch_page(PAGES["players"])
        else:
            build_button(model, "team")
    with tabs[4]:
        shots = season_data(model, "shots.csv")
        if len(shots):
            cf, how = court_frame(shots)
            mine = cf[cf.team == t]
            c2 = st.columns(2)
            c2[0].plotly_chart(shot_chart(mine, cf, f"{t} shots"), width="stretch", key="team_shots")
            c2[1].plotly_chart(shot_chart(cf[cf.opp == t], cf, f"Opponents vs {t}"), width="stretch", key="team_opp_shots")
            st.dataframe(zone_table(mine, cf), hide_index=True, width="stretch")
        else:
            build_button(model, "team_shots")
    with tabs[5]:
        shots = season_data(model, "shots.csv")
        names = player_names(pg)
        cp = clutch_players(shots, names, t) if len(shots) else pd.DataFrame()
        ct = clutch_teams(shots, ev) if len(shots) else pd.DataFrame()
        if len(ct):
            me = ct[ct.Team == t]
            if len(me):
                st.markdown(f"**Clutch record** (within 5 points, last 5 minutes): **{int(me.W.iloc[0])}-{int(me.L.iloc[0])}**, "
                            f"net {int(me.Net.iloc[0]):+d} points in clutch time")
        if len(cp):
            st.dataframe(cp[["Player", "pts", "FG", "FG%", "3PM", "games"]].rename(columns={"pts": "Clutch pts", "games": "Games"}).head(8),
                         hide_index=True, width="stretch")
        lu = season_data(model, "lineups.csv")
        lt = lineup_table(lu, names, t, 10) if len(lu) else pd.DataFrame()
        if len(lt):
            st.markdown("**Best five-man lineups** (10+ minutes together)")
            st.dataframe(lt.drop(columns="Team").head(10), hide_index=True, width="stretch")
        if not len(cp) and not len(lt):
            build_button(model, "team_clutch")
    with tabs[6]:
        done = games[games.state == "post"].tail(8).iloc[::-1]
        if model["demo"]:
            st.caption("Recaps need real ESPN data.")
        for _, g in done.iterrows():
            won = (g.home == t) == (g.home_pts > g.away_pts)
            c = st.columns([5, 1], vertical_alignment="center")
            c[0].markdown(f"{'✅' if won else '❌'} {g.date:%b %d} · {g.away} {int(g.away_pts)} – {int(g.home_pts)} {g.home}")
            if not model["demo"] and c[1].button("📰", key=f"tm_rc_{g.event_id}"):
                open_recap(g.event_id, g.date)


def build_button(model, key):
    if model["demo"]:
        st.caption("Demo league: made-up season data.")
        return
    st.info("This needs the season's game data. The daily robot builds it automatically — or build it now (a few minutes the first time).")
    if st.button("🔄 Build season data now", key=f"build_{key}"):
        bar = st.progress(0.0)
        pg, k = update_game_data(model["ev"], max_new=1300, progress=bar.progress)
        st.session_state.pg = pg
        st.success(f"Added {k} games.")
        st.rerun()


# ------------------------------- Players --------------------------------------
def page_players():
    model = model_now(); demo_banner(model)
    st.title("👤 Players")
    pg = season_data(model, "player_games.csv")
    if len(pg) == 0:
        build_button(model, "players")
        return
    d = pg.copy()
    for col in ["min", "pts", "reb", "ast", "fg3m", "stl", "blk", "tov", "fga", "fgm", "fg3a", "fta", "ftm"]:
        if col in d:
            d[col] = pd.to_numeric(d[col], errors="coerce").fillna(0)
    d["date"] = pd.to_datetime(d.date)
    tab = season_player_table(d)
    tab = tab.sort_values("pts", ascending=False)
    names = list(tab.name)
    want = st.session_state.pop("player_pick", None)
    idx = names.index(want) if want in names else 0
    nm = st.selectbox("Player", names, index=idx, key="player_sel")
    row = tab[tab.name == nm].iloc[0]
    pid, team = row.player_id, row.team
    logs = d[d.player_id == pid].sort_values("date")
    st.markdown(f'<div class="card" style="display:flex;gap:14px;align-items:center">'
                f'<img src="{headshot(pid)}" onerror="this.src=\'{logo_url(team)}\'" style="width:96px;height:96px;border-radius:50%;object-fit:cover;background:#232d42">'
                f'<div><div class="big">{esc(nm)}</div>{team_line(team)}</div></div>', unsafe_allow_html=True)
    k = st.columns(6)
    for col, (lab, v) in zip(k, [("PTS", row.pts), ("REB", row.reb), ("AST", row.ast), ("3PM", row.fg3m), ("MIN", row["min"]), ("GP", row.gp)]):
        col.metric(lab, f"{v:.1f}" if lab != "GP" else int(v))
    t1, t2, t3, t4, t5 = st.tabs(["📈 Trends", "🎯 Prop history", "📋 Game log", "🏀 Shot chart", "🔮 Next game"])
    with t1:
        stat = st.segmented_control("Stat", ["pts", "reb", "ast", "fg3m", "min"], default="pts",
                                    format_func=lambda s: {"min": "Minutes"}.get(s, STAT_NAMES.get(s, s)), key="pl_trend") or "pts"
        roll = logs[stat].rolling(5, min_periods=1).mean()
        fig = go.Figure([go.Bar(x=logs.date, y=logs[stat], name="Game", marker_color="#3b4a6b"),
                         go.Scatter(x=logs.date, y=roll, name="5-game avg", line=dict(color="#ffd34d", width=3))])
        fig.add_hline(y=logs[stat].mean(), line_dash="dot", line_color="#888", annotation_text="season avg")
        fig.update_layout(title=f"{nm}: {stat.upper()} by game", **PLOT, height=330)
        st.plotly_chart(fig, width="stretch")
    with t2:
        stat = st.segmented_control("Prop", PROP_STATS, default="pts", format_func=STAT_NAMES.get, key="pl_prop") or "pts"
        default_line = math.floor(logs[stat].median()) + 0.5 if len(logs) else 0.5
        line = st.number_input("Line", value=float(default_line), step=1.0, key=f"pl_line_{stat}")
        over = (logs[stat] > line)
        last10 = over.tail(10)
        k = st.columns(3)
        k[0].metric("Over this season", f"{over.mean():.0%}", f"{int(over.sum())} of {len(over)} games", delta_color="off")
        k[1].metric("Last 10", f"{last10.mean():.0%}", f"{int(last10.sum())} of {len(last10)}", delta_color="off")
        k[2].metric("Average", f"{logs[stat].mean():.1f}", f"median {logs[stat].median():.0f}", delta_color="off")
        fig = go.Figure(go.Bar(x=logs.date, y=logs[stat], marker_color=np.where(over, "#2ecc71", "#ff5a5a")))
        fig.add_hline(y=line, line_color="#ffd34d", annotation_text=f"line {line:g}")
        fig.update_layout(**PLOT, height=280)
        st.plotly_chart(fig, width="stretch")
        pp = load_cached("player_preds.csv")
        mine = grade_props(pp[(pp.player_id.astype(str) == str(pid)) & (pp.stat == stat)], d) if len(pp) else pd.DataFrame()
        if len(mine):
            st.caption(f"Model's {STAT_NAMES[stat].lower()} props for {nm}: {int(mine.hit.sum())}-{int((~mine.hit.astype(bool)).sum())}")
    with t3:
        opp = {}
        evi = model["ev"].set_index("event_id")
        for e in logs.event_id:
            if e in evi.index:
                g = evi.loc[e]
                opp[e] = ("vs " + g.away) if g.home == team else ("@ " + g.home)
        st.dataframe(pd.DataFrame({"Date": logs.date.dt.strftime("%b %d"), "Opp": logs.event_id.map(opp), "MIN": logs["min"].round(0),
                                   "PTS": logs.pts.astype(int), "REB": logs.reb.astype(int), "AST": logs.ast.astype(int),
                                   "3PM": logs.fg3m.astype(int), "STL": logs.stl.astype(int), "BLK": logs.blk.astype(int)}).iloc[::-1],
                     hide_index=True, width="stretch")
    with t4:
        shots = season_data(model, "shots.csv")
        if len(shots):
            cf, _ = court_frame(shots)
            mine = cf[cf.player_id.astype(str) == str(pid)]
            if len(mine):
                st.plotly_chart(shot_chart(mine, cf, f"{nm} shot chart"), width="stretch", key="pl_shots")
                st.dataframe(zone_table(mine, cf), hide_index=True, width="stretch")
            else:
                st.caption("No shot locations for this player yet.")
        else:
            build_button(model, "pl_shots")
    with t5:
        ev = model["ev"]
        nx = ev[((ev.home == team) | (ev.away == team)) & (ev.state == "pre")].head(1)
        if not len(nx):
            st.caption("No upcoming game.")
        else:
            g = nx.iloc[0]
            pool = get_pool(model, team)
            if len(pool) == 0 or str(pid) not in set(pool.player_id.astype(str)):
                st.caption("Not in the team's recent rotation.")
            else:
                lab = dict(neutral=False, rest_a="Auto", rest_h="Auto", boost_a=0.0, boost_h=0.0, pace=0.0)
                res = run_game(model, g, [], [], lab, 4000)
                side = "H" if g.home == team else "A"
                p, stt = (res["ph"], res["sh"]) if side == "H" else (res["pa"], res["sa"])
                hit = p.index[p.player_id.astype(str) == str(pid)]
                if len(hit):
                    i = int(hit[0])
                    st.markdown(f"**{g.away} @ {g.home} · {g.date:%a %b %d}** — projected {p.loc[i, 'exp_min']:.0f} minutes")
                    rows = []
                    for s_ in PROP_STATS:
                        v = stt[s_][:, i]
                        ln = math.floor(np.median(v)) + 0.5
                        rows.append({"Stat": STAT_NAMES[s_], "Projection": round(v.mean(), 1), "Line": ln,
                                     "Over %": round(100 * (v > ln).mean()), "Range (80%)": f"{np.percentile(v, 10):.0f}–{np.percentile(v, 90):.0f}"})
                    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# ------------------------------- Live -----------------------------------------
def page_live():
    model = model_now(); demo_banner(model)
    st.title("🔴 Live")
    st.caption("Updates every 30 seconds while this page is open.")

    @st.fragment(run_every=30)
    def board():
        d = today_et()
        try:
            live = fetch_live(d) if not model["demo"] else games_on(model, d)
        except Exception:
            live = games_on(model, d)
        if len(live) == 0:
            st.info("No games today.")
            return
        pred = predict_slate(model, live) if len(live) else live
        bets = load_table("bets.csv")
        ob = bets[(bets.status == "open")] if len(bets) else bets
        for _, r in pred.iterrows():
            state = r.state
            mu = r.model_margin
            if state == "in" and pd.notna(r.home_pts):
                fl = frac_left(r.get("period", 1), r.get("clock", "12:00"))
                lp = live_probs(r.home_pts - r.away_pts, r.home_pts + r.away_pts, fl, mu, r.model_total)
                wp = lp["win"]
                head = f"🔴 {r.status_text}"
            elif state == "post":
                wp = 1.0 if r.home_pts > r.away_pts else 0.0
                lp = None; head = "Final"
            else:
                wp = r.home_win; lp = None; head = str(r.status_text)
            sc = f"{int(r.away_pts)} – {int(r.home_pts)}" if state != "pre" and pd.notna(r.home_pts) else "vs"
            st.markdown(f'<div class="gcard" style="border-top:4px solid {TEAMS[r.home]["c1"]}"><div class="muted">{esc(head)}</div>'
                        f'<div class="trow">{tlogo(r.away)} <b>{r.away}</b><span class="big" style="margin:0 12px">{sc}</span>'
                        f'<b>{r.home}</b> {tlogo(r.home)}<span style="margin-left:auto" class="big">{wp:.0%} {r.home}</span></div>'
                        f'{prob_bar(1 - wp, r.away, r.home)}</div>', unsafe_allow_html=True)
            mine = ob[ob.event_id.astype(str) == str(r.event_id)] if len(ob) else ob
            for _, b in mine.iterrows():
                txt = live_bet_chance(b, r, lp)
                if txt:
                    st.markdown(f"&nbsp;&nbsp;🎟️ **{b.kind}: {b.pick} {'' if str(b.line) in ('', 'nan') else b.line}** — {txt}")
    board()


def live_bet_chance(b, r, lp):
    try:
        line = float(b.line) if str(b.line) not in ("", "nan") else 0.0
    except Exception:
        line = 0.0
    if r.state == "pre":
        return "not started"
    if lp is None:
        return "final — grading after the game"
    if b.kind == "Moneyline":
        p = lp["win"] if b.pick == r.home else 1 - lp["win"]
    elif b.kind == "Spread":
        m = lp["mean_m"] if b.pick == r.home else -lp["mean_m"]
        p = phi((m + line) / lp["sd_m"])
    elif b.kind == "Total":
        p = phi((lp["mean_t"] - line) / lp["sd_t"]) if b.pick == "Over" else 1 - phi((lp["mean_t"] - line) / lp["sd_t"])
    else:
        return "live chance only for moneyline, spread and total bets"
    return f"{p:.0%} chance to cash right now"


# ------------------------------- Stats Lab -------------------------------------
def page_stats():
    model = model_now(); demo_banner(model)
    st.title("🔬 Stats Lab")
    ev = model["ev"]
    pg = season_data(model, "player_games.csv")
    names = player_names(pg)
    t1, t2, t3, t4 = st.tabs(["🏀 Shot charts", "⏱️ Clutch", "🖐️ Lineups", "📅 Strength of schedule"])
    with t1:
        shots = season_data(model, "shots.csv")
        if not len(shots):
            build_button(model, "lab_shots")
        else:
            cf, how = court_frame(shots)
            c = st.columns(2)
            who = c[0].selectbox("Team", ["Whole league"] + ABBRS, key="lab_team", format_func=lambda x: x if x == "Whole league" else TEAMS[x]["name"])
            side = c[1].radio("Show", ["Shots taken", "Shots allowed"], horizontal=True, key="lab_side")
            s = cf if who == "Whole league" else (cf[cf.team == who] if side == "Shots taken" else cf[cf.opp == who])
            st.plotly_chart(shot_chart(s, cf, f"{who} — {side.lower()}"), width="stretch", key="lab_chart")
            st.dataframe(zone_table(s, cf), hide_index=True, width="stretch")
            st.caption("Each zone shows field-goal % and attempts: green = better than league average, red = worse.")
    with t2:
        shots = season_data(model, "shots.csv")
        if not len(shots):
            build_button(model, "lab_clutch")
        else:
            st.markdown("**Clutch time** = last 5 minutes of the 4th quarter or overtime, score within 5.")
            c = st.columns(2)
            cp = clutch_players(shots, names)
            c[0].markdown("**Top clutch scorers**")
            if len(cp):
                c[0].dataframe(cp[["Player", "team", "pts", "FG", "FG%", "games"]].rename(columns={"team": "Team", "pts": "Pts", "games": "Games"}).head(15),
                               hide_index=True, width="stretch")
            ct = clutch_teams(shots, ev)
            c[1].markdown("**Clutch records**")
            if len(ct):
                c[1].dataframe(ct, hide_index=True, width="stretch")
    with t3:
        lu = season_data(model, "lineups.csv")
        if not len(lu):
            build_button(model, "lab_lu")
        else:
            mn = st.slider("Minimum minutes together", 10, 200, 40, 10)
            lt = lineup_table(lu, names, None, mn)
            if len(lt):
                c = st.columns(2)
                c[0].markdown("**Best lineups**"); c[0].dataframe(lt.head(15), hide_index=True, width="stretch")
                c[1].markdown("**Worst lineups**"); c[1].dataframe(lt.tail(15).iloc[::-1], hide_index=True, width="stretch")
            else:
                st.caption("No lineups with that many minutes yet.")
    with t4:
        sos = strength_of_schedule(model, key=(model["season"], len(ev), round(float(model["ratings"].net.sum()), 3)))
        st.dataframe(sos, hide_index=True, width="stretch",
                     column_config={"Opp net rtg": st.column_config.NumberColumn(help="Average net rating of remaining opponents (higher = harder)")})
        st.caption("Rest edge = games where the team is more rested than its opponent minus games where it's less rested.")


# ------------------------------- Betting (upgraded) ----------------------------
def page_betting():
    model = model_now(); demo_banner(model)
    st.title("💰 Betting")
    t1, t2, t3 = st.tabs(["⚡ Bets & tracker", "🎰 Parlay of the day", "📊 Bankroll"])
    with t1:
        betting_core()
    with t2:
        d = today_et()
        pred = slate_predictions(model, d)
        par = todays_parlay(model, pred, d)
        if par is None:
            st.info("Not enough games left today to build a parlay.")
        else:
            legs = json.loads(par["legs"])
            st.markdown(f"### {len(legs)}-leg parlay · {fmt_odds(prob_to_american(1 / par['dec_odds']))}")
            for l in legs:
                st.markdown(f"- **{l['game']}** — {leg_text(l)} ({fmt_odds(l['odds'])}, model {l['p']:.0%})")
            st.caption(f"Model chance all legs hit: {par['prob']:.0%} · a $10 bet pays ${10 * (par['dec_odds'] - 1):,.2f}")
        pl = load_cached("parlays.csv")
        if len(pl):
            pl2, ch = grade_parlays(pl, model["ev"])
            if ch and not model["demo"]:
                save_table("parlays.csv", pl2, "grade parlays")
            done = pl2[pl2.status.isin(["won", "lost", "push"])]
            k = st.columns(3)
            k[0].metric("Parlay record", f"{(done.status == 'won').sum()}-{(done.status == 'lost').sum()}")
            k[1].metric("Profit ($10 each)", f"${pd.to_numeric(done.profit, errors='coerce').sum():,.2f}")
            k[2].metric("Pending", int((pl2.status == "open").sum()))
            st.dataframe(pd.DataFrame({"Date": pl2.date, "Legs": [" + ".join(leg_text(l) for l in json.loads(x)) for x in pl2.legs],
                                       "Odds": [fmt_odds(prob_to_american(1 / float(x))) for x in pl2.dec_odds], "Result": pl2.status,
                                       "Profit": pl2.profit}).iloc[::-1], hide_index=True, width="stretch")
    with t3:
        bankroll_dashboard(model)


def bankroll_dashboard(model):
    bets = load_table("bets.csv")
    bets, _ = grade_bets(bets, model["ev"])
    if len(bets) == 0:
        st.info("Log some bets and this fills in.")
        return
    b = bets.copy()
    b["profit"] = pd.to_numeric(b.profit, errors="coerce").fillna(0)
    b["stake"] = pd.to_numeric(b.stake, errors="coerce").fillna(0)
    s = b[b.status.isin(["won", "lost", "push"])].sort_values("placed")
    if len(s) == 0:
        st.info("Nothing settled yet.")
        return
    start = st.number_input("Starting bankroll ($)", 0.0, 1e7, float(st.session_state.get("bankroll0", 500.0)), 50.0)
    st.session_state.bankroll0 = start
    s["bank"] = start + s.profit.cumsum()
    k = st.columns(4)
    k[0].metric("Bankroll", f"${s.bank.iloc[-1]:,.2f}", f"{s.profit.sum():+,.2f}")
    k[1].metric("ROI", f"{s.profit.sum() / max(s.stake.sum(), 1):+.1%}")
    k[2].metric("Win rate", f"{(s.status == 'won').mean():.0%}")
    res = (s.status == "won").astype(int).tolist()
    best = cur = 0
    for x in res:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    k[3].metric("Best win streak", best)
    fig = go.Figure(go.Scatter(x=list(range(1, len(s) + 1)), y=s.bank, mode="lines+markers", line=dict(color="#2ecc71", width=3)))
    fig.add_hline(y=start, line_dash="dot", line_color="#888")
    fig.update_layout(title="Bankroll after each bet", xaxis_title="bet #", **PLOT, height=300)
    st.plotly_chart(fig, width="stretch")
    c = st.columns(2)
    byk = s.groupby("kind").agg(Bets=("id", "size"), Won=("status", lambda x: (x == "won").sum()), Staked=("stake", "sum"), Profit=("profit", "sum"))
    byk["ROI %"] = (100 * byk.Profit / byk.Staked.clip(lower=1)).round(1)
    c[0].markdown("**By bet type**"); c[0].dataframe(byk.reset_index().rename(columns={"kind": "Type"}), hide_index=True, width="stretch")
    s["team"] = s.pick.map(lambda p: team_abbr(str(p).split()[0]) if isinstance(p, str) and p else None)
    bt = s[s.team.notna()].groupby("team").agg(Bets=("id", "size"), Profit=("profit", "sum")).sort_values("Profit", ascending=False)
    c[1].markdown("**Best & worst teams to bet on**")
    if len(bt):
        c[1].dataframe(pd.concat([bt.head(5), bt.tail(5)]).drop_duplicates().reset_index().rename(columns={"team": "Team"}),
                       hide_index=True, width="stretch")


# ------------------------------- Season (upgraded) -----------------------------
def page_season():
    model = model_now(); demo_banner(model)
    st.title("🏆 Season & Playoffs")
    t1, t2, t3, t4, t5 = st.tabs(["📊 Odds", "🧩 Playoff picture", "📅 Strength of schedule", "🏆 NBA Cup", "🔁 Trade machine"])
    with t1:
        season_core()
    with t2:
        playoff_picture(model)
    with t3:
        ev = model["ev"]
        sos = strength_of_schedule(model, key=(model["season"], len(ev), round(float(model["ratings"].net.sum()), 3)))
        st.dataframe(sos, hide_index=True, width="stretch")
    with t4:
        nba_cup(model)
    with t5:
        trade_machine(model)


def playoff_picture(model):
    r = model["ratings"]
    marks = clinch_status(model)
    ss_ = season_sim(model, n=2000, key=(model["season"], 2000, round(float(r.net.sum()), 4), len(model["ev"])))
    for conf, name in (("E", "East"), ("W", "West")):
        teams = sorted([t for t in ABBRS if TEAMS[t]["conf"] == conf], key=lambda t: (-r.loc[t, "w"], r.loc[t, "l"]))
        rows = []
        for i, t in enumerate(teams):
            lead_gb = ((r.loc[teams[0], "w"] - r.loc[t, "w"]) + (r.loc[t, "l"] - r.loc[teams[0], "l"])) / 2
            zone = "🟢 Playoffs" if i < 6 else ("🟡 Play-in" if i < 10 else "⚪ Out")
            rows.append({"Seed": i + 1, "Team": TEAMS[t]["name"], "W-L": f"{r.loc[t, 'w']}-{r.loc[t, 'l']}", "GB": lead_gb,
                         "Zone": zone, "Mark": marks.get(t, ""), "Playoffs %": round(ss_.loc[t, "playoffs"]),
                         "Proj W": ss_.loc[t, "proj_w"]})
        st.markdown(f"**{name}**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("If the season ended today: " + ", ".join(f"{teams[a]} vs {teams[b]}" for a, b in ((0, 7), (1, 6), (2, 5), (3, 4))) +
                   f" (7–10 play-in: {', '.join(teams[6:10])})")
    st.caption("Marks: z = clinched #1 seed, x = clinched playoffs, pi = clinched play-in, e = eliminated (math only, ignoring tiebreakers).")


def nba_cup(model):
    groups, ko = cup_tables(model)
    if groups is None:
        st.info("ESPN hasn't tagged any NBA Cup games this season yet (or the Cup is over). They show up here automatically when tagged.")
        return
    if len(groups):
        st.markdown("**Group stage**")
        for grp, g in groups.groupby("group"):
            st.markdown(f"*{grp}*")
            st.dataframe(g.drop(columns="group").rename(columns={"team": "Team"}), hide_index=True, width="stretch")
    if len(ko):
        st.markdown("**Knockout rounds**")
        rows = []
        for _, g in ko.iterrows():
            if g.state == "post":
                res = f"{g.away} {int(g.away_pts)} – {int(g.home_pts)} {g.home}"; pw = ""
            else:
                p = game_prob(model, g.home, g.away, neutral="Semifinal" in g.note or "Championship" in g.note or "Final" in g.note)
                res = f"{g.away} @ {g.home} · {g.date:%b %d}"; pw = f"{g.home} {p:.0%}"
            rows.append({"Round": g.note, "Game": res, "Model": pw})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def trade_machine(model):
    pg = season_data(model, "player_games.csv")
    if len(pg) == 0:
        build_button(model, "trade")
        return
    tab = season_player_table(pg)
    st.caption("Move players between teams and see how both teams' ratings and odds change. Player value comes from their season production.")
    c = st.columns(2)
    a = c[0].selectbox("Team A", ABBRS, index=ABBRS.index(st.session_state.get("my_team", MY_TEAM_DEFAULT)), format_func=lambda t: TEAMS[t]["name"], key="tr_a")
    b = c[1].selectbox("Team B", [t for t in ABBRS if t != a], format_func=lambda t: TEAMS[t]["name"], key="tr_b")
    pa = tab[tab.team == a].sort_values("min", ascending=False)
    pb = tab[tab.team == b].sort_values("min", ascending=False)
    send_a = c[0].multiselect(f"{a} sends", list(pa.name), key="tr_sa")
    send_b = c[1].multiselect(f"{b} sends", list(pb.name), key="tr_sb")
    if not send_a and not send_b:
        return
    moves = [(pa[pa.name == n].iloc[0], a, b) for n in send_a] + [(pb[pb.name == n].iloc[0], b, a) for n in send_b]
    m2 = traded_model(model, moves)
    key = (model["season"], "trade", a, b, tuple(send_a), tuple(send_b))
    before = season_sim(model, n=1500, key=(model["season"], 1500, round(float(model["ratings"].net.sum()), 4), len(model["ev"])))
    after = season_sim(m2, n=1500, key=key)
    rows = []
    for t in (a, b):
        rows.append({"Team": TEAMS[t]["name"], "Net before": round(model["ratings"].loc[t, "net"], 1), "Net after": round(m2["ratings"].loc[t, "net"], 1),
                     "Proj W before": before.loc[t, "proj_w"], "Proj W after": after.loc[t, "proj_w"],
                     "Playoffs % before": round(before.loc[t, "playoffs"]), "Playoffs % after": round(after.loc[t, "playoffs"]),
                     "Title % before": round(before.loc[t, "title"], 1), "Title % after": round(after.loc[t, "title"], 1)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    for row, f, t in moves:
        st.caption(f"{row['name']}: worth about {player_impact(row):.1f} points per game over a replacement player.")


# ------------------------------- Races & Awards ---------------------------------
def page_races():
    model = model_now(); demo_banner(model)
    st.title("🏃 Races & Awards")
    t1, t2 = st.tabs(["🏅 Awards", "📊 Stat races & odds"])
    with t1:
        pg = season_data(model, "player_games.csv")
        if len(pg) == 0:
            build_button(model, "awards")
        else:
            aw = awards_tables(model, pg)
            if not aw:
                st.caption("Not enough games yet.")
            for name, df in aw.items():
                st.markdown(f"**{name}**")
                cols = {"name": "Player", "team": "Team", "gp": "GP", "pts": "PTS", "reb": "REB", "ast": "AST", "stl": "STL", "blk": "BLK"}
                show = df[list(cols) + ["Odds %"]].rename(columns=cols)
                for col in ("PTS", "REB", "AST", "STL", "BLK"):
                    show[col] = show[col].round(1)
                st.dataframe(show, hide_index=True, width="stretch",
                             column_config={"Odds %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%")})
            st.caption("A just-for-fun model from real season stats and team success (not betting odds). Early in the season the odds are spread out; "
                       "they tighten as games are played. Rookies come from ESPN rosters (0 years of experience).")
    with t2:
        races_core()


# ------------------------------- Tracker (upgraded) -----------------------------
def page_tracker():
    model = model_now(); demo_banner(model)
    st.title("📈 Tracker & Backtest")
    t1, t2 = st.tabs(["🎯 Games", "👤 Player props"])
    with t1:
        tracker_core()
    with t2:
        pp = load_cached("player_preds.csv")
        pg = season_data(model, "player_games.csv")
        if not model["demo"] and st.button("💾 Save today's prop projections now"):
            with st.spinner("Simulating every player…"):
                n = save_prop_projections(model, games_on(model, today_et()), _injuries_safe(False))
            load_cached.clear()
            st.success(f"Saved {n} projections.")
        g = grade_props(pp, pg) if len(pp) else pd.DataFrame()
        if not len(g):
            st.info("The daily robot saves the model's player-prop projections every day; they get graded here after the games.")
            return
        k = st.columns(4)
        k[0].metric("All props", f"{g.hit.mean():.1%}", f"{int(g.hit.sum())}-{int((~g.hit.astype(bool)).sum())}", delta_color="off")
        strong = g[g.conf >= 0.6]
        k[1].metric("Model 60%+ picks", f"{strong.hit.mean():.1%}" if len(strong) else "—", f"{len(strong)} props", delta_color="off")
        k[2].metric("Avg miss (points)", f"{g[g.stat == 'pts'].err.mean():.1f}")
        k[3].metric("Days tracked", g.date.nunique())
        by = g.groupby("stat").agg(Props=("hit", "size"), Hit=("hit", "mean"), Miss=("err", "mean")).reset_index()
        by["Stat"] = by.stat.map(STAT_NAMES)
        by["Hit %"] = (100 * by.Hit).round(1)
        st.markdown("**Which props is the model best at?**")
        st.dataframe(by[["Stat", "Props", "Hit %", "Miss"]].rename(columns={"Miss": "Avg miss"}).round(2), hide_index=True, width="stretch")
        g["bin"] = (g.conf * 10).clip(5, 9.99).astype(int)
        cal = g.groupby("bin").agg(pred=("conf", "mean"), act=("hit", "mean"), n=("hit", "size")).reset_index()
        fig = go.Figure([go.Scatter(x=[0.5, 1], y=[0.5, 1], mode="lines", line=dict(dash="dash", color="#666"), name="perfect"),
                         go.Scatter(x=cal.pred, y=cal.act, mode="markers+lines", marker=dict(size=np.sqrt(cal.n) * 2 + 5, color="#ffd34d"), name="model")])
        fig.update_layout(title="When the model says X%, does the prop hit X%?", xaxis_title="model confidence", yaxis_title="hit rate", **PLOT, height=320)
        st.plotly_chart(fig, width="stretch")
        recent = g.sort_values("date", ascending=False).head(40)
        st.dataframe(pd.DataFrame({"Date": recent.date, "Player": recent.name, "Stat": recent.stat.map(STAT_NAMES),
                                   "Pick": recent.pick + " " + recent.line.astype(str), "Model": (100 * recent.conf).round(0),
                                   "Actual": recent.actual, "": np.where(recent.hit, "✅", "❌")}), hide_index=True, width="stretch")


# ------------------------------- Daily robot ---------------------------------
def run_robot():
    """What the GitHub Action runs each day: predict, bot picks, title-odds snapshot, player stats, wake the app."""
    season = season_for(today_et())
    model = build_model(season)
    if model["demo"]:
        print("Couldn't reach ESPN — nothing saved.")
        return 1
    d = today_et()
    print(f"Season {season}: {len(model['ev'])} games loaded")
    pg, k = update_game_data(model["ev"], max_new=1300)
    print(f"Games added to season data (box scores, shots, lineups): {k}")
    try:
        inj = fetch_injuries()
    except Exception:
        inj = None
    games = model["ev"][(model["ev"].date == d)].copy()
    try:
        fresh = fetch_day(d).set_index("event_id")
        for c in ["state", "mkt_spread", "mkt_total", "ml_home", "ml_away"]:
            upd = games.event_id.map(fresh[c])
            games[c] = upd.where(upd.notna(), games[c])
    except Exception:
        pass
    if len(games):
        pen = slate_injury_penalties(model, inj, pg)
        pred = predict_slate(model, games, pen)
        n = save_predictions(pred)
        print(f"Predictions saved/updated: {n}")
        try:
            n = save_prop_projections(model, games, inj)
            print(f"Player prop projections saved: {n}")
        except Exception as e:
            print(f"Prop projections skipped: {e}")
        pl = load_table("parlays.csv")
        if not (pl.date.astype(str) == str(d)).any():
            par = build_parlay(pred[pred.state == "pre"])
            if par:
                save_table("parlays.csv", pd.concat([pl, pd.DataFrame([par])], ignore_index=True), "parlay of the day")
                print("Parlay of the day saved")
        pk = load_table("pickem.csv")
        pre = pred[pred.state == "pre"]
        bot = pd.DataFrame([dict(date=str(d), event_id=r.event_id, name=BOT, pick=r.pick, time="") for _, r in pre.iterrows()])
        if len(bot):
            pk = pk[~((pk.name == BOT) & pk.event_id.isin(bot.event_id))] if len(pk) else pk
            save_table("pickem.csv", pd.concat([pk, bot], ignore_index=True), "bot picks")
            print(f"Bot picks: {len(bot)}")
    pl = load_table("parlays.csv")
    pl2, ch = grade_parlays(pl, model["ev"])
    if ch:
        save_table("parlays.csv", pl2, "grade parlays")
    hist = load_table("odds_history.csv")
    if not (hist.date == str(d)).any():
        ss = season_sim(model, n=1500, key=("robot", str(d)))
        snap = pd.DataFrame(dict(date=str(d), team=ss.index, playoffs=ss.playoffs.round(1), top_seed=ss.top_seed.round(1),
                                 title=ss.title.round(1)))
        save_table("odds_history.csv", pd.concat([hist, snap], ignore_index=True), "odds snapshot")
        print("Title-odds snapshot saved")
    url = os.environ.get("APP_URL")
    if url:
        try:
            requests.get(url, timeout=30)
            print("Pinged the app")
        except Exception as e:
            print(f"Ping failed: {e}")
    return 0


# ------------------------------- Start ----------------------------------------
if ROBOT_MODE:
    sys.exit(run_robot())

st.set_page_config(page_title="NBA Sim", page_icon="🏀", layout="wide", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)
if st.session_state.get("light_on"):
    st.markdown(LIGHT_CSS, unsafe_allow_html=True)
PAGES = {
    "today": st.Page(page_today, title="Today", icon="📅", url_path="today", default=True),
    "slate": st.Page(page_slate, title="Slate", icon="🏀", url_path="slate"),
    "gc": st.Page(page_game_center, title="Game Center", icon="🎮", url_path="game"),
    "live": st.Page(page_live, title="Live", icon="🔴", url_path="live"),
    "recaps": st.Page(page_recaps, title="Recaps", icon="📰", url_path="recaps"),
    "bet": st.Page(page_betting, title="Betting", icon="💰", url_path="betting"),
    "pick": st.Page(page_pickem, title="Beat the Bot", icon="🤖", url_path="pickem"),
    "track": st.Page(page_tracker, title="Tracker", icon="📈", url_path="tracker"),
    "team": st.Page(page_team, title="My Team", icon="⭐", url_path="team"),
    "players": st.Page(page_players, title="Players", icon="👤", url_path="players"),
    "stats": st.Page(page_stats, title="Stats Lab", icon="🔬", url_path="stats"),
    "season": st.Page(page_season, title="Season", icon="🏆", url_path="season"),
    "races": st.Page(page_races, title="Races & Awards", icon="🏅", url_path="races"),
    "riv": st.Page(page_rivalries, title="Rivalries", icon="⚔️", url_path="rivalries"),
}
st.navigation({"Games": [PAGES[k] for k in ("today", "slate", "gc", "live", "recaps")],
               "Bets": [PAGES[k] for k in ("bet", "pick", "track")],
               "Teams & stats": [PAGES[k] for k in ("team", "players", "stats", "season", "races", "riv")]},
              position="top").run()
