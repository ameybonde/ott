import json
import re
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import load_npz

DATA = Path(__file__).parent / "ott_data"
ART = DATA / "artifacts" / "draft1"
PROFILES = DATA / "profiles.json"
RATINGS = {"loved": ("Loved it", 2.0), "liked": ("Liked it", 1.0), "no": ("Not for me", 0.0)}
CONFIG = {"row_size": 10, "min_row": 4, "continue_min_pct": 5, "continue_max_pct": 90}


class SimilarityDraft:
    def __init__(self, folder):
        self.S = load_npz(folder / "S.npz")
        self.Xw = load_npz(folder / "Xw.npz")
        self.ids = np.load(folder / "item_ids.npy")
        self.p = np.load(folder / "pop_scores.npy")
        self._popular = json.loads((folder / "popular.json").read_text())
        self.meta = json.loads((folder / "meta.json").read_text())
        self.upos = {x: j for j, x in enumerate(np.load(folder / "user_ids.npy").tolist())}
        self.ipos = {x: j for j, x in enumerate(self.ids.tolist())}

    def popular(self):
        return self._popular

    def rank(self, user, n=200):
        if user not in self.upos:
            return []
        r = self.Xw[self.upos[user]] @ self.S
        s = np.zeros(len(self.ids))
        if r.nnz:
            s[r.indices] = r.data / r.data.max()
        s += self.p
        top = np.argsort(-s, kind="stable")[:n]
        return self.ids[top[s[top] > 0]].tolist()

    def rank_items(self, weights, n=200):
        """Rank for a profile outside the training data. weights maps item_id to strength."""
        pairs = [(self.ipos[i], w) for i, w in weights.items() if i in self.ipos and w > 0]
        if not pairs:
            return []
        rows, w = zip(*pairs)
        s = np.asarray(self.S[list(rows)].T @ np.array(w)).ravel()
        if s.max() > 0:
            s = s / s.max()
        s = s + self.p
        top = np.argsort(-s, kind="stable")[:n]
        return self.ids[top[s[top] > 0]].tolist()

    def similar(self, item, n=200):
        if item not in self.ipos:
            return []
        r = self.S[self.ipos[item]]
        return self.ids[r.indices[np.argsort(-r.data, kind="stable")][:n]].tolist()


@st.cache_resource(show_spinner="Loading data and model...")
def load():
    inter = pd.read_csv(DATA / "interactions.csv",
                        usecols=["user_id", "item_id", "last_watch_dt", "watched_pct"],
                        parse_dates=["last_watch_dt"])
    inter = inter.dropna(subset=["last_watch_dt"])
    inter = inter.sort_values("user_id", kind="stable").reset_index(drop=True)

    items = pd.read_csv(DATA / "items_en.csv").drop_duplicates("item_id")
    items[["title", "genres"]] = items[["title", "genres"]].fillna("unknown")
    meta = {
        "title": dict(zip(items.item_id, items.title)),
        "type": dict(zip(items.item_id, items.content_type)),
        "year": dict(zip(items.item_id, items.release_year.fillna(-1).astype(int))),
        "genres": {i: {g.strip() for g in s.split(",")} for i, s in zip(items.item_id, items.genres)},
        "info": items.set_index("item_id"),
    }

    counts = inter.user_id.value_counts()
    examples = {
        "Heavy user": int(counts[(counts >= 20) & (counts <= 40)].index[0]),
        "Light user (1 title)": int(counts[counts == 1].index[0]),
    }
    return inter, inter.user_id.to_numpy(), meta, SimilarityDraft(ART), examples


def history(inter, user_column, user):
    lo, hi = np.searchsorted(user_column, [user, user + 1])
    return inter.iloc[lo:hi].sort_values("last_watch_dt", ascending=False, kind="stable")


def work_key(item, meta):
    name = re.sub(r"^\s*(\[[^\]]*\]\s*)+", "", str(meta["title"].get(item, "unknown"))).strip().lower()
    if name in ("", "unknown"):
        return item
    return (name, meta["year"].get(item), meta["type"].get(item))


def home(h, meta, model, ranked, liked_items=None, keep=None):
    title, ctype, genres = meta["title"], meta["type"], meta["genres"]
    if liked_items is None:   # dataset users: derive from watch percentage
        liked_min = h.item_id.map(ctype).map(model.meta["liked_pct"])
        liked_items = h[h.watched_pct >= liked_min].item_id.tolist()
    popular = model.popular()
    used = {work_key(i, meta) for i in h.item_id}
    rows = {}

    min_row = 1 if keep else CONFIG["min_row"]   # show short rows when filtering
    keep = keep or (lambda item: True)

    def add(name, candidates):
        row, keys = [], set()
        for i in candidates:
            k = work_key(i, meta)
            if k not in used and k not in keys and keep(i):
                row.append(i)
                keys.add(k)
                if len(row) == CONFIG["row_size"]:
                    break
        if len(row) >= min_row:
            rows[name] = row
            used.update(keys)

    partial = h[(h.watched_pct >= CONFIG["continue_min_pct"]) &
                (h.watched_pct < CONFIG["continue_max_pct"])]
    resume = [i for i in partial.item_id if keep(i)][:CONFIG["row_size"]]
    if resume:
        rows["Continue watching"] = resume

    if ranked:
        add("Top picks for you", ranked + popular)
    if liked_items:
        last_item = liked_items[0]
        add(f"Because you watched {title.get(last_item)}", model.similar(last_item))
        counts = Counter(g for i in liked_items for g in genres.get(i, ()))
        if counts:
            fav = counts.most_common(1)[0][0]
            add(f"More {fav} for you", [i for i in ranked + popular if fav in genres.get(i, set())])

    add("Trending now", popular)
    add("Popular films", [i for i in popular if ctype.get(i) == "film"])
    add("Popular series", [i for i in popular if ctype.get(i) == "series"])

    # extra browsing rows: simple rules on popular titles, not model output
    add("Recent releases", sorted(popular[:300], key=lambda i: -meta["year"].get(i, -1)))
    common = Counter(g for i in popular[:200] for g in genres.get(i, ()) if g not in ("", "unknown"))
    shelves = 0
    for genre, _ in common.most_common():
        before = len(rows)
        add(f"Popular in {genre}", [i for i in popular if genre in genres.get(i, set())])
        shelves += len(rows) - before
        if shelves == 2:
            break
    return rows


def read_profiles():
    return json.loads(PROFILES.read_text()) if PROFILES.exists() else {}


def write_profiles(profiles):
    PROFILES.write_text(json.dumps(profiles, indent=2))


def open_title(item):
    st.session_state["open"] = item


def close_title():
    st.session_state.pop("open", None)


def show_row(name, row, meta):
    st.subheader(name)
    for start in range(0, len(row), 5):
        for col, item in zip(st.columns(5), row[start:start + 5]):
            with col.container(border=True):
                st.button(str(meta["title"].get(item, "unknown")), key=f"{name}-{item}",
                          on_click=open_title, args=(item,), width="stretch")
                year = meta["year"].get(item, -1)
                st.caption(f"{meta['type'].get(item, '')} | {year if year > 0 else 'year unknown'}")


def save_activity(pid, item, **change):
    profiles = read_profiles()
    activity = profiles[pid]["activity"]
    entry = activity.pop(str(item), {"watched": 0, "rating": None})   # re-insert = most recent
    entry.update(change)
    activity[str(item)] = entry
    write_profiles(profiles)


def save_progress(pid, item, key):
    save_activity(pid, item, watched=st.session_state[key])


def title_page(item, meta, model, pid=None, entry=None):
    info = meta["info"].loc[item]

    def field(column):
        value = info.get(column)
        return None if pd.isna(value) or str(value).strip() in ("", "unknown") else value

    st.button("Back", on_click=close_title)
    st.header(str(meta["title"].get(item, "unknown")))
    year = meta["year"].get(item, -1)
    facts = [meta["type"].get(item), str(year) if year > 0 else None, field("countries")]
    if field("age_rating") is not None:
        facts.append(f"{int(float(field('age_rating')))}+")
    st.caption(" | ".join(str(f) for f in facts if f))
    st.write(field("description") or "No description available.")
    for label, column in (("Genres", "genres"), ("Director", "directors_translated"),
                          ("Cast", "actors_translated")):
        if field(column):
            st.markdown(f"**{label}:** {field(column)}")

    if pid:
        st.divider()
        key = f"watch-{pid}-{item}"
        st.slider("How much have you watched? (%)", 0, 100, entry.get("watched", 0),
                  key=key, on_change=save_progress, args=(pid, item, key))
        st.markdown("**Your rating** (press the selected one again to clear it)")
        for col, (code, (label, _)) in zip(st.columns(len(RATINGS)), RATINGS.items()):
            selected = entry.get("rating") == code
            col.button(label, key=f"rate-{code}-{item}", type="primary" if selected else "secondary",
                       on_click=save_activity, args=(pid, item),
                       kwargs={"rating": None if selected else code}, width="stretch")
    else:
        st.caption("Dataset users are read-only. Use your own profile to rate titles.")

    more = [i for i in model.similar(item) if work_key(i, meta) != work_key(item, meta)][:5]
    if more:
        show_row("More like this", more, meta)


def filter_bar(meta, popular):
    """Type and genre buttons. Returns a test for items, or None when nothing is selected."""
    common = Counter(g for i in popular[:500] for g in meta["genres"].get(i, ()) if g not in ("", "unknown"))
    kind = st.segmented_control("Show", ["Both", "Movies", "Series"], default=None if "f_type" in st.session_state
                                else "Both", key="f_type")
    chosen = set(st.pills("Genre", [g for g, _ in common.most_common(15)], selection_mode="multi", key="f_genre"))
    wanted = {"Movies": "film", "Series": "series"}.get(kind)
    if not wanted and not chosen:
        return None
    return lambda i: ((not wanted or meta["type"].get(i) == wanted) and
                      (not chosen or bool(chosen & meta["genres"].get(i, set()))))


st.set_page_config(page_title="OTT recommender", layout="wide")
st.title("OTT recommender")

missing = [str(p) for p in (DATA / "interactions.csv", DATA / "items_en.csv", ART / "S.npz") if not p.exists()]
if missing:
    st.error("Missing files:\n\n" + "\n\n".join(missing))
    st.stop()

inter, user_column, meta, model, examples = load()
for state_key in ("f_type", "f_genre"):
    if state_key in st.session_state:
        st.session_state[state_key] = st.session_state[state_key]
profiles = read_profiles()

mode = st.sidebar.radio("Who is watching?", ["My profile", "Dataset user"])
st.sidebar.caption(f"Model {model.meta['draft']}, data up to {model.meta['data_end']}. "
                   "Only the Top picks ranking method was evaluated offline.")

if mode == "Dataset user":
    choice = st.sidebar.selectbox("User", list(examples) + ["Enter a user ID"])
    if choice == "Enter a user ID":
        user = int(st.sidebar.number_input("User ID", min_value=0, step=1, value=examples["Heavy user"]))
    else:
        user = examples[choice]
    if st.session_state.get("viewer") != user:
        close_title()
        st.session_state["viewer"] = user
    if "open" in st.session_state:
        title_page(st.session_state["open"], meta, model)
        st.stop()
    h = history(inter, user_column, user)
    st.sidebar.metric("Titles watched", len(h))
    if h.empty:
        st.info("No watch history for this user, so only popularity rows are shown.")
    keep = filter_bar(meta, model.popular())
    rows = home(h, meta, model, model.rank(user), keep=keep)
    if not rows:
        st.info("Nothing matches these filters.")
    for name, row in rows.items():
        show_row(name, row, meta)
    st.stop()


if profiles:
    ids = list(profiles)
    active = st.session_state.get("active")
    pid = st.sidebar.selectbox("Profile", ids + ["new"], key=f"profile-{len(ids)}",
                               index=ids.index(active) if active in ids else 0,
                               format_func=lambda i: "Create new profile" if i == "new"
                               else f"{profiles[i]['name']} ({i})")
else:
    pid = "new"

if pid == "new":
    with st.form("create"):
        st.subheader("Create your profile")
        name = st.text_input("Name")
        age = st.selectbox("Age (optional)", ["Under 18", "18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
                           index=None, placeholder="Skip")
        sex = st.selectbox("Sex (optional)", ["Female", "Male", "Other"], index=None, placeholder="Skip")

        st.markdown("**Pick your favourites**")
        suggestions, seen_keys = [], set()
        for i in model.popular():
            k = work_key(i, meta)
            if k not in seen_keys:
                seen_keys.add(k)
                suggestions.append(i)
                if len(suggestions) == 20:
                    break
        ticked = []
        for start in range(0, len(suggestions), 4):
            for col, item in zip(st.columns(4), suggestions[start:start + 4]):
                if col.checkbox(f"{meta['title'].get(item, 'unknown')} ({meta['year'].get(item, -1)})",
                                key=f"fav-{item}"):
                    ticked.append(item)
        searched = st.multiselect(
            "Or search for any title", sorted(model.ipos, key=lambda i: str(meta["title"].get(i, ""))),
            format_func=lambda i: f"{meta['title'].get(i, 'unknown')} ({meta['year'].get(i, -1)})")
        submitted = st.form_submit_button("Create profile", type="primary")
    if submitted:
        if not name.strip():
            st.warning("Enter a name.")
        else:
            new_id = "new-" + uuid.uuid4().hex[:8]   # cannot clash with numeric dataset IDs
            profiles[new_id] = {"name": name.strip(), "age": age, "sex": sex,
                                "activity": {str(i): {"watched": 0, "rating": "liked"}
                                             for i in dict.fromkeys(ticked + searched)}}
            write_profiles(profiles)
            st.session_state["active"] = new_id
            st.rerun()
    st.stop()

profile = profiles[pid]
if "activity" not in profile:   # profile made by the earlier version of this app
    profile["activity"] = {str(i): {"watched": 0, "rating": "liked"} for i in profile.pop("liked", [])}
    write_profiles(profiles)

if st.session_state.get("viewer") != pid:
    close_title()
    st.session_state["viewer"] = pid

activity = {int(i): e for i, e in profile["activity"].items()}
if "open" in st.session_state:
    item = st.session_state["open"]
    title_page(item, meta, model, pid, activity.get(item, {}))
    st.stop()

weights = {}
for item, e in activity.items():
    if e["rating"]:
        weights[item] = RATINGS[e["rating"]][1]
    elif e["watched"] >= model.meta["liked_pct"].get(meta["type"].get(item), 101):
        weights[item] = 1.0
    else:
        weights[item] = 0.0

recent = list(activity)[::-1]   # most recent first
h = pd.DataFrame({"item_id": pd.Series(recent, dtype="int64"),
                  "watched_pct": pd.Series([activity[i]["watched"] for i in recent], dtype="float64")})
positive = [i for i in recent if weights[i] > 0]

st.header(f"Welcome, {profile['name']}")
if not positive:
    st.info("These are popular titles. Open one, then rate it or move the watch slider to personalise.")
keep = filter_bar(meta, model.popular())
rows = home(h, meta, model, model.rank_items(weights), positive, keep=keep)
if not rows:
    st.info("Nothing matches these filters.")
for name, row in rows.items():
    name = name.replace("Because you watched", "Because you enjoyed")
    show_row(name, row, meta)