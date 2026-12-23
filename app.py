import json
import re
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import load_npz

from gru_draft import GRUDraft

DATA = Path(__file__).parent / "ott_data"
ARTIFACTS = DATA / "artifacts"
TEST_CUTOFF = "2021-08-15"   # the check page uses models trained only up to this date
MODELS = {"Draft 2: GRU": "draft2_gru", "Draft 1: similarity": "draft1"}
PROFILES = DATA / "profiles.json"
RATINGS = {"loved": ("Loved it", 2.0), "liked": ("Liked it", 1.0), "no": ("Not for me", 0.0)}
CONFIG = {"row_size": 10, "min_row": 4, "continue_min_pct": 5, "continue_max_pct": 90}
ENGLISH_SPEAKING = {"USA", "US", "United States", "UK", "United Kingdom", "Great Britain", "England",
                    "Canada", "Australia", "Ireland", "New Zealand"}
EPISODE_MINUTES = 45   # the dataset has no episode data, so series are split into parts of about this length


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


def estimate_lengths(inter, types):
    """Estimate each title's length in minutes, and the number of episodes for series.

    The dataset has no runtimes. If someone watched 30 minutes and that was 25%, the title is about
    120 minutes long. The median over viewers is used; titles with under 5 such viewers get the type median.
    """
    part = inter[(inter.watched_pct >= 5) & (inter.watched_pct < 100)]
    minutes = part.total_dur / 60 / (part.watched_pct / 100)
    by_item = minutes.groupby(part.item_id).agg(["median", "size"])
    known = by_item.loc[by_item["size"] >= 5, "median"].to_dict()
    kind = pd.Series(types)
    typical = pd.Series(known).groupby(kind).median().to_dict()
    length = {i: max(1, round(known.get(i, typical.get(t, 90)))) for i, t in types.items()}
    episodes = {i: max(1, round(length[i] / EPISODE_MINUTES)) for i, t in types.items() if t == "series"}
    return length, episodes


LOADERS = {"draft2_gru": GRUDraft, "draft1": SimilarityDraft}


def countries_of(text):
    return {c.strip() for c in str(text).split(",")}


def display_title(title, original, countries):
    """English-language titles keep their original name instead of the back-translated one."""
    original = "" if pd.isna(original) else str(original).strip()
    if original and original.isascii() and countries_of(countries) & ENGLISH_SPEAKING:
        tag = re.match(r"\s*(\[[^\]]*\]\s*)*", str(title)).group().strip()   # keep tags such as [4K]
        return f"{tag} {original}".strip()
    return title


def starter_titles(model, meta, films=12, series=8, per_genre=3):
    """Titles to offer a new profile: the most watched English-language ones, spread over genres.

    A title is skipped at first if every one of its genres already has per_genre titles.
    Skipped titles are used only if there are not enough others.
    """
    usable = getattr(model, "token", model.ipos)   # titles the model has learned something about
    by_views = sorted(usable, key=lambda i: -meta["views"].get(i, 0))
    chosen = []
    for kind, size in (("film", films), ("series", series)):
        pool = [i for i in by_views if meta["type"].get(i) == kind]
        pool.sort(key=lambda i: not countries_of(meta["country"].get(i)) & ENGLISH_SPEAKING)   # English first
        picked, skipped, keys, genre_count = [], [], set(), Counter()
        for item in pool:
            key, genres = work_key(item, meta), meta["genres"].get(item, set())
            if key in keys:
                continue
            keys.add(key)
            if all(genre_count[g] >= per_genre for g in genres):
                skipped.append(item)
                continue
            genre_count.update(genres)
            picked.append(item)
            if len(picked) == size:
                break
        chosen += (picked + skipped)[:size]
    return chosen


@st.cache_resource(show_spinner="Loading model...")
def load_model(name):
    return LOADERS[name.split("_eval_")[0]](ARTIFACTS / name)


@st.cache_resource(show_spinner="Loading data...")
def load():
    inter = pd.read_csv(DATA / "interactions.csv",
                        usecols=["user_id", "item_id", "last_watch_dt", "total_dur", "watched_pct"],
                        parse_dates=["last_watch_dt"])
    inter = inter.dropna(subset=["last_watch_dt"])
    inter = inter.sort_values("user_id", kind="stable").reset_index(drop=True)

    items = pd.read_csv(DATA / "items_en.csv").drop_duplicates("item_id")
    items[["title", "genres"]] = items[["title", "genres"]].fillna("unknown")
    items["title"] = [display_title(*x) for x in zip(items.title, items.title_orig, items.countries)]
    meta = {
        "title": dict(zip(items.item_id, items.title)),
        "country": dict(zip(items.item_id, items.countries)),
        "views": inter.item_id.value_counts().to_dict(),
        "type": dict(zip(items.item_id, items.content_type)),
        "year": dict(zip(items.item_id, items.release_year.fillna(-1).astype(int))),
        "genres": {i: {g.strip() for g in s.split(",")} for i, s in zip(items.item_id, items.genres)},
        "info": items.set_index("item_id"),
    }

    meta["minutes"], meta["episodes"] = estimate_lengths(inter, meta["type"])
    inter = inter.drop(columns="total_dur")

    return inter, inter.user_id.to_numpy(), meta


def history(inter, user_column, user):
    lo, hi = np.searchsorted(user_column, [user, user + 1])
    return inter.iloc[lo:hi].sort_values("last_watch_dt", ascending=False, kind="stable")


def rank_profile(model, recent, weights):
    """Rank for a profile made in the app. recent: item ids, latest first."""
    if not hasattr(model, "rank_days"):   # draft 1
        return model.rank_items(weights)
    # The GRU reads watch days, oldest first. A profile has no dates, so each liked title is one day.
    days = [[(i, 1.0 if weights[i] > 1 else 0.75)] for i in reversed(recent) if weights[i] > 0]
    return model.rank_days(days, watched=recent)


def work_key(item, meta):
    name = re.sub(r"^\s*(\[[^\]]*\]\s*)+", "", str(meta["title"].get(item, "unknown"))).strip().lower()
    if name in ("", "unknown"):
        return item
    return (name, meta["year"].get(item), meta["type"].get(item))


def episode_length(item, meta):
    return max(1, round(meta["minutes"][item] / meta["episodes"][item]))


def episode_minutes(item, entry, meta):
    """Minutes watched per episode. Without episode data, assume episodes were watched in order."""
    if "episodes" in entry:
        return {int(k): m for k, m in entry["episodes"].items() if m > 0}
    length, watched = episode_length(item, meta), {}
    left = round(entry.get("watched", 0) / 100 * length * meta["episodes"][item])
    while left > 0:
        watched[len(watched) + 1] = min(left, length)
        left -= length
    return watched


def film_minutes(item, entry, meta):
    return entry.get("minutes", round(entry.get("watched", 0) / 100 * meta["minutes"][item]))


def current_episode(item, entry, meta):
    """(episode, minutes) to continue from, or None if the series is not started or is finished."""
    watched = episode_minutes(item, entry, meta)
    if not watched:
        return None
    length = episode_length(item, meta)
    last = entry.get("last") if entry.get("last") in watched else max(watched)
    if watched[last] >= CONFIG["continue_max_pct"] / 100 * length:   # finished: move to the next one
        last += 1
        if last > meta["episodes"][item]:
            return None
    return last, watched.get(last, 0)


def progress_note(item, entry, meta):
    """(text, share watched) for the Continue watching row, or None if there is nothing to continue."""
    if meta["type"].get(item) == "series":
        current = current_episode(item, entry, meta)
        if current is None:
            return None
        episode, minutes = current
        length = episode_length(item, meta)
        text = f"{minutes} of {length} min" if minutes else "up next"
        return f"Episode {episode} | {text}", min(minutes / length, 1.0)
    minutes, length = film_minutes(item, entry, meta), meta["minutes"].get(item, 90)
    share = minutes / length
    if not CONFIG["continue_min_pct"] / 100 <= share < CONFIG["continue_max_pct"] / 100:
        return None
    return f"{minutes} of {length} min", share


def home(h, meta, model, ranked, notes, liked_items, keep=None):
    title, ctype, genres = meta["title"], meta["type"], meta["genres"]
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

    resume = [i for i in h.item_id if i in notes and keep(i)][:CONFIG["row_size"]]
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


def log_in(pid):
    st.session_state["active"] = pid


def log_out():
    st.session_state.pop("active", None)
    close_title()


def delete_profile(pid):
    profiles = read_profiles()
    profiles.pop(pid, None)
    write_profiles(profiles)


@st.dialog("Delete profile")
def confirm_delete(pid, name):
    st.write(f"Delete **{name}** and its history? This cannot be undone.")
    yes, no = st.columns(2)
    if yes.button("Yes, delete", type="primary", key=f"confirm-{pid}", width="stretch"):
        delete_profile(pid)
        st.rerun()   # closes the dialog
    if no.button("Cancel", key=f"cancel-{pid}", width="stretch"):
        st.rerun()


def open_title(item):
    st.session_state["open"] = item


def close_title():
    st.session_state.pop("open", None)


ROW_HTML = """
<div class="row">
  <button class="arrow left" type="button" aria-label="Scroll left">&#8249;</button>
  <div class="track"></div>
  <button class="arrow right" type="button" aria-label="Scroll right">&#8250;</button>
</div>
"""

ROW_CSS = """
.row { position: relative; font-family: var(--st-font); }
.track { display: flex; gap: 14px; overflow-x: auto; padding: 4px 0; scroll-snap-type: x proximity;
         scrollbar-width: none; }
.track::-webkit-scrollbar { display: none; }
.card { flex: 0 0 210px; height: 142px; box-sizing: border-box; padding: 14px; scroll-snap-align: start;
        display: flex; flex-direction: column; justify-content: space-between; text-align: left;
        font: inherit; color: var(--st-text-color); cursor: pointer; border-radius: 10px;
        background: var(--st-secondary-background-color); border: 1px solid var(--st-border-color);
        transition: border-color .15s; }
.card:hover, .card:focus-visible { border-color: var(--st-primary-color); outline: none; }
.hit { border: 2px solid #2ea043; }
.title { font-size: 16px; font-weight: 600; line-height: 1.3; overflow: hidden; display: -webkit-box;
         -webkit-box-orient: vertical; -webkit-line-clamp: 3; }
.note { font-size: 13px; opacity: .7; }
.bar { height: 4px; margin-bottom: 6px; border-radius: 2px; overflow: hidden; background: var(--st-border-color); }
.fill { height: 100%; background: var(--st-primary-color); }
.arrow { position: absolute; top: 4px; bottom: 4px; width: 48px; z-index: 1; padding: 0; border: 0;
         font-size: 40px; line-height: 1; cursor: pointer; color: var(--st-text-color);
         opacity: 0; transition: opacity .15s; }
.left { left: 0; background: linear-gradient(to right, var(--st-background-color) 45%, transparent); }
.right { right: 0; background: linear-gradient(to left, var(--st-background-color) 45%, transparent); }
.row:hover .arrow, .arrow:focus-visible { opacity: 1; }
.arrow[hidden] { display: none; }
@media (hover: none) { .arrow { opacity: 1; } }
"""

ROW_JS = """
export default function ({ data, parentElement, setTriggerValue }) {
  const track = parentElement.querySelector(".track");
  const left = parentElement.querySelector(".left");
  const right = parentElement.querySelector(".right");

  const content = JSON.stringify(data.cards);
  if (track.dataset.content !== content) {
    track.dataset.content = content;
    track.replaceChildren(...data.cards.map((card) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = card.hit ? "card hit" : "card";
      button.title = card.title;
      const title = document.createElement("span");
      title.className = "title";
      title.textContent = card.title;
      const foot = document.createElement("span");
      if (card.share !== null) {
        const bar = document.createElement("div");
        bar.className = "bar";
        const fill = document.createElement("div");
        fill.className = "fill";
        fill.style.width = `${Math.round(card.share * 100)}%`;
        bar.append(fill);
        foot.append(bar);
      }
      const note = document.createElement("span");
      note.className = "note";
      note.textContent = card.note;
      foot.append(note);
      button.append(title, foot);
      button.onclick = () => setTriggerValue("open", card.item);
      return button;
    }));
    track.scrollLeft = 0;
  }

  // an arrow shows only when there is something to scroll to on that side
  const update = () => {
    left.hidden = track.scrollLeft <= 4;
    right.hidden = track.scrollLeft + track.clientWidth >= track.scrollWidth - 4;
  };
  const move = (side) => track.scrollBy({ left: side * track.clientWidth * 0.8, behavior: "smooth" });
  left.onclick = () => move(-1);
  right.onclick = () => move(1);
  track.onscroll = update;
  const observer = new ResizeObserver(update);
  observer.observe(track);
  update();
  return () => observer.disconnect();
}
"""

title_row = st.components.v2.component("title_row", html=ROW_HTML, css=ROW_CSS, js=ROW_JS)


def open_from_row(key):
    item = st.session_state[key]["open"]
    if item is not None:
        open_title(item)


def show_row(name, row, meta, notes=None, hits=()):
    """One row of titles that scrolls sideways. Titles in hits get a green border."""
    cards = []
    for item in row:
        year = meta["year"].get(item, -1)
        note, share = f"{meta['type'].get(item, '')} | {year if year > 0 else 'year unknown'}", None
        if notes and item in notes:
            note, share = notes[item]
        cards.append({"item": int(item), "title": str(meta["title"].get(item, "unknown")),
                      "note": note, "share": share, "hit": item in hits})
    st.subheader(name)
    key = f"row-{name}"
    title_row(data={"cards": cards}, key=key, on_open_change=lambda: open_from_row(key))


def save_activity(pid, item, **change):
    profiles = read_profiles()
    activity = profiles[pid]["activity"]
    entry = activity.pop(str(item), {"watched": 0, "rating": None})   # re-insert = most recent
    entry.update(change)
    activity[str(item)] = entry
    write_profiles(profiles)


def save_film(pid, item, key, length):
    """The model needs a percentage, so it is worked out from the minutes."""
    minutes = st.session_state[key]
    save_activity(pid, item, minutes=minutes, watched=round(100 * minutes / length, 1))


def save_episodes(pid, item, watched, last, total):
    save_activity(pid, item, episodes={str(k): m for k, m in watched.items()}, last=last,
                  watched=round(min(100 * sum(watched.values()) / total, 100), 1))


def save_episode(pid, item, key, episode, watched, total):
    save_episodes(pid, item, {**watched, episode: st.session_state[key]}, episode, total)


def progress_controls(item, meta, pid, entry):
    if meta["type"].get(item) != "series":
        length = meta["minutes"].get(item, 90)
        key = f"watch-{pid}-{item}"
        st.session_state.setdefault(key, min(film_minutes(item, entry, meta), length))
        st.slider(f"Watched so far (minutes, about {length} in total)", 0, length, key=key,
                  on_change=save_film, args=(pid, item, key, length))
        return

    count, length = meta["episodes"][item], episode_length(item, meta)
    watched = episode_minutes(item, entry, meta)
    choice = f"episode-{pid}-{item}"
    if choice not in st.session_state:
        current = current_episode(item, entry, meta)
        st.session_state[choice] = current[0] if current else (count if watched else 1)

    def label(episode):
        minutes = watched.get(episode, 0)
        if minutes >= CONFIG["continue_max_pct"] / 100 * length:
            return f"Episode {episode} (watched)"
        return f"Episode {episode} ({minutes} of {length} min)" if minutes else f"Episode {episode}"

    episode = st.selectbox("Episode", range(1, count + 1), key=choice, format_func=label)
    key = f"watch-{pid}-{item}-{episode}"
    st.session_state.setdefault(key, min(watched.get(episode, 0), length))
    st.slider(f"Episode {episode}: watched so far (minutes)", 0, length, key=key,
              on_change=save_episode, args=(pid, item, key, episode, watched, count * length))
    if episode > 1:
        earlier = {k: length for k in range(1, episode)}
        st.button("Mark all earlier episodes as watched", on_click=save_episodes,
                  args=(pid, item, {**watched, **earlier}, episode, count * length))
    st.caption("Episode numbers and lengths are estimates. The dataset does not include them.")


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
        progress_controls(item, meta, pid, entry)
        st.markdown("**Your rating** (press the selected one again to clear it)")
        for col, (code, (label, _)) in zip(st.columns(len(RATINGS)), RATINGS.items()):
            selected = entry.get("rating") == code
            col.button(label, key=f"rate-{code}-{item}", type="primary" if selected else "secondary",
                       on_click=save_activity, args=(pid, item),
                       kwargs={"rating": None if selected else code}, width="stretch")
    else:
        st.caption("Use your own profile to rate titles.")

    more = [i for i in model.similar(item) if work_key(i, meta) != work_key(item, meta)][:5]
    if more:
        show_row("More like this", more, meta)


@st.cache_data(show_spinner="Finding users to check...")
def users_to_check(_inter, _types, min_days):
    """Users with history up to the cutoff who liked at least one title in the week after it."""
    cutoff = pd.Timestamp(TEST_CUTOFF)
    before = _inter[_inter.last_watch_dt <= cutoff]
    week = _inter[(_inter.last_watch_dt > cutoff) & (_inter.last_watch_dt <= cutoff + pd.Timedelta(days=7))]
    liked = week[week.watched_pct >= week.item_id.map(_types).map({"film": 25, "series": 10})]
    before = before[before.user_id.isin(liked.user_id)]
    days = before.groupby("user_id").last_watch_dt.nunique()
    return days.index[days >= min_days].to_numpy()


def check_user(user, inter, user_column, meta, model):
    """What a user watched before the cutoff, the 10 predicted titles, and what they watched the week after."""
    h = history(inter, user_column, user)
    cutoff = pd.Timestamp(TEST_CUTOFF)
    before = h[h.last_watch_dt <= cutoff]
    after = h[(h.last_watch_dt > cutoff) & (h.last_watch_dt <= cutoff + pd.Timedelta(days=7))]
    watched, predicted = set(before.item_id), []
    for item in model.rank(user) + model.popular():
        if item not in watched and item not in predicted:
            predicted.append(item)
            if len(predicted) == 10:
                break
    liked = after[after.watched_pct >= after.item_id.map(meta["type"]).map(model.meta["liked_pct"])]
    return before, predicted, after, set(liked.item_id)


@st.cache_data(show_spinner="Checking 500 random users...")
def hit_rate(model_name, min_days, _users, _inter, _user_column, _meta, _model):
    sample = np.random.default_rng(42).choice(_users, min(500, len(_users)), replace=False)
    hits = 0
    for user in sample:
        _, predicted, _, liked = check_user(int(user), _inter, _user_column, _meta, _model)
        hits += bool(liked & set(predicted))
    return hits / len(sample), len(sample)


def random_user(users):
    st.session_state["check_id"] = int(np.random.default_rng().choice(users))
    close_title()


def check_page(inter, user_column, meta, model, model_name):
    st.header("Predicted vs actual")
    st.write("This model was trained only on data up to **15 August 2021**. It has never seen what these "
             "people watched from 16 to 22 August.")
    st.session_state.setdefault("check_regular", True)
    regular = st.checkbox("Only people with 3 or more watch days", key="check_regular")
    min_days = 3 if regular else 1
    users = users_to_check(inter, meta["type"], min_days)
    if "check_id" not in st.session_state:
        st.session_state["check_id"] = int(np.random.default_rng(42).choice(users))
    left, right = st.columns([1, 1], vertical_alignment="bottom")
    left.button("Pick a random person", type="primary", on_click=random_user, args=(users,), width="stretch")
    user = int(right.number_input("Or enter a user ID", min_value=0, step=1, key="check_id"))

    before, predicted, after, liked = check_user(user, inter, user_column, meta, model)
    if before.empty or not liked:
        st.info("This person has no history before the cutoff, or liked nothing in the test week. Pick another.")
        return
    hits = liked & set(predicted)
    rate, size = hit_rate(model_name, min_days, users, inter, user_column, meta, model)
    a, b = st.columns(2)
    a.metric("This person: liked titles we predicted", f"{len(hits)} of {len(liked)}")
    b.metric(f"{size} random people: at least one correct in the top 10", f"{rate:.0%}")

    show_row("1. What they had watched (latest first)", before.item_id.tolist()[:20], meta,
             {i: (f"{w:.0f}% watched", w / 100) for i, w in zip(before.item_id, before.watched_pct)})
    show_row("2. What we predicted (10 titles)", predicted, meta, hits=hits)
    show_row("3. What they actually watched, 16 to 22 August", after.item_id.tolist(), meta,
             {i: (f"{w:.0f}% watched" + ("" if i in liked else ", not liked"), w / 100)
              for i, w in zip(after.item_id, after.watched_pct)}, hits=hits)
    st.caption("Green border: predicted, and the person liked it. Liked means at least 25% of a film or 10% of a "
               "series. A title without a border is a miss, not proof that the suggestion was bad: the person may "
               "never have been shown it.")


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


st.set_page_config(page_title="OTT Recommendation System", layout="wide")
st.title("OTT Recommendation System")

mode = st.sidebar.radio("View", ["My profile", "Predicted vs actual"])
suffix = "" if mode == "My profile" else f"_eval_{TEST_CUTOFF}"
available = {label: name + suffix for label, name in MODELS.items() if (ARTIFACTS / (name + suffix) / "S.npz").exists()}
missing = [str(p) for p in (DATA / "interactions.csv", DATA / "items_en.csv") if not p.exists()]
if not available:
    missing.append(str(ARTIFACTS / ("draft2_gru" + suffix)))
if missing:
    st.error("Missing files:\n\n" + "\n\n".join(missing))
    st.stop()

inter, user_column, meta = load()
for state_key in ("f_type", "f_genre", "check_id", "check_regular"):   # keep choices while a title is open
    if state_key in st.session_state:
        st.session_state[state_key] = st.session_state[state_key]
profiles = read_profiles()

model_name = available[st.sidebar.radio("Model", list(available))]
model = load_model(model_name)
st.sidebar.caption(f"Model {model.meta['draft']}, data up to {model.meta['data_end']}. "
                   "Only Top picks was evaluated offline, on dataset users.")

if mode == "Predicted vs actual":
    if st.session_state.get("viewer") != "check":
        close_title()
        st.session_state["viewer"] = "check"
    if "open" in st.session_state:
        title_page(st.session_state["open"], meta, model)
    else:
        check_page(inter, user_column, meta, model, model_name)
    st.stop()

pid = st.session_state.get("active")
if not profiles:
    pid = "new"
elif pid != "new" and pid not in profiles:   # logged out: choose who is watching
    st.header("Choose a profile")
    for i, saved in profiles.items():
        pick, remove = st.columns([4, 1])
        titles = len(saved.get("activity", saved.get("liked", [])))
        pick.button(f"{saved['name']} ({titles} title{'' if titles == 1 else 's'})", key=f"pick-{i}", width="stretch",
                    on_click=log_in, args=(i,))
        if remove.button("Delete", key=f"delete-{i}", width="stretch"):
            confirm_delete(i, saved["name"])
    st.button("Create new profile", type="primary", on_click=log_in, args=("new",))
    st.stop()

if pid == "new":
    if profiles:
        st.button("Back to profiles", on_click=log_out)
    with st.form("create"):
        st.subheader("Create your profile")
        name = st.text_input("Name")

        st.markdown("**Pick your favourites**")
        suggestions = starter_titles(model, meta)
        ticked = []
        for start in range(0, len(suggestions), 4):
            for col, item in zip(st.columns(4), suggestions[start:start + 4]):
                name_only = re.sub(r"^\s*(\[[^\]]*\]\s*)+", "", str(meta["title"].get(item, "unknown")))
                if col.checkbox(f"{name_only} ({meta['year'].get(item, -1)})",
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
            profiles[new_id] = {"name": name.strip(),
                                "activity": {str(i): {"watched": 0, "rating": "liked"}
                                             for i in dict.fromkeys(ticked + searched)}}
            write_profiles(profiles)
            st.session_state["active"] = new_id
            st.rerun()
    st.stop()

profile = profiles[pid]
st.sidebar.divider()
st.sidebar.write(f"Logged in as **{profile['name']}**")
st.sidebar.button("Log out", on_click=log_out, width="stretch")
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

notes = {i: progress_note(i, activity[i], meta) for i in recent}
notes = {i: n for i, n in notes.items() if n}

st.header(f"Welcome, {profile['name']}")
if not positive:
    st.info("These are popular titles. Open one, then rate it or set how much you watched to personalise.")
keep = filter_bar(meta, model.popular())
rows = home(h, meta, model, rank_profile(model, recent, weights), notes, positive, keep=keep)
if not rows:
    st.info("Nothing matches these filters.")
for name, row in rows.items():
    name = name.replace("Because you watched", "Because you enjoyed")
    show_row(name, row, meta, notes if name == "Continue watching" else None)