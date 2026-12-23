"""Draft 2: a GRU that reads a user's watch days and scores every title.

Runs on numpy alone, so the harness and the app do not need TensorFlow.
Provides the same methods as draft 1: rank(user), similar(item), popular() and meta.
"""
import json

import numpy as np
from scipy.sparse import load_npz


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class GRUDraft:
    def __init__(self, folder):
        self.meta = json.loads((folder / "meta.json").read_text())
        data = np.load(folder / "model.npz")
        for name in data.files:
            setattr(self, name, data[name])
        self.S = load_npz(folder / "S.npz")
        self.history = load_npz(folder / "history.npz")
        self.vocab_pos = np.searchsorted(self.ids, self.vocab)
        self.upos = {u: j for j, u in enumerate(self.seq_users.tolist())}
        self.ipos = {i: j for j, i in enumerate(self.ids.tolist())}
        self.token = {i: t for t, i in enumerate(self.vocab.tolist(), start=2)}
        order = np.argsort(-self.popularity, kind="stable")
        self._popular = self.ids[order[self.popularity[order] > 0]].tolist()

    def popular(self):
        return self._popular

    def similar(self, item, n=200):
        """Titles liked by the same people (item-to-item similarity from draft 1)."""
        if item not in self.ipos:
            return []
        row = self.S[self.ipos[item]]
        return self.ids[row.indices[np.argsort(-row.data, kind="stable")][:n]].tolist()

    def rank(self, user, n=200):
        """Unwatched titles for a user in the training data, best first."""
        if user not in self.upos:
            return []
        j = self.upos[user]
        days = self.lengths[j]
        return self._top(self.tokens[j, :days], self.values[j, :days], self.gaps[j, :days],
                         self.history[j].indices, n)

    def rank_days(self, days, watched, n=200):
        """Rank for a profile outside the training data.

        days: oldest first, each a list of (item_id, value), value from 0 to 1.
        watched: item ids to leave out.
        """
        max_days, per_day = self.tokens.shape[1:]
        days = [d[:per_day] for d in days if d][-max_days:]
        if not days:
            return []
        tokens = np.zeros((len(days), per_day), dtype=int)
        values = np.zeros((len(days), per_day))
        for i, day in enumerate(days):
            for k, (item, value) in enumerate(day):
                tokens[i, k], values[i, k] = self.token.get(item, 1), value
        gaps = np.full(len(days), np.log1p(1))
        gaps[0] = 0
        return self._top(tokens, values, gaps, [self.ipos[i] for i in watched if i in self.ipos], n)

    def title_probs(self, tokens, values, gaps):
        """The network itself: day vectors, layer normalisation, GRU, softmax over titles."""
        weight = (tokens > 0) * (values.astype(np.float32) + 0.05)
        total = weight.sum(axis=1, keepdims=True)
        day = (self.title_vectors[tokens] * weight[..., None]).sum(axis=1) / np.maximum(total, 1e-6)
        x = np.concatenate([day, gaps[:, None], total], axis=1)
        x = (x - x.mean(axis=1, keepdims=True)) / np.sqrt(x.var(axis=1, keepdims=True) + 1e-3)
        x = x * self.norm_scale + self.norm_shift

        state = np.zeros(self.gru_recurrent.shape[0])
        for step in x:
            update_x, reset_x, new_x = np.split(step @ self.gru_kernel + self.gru_bias[0], 3)
            update_h, reset_h, new_h = np.split(state @ self.gru_recurrent + self.gru_bias[1], 3)
            update, reset = sigmoid(update_x + update_h), sigmoid(reset_x + reset_h)
            candidate = np.tanh(new_x + reset * new_h)
            state = update * state + (1 - update) * candidate

        score = self.title_vectors[2:] @ (state @ self.out_kernel + self.out_bias) + self.title_bias
        score = np.exp(score - score.max())
        return score / score.sum()

    def _top(self, tokens, values, gaps, watched, n):
        probs = np.zeros(len(self.ids))
        probs[self.vocab_pos] = self.title_probs(tokens, values, gaps)
        probs[watched] = 0
        score = probs / probs.max() + self.meta["popularity_weight"] * self.popularity
        score[watched] = -1
        top = np.argsort(-score, kind="stable")[:n]
        return self.ids[top[score[top] > 0]].tolist()
