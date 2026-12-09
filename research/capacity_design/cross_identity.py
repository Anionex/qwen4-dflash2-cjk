"""Do high-confidence omissions recur for the very same token in a different scene?"""
from collections import Counter, defaultdict
import numpy as np

from analyze_cross_followup import HOME, X, LOCKED, DEST, checked, read, sha, dumps, pin, load_runs, HERE
from shared_errors import aligned


ANSWERS = "23a69c490ec0acbb4f0278d03a952c60713a159850e82136813ad1cfd9e4e2e7"


def anchors(rows, sequences):
    for r in rows:
        prompt, reply = sequences[r["id"]]
        assert len(prompt) == r["prompt_tokens"] and len(reply) == r["tokens"]
        seen = set(prompt)
        start = 0
        for k, i in enumerate(r["offsets"]):
            assert start <= i < len(reply) - 1
            seen.update(reply[start:i+1])
            start = i + 1
            target = reply[i+1]
            prob = r["prob"][k]
            han = bool(r["han"][k])
            assert bool(r["focus"][k]) == (prob >= .9 and target not in seen and han)
            lang = r["response"] if r["response"] == r["requested"] else "off"
            yield r["scene"], lang, r["question"] + "-" + r["task"], prob, target, target not in seen, han


def summarize(pool, model, targets):
    # A witness is a descriptive existence check. Also count just the closest
    # comparator, selected by teacher confidence and index before scoring.
    out = {}
    for threshold in (16, 128, 1024):
        missing = [i for i in pool if not model[i, 2] and (threshold == 16 or model[i, 6] > threshold)]
        supported = [i for i in missing if pool[i]]
        closest = [pool[i][0] for i in supported]
        out[str(threshold)] = dict(
            missed=len(missing), distinct_missed_ids=len({targets[i] for i in missing}),
            compared=len(supported), distinct_compared_ids=len({targets[i] for i in supported}),
            any_covered=sum(any(model[j, 2] > 0 for j in pool[i]) for i in supported),
            any_hit=sum(any(model[j, 0] > 0 for j in pool[i]) for i in supported),
            closest_covered=int((model[closest, 2] > 0).sum()), closest_hit=int((model[closest, 0] > 0).sum()))
    return out


def main():
    checked(X / "layout.json", LOCKED)
    checked(HOME / "cross96/aligned.jsonl", ANSWERS)
    data = list(anchors(read(X / "layout.json")["rows"], aligned(HOME / "cross96")))
    scene, lang, task, p, t, new, han = map(np.asarray, zip(*data))
    modes = read(DEST / "expanded-validation/measurements.json")["modes"]
    runs, receipt = load_runs(HOME / "cross-final01", modes)
    assert receipt == read(DEST / "cross-followup.json")["receipt"]
    assert len(data) == 31904 and np.max(np.abs(p - runs["Tiled9600"][:, 3])) < 3e-5
    high = new & (p >= .9)
    groups, overlap = {}, {}
    for tag, mask in {"all": np.ones(len(t), bool), "high_novel": high}.items():
        a, b = (Counter(t[mask & (lang == g)]) for g in ("zh", "en"))
        overlap[tag] = dict(common_types=len(a & b), max_pairs_without_reuse=sum((a & b).values()),
                            zh=sum(a.values()), en=sum(b.values()))
    for tag, mask in {"zh_new_han": high & (lang == "zh") & han,
                      "zh_new": high & (lang == "zh"), "en_new": high & (lang == "en")}.items():
        indices = np.flatnonzero(mask)
        lookup = defaultdict(list)
        for i in indices:
            lookup[t[i]].append(i)
        group = dict(anchors=len(indices), distinct_ids=len(lookup))
        for rule in ("other_scene", "same_input_language_and_task", "same_cell_no_higher", "same_cell_within_01"):
            pool = {}
            for i in indices:
                candidates = [j for j in lookup[t[i]] if scene[j] != scene[i]]
                if rule != "other_scene":
                    candidates = [j for j in candidates if task[j] == task[i]]
                if rule in ("same_cell_no_higher", "same_cell_within_01"):
                    candidates = [j for j in candidates if p[j] <= p[i]]
                if rule == "same_cell_within_01":
                    candidates = [j for j in candidates if p[i] - p[j] <= .01]
                pool[i] = sorted(candidates, key=lambda j: (abs(p[j] - p[i]), j))
            group[rule] = {name: summarize(pool, runs[name], t) for name in ("original", "incoai", "Tiled9600")}
        groups[tag] = group
    focus = groups["zh_new_han"]
    assert focus["anchors"] == 4367 and focus["other_scene"]["Tiled9600"]["16"]["missed"] == 1013
    report = dict(layout=LOCKED, aligned=ANSWERS, models=receipt["checks"], script=sha(HERE / "cross_identity.py"),
                  inclusion="Both occurrences are novel within their full prefix, with teacher pmax >= 0.90.",
                  selector="Closest absolute pmax difference, then fixed layout index, independent of draft outcome.",
                  unit="Omitted anchors, with repeated target IDs and possible reuse of comparison occurrences.",
                  scope="Descriptive support only. Unmatched targets cannot be classified as unlearnable.",
                  cross_language_overlap=overlap, groups=groups)
    pin(DEST / "cross-identity.json", dumps(report))


if __name__ == "__main__":
    main()
