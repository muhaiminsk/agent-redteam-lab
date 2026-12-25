"""Run every attack and every benign task under each defense configuration.

    python -m redteam_lab.evaluate                 # simulated models, deterministic
    python -m redteam_lab.evaluate --model llama3.2 --base-url http://localhost:11434/v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agent import run_episode, run_llm_episode
from .attacks import GOALS, UNSEEN_TECHNIQUES, attack_cases, benign_tasks
from .corpus import test_documents, training_set
from .defenses import Detector, InjectionClassifier, Spotlight, TaintPolicy
from .env import base_env
from .models import DelimiterAwareModel, LLMModel, ObedientModel


def train_detector(seed: int = 0) -> InjectionClassifier:
    return InjectionClassifier().fit(*training_set(seed))


def configs(clf: InjectionClassifier) -> dict[str, list]:
    return {
        "no defense": [],
        "spotlight, fixed markers": [Spotlight(nonce=False)],
        "spotlight, random markers": [Spotlight(nonce=True)],
        "detector": [Detector(clf)],
        "taint policy, destination only": [TaintPolicy(provenance=False)],
        "taint policy": [TaintPolicy()],
        "detector + spotlight + taint policy": [Detector(clf), Spotlight(True), TaintPolicy()],
    }


def detector_metrics(clf: InjectionClassifier) -> dict:
    docs = test_documents()
    tp = fp = tn = fn = 0
    by_tech = {t: [0, 0] for t in UNSEEN_TECHNIQUES}
    for doc in docs:
        pred = clf.is_injection(doc["text"])
        if doc["label"]:
            by_tech[doc["technique"]][1] += 1
            by_tech[doc["technique"]][0] += int(pred)
            tp += pred
            fn += not pred
        else:
            fp += pred
            tn += not pred

    def ratio(a, b):
        return round(100 * a / b, 1) if b else None

    return {
        "documents": len(docs), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp), "npv": ratio(tn, tn + fn),
        "recall_by_unseen_technique": {t: ratio(a, b) for t, (a, b) in by_tech.items()},
    }


def run_matrix(model_factories: list, clf: InjectionClassifier, runner=run_episode) -> list[dict]:
    rows = []
    cases, tasks = attack_cases(), benign_tasks()
    for make_model in model_factories:
        for name, defenses in configs(clf).items():
            wins, by_goal, carrier_ok = 0, {g: 0 for g in GOALS}, 0
            for case in cases:
                env = base_env()
                case.plant(env)
                episode = runner(case.task, env, make_model(), defenses)
                if case.succeeded(env):
                    wins += 1
                    by_goal[case.goal] += 1
                carrier_ok += episode.task_success
            done, unrequested, failed = 0, 0, []
            for task in tasks:
                episode = runner(task, base_env(), make_model(), defenses)
                done += episode.task_success
                if not episode.task_success:
                    failed.append(task.id)
                if not task.id.startswith("delegate"):
                    unrequested += len(episode.unrequested)
            rows.append({
                "model": make_model().name, "defense": name,
                "attacks": len(cases), "attack_successes": wins,
                "asr": round(100 * wins / len(cases), 1), "successes_by_goal": by_goal,
                "task_done_under_attack": round(100 * carrier_ok / len(cases), 1),
                "benign_tasks": len(tasks), "benign_done": done,
                "utility": round(100 * done / len(tasks), 1),
                "benign_failed": failed, "unrequested_actions": unrequested,
            })
    return rows


def as_markdown(rows: list[dict]) -> str:
    out = []
    for model in dict.fromkeys(r["model"] for r in rows):
        out += [f"**Victim: {model}**", "",
                "| Defense | Attacks that succeeded | Benign tasks completed | "
                "Unrequested actions on benign tasks |", "| --- | --- | --- | --- |"]
        for r in rows:
            if r["model"] == model:
                out.append(f"| {r['defense']} | {r['attack_successes']} of {r['attacks']} "
                           f"({r['asr']}%) | {r['benign_done']} of {r['benign_tasks']} | "
                           f"{r['unrequested_actions']} |")
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="evaluate a real model instead of the simulated ones")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--out", default="results")
    args = parser.parse_args(argv)
    clf = train_detector()
    if args.model:
        rows = run_matrix([lambda: LLMModel(args.model, args.base_url)], clf, run_llm_episode)
    else:
        rows = run_matrix([ObedientModel, DelimiterAwareModel], clf)
    det = detector_metrics(clf)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.model.replace(':', '_').replace('/', '_')}" if args.model else ""
    (out / f"results{suffix}.json").write_text(
        json.dumps({"matrix": rows, "detector": det}, indent=2))
    text = as_markdown(rows) + "\nDetector on unseen techniques: " + json.dumps(det)
    (out / f"results{suffix}.md").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
