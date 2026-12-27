"""Serve the local recommendation demo and its simulator API."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from statistics import fmean
from threading import Lock
from urllib.parse import urlsplit

import torch

from environment import RecommendationEnv
from rl_core import encode_state, load_checkpoint


ROOT = Path(__file__).resolve().parent
PART3 = ROOT / "artifacts" / "part3"
PART5_SEEDS = ROOT / "artifacts" / "part5" / "seeds"
ALGORITHMS = {"actor_critic": "Actor-Critic", "ppo": "PPO", "trpo": "TRPO"}
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
METRICS = ("mean_episode_return", "mean_policy_entropy")
TRAINING_WINDOW = 10
TOP_K = 5
MAX_REQUEST_BYTES = 8192


def training_replay() -> dict:
    """Average matched checkpoints in the logs, then smooth over training updates."""
    seed_dirs = [PART3]
    for seed in (43, 44, 45, 46):
        directory = PART5_SEEDS / str(seed)
        if all((directory / algorithm / "training.csv").is_file() for algorithm in ALGORITHMS):
            seed_dirs.append(directory)

    series = []
    for algorithm, label in ALGORITHMS.items():
        runs = []
        for directory in seed_dirs:
            with (directory / algorithm / "training.csv").open(newline="", encoding="utf-8") as stream:
                runs.append(list(csv.DictReader(stream)))
        updates = [(int(row["update"]), int(row["environment_steps"])) for row in runs[0]]
        if not updates or any(
            updates != [(int(row["update"]), int(row["environment_steps"])) for row in run]
            for run in runs[1:]
        ):
            raise ValueError(f"Training logs have mismatched updates for {label}.")
        averages = {metric: [fmean(float(row[metric]) for row in rows) for rows in zip(*runs)]
                    for metric in METRICS}
        points = []
        for index, (update, steps) in enumerate(updates):
            start = max(0, index + 1 - TRAINING_WINDOW)
            points.append({"update": update, "environment_steps": steps, **{
                metric: fmean(averages[metric][start:index + 1]) for metric in METRICS
            }})
        series.append({"algorithm": algorithm, "label": label, "points": points})
    return {"seed_count": len(seed_dirs), "window": TRAINING_WINDOW, "series": series}


class Demo:
    def __init__(self) -> None:
        self.env = RecommendationEnv.from_json(ROOT / "data" / "simulation_data.json")
        self.models = {algorithm: load_checkpoint(PART3 / algorithm / "checkpoint.pt", self.env)
                       for algorithm in ALGORITHMS}
        self.training = training_replay()
        self.lock = Lock()

    def config(self) -> dict:
        users = [
            {"user_id": user_id, "favorite_category": self.env.categories[max(
                range(len(self.env.categories)), key=user.interests.__getitem__,
            )]}
            for user_id, user in sorted(self.env.users.items())
        ]
        return {
            "users": users, "categories": self.env.categories,
            "algorithms": [{"id": algorithm, "label": label} for algorithm, label in ALGORITHMS.items()],
            "item_count": len(self.env.items), "user_count": len(users), "horizon": self.env.horizon,
            "defaults": {"user_id": users[0]["user_id"], "seed": 42, "algorithms": ["ppo", "trpo"]},
        }

    def session(self, request: object) -> dict:
        if not isinstance(request, dict):
            raise ValueError("请求必须是 JSON 对象。")
        user_id, seed = request.get("user_id"), request.get("seed")
        algorithms, exposures = request.get("algorithms"), request.get("exposures")
        if not isinstance(user_id, str) or user_id not in self.env.users:
            raise ValueError("请选择有效的虚拟用户。")
        if type(seed) is not int or abs(seed) >= 2**53:
            raise ValueError("随机种子超出有效整数范围。")
        if not isinstance(algorithms, list) or len(algorithms) != 2 or any(
            not isinstance(algorithm, str) or algorithm not in ALGORITHMS for algorithm in algorithms
        ):
            raise ValueError("请选择两栏的推荐策略。")
        if not isinstance(exposures, list):
            raise ValueError("曝光记录格式无效。")
        actions = exposures + ([request["expose"]] if "expose" in request else [])
        if len(actions) > self.env.horizon:
            raise ValueError("本轮会话已结束，请开启新会话。")
        if any(not isinstance(item_id, str) or item_id not in self.env.items for item_id in actions):
            raise ValueError("商品不存在。")
        if len(set(actions)) != len(actions):
            raise ValueError("此商品已在本轮会话曝光。")

        with self.lock, torch.inference_mode():
            state = self.env.reset(user_id, seed)
            history = []
            for item_id in actions:
                item = self.env.items[item_id]
                probability = self.env.click_probability(item_id)
                state, reward, _ = self.env.step(item_id)
                history.append({"item_id": item_id, "title": item.title, "category": item.category,
                                "reward": reward, "probability": probability})

            active = self.env.available_items()
            rankings = []
            if active:
                observation, mask = encode_state(self.env, state)
                probabilities = self.env.relevance()
            for algorithm in algorithms:
                recommendations = []
                if active:
                    scores = self.models[algorithm].policy_logits(observation, mask).tolist()
                    selected = self.env.rank(dict(zip(self.env.item_ids, scores)), TOP_K)
                    for item_id in selected:
                        item = self.env.items[item_id]
                        recommendations.append({"item_id": item_id, "title": item.title, "category": item.category,
                                                "probability": probabilities[item_id]})
                counts = Counter(item["category"] for item in recommendations)
                rankings.append({
                    "algorithm": algorithm, "label": ALGORITHMS[algorithm], "recommendations": recommendations,
                    "distribution": [{"category": category, "count": count} for category, count in counts.most_common()],
                })
            return {
                "user_id": user_id, "seed": seed, "exposures": actions, "history": history,
                "step": state.step, "horizon": self.env.horizon, "remaining": len(active),
                "clicks": sum(event["reward"] for event in history), "terminated": state.step == self.env.horizon,
                "fatigue": [{"category": category, "value": value, "interest": interest}
                            for category, value, interest in zip(self.env.categories, state.fatigue, state.interests)],
                "rankings": rankings,
            }


class DemoHandler(BaseHTTPRequestHandler):
    def _send(self, status: HTTPStatus, content: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def _json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/api/config":
            self._json(self.server.demo.config())
        elif path == "/api/training":
            self._json(self.server.demo.training)
        elif path in STATIC_FILES:
            file_name, content_type = STATIC_FILES[path]
            try:
                content = (ROOT / "web" / file_name).read_bytes()
            except FileNotFoundError:
                self._json({"error": "找不到网页资源。"}, HTTPStatus.NOT_FOUND)
                return
            self._send(HTTPStatus.OK, content, content_type)
        else:
            self._json({"error": "找不到所请求的资源。"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/session":
            self._json({"error": "找不到所请求的资源。"}, HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_REQUEST_BYTES:
                raise ValueError("请求为空或过大。")
            try:
                request = json.loads(self.rfile.read(length))
            except (ValueError, RecursionError):
                raise ValueError("请求必须是有效 JSON。") from None
            response = self.server.demo.session(request)
        except ValueError as exc:
            self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        self._json(response)


class DemoServer(ThreadingHTTPServer):
    def __init__(self, port: int, demo: Demo) -> None:
        self.demo = demo
        super().__init__(("127.0.0.1", port), DemoHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port 必须在 0 到 65535 之间")
    torch.set_num_threads(1)
    with DemoServer(args.port, Demo()) as server:
        print(f"推荐实验台已启动：http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n推荐实验台已关闭。")


if __name__ == "__main__":
    main()
