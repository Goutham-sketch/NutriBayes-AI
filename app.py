"""Web server and REST API for the Hybrid AI Food Recommendation System."""

import argparse
import datetime as dt
import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from engine.models import HealthProfile
from engine.recommender import HybridFoodRecommender
from engine.storage import NutritionStorage


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


class AppContext:
    """Holds shared recommender and storage instances."""

    def __init__(self, db_path: Path | None = None):
        self.recommender = HybridFoodRecommender()
        self.storage = NutritionStorage(db_path=db_path)

    def build_dashboard_state(self, meal_type: str = "any") -> dict:
        profile = self.storage.get_profile()
        today = dt.date.today().isoformat()
        raw_logs = self.storage.get_meal_logs(today)
        priors = self.storage.get_all_priors()

        ai_output = self.recommender.recommend(
            profile=profile,
            meal_logs=raw_logs,
            food_priors=priors,
            meal_type=meal_type,
            top_n=8,
        )

        enriched_logs = []
        for entry in raw_logs:
            food = self.recommender.foods_by_id.get(entry["food_id"])
            servings = float(entry.get("servings", 1.0))
            enriched_logs.append(
                {
                    "id": entry["id"],
                    "meal_type": entry["meal_type"],
                    "food_id": entry["food_id"],
                    "food_name": food["name"] if food else entry["food_id"],
                    "servings": servings,
                    "logged_at": entry["logged_at"],
                    "calories": round(food["nutrients"]["calories"] * servings, 1) if food else 0.0,
                    "protein": round(food["nutrients"]["protein"] * servings, 1) if food else 0.0,
                }
            )

        catalog = [
            {
                "id": f["id"],
                "name": f["name"],
                "serving": f["serving"],
                "meal_types": f["meal_types"],
                "calories": f["nutrients"]["calories"],
                "protein": f["nutrients"]["protein"],
            }
            for f in self.recommender.foods
        ]

        return {
            "date": today,
            "meal_type": meal_type,
            "meal_logs": enriched_logs,
            "health_history": self.storage.get_health_history(limit=8),
            "catalog": catalog,
            "ai": ai_output,
        }


def make_handler(ctx: AppContext):
    class NutritionRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            # Keep server output clean
            return

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _serve_file(self, file_path: Path) -> None:
            if not file_path.exists() or not file_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            mime, _ = mimetypes.guess_type(str(file_path))
            content = file_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._serve_file(STATIC_DIR / "index.html")
                return
            if parsed.path.startswith("/static/"):
                rel = parsed.path[len("/static/"):]
                target = (STATIC_DIR / rel).resolve()
                if STATIC_DIR.resolve() not in target.parents and target != STATIC_DIR.resolve():
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                self._serve_file(target)
                return
            if parsed.path == "/api/state":
                qs = parse_qs(parsed.query)
                meal_type = qs.get("meal_type", ["any"])[0]
                self._send_json(ctx.build_dashboard_state(meal_type=meal_type))
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                data = self._read_json_body()
            except json.JSONDecodeError:
                self._send_json({"error": "Invalid JSON body"}, HTTPStatus.BAD_REQUEST)
                return

            meal_type = data.get("meal_type_filter", "any")

            if parsed.path == "/api/health":
                profile = HealthProfile.from_dict(data.get("profile", data))
                note = str(data.get("note", "Health status updated"))
                ctx.storage.update_profile(profile, note=note)
                self._send_json(ctx.build_dashboard_state(meal_type=meal_type))
                return

            if parsed.path == "/api/meals":
                food_id = data.get("food_id")
                if not food_id or food_id not in ctx.recommender.foods_by_id:
                    self._send_json({"error": "Unknown food_id"}, HTTPStatus.BAD_REQUEST)
                    return
                slot = str(data.get("meal_type", "snack"))
                servings = max(0.25, min(5.0, float(data.get("servings", 1.0))))
                ctx.storage.add_meal_log(food_id=food_id, meal_type=slot, servings=servings)
                self._send_json(ctx.build_dashboard_state(meal_type=meal_type))
                return

            if parsed.path == "/api/meals/clear":
                ctx.storage.clear_day_logs()
                self._send_json(ctx.build_dashboard_state(meal_type=meal_type))
                return

            if parsed.path == "/api/feedback":
                food_id = data.get("food_id")
                if not food_id or food_id not in ctx.recommender.foods_by_id:
                    self._send_json({"error": "Unknown food_id"}, HTTPStatus.BAD_REQUEST)
                    return
                liked = bool(data.get("liked", True))
                ctx.storage.update_food_feedback(food_id=food_id, liked=liked)
                self._send_json(ctx.build_dashboard_state(meal_type=meal_type))
                return

            self._send_json({"error": "Endpoint not found"}, HTTPStatus.NOT_FOUND)

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path.startswith("/api/meals/"):
                raw_id = parsed.path[len("/api/meals/"):]
                try:
                    log_id = int(raw_id)
                except ValueError:
                    self._send_json({"error": "Invalid meal log id"}, HTTPStatus.BAD_REQUEST)
                    return
                qs = parse_qs(parsed.query)
                meal_type = qs.get("meal_type", ["any"])[0]
                ctx.storage.delete_meal_log(log_id)
                self._send_json(ctx.build_dashboard_state(meal_type=meal_type))
                return
            self._send_json({"error": "Endpoint not found"}, HTTPStatus.NOT_FOUND)

    return NutritionRequestHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid AI Food Recommendation System")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    ctx = AppContext()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(ctx))
    print(f"NutriBayes AI running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down NutriBayes AI...")
        server.server_close()


if __name__ == "__main__":
    main()
