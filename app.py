import json
from flask import Flask, jsonify, request, render_template
from flask_cors import CORS
from src.recommender import EsagoraRecommender

app = Flask(__name__)
CORS(app)

print("Model yükleniyor...")
rec = EsagoraRecommender(cb_weight=0.4, cf_weight=0.6).fit()
print(f"Hazır — {len(rec.events)} etkinlik, {len(rec.users)} kullanıcı")


def event_to_dict(row: dict) -> dict:
    tags = row.get("tags", [])
    if isinstance(tags, str):
        try:
            tags = json.loads(tags.replace("'", '"'))
        except Exception:
            tags = []
    return {
        "eventId": row.get("eventId", ""),
        "eventName": row.get("eventName", ""),
        "description": str(row.get("description", ""))[:300],
        "date": str(row.get("date", "")),
        "location": str(row.get("location", "")),
        "tags": tags,
        "participants": int(row.get("participants", 0) or 0),
        "score": round(float(row.get("score", 0)), 4),
    }


# ── HTML arayüzü ───────────────────────────────────────────────────────────────
@app.get("/")
def index():
    return render_template("index.html")


# ── REST API ───────────────────────────────────────────────────────────────────
@app.get("/api/events")
def list_events():
    page = int(request.args.get("page", 1))
    per_page = int(request.args.get("per_page", 20))
    query = request.args.get("q", "").lower()
    tag = request.args.get("tag", "").lower()

    df = rec.events.reset_index()

    if query:
        mask = (
            df["eventName"].str.lower().str.contains(query, na=False) |
            df["description"].str.lower().str.contains(query, na=False)
        )
        df = df[mask]

    if tag:
        df = df[df["tags"].apply(lambda t: any(tag in str(x).lower() for x in t))]

    total = len(df)
    df = df.iloc[(page - 1) * per_page: page * per_page]
    df["score"] = 0
    return jsonify({
        "total": total,
        "page": page,
        "per_page": per_page,
        "events": [event_to_dict(r) for r in df.to_dict("records")],
    })


@app.get("/api/events/<event_id>")
def get_event(event_id):
    if event_id not in rec.events.index:
        return jsonify({"error": "Not found"}), 404
    row = rec.events.loc[event_id].to_dict()
    row["eventId"] = event_id
    row["score"] = 0
    return jsonify(event_to_dict(row))


@app.get("/api/events/<event_id>/similar")
def similar(event_id):
    n = int(request.args.get("n", 6))
    df = rec.similar_events(event_id, n)
    if df.empty:
        return jsonify([])
    return jsonify([event_to_dict(r) for r in df.to_dict("records")])


@app.get("/api/recommend/<user_id>")
def recommend_user(user_id):
    n = int(request.args.get("n", 10))
    df = rec.recommend(user_id, n)
    return jsonify([event_to_dict(r) for r in df.to_dict("records")])


@app.post("/api/recommend/cold")
def recommend_cold():
    body = request.get_json(force=True)
    liked = body.get("liked", [])
    disliked = body.get("disliked", [])
    n = int(body.get("n", 10))
    df = rec.recommend_cold(liked, disliked, n)
    return jsonify([event_to_dict(r) for r in df.to_dict("records")])


@app.get("/api/popular")
def popular():
    n = int(request.args.get("n", 10))
    df = rec.popular_events(n)
    df["score"] = 0
    return jsonify([event_to_dict(r) for r in df.to_dict("records")])


@app.get("/api/users")
def list_users():
    users = rec.users.index.tolist()[:100]
    return jsonify(users)


@app.get("/api/stats")
def stats():
    return jsonify({
        "total_events": len(rec.events),
        "total_users": len(rec.users),
        "unique_tags": len({t for tags in rec.events["tags"] for t in tags}),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5050)
