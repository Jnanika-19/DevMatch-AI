import asyncio
import json as jsonlib
from urllib.parse import urlsplit

from src.app import db, main


class ASGITestClient:
    def __init__(self, app): self.app = app
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def get(self, path): return self.request("GET", path)
    def post(self, path, json=None):
        return self.request("POST", path, jsonlib.dumps(json or {}).encode("utf-8"))
    def request(self, method, url, body=b""):
        parsed = urlsplit(url)
        messages = []
        async def receive():
            return {"type":"http.request", "body":body, "more_body":False}
        async def send(message): messages.append(message)
        scope = {"type":"http", "asgi":{"version":"3.0"}, "http_version":"1.1",
                 "method":method, "scheme":"http", "path":parsed.path,
                 "raw_path":parsed.path.encode(), "query_string":parsed.query.encode(),
                 "root_path":"", "headers":[(b"content-type",b"application/json")],
                 "server":("testserver",80), "client":("testclient",123)}
        asyncio.run(self.app(scope, receive, send))
        start = next(message for message in messages if message["type"] == "http.response.start")
        response_body = b"".join(message.get("body",b"") for message in messages
                                  if message["type"] == "http.response.body")
        import json as json_module
        class Response:
            def __init__(self):
                self.status_code = start["status"]
                self.text = response_body.decode("utf-8")
            def json(self): return json_module.loads(self.text)
        return Response()


# Test with the actual database
client = ASGITestClient(main.app)

print("=== /api/workload ===")
r = client.get("/api/workload")
print(f"Status: {r.status_code}")
print(jsonlib.dumps(r.json(), indent=2)[:3000])
print()

print("=== /api/recommendations ===")
r = client.get("/api/recommendations")
print(f"Status: {r.status_code}")
print(jsonlib.dumps(r.json(), indent=2)[:3000])
print()

print("=== /api/recommendations/9002502 ===")
r = client.get("/api/recommendations/9002502")
print(f"Status: {r.status_code}")
print(jsonlib.dumps(r.json(), indent=2)[:3000])
print()

print("=== /api/explainability/9002502 ===")
r = client.get("/api/explainability/9002502")
print(f"Status: {r.status_code}")
print(jsonlib.dumps(r.json(), indent=2)[:3000])
print()

print("=== /api/analytics ===")
r = client.get("/api/analytics")
print(f"Status: {r.status_code}")
print(jsonlib.dumps(r.json(), indent=2)[:3000])
print()

# Test error cases
print("=== /api/recommendations/999999 (not found) ===")
r = client.get("/api/recommendations/999999")
print(f"Status: {r.status_code}")
print(r.text)
print()

print("=== /api/explainability/999999 (not found) ===")
r = client.get("/api/explainability/999999")
print(f"Status: {r.status_code}")
print(r.text)
print()

print("=== /api/workload with pagination ===")
r = client.get("/api/workload?limit=5&offset=0")
print(f"Status: {r.status_code}")
print(jsonlib.dumps(r.json(), indent=2)[:2000])
print()

print("=== /api/recommendations with filters ===")
r = client.get("/api/recommendations?status=manual_review&limit=5")
print(f"Status: {r.status_code}")
print(jsonlib.dumps(r.json(), indent=2)[:2000])