from fastapi import FastAPI

app = FastAPI(title="Waste Classification")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
