from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from app.api.routes import router as api_router

app = FastAPI()

# Mount static files for HTML
app.mount("/static", StaticFiles(directory="app/static"), name="static")

# Register API routes
app.include_router(api_router)

@app.get("/")
async def root():
    with open("app/static/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())
