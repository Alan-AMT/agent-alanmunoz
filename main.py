from fastapi import FastAPI

from api.routes import router

app = FastAPI(title="chat-harness")
app.include_router(router)
