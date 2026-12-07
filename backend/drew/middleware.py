from fastapi import HTTPException
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

TOO_LARGE = "That request is too large."


class SecurityHeaders:
    """Adds restrictive security headers to every response; the API only ever sends JSON"""

    def __init__(self, app: ASGIApp, production: bool):
        """Picks the headers; HSTS only in production, where the API is served over https"""
        self.app = app
        self.headers = {
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
            "Referrer-Policy": "no-referrer",
            "Cross-Origin-Opener-Policy": "same-origin",
            "Cache-Control": "no-store",
        }

        if production:
            self.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Passes the request on and adds the headers to its response"""
        if scope["type"] != "http":
            await self.app(scope, receive, send)

            return

        async def send_with_headers(message: Message) -> None:
            """Adds the headers as the response starts"""
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)

                for name, value in self.headers.items():
                    headers[name] = value

            await send(message)

        await self.app(scope, receive, send_with_headers)


class BodyLimit:
    """Rejects request bodies over `max_bytes`, whether or not the caller declared their length"""

    def __init__(self, app: ASGIApp, max_bytes: int):
        """Wraps the app with the size limit"""
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Refuses a body declared too large up front, and stops one that grows too large as it arrives"""
        if scope["type"] != "http":
            await self.app(scope, receive, send)

            return

        declared = Headers(scope=scope).get("content-length")

        if declared is not None and (not declared.isdigit() or int(declared) > self.max_bytes):
            await JSONResponse({"error": TOO_LARGE}, status_code=413)(scope, receive, send)

            return

        received = 0

        async def limited_receive() -> Message:
            """Counts the body as it arrives; FastAPI passes an HTTPException raised here on to its handlers"""
            nonlocal received
            message = await receive()

            if message["type"] == "http.request":
                received += len(message.get("body", b""))

                if received > self.max_bytes:
                    raise HTTPException(status_code=413, detail=TOO_LARGE)

            return message

        await self.app(scope, limited_receive, send)
