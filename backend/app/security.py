"""
SmartTransit AI — API Security Middleware
Supports API Key authentication and Rate Limiting.
"""

import time
from functools import wraps
from typing import Optional, Dict
from collections import defaultdict

from fastapi import Request, HTTPException, Depends, Header
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from loguru import logger

from app.config import API_KEY, RATE_LIMIT_REQUESTS, RATE_LIMIT_WINDOW


# ─────────────────────────────────────────────────────────────
# SIMPLE IN-MEMORY RATE LIMITER (for single-instance deployments)
# ─────────────────────────────────────────────────────────────
class InMemoryRateLimiter:
    """
    Simple sliding window rate limiter.
    For production multi-instance deployments, use Redis-based rate limiting.
    """

    def __init__(self, max_requests: int = 100, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.requests: Dict[str, list] = defaultdict(list)

    def is_allowed(self, key: str) -> tuple[bool, dict]:
        """Check if request is allowed. Returns (allowed, headers_dict)."""
        now = time.time()
        window_start = now - self.window_seconds

        # Clean old entries
        self.requests[key] = [ts for ts in self.requests[key] if ts > window_start]

        current_count = len(self.requests[key])

        headers = {
            "X-RateLimit-Limit": str(self.max_requests),
            "X-RateLimit-Remaining": str(max(0, self.max_requests - current_count)),
            "X-RateLimit-Reset": str(int(now + self.window_seconds)),
        }

        if current_count >= self.max_requests:
            headers["Retry-After"] = str(int(self.requests[key][0] + self.window_seconds - now))
            return False, headers

        self.requests[key].append(now)
        return True, headers


# Global rate limiter instance
rate_limiter = InMemoryRateLimiter(
    max_requests=100,  # Default, can be overridden by env
    window_seconds=60
)


# ─────────────────────────────────────────────────────────────
# API KEY DEPENDENCY
# ─────────────────────────────────────────────────────────────
async def verify_api_key(x_api_key: Optional[str] = Header(None, alias="X-API-Key")):
    """
    FastAPI dependency to verify API key.
    Usage: Add `api_key: str = Depends(verify_api_key)` to endpoint.
    """
    if not API_KEY:
        # No API key configured - skip verification (development mode)
        return True

    if not x_api_key or x_api_key != API_KEY:
        logger.warning(f"Invalid API key attempt: {x_api_key[:8] if x_api_key else 'None'}...")
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"}
        )
    return True


# ─────────────────────────────────────────────────────────────
# RATE LIMIT MIDDLEWARE
# ─────────────────────────────────────────────────────────────
class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Middleware to apply rate limiting to all requests.
    Excludes health checks and docs from rate limiting.
    """

    EXCLUDED_PATHS = {"/", "/health", "/docs", "/redoc", "/openapi.json", "/favicon.ico"}

    async def dispatch(self, request: Request, call_next):
        # Skip rate limiting for excluded paths
        if request.url.path in self.EXCLUDED_PATHS:
            return await call_next(request)

        # Get client IP (consider X-Forwarded-For for proxied setups)
        client_ip = request.client.host if request.client else "unknown"
        forwarded_for = request.headers.get("X-Forwarded-For")
        if forwarded_for:
            client_ip = forwarded_for.split(",")[0].strip()

        rate_key = f"ip:{client_ip}"

        allowed, headers = rate_limiter.is_allowed(rate_key)

        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Please try again later."},
                headers=headers
            )

        response = await call_next(request)

        # Add rate limit headers to response
        for key, value in headers.items():
            response.headers[key] = value

        return response


# ─────────────────────────────────────────────────────────────
# UTILITY: Get client identifier for custom rate limiting
# ─────────────────────────────────────────────────────────────
def get_rate_limit_key(request: Request, user_id: Optional[str] = None) -> str:
    """
    Generate a rate limit key based on user ID (if authenticated) or IP.
    """
    if user_id:
        return f"user:{user_id}"

    client_ip = request.client.host if request.client else "unknown"
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        client_ip = forwarded_for.split(",")[0].strip()
    return f"ip:{client_ip}"


# ─────────────────────────────────────────────────────────────
# DECORATOR: Custom rate limit per endpoint
# ─────────────────────────────────────────────────────────────
def rate_limit(max_requests: int = 10, window_seconds: int = 60):
    """
    Decorator for endpoint-specific rate limiting.
    Usage:
        @app.get("/api/v1/expensive-operation")
        @rate_limit(max_requests=5, window_seconds=60)
        async def expensive_op():
            ...
    """
    limiter = InMemoryRateLimiter(max_requests, window_seconds)

    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # Extract request from args/kwargs
            request = None
            for arg in args:
                if isinstance(arg, Request):
                    request = arg
                    break
            if not request:
                for v in kwargs.values():
                    if isinstance(v, Request):
                        request = v
                        break

            if not request:
                # Can't determine client, skip rate limiting
                return await func(*args, **kwargs)

            client_ip = request.client.host if request.client else "unknown"
            rate_key = f"endpoint:{func.__name__}:ip:{client_ip}"

            allowed, headers = limiter.is_allowed(rate_key)
            if not allowed:
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded for {func.__name__}",
                    headers=headers
                )

            return await func(*args, **kwargs)
        return wrapper
    return decorator