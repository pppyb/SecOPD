from __future__ import annotations

import logging

from tinker.lib.retry_handler import RetryHandler

logger = logging.getLogger(__name__)

_PATCHED_RETRY_HANDLER = False


def _is_transient_nginx_404(exc: Exception) -> bool:
    """Detect gateway-style HTML 404s from Tinker future retrieval.

    These show up as ValueError raised by ``_APIFuture._result_async`` with a
    message that includes the original HTML body and ``status code
    e.status_code=404``. This is distinct from a normal API 404 JSON response
    and has been observed to be transient.
    """

    if not isinstance(exc, ValueError):
        return False

    msg = str(exc)
    return (
        "Error retrieving result:" in msg
        and "status code e.status_code=404" in msg
        and "<html>" in msg
        and "nginx" in msg
    )


def patch_retry_handler_for_transient_nginx_404() -> None:
    """Retry transient HTML 404s returned while retrieving Tinker futures."""

    global _PATCHED_RETRY_HANDLER
    if _PATCHED_RETRY_HANDLER:
        return

    original_should_retry = RetryHandler._should_retry

    def _patched_should_retry(self: RetryHandler, exception: Exception) -> bool:
        if _is_transient_nginx_404(exception):
            logger.warning(
                "Treating transient nginx 404 during Tinker future retrieval as retryable"
            )
            return True
        return original_should_retry(self, exception)

    RetryHandler._should_retry = _patched_should_retry
    _PATCHED_RETRY_HANDLER = True
    logger.info("Patched Tinker RetryHandler to retry transient nginx 404 future errors")
