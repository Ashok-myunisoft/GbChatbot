"""
department_role.py

Looks up the user's department and uses it as the chat role.

    GET {BaseURL}/fws/User/GetUser/?UserId={UserId}

BaseURL and UserId come from the login DTO, which is also passed back to the
API in the "Login" header.

A department whose name differs from its chat role can be mapped in .env:

    DEPARTMENT_ROLE_MAP=development:developer,other department:client

Departments not listed are used as the role unchanged.
"""

import json
import logging
import os
from typing import Optional

import requests

logger = logging.getLogger(__name__)

_API_PATH = "/fws/User/GetUser/"
_API_TIMEOUT = 10  # seconds


def _decode(value):
    """Decode a value that may be a JSON-encoded string."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _find_record(value) -> Optional[dict]:
    """Return the dict holding DepartmentName: the value itself or its first item."""
    value = _decode(value)
    if isinstance(value, list) and value:
        value = value[0]
    if isinstance(value, dict) and "DepartmentName" in value:
        return value
    return None


def _shape(value) -> str:
    """Describe a value's structure for logging, without its contents."""
    value = _decode(value)
    item = value[0] if isinstance(value, list) and value else value
    fields = sorted(item) if isinstance(item, dict) else ""
    return f"{type(value).__name__}{fields}"


def _map_role(department: str) -> str:
    """Translate a department name to a chat role using DEPARTMENT_ROLE_MAP."""
    for pair in os.getenv("DEPARTMENT_ROLE_MAP", "").split(","):
        name, _, role = pair.partition(":")
        if name.strip().lower() == department and role.strip():
            return role.strip().lower()
    return department


def get_department_role(login_dto: dict) -> Optional[str]:
    """
    Return the user's DepartmentName, lowercased.

    Returns None when it cannot be determined, so the caller keeps its
    existing role. Log messages deliberately carry no personal data: request
    exceptions include the URL (and therefore the UserId), so only the
    exception type is logged.
    """
    try:
        base_url = str(login_dto.get("BaseURL") or "").strip().rstrip("/")
        user_id = login_dto.get("UserId")
        if not base_url or user_id in (None, ""):
            logger.warning("[DepartmentRole] BaseURL or UserId missing in login DTO")
            return None

        response = requests.get(
            base_url + _API_PATH,
            params={"UserId": user_id},
            headers={"Login": json.dumps(login_dto)},
            timeout=_API_TIMEOUT,
        )
        if not response.ok:
            logger.warning("[DepartmentRole] API returned HTTP %s", response.status_code)
            return None

        data = _decode(response.json())

        # The API may wrap the user record in "Body" or "ResponseObject"
        record = _find_record(data)
        if record is None and isinstance(data, dict):
            record = _find_record(data.get("Body")) or _find_record(data.get("ResponseObject"))

        department = record.get("DepartmentName") if record else None
        if not isinstance(department, str) or not department.strip():
            # Field names and types only, never values: they may hold personal data
            logger.warning(
                "[DepartmentRole] DepartmentName missing in API response (Body=%s, ResponseObject=%s)",
                _shape(data.get("Body") if isinstance(data, dict) else None),
                _shape(data.get("ResponseObject") if isinstance(data, dict) else None),
            )
            return None

        return _map_role(department.strip().lower())

    except Exception as exc:
        logger.warning("[DepartmentRole] Lookup failed: %s", type(exc).__name__)
        return None
