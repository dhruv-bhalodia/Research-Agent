from datetime import datetime


def format_apa_citation(result: dict, index: int) -> str:
    title = result.get("title", "Unknown Title")
    url = result.get("url", "")
    date_str = _parse_date(result.get("date"))
    return f"[{index}] {title}. ({date_str}). Retrieved from {url}"


def _parse_date(date_raw) -> str:
    if not date_raw:
        return "n.d."
    try:
        for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d", "%B %d, %Y", "%b %d, %Y"):
            try:
                dt = datetime.strptime(date_raw, fmt)
                return dt.strftime("%Y, %B %d")
            except ValueError:
                continue
        return date_raw
    except Exception:
        return "n.d."
