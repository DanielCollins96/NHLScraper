import hashlib
import html
import json
import logging
import re
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from html.parser import HTMLParser
from random import uniform
from time import sleep
from typing import Any, Callable, Dict, List, Optional, Union
from urllib.parse import quote

import pandas as pd

try:
    from curl_cffi import requests as cf_requests
except ModuleNotFoundError:
    import requests as cf_requests


class PuckPediaError(RuntimeError):
    status_code: Optional[int] = None


class PuckPediaNotFound(PuckPediaError):
    """The slug has no PuckPedia page (HTTP 404)."""

    status_code = 404


class PuckPediaBlocked(PuckPediaError):
    """Cloudflare challenge or rate limit. Not the player's fault; stop and retry later."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


_LD_JSON_RE = re.compile(
    r'<script[^>]+type="application/ld\+json"[^>]*>(.*?)</script>',
    re.IGNORECASE | re.DOTALL,
)
_EP_META_RE = re.compile(r'<meta\s+name="puckpedia:ep"\s+content="(\d+)"', re.IGNORECASE)
_TEAM_LINK_RE = re.compile(r'href="(?:https://puckpedia\.com)?/team/([a-z0-9-]+)"')
_PLAYER_LINK_RE = re.compile(r'href="(?:https://puckpedia\.com)?/player/([a-z0-9-]+)"')


class _VisibleTextParser(HTMLParser):
    _ignored_tags = {"script", "style", "noscript", "svg"}

    def __init__(self):
        super().__init__()
        self._ignored_depth = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in self._ignored_tags:
            self._ignored_depth += 1
        if tag in {"br", "p", "div", "section", "article", "li", "tr", "td", "th", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._ignored_tags and self._ignored_depth:
            self._ignored_depth -= 1
        if tag in {"p", "div", "section", "article", "li", "tr", "td", "th", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._ignored_depth:
            return
        text = html.unescape(data).strip()
        if text:
            self.parts.append(text)
            self.parts.append("\n")

    def text(self):
        return "\n".join(part.strip() for part in self.parts if part.strip())


class PuckPediaScraper:
    """
    Scrape PuckPedia player contract pages into DataFrames.

    Output DataFrames match the nextjs-hockey salary tables:
    - player_external_ids
    - player_contracts
    - player_contract_seasons
    """

    def __init__(
        self,
        min_request_delay: float = 0.0,
        max_retries: int = 3,
        backoff_factor: float = 2.0,
        retry_statuses: Optional[List[int]] = None,
    ):
        self.base_url = "https://puckpedia.com/player"
        self.min_request_delay = min_request_delay
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.retry_statuses = set(retry_statuses or [408, 425, 429, 500, 502, 503, 504])
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    def concat_frames(self, frames: List[pd.DataFrame]) -> pd.DataFrame:
        usable_frames = [
            frame
            for frame in frames
            if not frame.empty and not frame.dropna(axis=1, how="all").empty
        ]
        return pd.concat(usable_frames, ignore_index=True) if usable_frames else pd.DataFrame()

    def failure_record(self, player_id: Any, slug: Any, exc: Exception) -> Dict[str, Any]:
        response = getattr(exc, "response", None)
        return {
            "playerId": player_id,
            "slug": slug,
            "status_code": getattr(response, "status_code", None),
            "error": str(exc),
            "failed_at": datetime.utcnow().isoformat(),
        }

    def log_scrape_failure(self, player_id: Any, slug: Any, exc: Exception) -> None:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
        message = f"Failed to scrape PuckPedia contracts for {player_id} ({slug}): {exc}"
        if status_code == 404 or "No contract data found" in str(exc):
            self.logger.debug(message)
        else:
            self.logger.error(message)

    def player_url(self, slug: str) -> str:
        clean_slug = str(slug or "").strip().strip("/")
        if not clean_slug:
            raise ValueError("puckpedia slug is required")
        if clean_slug.startswith("http://") or clean_slug.startswith("https://"):
            return clean_slug
        return f"{self.base_url}/{quote(clean_slug)}"

    def _get(self, url: str, timeout: int):
        try:
            return cf_requests.get(url, impersonate="chrome", timeout=timeout)
        except TypeError:
            return cf_requests.get(url, timeout=timeout)

    def fetch_player_page(self, slug: str, timeout: int = 30) -> str:
        url = self.player_url(slug)
        last_error = None

        for attempt in range(1, self.max_retries + 2):
            if self.min_request_delay:
                sleep(self.min_request_delay)

            try:
                response = self._get(url, timeout)
            except Exception as exc:
                last_error = exc
                if attempt > self.max_retries:
                    break
                sleep((self.backoff_factor ** (attempt - 1)) + uniform(0, 0.5))
                continue

            if response.status_code == 403 and "Just a moment" in response.text:
                raise PuckPediaBlocked(
                    "PuckPedia returned a Cloudflare challenge. Use a permitted environment, "
                    "PuckPedia's data API, or pass saved HTML/text to parse_player_page().",
                    status_code=403,
                )

            if response.status_code == 404:
                raise PuckPediaNotFound(f"No PuckPedia page at {url}")

            if response.status_code in self.retry_statuses and attempt <= self.max_retries:
                retry_after = response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else self.backoff_factor ** (attempt - 1)
                sleep(delay + uniform(0, 0.5))
                continue

            if response.status_code == 429:
                raise PuckPediaBlocked(f"PuckPedia rate limited {url} after {self.max_retries} retries", status_code=429)

            response.raise_for_status()
            return response.text

        raise last_error or RuntimeError(f"Failed to fetch {url}")

    def player_directory(self, seed_team: str = "minnesota-wild", max_workers: int = 4) -> List[str]:
        """
        Every player slug linked from the 32 team pages (roster, reserve list, prospects).

        PuckPedia slugs do not always follow the NHL name ("matthew-boldy",
        "joel-erikssonek"), so this is the fallback when a name-derived slug 404s.
        """
        seed = self.fetch_player_page(f"https://puckpedia.com/team/{seed_team}")
        teams = sorted(set(_TEAM_LINK_RE.findall(seed)))
        slugs = set(_PLAYER_LINK_RE.findall(seed))

        def fetch_team(team: str) -> str:
            try:
                return self.fetch_player_page(f"https://puckpedia.com/team/{team}")
            except PuckPediaBlocked:
                raise
            except Exception as exc:
                self.logger.warning("Could not read PuckPedia team page %s: %s", team, exc)
                return ""

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for page in pool.map(fetch_team, [team for team in teams if team != seed_team]):
                slugs.update(_PLAYER_LINK_RE.findall(page))

        self.logger.info("PuckPedia slug directory: %s players from %s team pages", len(slugs), len(teams))
        return sorted(slugs)

    def parse_identity(self, page: str) -> Dict[str, Any]:
        """Read the player bio PuckPedia embeds as schema.org JSON-LD, used to verify slug matches."""
        identity: Dict[str, Any] = {
            "name": None,
            "birth_date": None,
            "team": None,
            "position": None,
            "ep_id": None,
        }
        ep_match = _EP_META_RE.search(page or "")
        if ep_match:
            identity["ep_id"] = ep_match.group(1)

        for match in _LD_JSON_RE.finditer(page or ""):
            try:
                payload = json.loads(match.group(1))
            except ValueError:
                continue
            for node in payload if isinstance(payload, list) else [payload]:
                if not isinstance(node, dict):
                    continue
                role = node.get("member") if node.get("@type") == "SportsTeam" else None
                person = role.get("member") if isinstance(role, dict) else None
                if node.get("@type") == "Person":
                    person = node
                if not isinstance(person, dict):
                    continue
                identity["name"] = person.get("name")
                identity["birth_date"] = person.get("birthDate")
                if node.get("@type") == "SportsTeam":
                    identity["team"] = node.get("name")
                    identity["position"] = role.get("roleName")
                return identity

        return identity

    def read_player_page_file(self, path: str) -> str:
        with open(path, "r", encoding="utf-8") as file:
            return file.read()

    def html_to_text(self, page: str) -> str:
        if "<html" not in page[:500].lower() and "<!doctype" not in page[:500].lower():
            return page

        parser = _VisibleTextParser()
        parser.feed(page)
        return parser.text()

    def normalize_lines(self, page: str) -> List[str]:
        text = self.html_to_text(page)
        lines = []
        for line in text.splitlines():
            clean = re.sub(r"\s+", " ", html.unescape(line)).strip()
            if clean:
                lines.append(clean)
        return lines

    def parse_money(self, value: Any) -> Optional[int]:
        values = self.parse_money_values(value)
        return values[0] if values else None

    def parse_money_values(self, value: Any) -> List[int]:
        text_value = re.sub(r"\s+", " ", str(value or "").replace("\xa0", " ")).strip()
        values = []
        previous_value = None
        previous_had_suffix = False
        for match in re.finditer(r"\$([0-9][0-9,]*(?:\.[0-9]+)?)(?:\s*([KMB]))?", text_value, re.IGNORECASE):
            amount = float(match.group(1).replace(",", ""))
            suffix = (match.group(2) or "").upper()
            multiplier = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000}.get(suffix, 1)
            parsed_value = int(round(amount * multiplier))
            if suffix and not previous_had_suffix and previous_value == parsed_value:
                previous_had_suffix = True
                continue
            if (
                not suffix
                and previous_value is not None
                and amount < 1000
                and previous_value == int(round(amount * 1_000_000))
            ):
                previous_had_suffix = False
                continue
            values.append(parsed_value)
            previous_value = parsed_value
            previous_had_suffix = bool(suffix)
        return values

    def find_line(self, lines: List[str], label: str, start: int = 0, end: Optional[int] = None) -> Optional[int]:
        end = len(lines) if end is None else end
        label_lower = label.lower()
        for idx in range(start, end):
            line_lower = lines[idx].lower()
            if line_lower == label_lower or line_lower.startswith(label_lower + " "):
                return idx
        return None

    def value_after_label(self, lines: List[str], label: str, start: int, end: int) -> Optional[str]:
        idx = self.find_line(lines, label, start, end)
        if idx is None:
            return None

        if lines[idx].lower().startswith(label.lower() + " "):
            return lines[idx][len(label):].strip()

        return lines[idx + 1] if idx + 1 < end else None

    def money_after_label(self, lines: List[str], label: str, start: int, end: int) -> Optional[int]:
        return self.parse_money(self.value_after_label(lines, label, start, end))

    def int_after_label(self, lines: List[str], label: str, start: int, end: int) -> Optional[int]:
        value = self.value_after_label(lines, label, start, end)
        if not value:
            return None
        match = re.search(r"\d+", value)
        return int(match.group(0)) if match else None

    def bool_in_block(self, lines: List[str], label: str, start: int, end: int) -> Optional[bool]:
        idx = self.find_line(lines, label, start, end)
        if idx is None:
            return None
        value = lines[idx + 1].lower() if idx + 1 < end else ""
        if value in {"yes", "true", "eligible"}:
            return True
        if value in {"no", "false", "not eligible"}:
            return False
        return True

    def status_block(self, lines: List[str], label: str, start: int, end: int) -> Dict[str, Any]:
        """
        Parse "Signing Status" / "Expiry Status" blocks.

        PuckPedia renders them as separate lines, e.g.
        ["Expiry", "Status", "UFA", "2028", "age 31"] or ["Signing", "Status", "NA", "age 18"].
        The older single-line form ("Expiry Status UFA") is still accepted.
        """
        result: Dict[str, Any] = {"status": None, "year": None, "age": None}
        cursor = None
        for idx in range(start, end - 1):
            if lines[idx] == label and lines[idx + 1] == "Status":
                cursor = idx + 2
                break
        if cursor is None:
            single = self.find_line(lines, f"{label} Status", start, end)
            if single is None:
                return result
            inline = lines[single][len(label) + len(" Status"):].strip()
            if inline:
                result["status"] = inline.split()[0]
                cursor = single + 1
            else:
                cursor = single + 1

        if result["status"] is None and cursor < end:
            result["status"] = lines[cursor]
            cursor += 1

        for line in lines[cursor:min(cursor + 2, end)]:
            if re.fullmatch(r"\d{4}", line):
                result["year"] = int(line)
            elif re.fullmatch(r"age \d+", line, re.IGNORECASE):
                result["age"] = int(line.split()[1])

        return result

    def contract_id(self, player_id: Union[int, str], start_season: Optional[str], end_season: Optional[str], ordinal: int = 0) -> str:
        """
        Stable id from player + season window, so reordering or new contracts on the page
        do not change existing ids. `ordinal` only separates two contracts with the same window.
        """
        raw = f"puckpedia:{player_id}:{start_season or ''}:{end_season or ''}"
        if ordinal:
            raw += f":{ordinal}"
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
        return f"puckpedia-{player_id}-{digest}"

    def season_id(self, season: Optional[str]) -> Optional[str]:
        if season is None:
            return None

        season_text = str(season).strip()
        if re.fullmatch(r"\d{8}", season_text):
            return season_text

        match = re.fullmatch(r"(\d{4})-(\d{2})", season_text)
        if not match:
            return season_text or None

        start_year = int(match.group(1))
        end_suffix = int(match.group(2))
        end_year = (start_year // 100) * 100 + end_suffix
        if end_year <= start_year:
            end_year += 100

        return f"{start_year}{end_year}"

    def contract_seasons(self, lines: List[str], start: int, end: int) -> List[str]:
        table_idx = self.find_line(lines, "Abbreviated $Amounts", start, end)
        if table_idx is None:
            return []

        seasons = []
        for line in lines[table_idx + 1:end]:
            if re.fullmatch(r"\d{4}-\d{2}", line):
                seasons.append(self.season_id(line))
                continue
            if seasons and (re.fullmatch(r"\d{4}", line) or line.startswith("Cap Hit")):
                break
        return seasons

    def season_money_values(self, lines: List[str], label: str, seasons: List[str], start: int, end: int) -> List[Optional[int]]:
        table_idx = self.find_line(lines, "Abbreviated $Amounts", start, end)
        search_start = table_idx + 1 if table_idx is not None else start
        idx = self.find_line(lines, label, search_start, end)
        if idx is None or not seasons:
            return [None] * len(seasons)

        stop_labels = {
            "Cap Hit", "AAV", "Base Salary", "Perf. Bonus", "Signing Bonus",
            "Total Salary", "Minors Salary", "Clauses", "UFA Year", "Slide Year",
            "Buy Out", "Notes", "PuckPedia Content",
        }
        row_parts = [lines[idx]]
        cursor = idx + 1
        while cursor < end:
            if any(lines[cursor] == stop_label or lines[cursor].startswith(stop_label + " ") for stop_label in stop_labels):
                break
            row_parts.append(lines[cursor])
            cursor += 1

        values = self.parse_money_values(" ".join(row_parts))
        values = values[:len(seasons)]
        return values + [None] * (len(seasons) - len(values))

    def season_text_values(self, lines: List[str], label: str, seasons: List[str], start: int, end: int) -> List[Optional[str]]:
        idx = self.find_line(lines, label, start, end)
        if idx is None or not seasons:
            return [None] * len(seasons)

        values = []
        if lines[idx].lower().startswith(label.lower() + " "):
            values.extend(lines[idx][len(label):].strip().split())

        cursor = idx + 1
        stop_labels = {"UFA Year", "Slide Year", "Buy Out", "Notes", "PuckPedia Content"}
        while len(values) < len(seasons) and cursor < end:
            if any(lines[cursor] == stop_label or lines[cursor].startswith(stop_label + " ") for stop_label in stop_labels) or re.search(r"\$[0-9]", lines[cursor]):
                break
            values.extend(lines[cursor].split())
            cursor += 1

        values = [value if value not in {"-", "--"} else None for value in values[:len(seasons)]]
        return values + [None] * (len(seasons) - len(values))

    def parse_player_page(
        self,
        player_id: Union[int, str],
        slug: str,
        page: str,
        source_url: Optional[str] = None,
    ) -> Dict[str, pd.DataFrame]:
        lines = self.normalize_lines(page)
        if "Just a moment" in "\n".join(lines[:30]):
            raise PuckPediaBlocked("Cannot parse Cloudflare challenge page as PuckPedia player data", status_code=403)

        source_url = source_url or self.player_url(slug)
        scraped_at = datetime.utcnow().isoformat()
        external_ids = pd.DataFrame([{
            "playerId": int(player_id),
            "source": "puckpedia",
            "source_slug": slug,
            "source_url": source_url,
            "matched_by": "slug",
            "confidence": 1.0,
            "last_verified_at": scraped_at,
        }])

        signing_indexes = [idx for idx, line in enumerate(lines) if line == "Signing Details"]
        contracts = []
        season_rows = []
        window_counts: Dict[tuple, int] = {}

        for contract_index, start_idx in enumerate(signing_indexes):
            end_idx = signing_indexes[contract_index + 1] if contract_index + 1 < len(signing_indexes) else len(lines)
            block = lines[start_idx:end_idx]

            raw_start_season = None
            raw_end_season = None
            start_season = None
            end_season = None
            for offset, line in enumerate(block):
                if re.fullmatch(r"\d{4}-\d{2}", line):
                    raw_start_season = line
                    start_season = self.season_id(line)
                    if offset + 2 < len(block) and block[offset + 1].lower() == "to":
                        raw_end_season = block[offset + 2]
                        end_season = self.season_id(raw_end_season)
                    else:
                        # One-year deals show a single season with no "to <end>".
                        raw_end_season = raw_start_season
                        end_season = start_season
                    break

            window = (start_season, end_season)
            ordinal = window_counts.get(window, 0)
            window_counts[window] = ordinal + 1
            contract_id = self.contract_id(player_id, start_season, end_season, ordinal)
            signing = self.status_block(lines, "Signing", start_idx, end_idx)
            expiry = self.status_block(lines, "Expiry", start_idx, end_idx)
            contracts.append({
                "contract_id": contract_id,
                "playerId": int(player_id),
                "source": "puckpedia",
                "start_season": start_season,
                "end_season": end_season,
                "signing_date": self.value_after_label(lines, "Signed", start_idx, end_idx),
                "signing_team": None,
                "contract_type": self.value_after_label(lines, "Contract Level", start_idx, end_idx),
                "term_years": self.int_after_label(lines, "Term", start_idx, end_idx),
                "total_value": self.money_after_label(lines, "Total Value", start_idx, end_idx),
                "cap_hit": self.money_after_label(lines, "Cap Hit", start_idx, end_idx),
                "aav": self.money_after_label(lines, "AAV", start_idx, end_idx),
                "signing_status": signing["status"],
                "expiry_status": expiry["status"],
                "expiry_year": expiry["year"],
                "expiry_age": expiry["age"],
                "signing_age": signing["age"],
                "signing_gm": self.value_after_label(lines, "Signing GM", start_idx, end_idx),
                "signing_agent": self.value_after_label(lines, "Signing Agent", start_idx, end_idx),
                "qualifying_offer": self.money_after_label(lines, "Qualifying Offer", start_idx, end_idx),
                "arbitration_eligible": self.bool_in_block(lines, "Arbitration Eligible", start_idx, end_idx),
                "notes": self.value_after_label(lines, "Notes", start_idx, end_idx),
                "source_url": source_url,
                "scraped_at": scraped_at,
            })

            seasons = self.contract_seasons(lines, start_idx, end_idx)
            cap_hits = self.season_money_values(lines, "Cap Hit", seasons, start_idx, end_idx)
            aavs = self.season_money_values(lines, "AAV", seasons, start_idx, end_idx)
            base_salaries = self.season_money_values(lines, "Base Salary", seasons, start_idx, end_idx)
            performance_bonuses = self.season_money_values(lines, "Perf. Bonus", seasons, start_idx, end_idx)
            signing_bonuses = self.season_money_values(lines, "Signing Bonus", seasons, start_idx, end_idx)
            total_salaries = self.season_money_values(lines, "Total Salary", seasons, start_idx, end_idx)
            minors_salaries = self.season_money_values(lines, "Minors Salary", seasons, start_idx, end_idx)
            clauses = self.season_text_values(lines, "Clauses", seasons, start_idx, end_idx)
            ufa_years = self.season_text_values(lines, "UFA Year", seasons, start_idx, end_idx)
            slide_years = self.season_text_values(lines, "Slide Year", seasons, start_idx, end_idx)

            for idx, season in enumerate(seasons):
                season_rows.append({
                    "contract_id": contract_id,
                    "playerId": int(player_id),
                    "season": season,
                    "team_id": None,
                    "cap_hit": cap_hits[idx],
                    "aav": aavs[idx],
                    "base_salary": base_salaries[idx],
                    "performance_bonus": performance_bonuses[idx],
                    "signing_bonus": signing_bonuses[idx],
                    "total_salary": total_salaries[idx],
                    "minors_salary": minors_salaries[idx],
                    "clause": clauses[idx],
                    "is_slide_year": bool(slide_years[idx]),
                    "is_ufa_year": bool(ufa_years[idx]),
                    "buyout_url": None,
                    "scraped_at": scraped_at,
                })

        return {
            "external_ids": external_ids,
            "contracts": pd.DataFrame(contracts),
            "contract_seasons": pd.DataFrame(season_rows),
        }

    def has_contract_data(self, data: Dict[str, pd.DataFrame]) -> bool:
        return not data["contracts"].empty or not data["contract_seasons"].empty

    def scrape_player(self, player_id: Union[int, str], slug: str, page: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        source_url = self.player_url(slug)
        page = page if page is not None else self.fetch_player_page(slug)
        return self.parse_player_page(player_id=player_id, slug=slug, page=page, source_url=source_url)

    def scrape_player_from_file(self, player_id: Union[int, str], slug: str, path: str) -> Dict[str, pd.DataFrame]:
        page = self.read_player_page_file(path)
        return self.parse_player_page(
            player_id=player_id,
            slug=slug,
            page=page,
            source_url=self.player_url(slug),
        )

    def scrape_players(
        self,
        players: List[Dict[str, Union[int, str]]],
        engine=None,
        schema: str = "staging1",
        delay: float = 1.0,
        max_workers: int = 1,
        progress_callback: Optional[Callable[[int], None]] = None,
        log_per_player: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        all_external_ids = []
        all_contracts = []
        all_contract_seasons = []
        failures = []

        if max_workers and max_workers > 1:
            data = self.scrape_players_concurrent(
                players,
                delay=delay,
                max_workers=max_workers,
                progress_callback=progress_callback,
                log_per_player=log_per_player,
            )
            if engine is not None:
                with engine.begin() as conn:
                    if not data["external_ids"].empty:
                        data["external_ids"].to_sql("player_external_ids", conn, if_exists="replace", index=False, schema=schema)
                    if not data["contracts"].empty:
                        data["contracts"].to_sql("player_contracts", conn, if_exists="replace", index=False, schema=schema)
                    if not data["contract_seasons"].empty:
                        data["contract_seasons"].to_sql("player_contract_seasons", conn, if_exists="replace", index=False, schema=schema)
            return data

        for player in players:
            player_id = player.get("playerId")
            slug = player.get("slug")
            if not player_id or not slug:
                self.logger.warning(f"Skipping PuckPedia player without playerId/slug: {player}")
                continue

            try:
                html_path = player.get("html_path")
                if html_path:
                    data = self.scrape_player_from_file(player_id=player_id, slug=slug, path=html_path)
                else:
                    data = self.scrape_player(player_id=player_id, slug=slug)
                if not data["external_ids"].empty:
                    all_external_ids.append(data["external_ids"])
                if not data["contracts"].empty:
                    all_contracts.append(data["contracts"])
                if not data["contract_seasons"].empty:
                    all_contract_seasons.append(data["contract_seasons"])
                if log_per_player:
                    self.logger.info(f"Scraped PuckPedia contracts for {player_id} ({slug})")
            except Exception as exc:
                self.log_scrape_failure(player_id, slug, exc)
                failures.append(self.failure_record(player_id, slug, exc))
            finally:
                if progress_callback:
                    progress_callback(1)

            if delay:
                sleep(delay)

        data = {
            "external_ids": self.concat_frames(all_external_ids),
            "contracts": self.concat_frames(all_contracts),
            "contract_seasons": self.concat_frames(all_contract_seasons),
            "failures": pd.DataFrame(failures),
        }

        if engine is not None:
            with engine.begin() as conn:
                if not data["external_ids"].empty:
                    data["external_ids"].to_sql("player_external_ids", conn, if_exists="replace", index=False, schema=schema)
                if not data["contracts"].empty:
                    data["contracts"].to_sql("player_contracts", conn, if_exists="replace", index=False, schema=schema)
                if not data["contract_seasons"].empty:
                    data["contract_seasons"].to_sql("player_contract_seasons", conn, if_exists="replace", index=False, schema=schema)

        return data

    def scrape_player_input(self, player: Dict[str, Union[int, str]]) -> Dict[str, pd.DataFrame]:
        player_id = player.get("playerId")
        slug = player.get("slug")
        if not player_id or not slug:
            raise ValueError(f"Player input requires playerId and slug: {player}")

        html_path = player.get("html_path")
        if html_path:
            return self.scrape_player_from_file(player_id=player_id, slug=slug, path=html_path)

        slug_candidates = player.get("slug_candidates") or [slug]
        last_error = None
        for candidate_slug in slug_candidates:
            try:
                data = self.scrape_player(player_id=player_id, slug=candidate_slug)
                if self.has_contract_data(data):
                    return data
                last_error = RuntimeError(f"No contract data found for slug {candidate_slug}")
            except Exception as exc:
                last_error = exc

        raise last_error or RuntimeError(f"No usable PuckPedia slug found for {player_id} ({slug})")

    def scrape_players_concurrent(
        self,
        players: List[Dict[str, Union[int, str]]],
        delay: float = 0.25,
        max_workers: int = 5,
        progress_callback: Optional[Callable[[int], None]] = None,
        log_per_player: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        all_external_ids = []
        all_contracts = []
        all_contract_seasons = []
        failures = []

        def scrape_one(index: int, player: Dict[str, Union[int, str]]) -> Optional[Dict[str, Any]]:
            player_id = player.get("playerId")
            slug = player.get("slug")
            if not player_id or not slug:
                self.logger.warning(f"Skipping PuckPedia player without playerId/slug: {player}")
                return None

            if delay:
                sleep((index % max_workers) * delay)

            try:
                data = self.scrape_player_input(player)
                if log_per_player:
                    self.logger.info(f"Scraped PuckPedia contracts for {player_id} ({slug})")
                return {"data": data}
            except Exception as exc:
                self.log_scrape_failure(player_id, slug, exc)
                return {
                    "failure": self.failure_record(player_id, slug, exc)
                }

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(scrape_one, index, player)
                for index, player in enumerate(players)
            ]

            for future in as_completed(futures):
                result = future.result()
                if not result:
                    if progress_callback:
                        progress_callback(1)
                    continue
                failure = result.get("failure")
                if failure:
                    failures.append(failure)
                    if progress_callback:
                        progress_callback(1)
                    continue
                data = result["data"]
                if not data["external_ids"].empty:
                    all_external_ids.append(data["external_ids"])
                if not data["contracts"].empty:
                    all_contracts.append(data["contracts"])
                if not data["contract_seasons"].empty:
                    all_contract_seasons.append(data["contract_seasons"])
                if progress_callback:
                    progress_callback(1)

        return {
            "external_ids": self.concat_frames(all_external_ids),
            "contracts": self.concat_frames(all_contracts),
            "contract_seasons": self.concat_frames(all_contract_seasons),
            "failures": pd.DataFrame(failures),
        }

    async def scrape_players_async(
        self,
        players: List[Dict[str, Union[int, str]]],
        delay: float = 0.25,
        max_concurrency: int = 5,
        progress_callback: Optional[Callable[[int], None]] = None,
        log_per_player: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        semaphore = asyncio.Semaphore(max_concurrency)

        async def scrape_one(index: int, player: Dict[str, Union[int, str]]) -> Optional[Dict[str, Any]]:
            player_id = player.get("playerId")
            slug = player.get("slug")
            if not player_id or not slug:
                self.logger.warning(f"Skipping PuckPedia player without playerId/slug: {player}")
                return None

            async with semaphore:
                if delay:
                    await asyncio.sleep((index % max_concurrency) * delay)
                try:
                    data = await asyncio.to_thread(self.scrape_player_input, player)
                    if log_per_player:
                        self.logger.info(f"Scraped PuckPedia contracts for {player_id} ({slug})")
                    return {"data": data}
                except Exception as exc:
                    self.log_scrape_failure(player_id, slug, exc)
                    return {
                        "failure": self.failure_record(player_id, slug, exc)
                    }

        results = await asyncio.gather(
            *(scrape_one(index, player) for index, player in enumerate(players))
        )

        external_ids = []
        contracts = []
        contract_seasons = []
        failures = []

        for result in results:
            if not result:
                if progress_callback:
                    progress_callback(1)
                continue
            failure = result.get("failure")
            if failure:
                failures.append(failure)
                if progress_callback:
                    progress_callback(1)
                continue
            data = result["data"]
            if not data["external_ids"].empty:
                external_ids.append(data["external_ids"])
            if not data["contracts"].empty:
                contracts.append(data["contracts"])
            if not data["contract_seasons"].empty:
                contract_seasons.append(data["contract_seasons"])
            if progress_callback:
                progress_callback(1)

        return {
            "external_ids": self.concat_frames(external_ids),
            "contracts": self.concat_frames(contracts),
            "contract_seasons": self.concat_frames(contract_seasons),
            "failures": pd.DataFrame(failures),
        }
