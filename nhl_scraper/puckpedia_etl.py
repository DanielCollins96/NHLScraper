"""
Resumable, season-aware PuckPedia contract ETL.

Every player we look at gets a row in newapi.player_contract_scrape_status recording
what happened (ok / incomplete / no_contracts / not_found / identity_mismatch / failed /
blocked), when, for which season, and whether the contract data looked complete.

Each batch is written straight to newapi (contracts, seasons, external ids, status) in
one transaction, so a run that is killed keeps every finished batch. The next run asks
the status table who is still due and carries on from there instead of starting over.

Who is due (lower priority number goes first):
  0  never looked at (new players)
  1  not yet checked for the target season (once-per-season sweep)
  2  failed / blocked, after an exponential backoff
  3  contract expires within the target season, or data incomplete: every `pending_days`
  4  not_found / identity_mismatch / gave up after max failures: every `not_found_days`
  5  everyone else: every `stale_days`

Schema lives in nhl-skaters-goalies-table-insert/player_contracts.sql.

CLI:
  python -m nhl_scraper.puckpedia_etl --dry-run
  python -m nhl_scraper.puckpedia_etl --max-minutes 45
"""

import argparse
import asyncio
import json
import logging
import math
import os
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from sqlalchemy import bindparam, create_engine, text

from .puckpedia_scraper import PuckPediaBlocked, PuckPediaNotFound, PuckPediaScraper

SOURCE = "puckpedia"

# Outcomes that mean we read a real page for the right player.
SUCCESS_STATUSES = {"ok", "incomplete", "no_contracts"}

CONTRACT_COLUMNS = [
    "contract_id", "playerId", "source", "start_season", "end_season", "signing_date",
    "signing_team", "contract_type", "term_years", "total_value", "cap_hit", "aav",
    "signing_status", "expiry_status", "expiry_year", "expiry_age", "signing_age",
    "signing_gm", "signing_agent", "qualifying_offer", "arbitration_eligible", "notes",
    "source_url", "scraped_at",
]
SEASON_COLUMNS = [
    "contract_id", "playerId", "season", "team_id", "cap_hit", "aav", "base_salary",
    "performance_bonus", "signing_bonus", "total_salary", "minors_salary", "clause",
    "is_slide_year", "is_ufa_year", "buyout_url", "scraped_at",
]
INT_COLUMNS = {
    "playerId", "term_years", "total_value", "cap_hit", "aav", "expiry_year", "expiry_age",
    "signing_age", "qualifying_offer", "team_id", "base_salary", "performance_bonus",
    "signing_bonus", "total_salary", "minors_salary",
}


def current_nhl_season(today: Optional[date] = None) -> str:
    """Contract years roll over on July 1, matching readmodel.player_current_contract."""
    today = today or date.today()
    start = today.year if today.month >= 7 else today.year - 1
    return f"{start}{start + 1}"


def shift_season(season: str, years: int) -> str:
    start = int(str(season)[:4]) + years
    return f"{start}{start + 1}"


def season_range(start_season: str, end_season: str) -> List[str]:
    start, end = int(start_season[:4]), int(end_season[:4])
    if end < start or end - start > 15:
        return []
    return [f"{year}{year + 1}" for year in range(start, end + 1)]


def clean_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if value is pd.NaT or (not isinstance(value, (list, dict, str)) and pd.isna(value)):
        return None
    if hasattr(value, "item"):  # numpy scalar
        value = value.item()
    return value


def parse_signing_date(value: Any) -> Optional[date]:
    value = clean_value(value)
    if not value:
        return None
    if isinstance(value, date):
        return value
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(str(value).strip(), fmt).date()
        except ValueError:
            continue
    return None


def to_json(rows: List[Dict[str, Any]]) -> str:
    """Rows as a JSON array for jsonb_populate_recordset / jsonb_to_recordset (dates as ISO text)."""
    clean = [{key: clean_value(value) for key, value in row.items()} for row in rows]
    return json.dumps(clean, default=str, allow_nan=False)


def records(frame: Optional[pd.DataFrame], columns: List[str]) -> List[Dict[str, Any]]:
    if frame is None or frame.empty:
        return []
    rows = []
    for raw in frame.reindex(columns=columns).to_dict(orient="records"):
        row = {column: clean_value(raw.get(column)) for column in columns}
        for column in INT_COLUMNS & row.keys():
            if row[column] is not None:
                row[column] = int(row[column])
        rows.append(row)
    return rows


def assess_completeness(contracts: List[Dict[str, Any]], seasons: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
    """
    "Full data" means every contract has its headline numbers and a season row with a
    cap hit for every season in its window. Returns (is_complete, issues).
    """
    issues: List[str] = []
    if not contracts:
        return False, ["no contracts"]

    seasons_by_contract: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in seasons:
        seasons_by_contract.setdefault(row["contract_id"], {})[row["season"]] = row

    for contract in contracts:
        label = f"{contract.get('start_season') or '?'}-{contract.get('end_season') or '?'}"
        missing = [
            name for name in ("start_season", "end_season", "cap_hit", "term_years", "total_value")
            if contract.get(name) is None
        ]
        if missing:
            issues.append(f"{label}: missing {', '.join(missing)}")
        if not contract.get("start_season") or not contract.get("end_season"):
            continue

        expected = season_range(contract["start_season"], contract["end_season"])
        found = seasons_by_contract.get(contract["contract_id"], {})
        missing_seasons = [season for season in expected if season not in found]
        if missing_seasons:
            issues.append(f"{label}: no season rows for {', '.join(missing_seasons)}")
        no_cap = [season for season in expected if season in found and found[season].get("cap_hit") is None]
        if no_cap:
            issues.append(f"{label}: no cap hit for {', '.join(no_cap)}")

    return not issues, issues


@dataclass
class ScrapeOutcome:
    player_id: int
    status: str
    slug: Optional[str] = None
    source_url: Optional[str] = None
    status_code: Optional[int] = None
    error: Optional[str] = None
    identity: Dict[str, Any] = field(default_factory=dict)
    identity_check: Optional[str] = None
    contracts: List[Dict[str, Any]] = field(default_factory=list)
    seasons: List[Dict[str, Any]] = field(default_factory=list)
    is_complete: Optional[bool] = None
    issues: List[str] = field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        return self.status in SUCCESS_STATUSES

    @property
    def latest_end_season(self) -> Optional[str]:
        ends = [c["end_season"] for c in self.contracts if c.get("end_season")]
        return max(ends) if ends else None


class RunAlreadyActive(RuntimeError):
    pass


class PuckPediaContractsETL:
    def __init__(
        self,
        engine,
        scraper: Optional[PuckPediaScraper] = None,
        schema: str = "newapi",
    ):
        self.engine = engine
        self.scraper = scraper or PuckPediaScraper(min_request_delay=0.15, max_retries=3, backoff_factor=1.5)
        self.schema = schema
        self._directory: Optional[List[str]] = None
        self.logger = logging.getLogger(__name__)

    # ------------------------------------------------------------------ slugs

    @staticmethod
    def slugify_player_name(name: str) -> str:
        ascii_name = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii")
        ascii_name = re.sub(r"['.]", "", ascii_name.lower())
        return re.sub(r"[^a-z0-9]+", "-", ascii_name).strip("-")

    # ------------------------------------------------------------- selection

    def check_schema(self) -> None:
        required = {
            "player_contract_etl_runs": None,
            "player_contract_scrape_status": "checked_for_season",
            "player_contracts": None,
            "player_contract_seasons": None,
            "player_external_ids": None,
        }
        with self.engine.connect() as conn:
            for table, column in required.items():
                sql = (
                    "SELECT 1 FROM information_schema.columns WHERE table_schema = :schema "
                    "AND table_name = :table" + (" AND column_name = :column" if column else "") + " LIMIT 1"
                )
                params = {"schema": self.schema, "table": table}
                if column:
                    params["column"] = column
                if conn.execute(text(sql), params).scalar() is None:
                    raise RuntimeError(
                        f"{self.schema}.{table} is missing or out of date. Apply "
                        "nhl-skaters-goalies-table-insert/player_contracts.sql first."
                    )

    def _due_sql(self, select_sql: str, order_limit_sql: str = "") -> str:
        s = self.schema
        return f"""
            WITH latest_players AS (
              SELECT DISTINCT ON (p."playerId")
                p."playerId",
                TRIM(CONCAT(p."firstName", ' ', p."lastName")) AS player_name,
                p."firstName" AS first_name,
                p."lastName" AS last_name,
                p."birthDate" AS birth_date,
                p."isActive" AS is_active,
                p."currentTeamAbbrev" AS team
              FROM {s}.players p
              WHERE p."playerId" IS NOT NULL
              ORDER BY p."playerId", p.occurrence_number DESC
            ),
            recent_seasons AS (
              SELECT "playerId", MAX(season) AS last_season
              FROM (
                SELECT "playerId", season::BIGINT AS season FROM {s}.season_skater WHERE is_active = TRUE
                UNION ALL
                SELECT "playerId", season::BIGINT AS season FROM {s}.season_goalie WHERE is_active = TRUE
              ) rows
              GROUP BY "playerId"
            ),
            contract_coverage AS (
              SELECT "playerId", MAX(end_season) AS latest_end_season
              FROM {s}.player_contracts
              WHERE source = '{SOURCE}'
              GROUP BY "playerId"
            ),
            candidates AS (
              SELECT
                lp."playerId",
                lp.player_name,
                lp.first_name,
                lp.last_name,
                lp.birth_date,
                lp.team,
                rs.last_season,
                ext.source_slug AS known_slug,
                st.status,
                st.last_attempted_at,
                CASE
                  WHEN st."playerId" IS NULL THEN 0
                  WHEN :force THEN 5
                  WHEN st.status IN ('failed', 'blocked')
                       AND COALESCE(st.consecutive_failures, 0) < :max_failures THEN
                    CASE WHEN st.last_attempted_at < now() - LEAST(
                           :retry_hours * power(2, LEAST(GREATEST(COALESCE(st.consecutive_failures, 0), 1) - 1, 10))
                             * interval '1 hour',
                           interval '7 days')
                         THEN 2 END
                  WHEN st.status IN ('not_found', 'identity_mismatch', 'failed', 'blocked') THEN
                    CASE WHEN st.last_attempted_at < now() - :not_found_days * interval '1 day'
                           OR (:retry_not_found AND st.status IN ('not_found', 'identity_mismatch')
                               AND st.last_attempted_at < CAST(:retry_before AS TIMESTAMPTZ))
                         THEN 4 END
                  WHEN st.checked_for_season IS DISTINCT FROM :target_season THEN 1
                  WHEN st.status <> 'ok'
                       OR st.is_complete IS NOT TRUE
                       OR COALESCE(st.latest_end_season, cc.latest_end_season, '') <= :target_season THEN
                    CASE WHEN COALESCE(st.last_success_at, st.last_attempted_at) < now() - :pending_days * interval '1 day'
                         THEN 3 END
                  WHEN COALESCE(st.last_success_at, st.last_attempted_at) < now() - :stale_days * interval '1 day' THEN 5
                END AS priority
              FROM latest_players lp
              LEFT JOIN recent_seasons rs ON rs."playerId" = lp."playerId"
              LEFT JOIN contract_coverage cc ON cc."playerId" = lp."playerId"
              LEFT JOIN {s}.player_external_ids ext
                ON ext."playerId" = lp."playerId" AND ext.source = '{SOURCE}'
              LEFT JOIN {s}.player_contract_scrape_status st
                ON st."playerId" = lp."playerId" AND st.source = '{SOURCE}'
              WHERE lp.player_name <> ''
                AND (
                  :all_players
                  OR CAST(:player_ids AS BIGINT[]) IS NOT NULL
                  OR lp.is_active IS TRUE
                  OR rs.last_season >= :min_recent_season
                  OR cc.latest_end_season >= :target_season
                )
                AND (CAST(:player_ids AS BIGINT[]) IS NULL OR lp."playerId" = ANY(CAST(:player_ids AS BIGINT[])))
            )
            {select_sql}
            FROM candidates
            WHERE priority IS NOT NULL
            {order_limit_sql}
        """

    def _due_params(self, options: Dict[str, Any]) -> Dict[str, Any]:
        target = options["target_season"]
        return {
            "target_season": target,
            "min_recent_season": int(shift_season(target, -options["recent_seasons"])),
            "force": options["force"],
            "all_players": options["all_players"],
            "max_failures": options["max_failures"],
            "retry_hours": options["retry_hours"],
            "pending_days": options["pending_days"],
            "not_found_days": options["not_found_days"],
            "stale_days": options["stale_days"],
            "player_ids": options["player_ids"] or None,
            "retry_not_found": options.get("retry_not_found", False),
            "retry_before": options.get("retry_before"),
        }

    def select_due_players(self, options: Dict[str, Any], limit: Optional[int] = None) -> pd.DataFrame:
        sql = self._due_sql(
            "SELECT *",
            """
            ORDER BY priority, last_season DESC NULLS LAST, last_attempted_at ASC NULLS FIRST, "playerId"
            """ + ("LIMIT :limit" if limit else ""),
        )
        params = self._due_params(options)
        if limit:
            params["limit"] = limit
        return pd.read_sql(text(sql), self.engine, params=params)

    def count_due(self, options: Dict[str, Any]) -> Dict[int, int]:
        sql = self._due_sql("SELECT priority, COUNT(*) AS players", "GROUP BY priority ORDER BY priority")
        with self.engine.connect() as conn:
            rows = conn.execute(text(sql), self._due_params(options)).all()
        return {int(row.priority): int(row.players) for row in rows}

    # --------------------------------------------------------------- scraping

    def slug_candidates(self, player: Dict[str, Any], max_slug_suffix: int) -> Tuple[List[str], List[str]]:
        """
        (primary slugs to try in order, fallbacks tried only after a 404 or mismatch).

        Fallbacks are "<slug>-2".. for namesakes plus any slugs the team-page directory
        matched on last name; they are only accepted with a positive birthdate match.
        """
        derived = self.slugify_player_name(clean_value(player.get("player_name")) or "")
        primary = []
        for slug in (clean_value(player.get("known_slug")), derived):  # pandas gives NaN, which is truthy
            if slug and slug not in primary:
                primary.append(slug)
        fallbacks = list(player.get("directory_slugs") or [])
        fallbacks += [f"{derived}-{n}" for n in range(2, max_slug_suffix + 1)] if derived else []
        unique = []
        for slug in fallbacks:
            if slug not in primary and slug not in unique:
                unique.append(slug)
        return primary, unique

    @staticmethod
    def name_keys(name: Any) -> set:
        """Compact ascii forms of a name: "Stützle" -> {"stutzle", "stuetzle"}, "Eriksson Ek" -> {"erikssonek"}."""
        name = str(clean_value(name) or "")
        german = name.translate(str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue"}))
        keys = set()
        for variant in (name, german):
            key = re.sub(r"[^a-z0-9]", "", PuckPediaContractsETL.slugify_player_name(variant))
            if key:
                keys.add(key)
        return keys

    def directory_matches(self, player: Dict[str, Any], directory: List[str], limit: int = 4) -> List[str]:
        """Directory slugs whose name part ends with the player's last name; same first initial first."""
        last_keys = self.name_keys(player.get("last_name"))
        if not last_keys:
            return []
        first_keys = self.name_keys(player.get("first_name"))
        initials = {key[0] for key in first_keys}
        matches = []
        for slug in directory:
            compact = re.sub(r"-\d+$", "", slug).replace("-", "")
            if any(compact.endswith(key) and len(compact) > len(key) for key in last_keys):
                matches.append(slug)
        matches.sort(key=lambda slug: (
            not any(slug.replace("-", "").startswith(key) for key in first_keys),
            slug[0] not in initials,
            slug,
        ))
        return matches[:limit]

    def identity_check(self, player: Dict[str, Any], identity: Dict[str, Any]) -> Optional[str]:
        """
        "match", "fuzzy" (same name and birth year+month, or day/month swapped: a typo on one
        side), "mismatch", or None when either birthdate is unknown.
        """
        expected = str(clean_value(player.get("birth_date")) or "")[:10]
        found = str(identity.get("birth_date") or "")[:10]
        if len(expected) < 10 or len(found) < 10:
            return None
        if expected == found:
            return "match"
        same_name = bool(self.name_keys(player.get("player_name")) & self.name_keys(identity.get("name")))
        ey, em, ed = expected.split("-")
        fy, fm, fd = found.split("-")
        if same_name and ey == fy and (em == fm or (em, ed) == (fd, fm)):
            return "fuzzy"
        return "mismatch"

    def scrape_one(self, player: Dict[str, Any], max_slug_suffix: int = 4) -> ScrapeOutcome:
        player_id = int(player["playerId"])
        primary, fallbacks = self.slug_candidates(player, max_slug_suffix)
        if not primary:
            return ScrapeOutcome(player_id, "failed", error="player has no usable name for a slug")

        mismatch: Optional[ScrapeOutcome] = None
        not_found: Optional[ScrapeOutcome] = None
        queue = list(primary)
        tried = set()

        while queue:
            slug = queue.pop(0)
            tried.add(slug)
            url = self.scraper.player_url(slug)
            try:
                page = self.scraper.fetch_player_page(slug)
            except PuckPediaNotFound as exc:
                not_found = not_found or ScrapeOutcome(player_id, "not_found", slug, url, 404, str(exc))
                queue.extend(s for s in fallbacks if s not in tried and s not in queue)
                continue
            except PuckPediaBlocked as exc:
                return ScrapeOutcome(player_id, "blocked", slug, url, exc.status_code, str(exc))
            except Exception as exc:  # network, 5xx after retries, etc.
                response = getattr(exc, "response", None)
                return ScrapeOutcome(player_id, "failed", slug, url, getattr(response, "status_code", None), str(exc)[:500])

            identity = self.scraper.parse_identity(page)
            check = self.identity_check(player, identity)
            needs_proof = slug not in primary
            if check == "mismatch" or (needs_proof and check not in ("match", "fuzzy")):
                if needs_proof:
                    # A fallback that is someone else: the player is still not found.
                    queue.extend(s for s in fallbacks if s not in tried and s not in queue)
                    continue
                mismatch = mismatch or ScrapeOutcome(
                    player_id, "identity_mismatch", slug, url, 200,
                    f"page birthDate {identity.get('birth_date')} != {str(player.get('birth_date'))[:10]}",
                    identity=identity, identity_check=check or "unverified",
                )
                queue.extend(s for s in fallbacks if s not in tried and s not in queue)
                continue

            try:
                data = self.scraper.parse_player_page(player_id, slug, page, source_url=url)
            except PuckPediaBlocked as exc:
                return ScrapeOutcome(player_id, "blocked", slug, url, exc.status_code, str(exc))
            except Exception as exc:
                return ScrapeOutcome(player_id, "failed", slug, url, 200, f"parse error: {exc}"[:500],
                                     identity=identity)

            contracts = records(data.get("contracts"), CONTRACT_COLUMNS)
            for row in contracts:
                row["signing_date"] = parse_signing_date(row["signing_date"])
                row["source"] = SOURCE
            seasons = records(data.get("contract_seasons"), SEASON_COLUMNS)
            for row in seasons:
                row["is_slide_year"] = bool(row["is_slide_year"])
                row["is_ufa_year"] = bool(row["is_ufa_year"])

            is_complete, issues = assess_completeness(contracts, seasons)
            status = "no_contracts" if not contracts else ("ok" if is_complete else "incomplete")
            return ScrapeOutcome(
                player_id, status, slug, url, 200,
                identity=identity,
                identity_check=check or "unverified",
                contracts=contracts, seasons=seasons,
                is_complete=is_complete if contracts else None,
                issues=issues if contracts else [],
            )

        return mismatch or not_found or ScrapeOutcome(player_id, "failed", error="no slug candidates tried")

    def scrape_batch(self, players: List[Dict[str, Any]], max_workers: int, max_slug_suffix: int,
                     progress=None) -> List[ScrapeOutcome]:
        def work(player):
            try:
                return self.scrape_one(player, max_slug_suffix=max_slug_suffix)
            except Exception as exc:  # never let one player kill the batch
                self.logger.exception("Unexpected error scraping %s", player.get("playerId"))
                return ScrapeOutcome(int(player["playerId"]), "failed", error=f"unexpected: {exc}"[:500])
            finally:
                if progress is not None:
                    progress.update(1)

        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            return list(pool.map(work, players))

    # ------------------------------------------------------------- persisting

    def persist_batch(self, run_id: int, target_season: str, outcomes: List[ScrapeOutcome]) -> Dict[str, int]:
        """Write one batch atomically: contracts, seasons, external ids, status, run counters."""
        s = self.schema
        stats = {"contracts_upserted": 0, "contracts_deleted": 0, "seasons_upserted": 0, "seasons_deleted": 0}
        with_contracts = [o for o in outcomes if o.status in ("ok", "incomplete") and o.contracts]
        verified = [o for o in outcomes if o.succeeded and o.slug]

        with self.engine.begin() as conn:
            # One statement per table: rows go up as a single JSON parameter, so a batch costs
            # a handful of round trips instead of one per row (matters on a remote database).
            contract_rows = list({row["contract_id"]: row for o in with_contracts for row in o.contracts}.values())
            season_rows = list({
                (row["contract_id"], row["season"]): row for o in with_contracts for row in o.seasons
            }.values())

            if contract_rows:
                columns = ", ".join(f'"{c}"' for c in CONTRACT_COLUMNS)
                updates = ", ".join(f'"{c}" = EXCLUDED."{c}"' for c in CONTRACT_COLUMNS if c != "contract_id")
                conn.execute(text(f"""
                    INSERT INTO {s}.player_contracts ({columns}, updated_at)
                    SELECT {columns}, now()
                    FROM jsonb_populate_recordset(NULL::{s}.player_contracts, CAST(:rows AS JSONB))
                    ON CONFLICT (contract_id) DO UPDATE SET {updates}, updated_at = now()
                """), {"rows": to_json(contract_rows)})
                stats["contracts_upserted"] = len(contract_rows)

            if season_rows:
                columns = ", ".join(f'"{c}"' for c in SEASON_COLUMNS)
                updates = ", ".join(
                    f'"{c}" = EXCLUDED."{c}"' for c in SEASON_COLUMNS if c not in ("contract_id", "season")
                )
                conn.execute(text(f"""
                    INSERT INTO {s}.player_contract_seasons ({columns}, updated_at)
                    SELECT {columns}, now()
                    FROM jsonb_populate_recordset(NULL::{s}.player_contract_seasons, CAST(:rows AS JSONB))
                    ON CONFLICT (contract_id, season) DO UPDATE SET {updates}, updated_at = now()
                """), {"rows": to_json(season_rows)})
                stats["seasons_upserted"] = len(season_rows)

            if with_contracts:
                # The page is the source of truth for these players: drop contracts and season
                # rows it no longer lists (corrected windows, old ids). Players whose page
                # parsed to zero contracts are left alone in case the parse broke.
                player_ids = [o.player_id for o in with_contracts]
                contract_ids = [row["contract_id"] for row in contract_rows]
                season_keys = [f"{row['contract_id']}|{row['season']}" for row in season_rows]
                stats["contracts_deleted"] = conn.execute(text(f"""
                    DELETE FROM {s}.player_contracts
                    WHERE source = '{SOURCE}'
                      AND "playerId" = ANY(:player_ids)
                      AND NOT (contract_id = ANY(:contract_ids))
                """), {"player_ids": player_ids, "contract_ids": contract_ids}).rowcount
                stats["seasons_deleted"] = conn.execute(text(f"""
                    DELETE FROM {s}.player_contract_seasons
                    WHERE contract_id = ANY(:contract_ids)
                      AND NOT ((contract_id || '|' || season) = ANY(:season_keys))
                """), {"contract_ids": contract_ids, "season_keys": season_keys or [""]}).rowcount

            if verified:
                conn.execute(text(f"""
                    INSERT INTO {s}.player_external_ids (
                        "playerId", source, source_slug, source_url, matched_by, confidence,
                        last_verified_at, updated_at
                    )
                    SELECT r.player_id, '{SOURCE}', r.slug, r.url, r.matched_by, r.confidence, now(), now()
                    FROM jsonb_to_recordset(CAST(:rows AS JSONB)) AS r(
                        player_id BIGINT, slug TEXT, url TEXT, matched_by TEXT, confidence NUMERIC
                    )
                    ON CONFLICT ("playerId", source) DO UPDATE SET
                        source_slug = EXCLUDED.source_slug,
                        source_url = EXCLUDED.source_url,
                        matched_by = EXCLUDED.matched_by,
                        confidence = EXCLUDED.confidence,
                        last_verified_at = EXCLUDED.last_verified_at,
                        updated_at = now()
                """), {"rows": to_json([
                    {
                        "player_id": o.player_id,
                        "slug": o.slug,
                        "url": o.source_url,
                        "matched_by": {"match": "slug+birthdate", "fuzzy": "slug+name+birth month"}.get(
                            o.identity_check, "slug"),
                        "confidence": {"match": 1.0, "fuzzy": 0.9}.get(o.identity_check, 0.7),
                    }
                    for o in verified
                ])})

            conn.execute(text(f"""
                INSERT INTO {s}.player_contract_scrape_status AS st (
                    "playerId", source, source_slug, status, status_code, error,
                    last_attempted_at, attempts, consecutive_failures, last_success_at, last_run_id,
                    contracts_found, seasons_found, latest_end_season, checked_for_season,
                    is_complete, missing_fields, identity_check, source_birth_date, source_team,
                    source_ep_id, updated_at
                )
                SELECT
                    r.player_id, '{SOURCE}', r.slug, r.status, r.status_code, r.error,
                    now(), 1, CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END,
                    CASE WHEN r.succeeded THEN now() END, :run_id,
                    r.contracts_found, r.seasons_found, r.latest_end_season,
                    CASE WHEN r.succeeded THEN CAST(:target_season AS TEXT) END,
                    r.is_complete, r.missing_fields, r.identity_check,
                    r.source_birth_date, r.source_team, r.source_ep_id, now()
                FROM jsonb_to_recordset(CAST(:rows AS JSONB)) AS r(
                    player_id BIGINT, slug TEXT, status TEXT, status_code INTEGER, error TEXT,
                    succeeded BOOLEAN, contracts_found INTEGER, seasons_found INTEGER,
                    latest_end_season TEXT, is_complete BOOLEAN, missing_fields TEXT[],
                    identity_check TEXT, source_birth_date DATE, source_team TEXT, source_ep_id TEXT
                )
                ON CONFLICT ("playerId", source) DO UPDATE SET
                    source_slug = COALESCE(EXCLUDED.source_slug, st.source_slug),
                    status = EXCLUDED.status,
                    status_code = EXCLUDED.status_code,
                    error = EXCLUDED.error,
                    last_attempted_at = EXCLUDED.last_attempted_at,
                    attempts = COALESCE(st.attempts, 0) + 1,
                    consecutive_failures = CASE
                        WHEN EXCLUDED.status = 'failed' THEN COALESCE(st.consecutive_failures, 0) + 1
                        WHEN EXCLUDED.status = 'blocked' THEN COALESCE(st.consecutive_failures, 0)
                        ELSE 0 END,
                    last_success_at = COALESCE(EXCLUDED.last_success_at, st.last_success_at),
                    last_run_id = EXCLUDED.last_run_id,
                    contracts_found = CASE WHEN EXCLUDED.last_success_at IS NOT NULL
                        THEN EXCLUDED.contracts_found ELSE st.contracts_found END,
                    seasons_found = CASE WHEN EXCLUDED.last_success_at IS NOT NULL
                        THEN EXCLUDED.seasons_found ELSE st.seasons_found END,
                    latest_end_season = CASE WHEN EXCLUDED.last_success_at IS NOT NULL
                        THEN EXCLUDED.latest_end_season ELSE st.latest_end_season END,
                    checked_for_season = COALESCE(EXCLUDED.checked_for_season, st.checked_for_season),
                    is_complete = CASE WHEN EXCLUDED.last_success_at IS NOT NULL
                        THEN EXCLUDED.is_complete ELSE st.is_complete END,
                    missing_fields = CASE WHEN EXCLUDED.last_success_at IS NOT NULL
                        THEN EXCLUDED.missing_fields ELSE st.missing_fields END,
                    identity_check = COALESCE(EXCLUDED.identity_check, st.identity_check),
                    source_birth_date = COALESCE(EXCLUDED.source_birth_date, st.source_birth_date),
                    source_team = COALESCE(EXCLUDED.source_team, st.source_team),
                    source_ep_id = COALESCE(EXCLUDED.source_ep_id, st.source_ep_id),
                    updated_at = now()
            """), {"run_id": run_id, "target_season": target_season, "rows": to_json([
                {
                    "player_id": o.player_id,
                    "slug": o.slug,
                    "status": o.status,
                    "status_code": o.status_code,
                    "error": o.error,
                    "succeeded": o.succeeded,
                    "contracts_found": len(o.contracts) if o.succeeded else None,
                    "seasons_found": len(o.seasons) if o.succeeded else None,
                    "latest_end_season": o.latest_end_season,
                    "is_complete": o.is_complete,
                    "missing_fields": o.issues if o.succeeded else None,
                    "identity_check": o.identity_check,
                    "source_birth_date": o.identity.get("birth_date"),
                    "source_team": o.identity.get("team"),
                    "source_ep_id": o.identity.get("ep_id"),
                }
                for o in outcomes
            ])})

            counts: Dict[str, int] = {}
            for o in outcomes:
                counts[o.status] = counts.get(o.status, 0) + 1
            conn.execute(text(f"""
                UPDATE {s}.player_contract_etl_runs SET
                    heartbeat_at = now(),
                    players_attempted = players_attempted + :attempted,
                    players_ok = players_ok + :ok,
                    players_failed = players_failed + :failed,
                    status_counts = (
                        SELECT COALESCE(jsonb_object_agg(key, total), '{{}}'::jsonb)
                        FROM (
                            SELECT key, SUM(value::INT) AS total
                            FROM (
                                SELECT * FROM jsonb_each_text(COALESCE(status_counts, '{{}}'::jsonb))
                                UNION ALL
                                SELECT * FROM jsonb_each_text(CAST(:counts AS JSONB))
                            ) merged
                            GROUP BY key
                        ) totals
                    ),
                    contracts_upserted = contracts_upserted + :contracts_upserted,
                    contracts_deleted = contracts_deleted + :contracts_deleted,
                    seasons_upserted = seasons_upserted + :seasons_upserted
                WHERE run_id = :run_id
            """), {
                "run_id": run_id,
                "attempted": len(outcomes),
                "ok": sum(1 for o in outcomes if o.succeeded),
                "failed": sum(1 for o in outcomes if o.status in ("failed", "blocked")),
                "counts": json.dumps(counts),
                **stats,
            })

        return stats

    # ------------------------------------------------------------- run state

    def start_run(self, options: Dict[str, Any], stale_after_minutes: int, take_over: bool) -> int:
        s = self.schema
        with self.engine.begin() as conn:
            # A run whose process died never reaches finish_run; expire it by heartbeat.
            conn.execute(text(f"""
                UPDATE {s}.player_contract_etl_runs
                SET status = 'aborted', finished_at = now(),
                    error = COALESCE(error, 'heartbeat expired; process presumably killed')
                WHERE status = 'running'
                  AND (:take_over OR COALESCE(heartbeat_at, started_at) < now() - :stale * interval '1 minute')
            """), {"stale": stale_after_minutes, "take_over": take_over})

            run_id = conn.execute(text(f"""
                INSERT INTO {s}.player_contract_etl_runs (source, target_season, status, heartbeat_at, options)
                SELECT '{SOURCE}', :target_season, 'running', now(), CAST(:options AS JSONB)
                WHERE NOT EXISTS (
                    SELECT 1 FROM {s}.player_contract_etl_runs
                    WHERE status = 'running' AND source = '{SOURCE}'
                )
                RETURNING run_id
            """), {
                "target_season": options["target_season"],
                "options": json.dumps(options, default=str),
            }).scalar()

            if run_id is None:
                active = conn.execute(text(f"""
                    SELECT run_id, started_at, heartbeat_at FROM {s}.player_contract_etl_runs
                    WHERE status = 'running' AND source = '{SOURCE}' ORDER BY run_id DESC LIMIT 1
                """)).first()
                raise RunAlreadyActive(
                    f"Contract run {active.run_id} is still running (started {active.started_at}, "
                    f"heartbeat {active.heartbeat_at}). Wait for it, or pass take_over=True / --take-over."
                )
            return int(run_id)

    def finish_run(self, run_id: int, status: str, planned: int, remaining: Dict[int, int],
                   error: Optional[str] = None) -> None:
        with self.engine.begin() as conn:
            conn.execute(text(f"""
                UPDATE {self.schema}.player_contract_etl_runs SET
                    status = :status, finished_at = now(), heartbeat_at = now(),
                    players_planned = :planned, players_remaining = :remaining,
                    error = :error
                WHERE run_id = :run_id
            """), {
                "run_id": run_id,
                "status": status,
                "planned": planned,
                "remaining": sum(remaining.values()) if remaining is not None else None,
                "error": error,
            })

    # -------------------------------------------------------------------- run

    def run(
        self,
        target_season: Optional[str] = None,
        limit: Optional[int] = None,
        batch_size: int = 25,
        max_workers: int = 5,
        max_minutes: Optional[float] = None,
        max_consecutive_blocked: int = 10,
        max_slug_suffix: int = 4,
        recent_seasons: int = 2,
        all_players: bool = False,
        player_ids: Optional[List[int]] = None,
        force: bool = False,
        retry_not_found: bool = False,
        use_directory: bool = True,
        pending_days: int = 7,
        stale_days: int = 60,
        not_found_days: int = 30,
        retry_hours: float = 6,
        max_failures: int = 5,
        stale_run_minutes: int = 30,
        take_over: bool = False,
        dry_run: bool = False,
        show_progress: bool = True,
        merge_to_target: Any = None,  # accepted for old notebook calls; writes are always per batch now
        **legacy_kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Scrape whoever is due, writing each batch as it finishes.

        Re-running after a crash, Ctrl-C, Cloudflare block or time budget picks up the
        players still due. Returns {"run_id", "status", "summary", "outcomes", "remaining"}.
        """
        if legacy_kwargs:
            self.logger.info("Ignoring old run() options no longer used: %s", sorted(legacy_kwargs))

        options = {
            "target_season": target_season or current_nhl_season(),
            "recent_seasons": recent_seasons,
            "all_players": all_players,
            "player_ids": [int(pid) for pid in player_ids] if player_ids else None,
            "force": force,
            "retry_not_found": retry_not_found,
            # Only misses from before this run: what this run retries is not due again.
            "retry_before": datetime.now(timezone.utc).isoformat() if retry_not_found else None,
            "pending_days": pending_days,
            "stale_days": stale_days,
            "not_found_days": not_found_days,
            "retry_hours": retry_hours,
            "max_failures": max_failures,
        }
        self.check_schema()
        due = self.select_due_players(options, limit=limit)
        by_priority = due["priority"].value_counts().sort_index().to_dict() if not due.empty else {}
        self.logger.info(
            "Contracts for %s: %s players due this run (by priority %s)",
            options["target_season"], len(due), by_priority,
        )

        if dry_run:
            return {"run_id": None, "status": "dry_run", "due": due, "remaining": self.count_due(options)}

        run_id = self.start_run({**options, "limit": limit, "batch_size": batch_size},
                                stale_after_minutes=stale_run_minutes, take_over=take_over)
        self.logger.info("Started contract run %s", run_id)

        players = [{key: clean_value(value) for key, value in row.items()} for row in due.to_dict(orient="records")]
        self.attach_directory_slugs(players, use_directory)
        outcomes: List[ScrapeOutcome] = []
        totals = {"contracts_upserted": 0, "contracts_deleted": 0, "seasons_upserted": 0, "seasons_deleted": 0}
        deadline = time.monotonic() + max_minutes * 60 if max_minutes else None
        run_status, error = "completed", None
        consecutive_blocked = 0

        progress_context = nullcontext()
        if show_progress:
            try:
                from tqdm.auto import tqdm
                progress_context = tqdm(total=len(players), desc="PuckPedia contracts", unit="player",
                                        dynamic_ncols=True)
            except ModuleNotFoundError:
                pass

        try:
            with progress_context as progress:
                for start in range(0, len(players), batch_size):
                    if deadline and time.monotonic() > deadline:
                        run_status = "partial"
                        self.logger.info("Time budget reached; stopping before the next batch")
                        break

                    batch = players[start:start + batch_size]
                    batch_outcomes = self.scrape_batch(batch, max_workers, max_slug_suffix, progress)
                    batch_stats = self.persist_batch(run_id, options["target_season"], batch_outcomes)
                    outcomes.extend(batch_outcomes)
                    for key, value in batch_stats.items():
                        totals[key] += value

                    for outcome in batch_outcomes:
                        consecutive_blocked = consecutive_blocked + 1 if outcome.status == "blocked" else 0
                    if progress is not None and hasattr(progress, "set_postfix"):
                        progress.set_postfix(contracts=totals["contracts_upserted"],
                                             failed=sum(1 for o in outcomes if not o.succeeded))
                    else:
                        self.logger.info("Batch done: %s/%s players", min(start + batch_size, len(players)),
                                         len(players))

                    if max_consecutive_blocked and consecutive_blocked >= max_consecutive_blocked:
                        run_status = "aborted"
                        error = f"{consecutive_blocked} consecutive blocked responses from PuckPedia"
                        self.logger.error("%s; stopping. Re-run later to resume.", error)
                        break
        except BaseException as exc:  # Ctrl-C included: finished batches are already saved
            remaining = self._safe_count_due(options)
            self.finish_run(run_id, "aborted", len(players), remaining, error=f"{type(exc).__name__}: {exc}"[:500])
            raise

        remaining = self._safe_count_due(options)
        if run_status == "completed" and limit and remaining:
            run_status = "partial"
        self.finish_run(run_id, run_status, len(players), remaining, error)

        summary = self.summarize(outcomes, totals, remaining)
        self.logger.info("Contract run %s %s: %s", run_id, run_status, summary)
        return {
            "run_id": run_id,
            "status": run_status,
            "summary": pd.DataFrame([summary]),
            "outcomes": pd.DataFrame([
                {
                    "playerId": o.player_id,
                    "status": o.status,
                    "slug": o.slug,
                    "contracts": len(o.contracts),
                    "seasons": len(o.seasons),
                    "latest_end_season": o.latest_end_season,
                    "is_complete": o.is_complete,
                    "issues": "; ".join(o.issues) or None,
                    "error": o.error,
                }
                for o in outcomes
            ]),
            "remaining": remaining,
        }

    def attach_directory_slugs(self, players: List[Dict[str, Any]], use_directory: bool) -> None:
        """Give players without a verified slug fallback slugs from the team-page directory."""
        needy = [p for p in players if not p.get("known_slug") or p.get("status") in ("not_found", "identity_mismatch")]
        if not use_directory or not needy:
            return
        if self._directory is None:
            try:
                self._directory = self.scraper.player_directory()
            except Exception as exc:
                self.logger.warning("Could not build the PuckPedia slug directory, guessing slugs only: %s", exc)
                self._directory = []
        for player in needy:
            player["directory_slugs"] = self.directory_matches(player, self._directory)

    async def run_async(self, **kwargs: Any) -> Dict[str, Any]:
        return await asyncio.to_thread(self.run, **kwargs)

    def _safe_count_due(self, options: Dict[str, Any]) -> Optional[Dict[int, int]]:
        try:
            return self.count_due(options)
        except Exception:
            self.logger.warning("Could not count remaining due players", exc_info=True)
            return None

    @staticmethod
    def summarize(outcomes: List[ScrapeOutcome], totals: Dict[str, int],
                  remaining: Optional[Dict[int, int]]) -> Dict[str, Any]:
        summary: Dict[str, Any] = {"players": len(outcomes)}
        for status in ("ok", "incomplete", "no_contracts", "not_found", "identity_mismatch", "failed", "blocked"):
            summary[status] = sum(1 for o in outcomes if o.status == status)
        summary.update(totals)
        summary["still_due"] = sum(remaining.values()) if remaining is not None else None
        return summary


# ------------------------------------------------------------------------ CLI

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m nhl_scraper.puckpedia_etl",
        description="Resumable PuckPedia contract ETL. Re-run to continue where the last run stopped.",
    )
    parser.add_argument("--db-url", default=os.getenv("DB_CONNECTION"),
                        help="SQLAlchemy URL (default: $DB_CONNECTION)")
    parser.add_argument("--season", dest="target_season", help="Target season, e.g. 20262027 (default: current)")
    parser.add_argument("--limit", type=int, help="Max players this run")
    parser.add_argument("--max-minutes", type=float, help="Stop cleanly before the next batch after this long")
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--workers", dest="max_workers", type=int, default=5)
    parser.add_argument("--player-id", dest="player_ids", type=int, action="append",
                        help="Only these players (repeatable)")
    parser.add_argument("--all-players", action="store_true",
                        help="Include retired/historical players, not just active and recent ones")
    parser.add_argument("--recent-seasons", type=int, default=2)
    parser.add_argument("--force", action="store_true", help="Treat every candidate as due")
    parser.add_argument("--retry-not-found", action="store_true",
                        help="Retry not_found / identity_mismatch players now instead of waiting --not-found-days")
    parser.add_argument("--no-directory", dest="use_directory", action="store_false",
                        help="Do not read team pages for slugs PuckPedia names differently")
    parser.add_argument("--pending-days", type=int, default=7)
    parser.add_argument("--stale-days", type=int, default=60)
    parser.add_argument("--not-found-days", type=int, default=30)
    parser.add_argument("--retry-hours", type=float, default=6)
    parser.add_argument("--max-failures", type=int, default=5)
    parser.add_argument("--take-over", action="store_true",
                        help="Mark any run still marked 'running' as aborted and start anyway")
    parser.add_argument("--dry-run", action="store_true", help="Show who is due without scraping")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not args.db_url:
        parser.error("set --db-url or DB_CONNECTION")

    engine = create_engine(args.db_url, pool_pre_ping=True)
    etl = PuckPediaContractsETL(engine)
    kwargs = {k: v for k, v in vars(args).items() if k not in ("db_url", "no_progress")}
    kwargs["show_progress"] = not args.no_progress
    result = etl.run(**kwargs)

    if args.dry_run:
        due = result["due"]
        print(f"{len(due)} players due for {kwargs.get('target_season') or current_nhl_season()}")
        print("by priority:", result["remaining"])
        if not due.empty:
            print(due[["playerId", "player_name", "priority", "status", "last_season", "known_slug"]]
                  .head(40).to_string(index=False))
        return 0

    print(result["summary"].to_string(index=False))
    return 0 if result["status"] in ("completed", "partial") else 1


if __name__ == "__main__":
    raise SystemExit(main())
