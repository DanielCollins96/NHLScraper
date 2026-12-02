import logging
import re
import unicodedata
import asyncio
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
from sqlalchemy import text

from .puckpedia_scraper import PuckPediaScraper


class PuckPediaContractsETL:
    """
    ETL for PuckPedia player contract data.

    Default flow:
    1. Read NHL player IDs and names from Postgres.
    2. Derive PuckPedia slugs from player names.
    3. Scrape/parse each PuckPedia player page.
    4. Write DataFrames to staging tables.
    5. Optionally merge staging rows into newapi salary tables.
    """

    def __init__(
        self,
        engine,
        scraper: Optional[PuckPediaScraper] = None,
        source_schema: str = "readmodel",
        staging_schema: str = "staging1",
        target_schema: str = "newapi",
    ):
        self.engine = engine
        self.scraper = scraper or PuckPediaScraper()
        self.source_schema = source_schema
        self.staging_schema = staging_schema
        self.target_schema = target_schema
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    def slugify_player_name(self, name: str) -> str:
        ascii_name = (
            unicodedata.normalize("NFKD", str(name or ""))
            .encode("ascii", "ignore")
            .decode("ascii")
        )
        ascii_name = ascii_name.lower()
        ascii_name = re.sub(r"['.]", "", ascii_name)
        ascii_name = re.sub(r"[^a-z0-9]+", "-", ascii_name)
        return ascii_name.strip("-")

    def get_players(
        self,
        limit: Optional[int] = None,
        only_missing_external_ids: bool = True,
        recent_players_first: bool = True,
        skip_not_found: bool = True,
    ) -> pd.DataFrame:
        """
        Read player IDs and names from the database.

        Uses readmodel.players by default because it has the current project shape:
        "playerId", player_name.
        """
        limit_sql = "LIMIT :limit" if limit else ""
        missing_join_sql = ""
        missing_where_sql = ""
        status_join_sql = ""
        status_where_sql = ""

        if only_missing_external_ids:
            missing_join_sql = f"""
              LEFT JOIN {self.target_schema}.player_external_ids external_ids
                ON external_ids."playerId" = players."playerId"
               AND external_ids.source = 'puckpedia'
            """
            missing_where_sql = 'AND external_ids."playerId" IS NULL'

        if skip_not_found:
            with self.engine.begin() as conn:
                has_status_table = conn.execute(
                    text("SELECT to_regclass(:table_name) IS NOT NULL"),
                    {"table_name": f"{self.target_schema}.player_contract_scrape_status"},
                ).scalar()

            if has_status_table:
                status_join_sql = f"""
                  LEFT JOIN {self.target_schema}.player_contract_scrape_status scrape_status
                    ON scrape_status."playerId" = players."playerId"
                   AND scrape_status.source = 'puckpedia'
                """
                status_where_sql = "AND COALESCE(scrape_status.status, '') <> 'not_found'"

        recent_cte_sql = "recent_seasons AS (SELECT NULL::BIGINT AS \"playerId\", NULL::BIGINT AS last_season WHERE FALSE)"
        recent_join_sql = ""
        recent_select_sql = "NULL::BIGINT AS last_season"
        order_sql = "players.player_name"

        if recent_players_first:
            recent_select_sql = "player_seasons.last_season"
            recent_cte_sql = f"""
              recent_seasons AS (
                SELECT
                  season_rows."playerId",
                  MAX(season_rows.season) AS last_season
                FROM (
                  SELECT "playerId", season::BIGINT AS season
                  FROM {self.target_schema}.skaters
                  WHERE is_active = TRUE
                  UNION ALL
                  SELECT "playerId", season::BIGINT AS season
                  FROM {self.target_schema}.goalies
                  WHERE is_active = TRUE
                  UNION ALL
                  SELECT "playerId", season::BIGINT AS season
                  FROM {self.target_schema}.season_skater
                  WHERE is_active = TRUE
                  UNION ALL
                  SELECT "playerId", season::BIGINT AS season
                  FROM {self.target_schema}.season_goalie
                  WHERE is_active = TRUE
                ) season_rows
                GROUP BY season_rows."playerId"
              )
            """
            recent_join_sql = """
              LEFT JOIN recent_seasons player_seasons
                ON player_seasons."playerId" = players."playerId"
            """
            order_sql = "last_season DESC NULLS LAST, player_name ASC, \"playerId\" DESC"

        sql = text(f"""
            WITH
            {recent_cte_sql},
            player_candidates AS (
              SELECT DISTINCT ON (players."playerId")
                players."playerId",
                players.player_name,
                {recent_select_sql}
              FROM {self.source_schema}.players players
              {missing_join_sql}
              {status_join_sql}
              {recent_join_sql}
              WHERE players."playerId" IS NOT NULL
                AND players.player_name IS NOT NULL
                {missing_where_sql}
                {status_where_sql}
              ORDER BY players."playerId", {recent_select_sql} DESC NULLS LAST, players.player_name
            )
            SELECT *
            FROM player_candidates
            ORDER BY {order_sql}
            {limit_sql};
        """)

        params = {"limit": limit} if limit else {}
        return pd.read_sql(sql, self.engine, params=params)

    def build_player_inputs(
        self,
        players_df: pd.DataFrame,
        html_dir: Optional[str] = None,
        max_slug_suffix: int = 4,
    ) -> List[Dict[str, object]]:
        html_root = Path(html_dir).expanduser() if html_dir else None
        players = []
        duplicate_names = set()

        if not players_df.empty and "player_name" in players_df.columns:
            normalized_names = players_df["player_name"].fillna("").map(
                lambda name: self.slugify_player_name(name)
            )
            duplicate_names = set(normalized_names[normalized_names.duplicated(keep=False)])

        for row in players_df.to_dict(orient="records"):
            player_id = row.get("playerId")
            player_name = row.get("player_name")
            slug = self.slugify_player_name(player_name)
            if not player_id or not slug:
                continue

            player = {
                "playerId": int(player_id),
                "player_name": player_name,
                "slug": slug,
                "slug_candidates": (
                    [slug] + [f"{slug}-{suffix}" for suffix in range(2, max_slug_suffix + 1)]
                    if slug in duplicate_names
                    else [slug]
                ),
            }

            if html_root:
                html_path = html_root / f"{slug}.html"
                text_path = html_root / f"{slug}.txt"
                if html_path.exists():
                    player["html_path"] = str(html_path)
                elif text_path.exists():
                    player["html_path"] = str(text_path)

            players.append(player)

        return players

    def chunk_players(self, players: List[Dict[str, object]], batch_size: int) -> Iterable[List[Dict[str, object]]]:
        for start in range(0, len(players), batch_size):
            yield players[start:start + batch_size]

    def season_id(self, season):
        if season is None or pd.isna(season):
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

    def normalize_contract_seasons(self, data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        contracts = data.get("contracts", pd.DataFrame()).copy()
        contract_seasons = data.get("contract_seasons", pd.DataFrame()).copy()

        for column in ["start_season", "end_season"]:
            if column in contracts.columns:
                contracts[column] = contracts[column].map(self.season_id)

        if "season" in contract_seasons.columns:
            contract_seasons["season"] = contract_seasons["season"].map(self.season_id)

        return {
            "external_ids": data.get("external_ids", pd.DataFrame()),
            "contracts": contracts,
            "contract_seasons": contract_seasons,
            "failures": data.get("failures", pd.DataFrame()),
        }

    def write_staging(self, data: Dict[str, pd.DataFrame], if_exists: str = "append") -> None:
        data = self.normalize_contract_seasons(data)

        with self.engine.begin() as conn:
            conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {self.staging_schema}"))

            if not data["external_ids"].empty:
                data["external_ids"].to_sql(
                    "player_external_ids",
                    conn,
                    if_exists=if_exists,
                    index=False,
                    schema=self.staging_schema,
                )

            if not data["contracts"].empty:
                data["contracts"].to_sql(
                    "player_contracts",
                    conn,
                    if_exists=if_exists,
                    index=False,
                    schema=self.staging_schema,
                )

            if not data["contract_seasons"].empty:
                data["contract_seasons"].to_sql(
                    "player_contract_seasons",
                    conn,
                    if_exists=if_exists,
                    index=False,
                    schema=self.staging_schema,
                )

            if "failures" in data and not data["failures"].empty:
                data["failures"].to_sql(
                    "player_contract_failures",
                    conn,
                    if_exists=if_exists,
                    index=False,
                    schema=self.staging_schema,
                )

    def merge_staging_to_target(self) -> None:
        """
        Merge staging rows into newapi salary tables.

        Assumes player_contracts.sql has already created the target tables and sync procedure.
        """
        with self.engine.begin() as conn:
            conn.execute(text("CALL sync_player_contracts_from_staging()"))

    def run(
        self,
        limit: Optional[int] = None,
        batch_size: int = 25,
        delay: float = 1.0,
        html_dir: Optional[str] = None,
        only_missing_external_ids: bool = True,
        write_staging: bool = True,
        merge_to_target: bool = False,
        replace_staging_first_batch: bool = True,
        max_workers: int = 5,
        max_slug_suffix: int = 4,
        keep_results: bool = True,
        recent_players_first: bool = True,
        skip_not_found: bool = True,
        show_progress: bool = True,
        log_per_player: bool = False,
    ) -> Dict[str, pd.DataFrame]:
        players_df = self.get_players(
            limit=limit,
            only_missing_external_ids=only_missing_external_ids,
            recent_players_first=recent_players_first,
            skip_not_found=skip_not_found,
        )
        players = self.build_player_inputs(
            players_df,
            html_dir=html_dir,
            max_slug_suffix=max_slug_suffix,
        )
        self.logger.info(f"Prepared {len(players)} PuckPedia player inputs")
        if "last_season" in players_df.columns and not players_df.empty:
            preview = players_df[["player_name", "last_season"]].head(10).to_dict(orient="records")
            self.logger.info(f"PuckPedia player selection preview: {preview}")

        all_external_ids = []
        all_contracts = []
        all_contract_seasons = []
        all_failures = []
        totals = {
            "players": len(players),
            "external_ids": 0,
            "contracts": 0,
            "contract_seasons": 0,
            "failures": 0,
        }

        progress_context = nullcontext()
        progress_bar = None
        if show_progress:
            try:
                from tqdm.auto import tqdm

                progress_context = tqdm(
                    total=len(players),
                    desc="PuckPedia contracts",
                    unit="player",
                    dynamic_ncols=True,
                )
            except ModuleNotFoundError:
                self.logger.warning("tqdm is not installed; falling back to batch progress logs")

        with progress_context as progress_bar:
            progress_callback = progress_bar.update if progress_bar is not None else None

            for batch_index, batch in enumerate(self.chunk_players(players, batch_size), start=1):
                self.logger.info(f"Scraping PuckPedia batch {batch_index}: {len(batch)} players")
                data = self.scraper.scrape_players(
                    batch,
                    delay=delay,
                    max_workers=max_workers,
                    progress_callback=progress_callback,
                    log_per_player=log_per_player,
                )
                data = self.normalize_contract_seasons(data)

                if not data["external_ids"].empty:
                    totals["external_ids"] += len(data["external_ids"])
                    if keep_results:
                        all_external_ids.append(data["external_ids"])
                if not data["contracts"].empty:
                    totals["contracts"] += len(data["contracts"])
                    if keep_results:
                        all_contracts.append(data["contracts"])
                if not data["contract_seasons"].empty:
                    totals["contract_seasons"] += len(data["contract_seasons"])
                    if keep_results:
                        all_contract_seasons.append(data["contract_seasons"])
                if "failures" in data and not data["failures"].empty:
                    totals["failures"] += len(data["failures"])
                    if keep_results:
                        all_failures.append(data["failures"])

                if write_staging:
                    if_exists = "replace" if batch_index == 1 and replace_staging_first_batch else "append"
                    self.write_staging(data, if_exists=if_exists)

                if progress_bar is not None:
                    progress_bar.set_postfix(
                        contracts=totals["contracts"],
                        seasons=totals["contract_seasons"],
                        failures=totals["failures"],
                    )
                else:
                    self.logger.info(
                        "PuckPedia batch %s complete: %s/%s players, %s external ids, %s contracts, %s season rows, %s failures",
                        batch_index,
                        min(batch_index * batch_size, len(players)),
                        len(players),
                        len(data["external_ids"]),
                        len(data["contracts"]),
                        len(data["contract_seasons"]),
                        len(data.get("failures", pd.DataFrame())),
                    )

        result = {
            "external_ids": pd.concat(all_external_ids, ignore_index=True) if all_external_ids else pd.DataFrame(),
            "contracts": pd.concat(all_contracts, ignore_index=True) if all_contracts else pd.DataFrame(),
            "contract_seasons": pd.concat(all_contract_seasons, ignore_index=True) if all_contract_seasons else pd.DataFrame(),
            "failures": pd.concat(all_failures, ignore_index=True) if all_failures else pd.DataFrame(),
            "summary": pd.DataFrame([totals]),
        }

        if merge_to_target:
            self.merge_staging_to_target()

        return result

    async def run_async(
        self,
        limit: Optional[int] = None,
        batch_size: int = 25,
        delay: float = 0.25,
        html_dir: Optional[str] = None,
        only_missing_external_ids: bool = True,
        write_staging: bool = True,
        merge_to_target: bool = False,
        replace_staging_first_batch: bool = True,
        max_concurrency: int = 5,
        max_slug_suffix: int = 4,
        keep_results: bool = True,
        recent_players_first: bool = True,
        skip_not_found: bool = True,
        show_progress: bool = True,
        log_per_player: bool = False,
    ) -> Dict[str, pd.DataFrame]:
        players_df = await asyncio.to_thread(
            self.get_players,
            limit=limit,
            only_missing_external_ids=only_missing_external_ids,
            recent_players_first=recent_players_first,
            skip_not_found=skip_not_found,
        )
        players = self.build_player_inputs(
            players_df,
            html_dir=html_dir,
            max_slug_suffix=max_slug_suffix,
        )
        self.logger.info(f"Prepared {len(players)} PuckPedia player inputs")
        if "last_season" in players_df.columns and not players_df.empty:
            preview = players_df[["player_name", "last_season"]].head(10).to_dict(orient="records")
            self.logger.info(f"PuckPedia player selection preview: {preview}")

        all_external_ids = []
        all_contracts = []
        all_contract_seasons = []
        all_failures = []
        totals = {
            "players": len(players),
            "external_ids": 0,
            "contracts": 0,
            "contract_seasons": 0,
            "failures": 0,
        }

        progress_context = nullcontext()
        progress_bar = None
        if show_progress:
            try:
                from tqdm.auto import tqdm

                progress_context = tqdm(
                    total=len(players),
                    desc="PuckPedia contracts",
                    unit="player",
                    dynamic_ncols=True,
                )
            except ModuleNotFoundError:
                self.logger.warning("tqdm is not installed; falling back to batch progress logs")

        with progress_context as progress_bar:
            progress_callback = progress_bar.update if progress_bar is not None else None

            for batch_index, batch in enumerate(self.chunk_players(players, batch_size), start=1):
                self.logger.info(f"Scraping PuckPedia batch {batch_index}: {len(batch)} players")
                data = await self.scraper.scrape_players_async(
                    batch,
                    delay=delay,
                    max_concurrency=max_concurrency,
                    progress_callback=progress_callback,
                    log_per_player=log_per_player,
                )
                data = self.normalize_contract_seasons(data)

                if not data["external_ids"].empty:
                    totals["external_ids"] += len(data["external_ids"])
                    if keep_results:
                        all_external_ids.append(data["external_ids"])
                if not data["contracts"].empty:
                    totals["contracts"] += len(data["contracts"])
                    if keep_results:
                        all_contracts.append(data["contracts"])
                if not data["contract_seasons"].empty:
                    totals["contract_seasons"] += len(data["contract_seasons"])
                    if keep_results:
                        all_contract_seasons.append(data["contract_seasons"])
                if "failures" in data and not data["failures"].empty:
                    totals["failures"] += len(data["failures"])
                    if keep_results:
                        all_failures.append(data["failures"])

                if write_staging:
                    if_exists = "replace" if batch_index == 1 and replace_staging_first_batch else "append"
                    await asyncio.to_thread(self.write_staging, data, if_exists=if_exists)

                if progress_bar is not None:
                    progress_bar.set_postfix(
                        contracts=totals["contracts"],
                        seasons=totals["contract_seasons"],
                        failures=totals["failures"],
                    )
                else:
                    self.logger.info(
                        "PuckPedia batch %s complete: %s/%s players, %s external ids, %s contracts, %s season rows, %s failures",
                        batch_index,
                        min(batch_index * batch_size, len(players)),
                        len(players),
                        len(data["external_ids"]),
                        len(data["contracts"]),
                        len(data["contract_seasons"]),
                        len(data.get("failures", pd.DataFrame())),
                    )

        result = {
            "external_ids": pd.concat(all_external_ids, ignore_index=True) if all_external_ids else pd.DataFrame(),
            "contracts": pd.concat(all_contracts, ignore_index=True) if all_contracts else pd.DataFrame(),
            "contract_seasons": pd.concat(all_contract_seasons, ignore_index=True) if all_contract_seasons else pd.DataFrame(),
            "failures": pd.concat(all_failures, ignore_index=True) if all_failures else pd.DataFrame(),
            "summary": pd.DataFrame([totals]),
        }

        if merge_to_target:
            await asyncio.to_thread(self.merge_staging_to_target)

        return result
