"""
PuckPedia contract parser + resumable ETL tests.

Unit tests always run. The DB tests need a disposable Postgres:

    CONTRACTS_TEST_DB_URL=postgresql+psycopg2://postgres@localhost:54329/contracts_test pytest tests

They drop and recreate the newapi/readmodel schemas in that database, then apply
../nhl-skaters-goalies-table-insert/player_contracts.sql (override with CONTRACTS_SQL_PATH).
"""

import json
import os
from datetime import date
from pathlib import Path

import pytest

from nhl_scraper.puckpedia_etl import (
    PuckPediaContractsETL,
    assess_completeness,
    current_nhl_season,
    parse_signing_date,
    season_range,
)
from nhl_scraper.puckpedia_scraper import PuckPediaBlocked, PuckPediaNotFound, PuckPediaScraper


def season_label(start_year):
    return f"{start_year}-{str(start_year + 1)[2:]}"


def contract_lines(start_year, years, cap_hit, signed, signing_status="UFA", expiry_status="UFA"):
    seasons = [season_label(start_year + i) for i in range(years)]
    money = f"${cap_hit:,}"
    return [
        "Signing Details", seasons[0], "to", seasons[-1],
        "Cap Hit", money, "Term", f"{years} years",
        "Total Value", f"${cap_hit * years:,}",
        "Signing", "Status", signing_status, "age 25",
        "Expiry", "Status", expiry_status, str(start_year + years), "age 30",
        "Signed", signed,
        "Signing GM", "Some GM", "Signing Agent", "Some Agent",
        "Abbreviated $Amounts", *seasons, str(start_year + years),
        "Cap Hit", *[money] * years,
        "AAV", *[money] * years,
        "Base Salary", *[money] * years,
        "Total Salary", *[money] * years,
        "Clauses", "UFA Year", "Notes", "-",
    ]


def make_page(name, birth_date, contracts, team="Edmonton Oilers"):
    ld = {
        "@context": "https://schema.org", "@type": "SportsTeam", "name": team,
        "member": {"@type": "OrganizationRole", "roleName": "Center",
                   "member": {"@type": "Person", "name": name, "birthDate": birth_date}},
    }
    lines = [name, "Overview"]
    for contract in contracts:
        lines.extend(contract_lines(*contract))
    body = "".join(f"<div>{line}</div>" for line in lines)
    return (
        "<!doctype html><html><head>"
        '<meta name="puckpedia:ep" content="12345" />'
        f'<script type="application/ld+json">{json.dumps(ld)}</script>'
        f"</head><body>{body}</body></html>"
    )


# ----------------------------------------------------------------- unit tests

def test_parses_split_status_labels_and_identity():
    scraper = PuckPediaScraper()
    page = make_page("Test Player", "1997-01-13", [(2018, 8, 12_500_000, "Jul 5, 2017", "RFA", "UFA")])

    identity = scraper.parse_identity(page)
    assert identity == {"name": "Test Player", "birth_date": "1997-01-13", "team": "Edmonton Oilers",
                        "position": "Center", "ep_id": "12345"}

    data = scraper.parse_player_page(1, "test-player", page)
    contract = data["contracts"].iloc[0]
    assert contract["start_season"] == "20182019"
    assert contract["end_season"] == "20252026"
    assert contract["signing_status"] == "RFA"
    assert contract["signing_age"] == 25
    assert contract["expiry_status"] == "UFA"
    assert contract["expiry_year"] == 2026
    assert contract["expiry_age"] == 30
    assert len(data["contract_seasons"]) == 8
    assert data["contract_seasons"]["cap_hit"].tolist() == [12_500_000] * 8


def test_one_year_deal_ends_in_its_start_season():
    scraper = PuckPediaScraper()
    page = make_page("Vet", None, [(2026, 1, 4_250_000, "Jul 1, 2026")])
    page = page.replace("<div>to</div><div>2026-27</div>", "", 1)  # PuckPedia omits "to <end>"
    contract = scraper.parse_player_page(1, "vet", page)["contracts"].iloc[0]
    assert contract["start_season"] == contract["end_season"] == "20262027"


def test_contract_ids_do_not_depend_on_page_order():
    scraper = PuckPediaScraper()
    a = (2015, 3, 925_000, "Jul 3, 2015")
    b = (2018, 8, 12_500_000, "Jul 5, 2017")
    first = scraper.parse_player_page(1, "x", make_page("X", None, [a, b]))["contracts"]
    second = scraper.parse_player_page(1, "x", make_page("X", None, [b, a]))["contracts"]
    assert set(first["contract_id"]) == set(second["contract_id"])


def test_completeness_flags_missing_season_rows():
    contracts = [{"contract_id": "c1", "start_season": "20242025", "end_season": "20262027",
                  "cap_hit": 1, "term_years": 3, "total_value": 3}]
    seasons = [{"contract_id": "c1", "season": "20242025", "cap_hit": 1},
               {"contract_id": "c1", "season": "20252026", "cap_hit": None}]
    ok, issues = assess_completeness(contracts, seasons)
    assert not ok
    assert any("20262027" in issue for issue in issues)
    assert any("no cap hit for 20252026" in issue for issue in issues)

    seasons[1]["cap_hit"] = 1
    seasons.append({"contract_id": "c1", "season": "20262027", "cap_hit": 1})
    assert assess_completeness(contracts, seasons) == (True, [])


def test_season_helpers():
    assert current_nhl_season(date(2026, 6, 30)) == "20252026"
    assert current_nhl_season(date(2026, 7, 1)) == "20262027"
    assert season_range("20242025", "20262027") == ["20242025", "20252026", "20262027"]
    assert parse_signing_date("Jul 3, 2015") == date(2015, 7, 3)
    assert parse_signing_date("garbage") is None


def test_slug_candidates_prefer_known_slug():
    etl = PuckPediaContractsETL(engine=None)
    primary, suffixed = etl.slug_candidates({"player_name": "Sébastien Aho", "known_slug": "sebastian-aho-d"}, 3)
    assert primary == ["sebastian-aho-d", "sebastien-aho"]
    assert suffixed == ["sebastien-aho-2", "sebastien-aho-3"]

    # pandas hands back NaN (truthy) for players with no stored slug
    primary, _ = etl.slug_candidates({"player_name": "Connor McDavid", "known_slug": float("nan")}, 2)
    assert primary == ["connor-mcdavid"]


def test_directory_matching_handles_puckpedia_spellings():
    etl = PuckPediaContractsETL(engine=None)
    directory = ["matthew-boldy", "joel-erikssonek", "tim-stuetzle", "brock-boeser", "jack-hughes", "quinn-hughes"]
    assert etl.directory_matches({"first_name": "Matt", "last_name": "Boldy"}, directory) == ["matthew-boldy"]
    assert etl.directory_matches({"first_name": "Joel", "last_name": "Eriksson Ek"}, directory) == ["joel-erikssonek"]
    assert etl.directory_matches({"first_name": "Tim", "last_name": "Stützle"}, directory) == ["tim-stuetzle"]
    assert etl.directory_matches({"first_name": "Quinn", "last_name": "Hughes"}, directory) == ["quinn-hughes", "jack-hughes"]


def test_identity_check_tolerates_birthdate_typos_only_for_the_same_name():
    etl = PuckPediaContractsETL(engine=None)
    player = {"player_name": "Pierre-Cedric Labrie", "birth_date": "1986-12-06"}
    assert etl.identity_check(player, {"name": "Pierre-Cédric Labrie", "birth_date": "1986-12-06"}) == "match"
    assert etl.identity_check(player, {"name": "Pierre-Cédric Labrie", "birth_date": "1986-06-12"}) == "fuzzy"
    assert etl.identity_check(player, {"name": "Pierre-Cédric Labrie", "birth_date": "1986-12-17"}) == "fuzzy"
    assert etl.identity_check(player, {"name": "Someone Else", "birth_date": "1986-12-17"}) == "mismatch"
    assert etl.identity_check(player, {"name": "Pierre-Cédric Labrie", "birth_date": "1987-12-06"}) == "mismatch"
    assert etl.identity_check(player, {"name": "Pierre-Cédric Labrie", "birth_date": None}) is None


# ------------------------------------------------------------ DB integration

DB_URL = os.getenv("CONTRACTS_TEST_DB_URL")
SQL_PATH = Path(os.getenv(
    "CONTRACTS_SQL_PATH",
    Path(__file__).resolve().parents[2] / "nhl-skaters-goalies-table-insert" / "player_contracts.sql",
))
TARGET = "20262027"

PLAYERS = {
    # playerId: (first, last, birthDate, isActive, last_season)
    1: ("Connor", "Test", "1997-01-13", True, 20252026),
    2: ("Mack", "Rookie", "2006-06-13", True, 20252026),
    3: ("Same", "Name", "1997-07-26", True, 20252026),   # page "same-name" is a namesake
    4: ("Ghost", "Player", "1990-01-01", True, 20252026),  # no page anywhere
    5: ("Old", "Timer", "1950-01-01", False, 19801981),    # retired: outside the default pool
}


class FakeScraper(PuckPediaScraper):
    def __init__(self, pages):
        super().__init__(max_retries=0)
        self.pages = pages
        self.fetched = []
        self.blocked = False
        self.crash_on = None
        self.directory = []

    def player_directory(self, *args, **kwargs):
        return list(self.directory)

    def fetch_player_page(self, slug, timeout=30):
        self.fetched.append(slug)
        if self.blocked:
            raise PuckPediaBlocked("challenge", status_code=403)
        if slug == self.crash_on:
            raise KeyboardInterrupt
        if slug not in self.pages:
            raise PuckPediaNotFound(slug)
        return self.pages[slug]


def default_pages():
    return {
        "connor-test": make_page("Connor Test", "1997-01-13", [
            (2015, 3, 925_000, "Jul 3, 2015"),
            (2018, 8, 12_500_000, "Jul 5, 2017"),
            (2026, 2, 12_500_000, "Oct 6, 2025"),
        ]),
        "mack-rookie": make_page("Mack Rookie", "2006-06-13", [(2024, 3, 975_000, "Jul 6, 2024", "NA", "RFA")]),
        "same-name": make_page("Same Name", "1996-02-17", [(2020, 2, 1_000_000, "Jul 1, 2020")]),
        "same-name-2": make_page("Same Name", "1997-07-26", [(2024, 8, 9_750_000, "Jul 26, 2023")]),
    }


@pytest.fixture()
def engine():
    if not DB_URL:
        pytest.skip("CONTRACTS_TEST_DB_URL not set")
    from sqlalchemy import create_engine, text

    eng = create_engine(DB_URL)
    with eng.begin() as conn:
        conn.execute(text("DROP SCHEMA IF EXISTS newapi CASCADE; DROP SCHEMA IF EXISTS readmodel CASCADE;"))
        conn.execute(text("""
            CREATE SCHEMA newapi;
            CREATE TABLE newapi.players (
                "playerId" BIGINT, "firstName" TEXT, "lastName" TEXT, "birthDate" DATE,
                "isActive" BOOLEAN, "currentTeamAbbrev" TEXT, occurrence_number INTEGER DEFAULT 1
            );
            CREATE TABLE newapi.season_skater ("playerId" BIGINT, season TEXT, is_active BOOLEAN);
            CREATE TABLE newapi.season_goalie ("playerId" BIGINT, season TEXT, is_active BOOLEAN);
        """))
        for pid, (first, last, born, active, season) in PLAYERS.items():
            conn.execute(text("""
                INSERT INTO newapi.players VALUES (:pid, :first, :last, :born, :active, 'EDM', 1);
                INSERT INTO newapi.season_skater VALUES (:pid, :season, TRUE);
            """), {"pid": pid, "first": first, "last": last, "born": born, "active": active,
                   "season": str(season)})
        conn.connection.cursor().execute(SQL_PATH.read_text())
    yield eng
    eng.dispose()


def etl_with(engine, scraper):
    return PuckPediaContractsETL(engine, scraper=scraper)


def scalar(engine, sql, **params):
    from sqlalchemy import text
    with engine.connect() as conn:
        return conn.execute(text(sql), params).scalar()


def run(etl, **kwargs):
    return etl.run(target_season=TARGET, batch_size=2, max_workers=2, show_progress=False, **kwargs)


def test_first_run_records_every_outcome(engine):
    scraper = FakeScraper(default_pages())
    result = run(etl_with(engine, scraper))

    assert result["status"] == "completed"
    statuses = dict(zip(result["outcomes"]["playerId"], result["outcomes"]["status"]))
    assert statuses == {1: "ok", 2: "ok", 3: "ok", 4: "not_found"}  # 5 is retired, not in the pool
    assert scalar(engine, "SELECT source_slug FROM newapi.player_external_ids WHERE \"playerId\" = 3") == "same-name-2"
    assert scalar(engine, "SELECT COUNT(*) FROM newapi.player_contracts WHERE \"playerId\" = 1") == 3
    assert scalar(engine, "SELECT expiry_status FROM newapi.player_contracts WHERE \"playerId\" = 2") == "RFA"
    assert scalar(engine, "SELECT checked_for_season FROM newapi.player_contract_scrape_status WHERE \"playerId\" = 1") == TARGET
    assert result["remaining"] == {}

    # Nothing is due right after a full run, so a second run scrapes nothing.
    scraper.fetched.clear()
    again = run(etl_with(engine, scraper))
    assert scraper.fetched == []
    assert again["summary"]["players"].iloc[0] == 0


def test_cut_off_run_resumes_with_the_rest(engine):
    scraper = FakeScraper(default_pages())
    scraper.crash_on = "same-name"  # second batch (players 3, 4) dies mid-way

    with pytest.raises(KeyboardInterrupt):
        run(etl_with(engine, scraper))

    assert scalar(engine, "SELECT status FROM newapi.player_contract_etl_runs ORDER BY run_id DESC LIMIT 1") == "aborted"
    assert scalar(engine, "SELECT COUNT(*) FROM newapi.player_contract_scrape_status") == 2  # first batch kept

    scraper.crash_on = None
    scraper.fetched.clear()
    result = run(etl_with(engine, scraper))
    assert set(result["outcomes"]["playerId"]) == {3, 4}
    assert "connor-test" not in scraper.fetched


def test_limit_marks_partial_and_new_players_go_first(engine):
    scraper = FakeScraper(default_pages())
    first = run(etl_with(engine, scraper), limit=1)
    assert first["status"] == "partial"
    assert sum(first["remaining"].values()) == 3

    finished = run(etl_with(engine, scraper))
    assert set(finished["outcomes"]["playerId"]) == {2, 3, 4}

    # A new signing shows up in players mid-season: only it is due, nobody else is re-scraped.
    from sqlalchemy import text
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO newapi.players VALUES (6, 'New', 'Guy', '2007-01-01', TRUE, 'EDM', 1)"))
    scraper.pages["new-guy"] = make_page("New Guy", "2007-01-01", [(2026, 3, 950_000, "Jul 1, 2026")])
    scraper.fetched.clear()
    second = run(etl_with(engine, scraper))
    assert second["outcomes"]["playerId"].tolist() == [6]
    assert scraper.fetched == ["new-guy"]


def test_sql_file_can_be_reapplied(engine):
    run(etl_with(engine, FakeScraper(default_pages())))
    with engine.begin() as conn:
        conn.connection.cursor().execute(SQL_PATH.read_text())
    assert scalar(engine, "SELECT COUNT(*) FROM newapi.player_contract_scrape_status") == 4
    assert scalar(engine, "SELECT SUM(players) FROM newapi.player_contract_scrape_summary") == 4


def test_rescrape_removes_contracts_the_page_no_longer_lists(engine):
    from sqlalchemy import text
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO newapi.player_contracts (contract_id, "playerId", start_season, end_season)
            VALUES ('puckpedia-1-oldpositional', 1, '20182019', '20252026');
            INSERT INTO newapi.player_contract_seasons (contract_id, "playerId", season)
            VALUES ('puckpedia-1-oldpositional', 1, '20182019');
        """))
    result = run(etl_with(engine, FakeScraper(default_pages())), player_ids=[1])
    assert result["summary"]["contracts_deleted"].iloc[0] == 1
    assert scalar(engine, "SELECT COUNT(*) FROM newapi.player_contracts WHERE contract_id = 'puckpedia-1-oldpositional'") == 0
    assert scalar(engine, "SELECT COUNT(*) FROM newapi.player_contract_seasons WHERE contract_id = 'puckpedia-1-oldpositional'") == 0


def test_new_season_sweeps_everyone_once(engine):
    scraper = FakeScraper(default_pages())
    run(etl_with(engine, scraper))
    scraper.fetched.clear()

    next_season = etl_with(engine, scraper).run(target_season="20272028", show_progress=False)
    # Successful players get re-checked for the new season; not_found waits for its own cadence.
    assert set(next_season["outcomes"]["playerId"]) == {1, 2, 3}


def test_blocked_responses_stop_the_run_and_are_retried_later(engine):
    scraper = FakeScraper(default_pages())
    scraper.blocked = True
    result = run(etl_with(engine, scraper), max_consecutive_blocked=2)
    assert result["status"] == "aborted"
    assert len(result["outcomes"]) == 2  # stopped after the first batch
    assert scalar(engine, "SELECT MAX(consecutive_failures) FROM newapi.player_contract_scrape_status") == 0

    # Blocked players back off for retry_hours; others are still never-seen and due now.
    scraper.blocked = False
    resumed = run(etl_with(engine, scraper))
    assert set(resumed["outcomes"]["playerId"]) == {3, 4}
    later = run(etl_with(engine, scraper), retry_hours=0)
    assert set(later["outcomes"]["playerId"]) == {1, 2}


def test_second_concurrent_run_is_refused(engine):
    from nhl_scraper.puckpedia_etl import RunAlreadyActive
    etl = etl_with(engine, FakeScraper(default_pages()))
    etl.start_run({"target_season": TARGET}, stale_after_minutes=30, take_over=False)
    with pytest.raises(RunAlreadyActive):
        run(etl)
    assert run(etl, take_over=True)["status"] == "completed"


def test_directory_finds_renamed_slugs_but_only_with_birthdate_proof(engine):
    from sqlalchemy import text
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO newapi.players VALUES
                (7, 'Matt', 'Boldy', '2001-04-05', TRUE, 'MIN', 1),
                (8, 'Joe', 'Nobirth', '2000-01-01', TRUE, 'MIN', 1)
        """))
    scraper = FakeScraper(default_pages())
    scraper.pages["matthew-boldy"] = make_page("Matthew Boldy", "2001-04-05", [(2024, 7, 7_000_000, "Jan 1, 2024")])
    scraper.pages["joseph-nobirth"] = make_page("Joseph Nobirth", None, [(2024, 1, 800_000, "Jul 1, 2024")])
    scraper.directory = ["matthew-boldy", "joseph-nobirth"]

    result = run(etl_with(engine, scraper), player_ids=[7, 8])
    statuses = dict(zip(result["outcomes"]["playerId"], result["outcomes"]["status"]))
    assert statuses == {7: "ok", 8: "not_found"}  # directory page without a birthdate: not trusted
    assert scalar(engine, "SELECT source_slug FROM newapi.player_external_ids WHERE \"playerId\" = 7") == "matthew-boldy"
    assert scalar(engine, "SELECT COUNT(*) FROM newapi.player_contracts WHERE \"playerId\" = 8") == 0


def test_retry_not_found_requeues_misses_immediately(engine):
    scraper = FakeScraper(default_pages())
    run(etl_with(engine, scraper))
    scraper.pages["ghostie-player"] = make_page("Ghost Player", "1990-01-01", [(2025, 2, 900_000, "Jul 1, 2025")])
    scraper.directory = ["ghostie-player"]

    assert run(etl_with(engine, scraper))["summary"]["players"].iloc[0] == 0
    retried = run(etl_with(engine, scraper), retry_not_found=True)
    assert dict(zip(retried["outcomes"]["playerId"], retried["outcomes"]["status"])) == {4: "ok"}
    assert retried["remaining"] == {}
