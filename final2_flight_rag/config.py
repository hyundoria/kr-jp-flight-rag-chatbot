"""Final Project 2 설정: 인천(ICN) vs 청주(CJJ) 출발 일본 4개 도시 왕복 항공권 가격 추적.

- 데이터 소스: SerpApi의 Skyscanner Flights 엔진 (스카이스캐너 검색 결과를 JSON으로 받음)
  공항은 IATA 코드가 아니라 스카이스캐너 장소 ID로 지정한다 -> 자동완성 API로 한 번 찾아 places.json에 저장해 둔다.
- 매일 1회, 같은 왕복 일정(2027-02-10 출발 / 2027-02-16 귀국)을 8개 노선에서 조회한다.
  같은 항공권을 매일 추적해야 "출발 n일 전 가격" 곡선을 얻을 수 있다.
- SerpApi 무료 플랜 월 250회: 8노선 x 31일 = 248회. 재시도하면 한도를 넘으므로 재시도하지 않는다.
"""
from dataclasses import dataclass
from datetime import date
from zoneinfo import ZoneInfo

from common import DATA_DIR

KST = ZoneInfo("Asia/Seoul")

ORIGINS = {"ICN": "인천", "CJJ": "청주"}

# 목적지 key -> (한국어 이름, 도시/공항 설명). 도쿄는 도시 ID로 나리타+하네다를 한 번에 조회한다.
DESTINATIONS = {
    "TYO": ("도쿄", "나리타·하네다"),
    "NGO": ("나고야", "주부"),
    "CTS": ("삿포로", "신치토세"),
    "KIX": ("오사카", "간사이"),
}

# 스카이스캐너 장소 찾기: key -> (자동완성 검색어, 고를 suggestion type, 맞춰 볼 코드 필드, 코드 값)
PLACE_QUERIES = {
    "ICN": ("Incheon", "airport", "code", "ICN"),
    "CJJ": ("Cheongju", "airport", "code", "CJJ"),
    "TYO": ("Tokyo", "city", "iata_code", "TYO"),
    "NGO": ("Nagoya", "airport", "code", "NGO"),
    "CTS": ("Sapporo", "airport", "code", "CTS"),
    "KIX": ("Osaka", "airport", "code", "KIX"),
}
MARKET = {"gl": "kr", "hl": "ko-KR", "currency": "KRW"}

OUTBOUND_DATE = date(2027, 2, 10)  # 수요일
RETURN_DATE = date(2027, 2, 16)  # 화요일 (6박 7일)

DAILY_CALL_CAP = 8
MONTHLY_CALL_CAP = 250

FINAL2_DIR = DATA_DIR / "final2"
DB_PATH = FINAL2_DIR / "flights.db"
RAW_DIR = FINAL2_DIR / "raw"
INDEX_DIR = FINAL2_DIR / "index"

# 합성 데이터(개발/테스트용)는 실제 데이터와 섞이지 않게 별도 경로에 둔다
SYNTH_DIR = DATA_DIR / "final2_synthetic"


@dataclass(frozen=True)
class Route:
    origin: str  # ICN / CJJ
    dest: str  # TYO / NGO / CTS / KIX

    @property
    def label(self) -> str:
        return f"{ORIGINS[self.origin]}({self.origin})→{DESTINATIONS[self.dest][0]}({self.dest})"


ROUTES = [Route(o, d) for o in ORIGINS for d in DESTINATIONS]


def paths_for(synthetic: bool):
    """(db_path, raw_dir, index_dir)"""
    base = SYNTH_DIR if synthetic else FINAL2_DIR
    return base / "flights.db", base / "raw", base / "index"


PLACES_PATH = FINAL2_DIR / "places.json"  # {"ICN": {"id": "...", "name": "...", ...}, ...}
