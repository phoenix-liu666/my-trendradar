"""连续 15 个自然日的邮件周期。每天仍按原算法独立计算热度。"""

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from statistics import mean
from typing import Dict, List, Optional

from .history import SnapshotStore, compute_deltas
from .models import RepoRecord, SNAPSHOT_FIELDS
from .ranking import PeriodStats, ScoredRepo, rank_repositories
from .state import StateStore
from .timeutils import parse_date_str, parse_github_time

DAYS = 15


def next_due(today: str, store: SnapshotStore, states: StateStore) -> str:
    """兼容旧日报的 email_sent。跨日补发仍沿用原期末，避免漏掉首日。"""
    for day in reversed(states.available_dates()):
        if day >= today or not parse_date_str(day):
            continue
        state = states.load(day)
        if state.email_sent:
            previous = parse_date_str(state.digest_end)
            if not previous or previous > date.fromisoformat(day):
                previous = date.fromisoformat(day)
            due = previous + timedelta(days=DAYS)
            break
    else:
        first = next((d for d in store.available_dates() if d <= today and parse_date_str(d)), today)
        due = date.fromisoformat(first) + timedelta(days=DAYS - 1)

    # 长期停机后只恢复最近一个到期窗口，避免连续多日补发陈旧邮件。
    overdue = (date.fromisoformat(today) - due).days
    if overdue >= DAYS:
        due += timedelta(days=(overdue // DAYS) * DAYS)
    return due.isoformat()


@dataclass
class Digest:
    start: str
    end: str
    coverage: int
    scored: List[ScoredRepo]


def _restore(name: str, raw: dict) -> RepoRecord:
    fields = {key: raw[key] for key in SNAPSHOT_FIELDS if key in raw}
    for key in ("stars", "forks", "open_issues", "trending_rank", "trending_stars_today"):
        if key in fields and type(fields[key]) is not int:
            fields.pop(key)
    topics = raw.get("topics")
    return RepoRecord(
        full_name=name,
        description=raw.get("description") if isinstance(raw.get("description"), str) else None,
        topics=[t for t in topics if isinstance(t, str)] if isinstance(topics, list) else [],
        **fields,
    )


def build_digest(store: SnapshotStore, end: str, *, current: Optional[List[RepoRecord]] = None,
                 generated_at: datetime) -> Digest:
    """期内并集按不区分大小写的仓库名去重。基准快照仅参与差值。"""
    last = date.fromisoformat(end)
    first = last - timedelta(days=DAYS - 1)
    observations = defaultdict(list)
    history: Dict[date, dict] = {}
    coverage = 0
    for offset in range(-7, DAYS):
        day = first + timedelta(days=offset)
        key = day.isoformat()
        if offset < 0:
            history[day] = store.load_repositories(key)
            continue

        if day == last and current is not None:
            records = current
            observed_at = generated_at
        else:
            snapshot = store.load(key) or {}
            raw = snapshot.get("repositories")
            if not isinstance(raw, dict):
                continue
            records = [_restore(name, value) for name, value in raw.items()
                       if name and isinstance(value, dict)]
            observed_at = parse_github_time(snapshot.get("generated_at"))
        if not records:
            continue
        coverage += 1
        observed_at = observed_at or datetime.combine(day, generated_at.timetz())
        history[day] = {r.full_name.lower(): {"stars": r.stars} for r in records}
        deltas = compute_deltas(records, history.get(day - timedelta(days=1)),
                                history.get(day - timedelta(days=7)))
        for item in rank_repositories(records, deltas, reference_time=observed_at):
            observations[item.full_name.lower()].append((day, item))

    ranked = []
    baseline = history[first - timedelta(days=1)]
    for name, entries in observations.items():
        last_seen, latest = entries[-1]
        ranks = [item.record.trending_rank for _, item in entries if item.record.trending_rank]
        record = replace(latest.record, trending_rank=min(ranks, default=None))
        # 仅在起止两端都可比时计算完整的 15 日净增。其余只给出实际观测区间。
        points = [(day, item.record.stars) for day, item in entries if item.record.stars is not None]
        before = baseline.get(name, {}).get("stars")
        if type(before) is int:
            points.insert(0, (first - timedelta(days=1), before))
        stats = PeriodStats(first.isoformat(), end, len(entries), last_seen.isoformat(), len(ranks))
        stats.coverage_days = coverage
        speed, estimated = latest.rising_speed, latest.rising_speed_estimated
        if len(points) >= 2:
            start_day, start_stars = points[0]
            end_day, end_stars = points[-1]
            stats.change = end_stars - start_stars
            stats.change_start, stats.change_end = start_day.isoformat(), end_day.isoformat()
            speed = stats.change / (end_day - start_day).days
            estimated = False
        ranked.append(replace(
            latest, record=record, period=stats,
            score=round(mean(item.score for _, item in entries), 2),
            rising_speed=speed, rising_speed_estimated=estimated,
        ))

    ranked.sort(key=lambda item: (-item.score, -item.period.seen_days,
                                  -(item.record.stars or 0), item.full_name.lower()))
    return Digest(first.isoformat(), end, coverage, ranked)
