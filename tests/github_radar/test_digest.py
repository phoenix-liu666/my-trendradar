"""15 天汇总的真实 CLI 流程，采集、SMTP 和模型调用均离线。"""

import json
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from github_radar import cli
from github_radar.ai.prompts import build_repo_facts, build_synthesis_prompt
from github_radar.ai.synthesis import build_summary_payload
from github_radar.digest import build_digest, next_due
from github_radar.history import SnapshotStore
from github_radar.state import StateStore
from .test_pipeline import EMAIL_ENV, fake_collection, make_records


def day(n):
    return (date(2026, 12, 20) + timedelta(days=n)).isoformat()


def moment(n):
    return datetime.fromisoformat(day(n) + "T08:17:00+08:00")


class DigestTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = SnapshotStore(self.root)
        self.states = StateStore(self.root / "state")

    def run_day(self, n, *flags, ok=True, stars=None):
        records = make_records(stars or {"org/project": 1000 + n}, "2026-12-18T00:00:00Z")
        args = ["--date", day(n), "--timezone", "Asia/Shanghai",
                "--data-dir", str(self.root), "--output-dir", str(self.root / "mail"), *flags]
        with mock.patch.object(cli, "now", return_value=moment(n)), \
             mock.patch.object(cli, "GitHubAPIClient") as client, \
             mock.patch.object(cli, "collect_candidates", return_value=fake_collection(records)) as collect, \
             mock.patch.object(cli, "_send", return_value=ok) as send, \
             mock.patch.dict(cli.os.environ, EMAIL_ENV, clear=True):
            client.return_value.rate_limited = False
            self.assertEqual(cli.main(args), 0 if ok else 1)
            self.assertLessEqual(send.call_count, 1)
            self.collect = collect
            return send.call_args.args[1:] if send.called else None

    def save_day(self, n, stars):
        records = make_records(stars, "2026-12-18T00:00:00Z")
        self.store.save(day(n), records, generated_at=moment(n).isoformat(), include_metadata=True)

    def previous_email(self):
        # 线上旧版日报没有 digest_end 字段。
        path = self.states.path_for(day(0))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"email_sent": True, "snapshot_completed": True}), encoding="utf-8")

    def test_two_consecutive_periods_and_four_daily_triggers(self):
        self.previous_email()
        self.save_day(0, {"org/project": 1000, "old/outside": 42})
        with mock.patch.object(cli, "_run_ai", wraps=cli._run_ai) as ai:
            for n in range(1, 31):
                stars = {"org/project": 1000 + n}
                if n == 1:
                    stars["old/early"] = 90
                mail = self.run_day(n, stars=stars)
                self.assertTrue(self.store.exists(day(n)))
                if n in (15, 30):
                    subject, html, text = mail
                    self.assertIn(day(n - 14) + " 至 " + day(n), subject)
                    for body in (html, text):
                        self.assertIn("15/15 天", body)
                        self.assertIn("15 天净增 +15", body)
                        self.assertIn("Hot 15 Days", body)
                        self.assertNotIn("old/outside", body)
                        self.assertEqual("old/early description" in body, n == 15)
                        self.assertNotIn("今日概览", body)
                else:
                    self.assertIsNone(mail)
                if n in (2, 15):
                    for _ in range(3):
                        self.assertIsNone(self.run_day(n))
                        self.collect.assert_not_called()
            self.assertEqual(ai.call_count, 2)
        self.assertEqual(next_due(day(31), self.store, self.states), day(45))

    def test_first_install_and_manual_preview(self):
        self.assertIsNone(self.run_day(1))
        self.assertIsNone(self.run_day(2, "--no-email"))
        self.assertFalse(self.states.load(day(2)).email_sent)
        self.assertEqual(next_due(day(3), self.store, self.states), day(15))
        self.assertIsNone(self.run_day(14))
        mail = self.run_day(15)
        self.assertIn("4/15 天", mail[1])
        self.assertIn("11 天缺少快照", mail[2])
        self.assertIn("15 天净增 —", mail[2])

    def test_retry_same_day_uses_official_snapshot(self):
        self.previous_email()
        failed = self.run_day(15, ok=False)
        success = self.run_day(15, stars={"other/later": 10})
        self.assertEqual(failed, success)
        self.assertIsNone(self.run_day(15))

    def test_late_retry_does_not_shift_or_mix_periods(self):
        self.previous_email()
        self.save_day(1, {"old/early": 128})
        failed = self.run_day(15, ok=False)
        subject, html, text = self.run_day(16, stars={"next/period": 100})
        self.assertEqual(failed[0], subject)
        self.assertIn("old/early", html)
        self.assertNotIn("next/period", text)
        self.assertEqual(self.states.load(day(16)).digest_end, day(15))
        self.assertIsNone(self.run_day(29))
        self.assertIn("next/period", self.run_day(30)[1])

    def test_partial_growth_case_insensitive_and_ai_input(self):
        self.save_day(0, {"outside/only": 99})
        self.save_day(2, {"Ex/Repo": 20})
        self.save_day(10, {"ex/repo": 420})
        result = build_digest(self.store, day(15), generated_at=moment(15))
        self.assertEqual(len(result.scored), 1)
        repo = result.scored[0]
        self.assertEqual(repo.period.seen_days, 2)
        self.assertAlmostEqual(repo.rising_speed, 50.0)
        facts = build_repo_facts(SimpleNamespace(record=repo.record, scored=repo))
        self.assertNotIn("delta_15d", facts)
        self.assertEqual(facts["observed_delta"], 400)
        self.assertEqual(facts["observed_from"], day(2))
        self.assertEqual(facts["observed_until"], day(10))
        payload = build_summary_payload([repo], [], [], {}, date=day(15))
        self.assertEqual(payload["hot_15d"][0]["seen_days"], 2)
        prompt = build_synthesis_prompt(payload)
        self.assertIn("15 天", prompt)
        self.assertIn(day(1), prompt)
        self.assertNotIn("今日汇总数据", prompt)

    def test_force_run_explicit_override(self):
        self.previous_email()
        self.assertIsNone(self.run_day(2, "--force-run", "--no-email"))
        self.assertIsNotNone(self.run_day(3, "--force-run"))
        self.assertIsNone(self.run_day(15))
        self.assertIsNotNone(self.run_day(18))

    def test_ai_digest_and_cached_retry_with_original_sections(self):
        from github_radar.ai.client import DeepSeekClient
        from github_radar.ai.config import load_ai_config
        from github_radar.ai.pipeline import run_ai_enhancement
        from github_radar.report import ReportContext, ReportSummary, render_html, render_text
        from .ai_helpers import FakeChatSession, FakeReadmeClient, no_sleep
        from .test_ai_pipeline import AI_ENV, SECRET, responder

        self.save_day(1, {"acme/coding-agent": 100})
        self.save_day(15, {"acme/coding-agent": 310})
        digest = build_digest(self.store, day(15), generated_at=moment(15))
        scored = digest.scored
        session = FakeChatSession(responder())
        client = DeepSeekClient(SECRET, model="deepseek-v4-flash", api_base="https://api.deepseek.com",
                                session=session, sleep_func=no_sleep)
        kwargs = dict(config=load_ai_config(AI_ENV), data_dir=self.root, date=day(15),
                      github_client=FakeReadmeClient({"acme/coding-agent": "# A coding agent"}),
                      deepseek_client=client, env=AI_ENV, sleep_func=no_sleep,
                      now_iso=moment(15).isoformat())
        ai = run_ai_enhancement(scored, scored, scored, **kwargs)
        self.assertTrue(ai.synthesis_available)
        self.assertTrue(ai.for_you)
        again = run_ai_enhancement(scored, scored, scored, **kwargs)
        self.assertTrue(again.reused)
        ctx = ReportContext(ReportSummary(date=day(15), period_days=2), scored, scored, ai=ai)
        for body in (render_text(ctx), render_html(ctx)):
            for label in ("本期 GitHub 技术信号", "本期主线", "下期关注", "For You", "Hot 15 Days",
                          "Rising", "AI 使用情况", "预估本期费用"):
                self.assertIn(label, body)
            self.assertNotIn("今日 GitHub 技术信号", body)
