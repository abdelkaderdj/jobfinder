import json
import os
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("GROQ_API_KEY", "validation-dummy-key")
os.environ.setdefault("GMAIL_APP_PASSWORD", "validation-dummy-password")
os.environ.setdefault("GMAIL_ADDRESS", "validation@example.org")
os.environ.setdefault("JOBFINDER_CANDIDATE_PROFILE", "validation profile")
os.environ.setdefault("JOBFINDER_CANDIDATE_NAME", "Validation User")

os.environ["TELEGRAM_BOT_TOKEN"] = "test-token"
os.environ["TELEGRAM_BOT_CHAT_ID"] = "12345"

from telegram_control import TelegramJobBot, event_key, main_menu_keyboard, now_local
from cloud_runner import (
    clear_expired_ai_provider_retry_window,
    provider_cooldown_remaining_seconds,
    record_ai_provider_cooldown,
    record_ai_provider_status,
    require_ai_provider,
)
import auto_jobfinder_cloud as processor
from auto_jobfinder_cloud import log_job_result_safely


class FakeProcessor:
    def __init__(self, status="sent"):
        self.status = status
        self.calls = []
        self.manual_calls = []

    def send_approved_review(self, item):
        self.calls.append(item)
        return {"status": self.status}

    def send_manually_approved_review(self, item):
        self.manual_calls.append(item)
        record = item.get("record") or {}
        if record.get("analysis_fallback"):
            raise RuntimeError("An extraction-fallback card cannot be submitted")
        if not (
            record.get("contact_scope_matched") is True
            or record.get("global_application_email") is True
        ):
            raise RuntimeError("The email recipient is not safely associated with this position")
        if len(record.get("emails") or []) != 1:
            raise RuntimeError("A single unambiguous email recipient is required")
        if not record.get("cv") or not (
            record.get("application_job_title") or record.get("job_title")
        ):
            raise RuntimeError("The selected CV or job title is unavailable")
        return {"status": self.status}

    def process_post(self, post, manual_apply=False):
        self.manual_calls.append((post, manual_apply))
        return True


def sample_event(decision="REVIEW"):
    record = {
        "source": "rcrdz1",
        "message_id": 77,
        "channel": "rcrdz1",
        "job_title": "Technicien de Maintenance",
        "application_job_title": "Technicien de Maintenance",
        "company": "Test Company",
        "location": "Oran",
        "decision": decision,
        "score": 75,
        "reason": "Test reason",
        "emails": ["jobs@example.org"],
        "cv": "/tmp/cv_ats_fr.pdf",
        "location_status": "allowed_local",
        "contact_scope_matched": True,
        "sent": False,
        "job_duplicate": False,
    }
    return {
        "post": {
            "source": "rcrdz1",
            "message_id": 77,
            "text": "Technicien de Maintenance — Oran — jobs@example.org",
        },
        "record": record,
        "job": {"job_title": "Technicien de Maintenance", "company": "Test Company"},
        "advertisement": "Technicien de Maintenance — Oran — jobs@example.org",
    }


class TelegramControlTests(unittest.TestCase):
    def build_bot(self, processor=None, allow_review_actions=True):
        bot = TelegramJobBot(
            {}, processor or FakeProcessor(), lambda _reason: None,
            allow_review_actions=allow_review_actions,
        )
        sent_messages = []
        bot._send_message = lambda chat, text, keyboard=None: (
            sent_messages.append((str(chat), text, keyboard)) or {"message_id": 42}
        )
        bot._answer_callback = lambda *args, **kwargs: None
        bot._edit_message = lambda *args, **kwargs: None
        return bot, sent_messages

    def test_start_displays_persistent_arabic_main_menu(self):
        bot, sent = self.build_bot()
        bot._handle_message({
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 12345},
            "text": "/start",
        })
        self.assertEqual(len(sent), 1)
        self.assertIn("مرحبًا بك في JobFinder", sent[0][1])
        keyboard = sent[0][2]
        self.assertTrue(keyboard["one_time_keyboard"])
        self.assertNotIn("is_persistent", keyboard)
        self.assertTrue(keyboard["resize_keyboard"])
        labels = [button["text"] for row in keyboard["keyboard"] for button in row]
        self.assertIn("📥 المراجعات المعلقة", labels)
        self.assertIn("📨 التقديم على عرض أختاره", labels)
        self.assertIn("📨 طلبات اليوم", labels)
        self.assertIn("📊 ملخص اليوم", labels)
        self.assertIn("📡 حالة النظام", labels)
        self.assertNotIn("▶️ استئناف", labels)

    def test_main_menu_keyboard_uses_single_state_aware_toggle_action(self):
        active = [button["text"] for row in main_menu_keyboard(False)["keyboard"] for button in row]
        paused = [button["text"] for row in main_menu_keyboard(True)["keyboard"] for button in row]
        self.assertIn("⏯ تشغيل/إيقاف", active)
        self.assertIn("⏯ تشغيل/إيقاف", paused)
        for labels in (active, paused):
            self.assertNotIn("⏸ إيقاف مؤقت", labels)
            self.assertNotIn("▶️ استئناف", labels)

    def test_toggle_menu_button_switches_saved_runtime_state(self):
        bot, sent = self.build_bot()
        message = {
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 12345},
            "text": "⏯ تشغيل/إيقاف",
        }
        bot._handle_message(message)
        self.assertTrue(bot.state["paused"])
        self.assertIn("أوقفت معالجة الإعلانات", sent[-1][1])
        bot._handle_message(message)
        self.assertFalse(bot.state["paused"])
        self.assertIn("استؤنفت معالجة الإعلانات", sent[-1][1])

    def test_sent_today_lists_only_records_with_todays_algeria_timestamp(self):
        bot, sent = self.build_bot()
        today = now_local().date().isoformat()
        bot.state["sent_applications_jsonl"] = "\n".join([
            json.dumps({
                "key": "today",
                "sent_at": f"{today}T10:45:00+01:00",
                "application_job_title": "Technicien de Maintenance",
                "company": "Today Company",
                "location": "Oran",
                "email": "today@example.org",
                "cv": "/runner/cvs/cv_ats_fr.pdf",
            }),
            json.dumps({
                "key": "old",
                "sent_at": "2020-01-01T10:45:00+01:00",
                "application_job_title": "Old Job",
                "company": "Old Company",
            }),
            json.dumps({
                "key": "legacy",
                "application_job_title": "Legacy Job",
            }),
        ])
        bot._handle_message({
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 12345},
            "text": "/sent",
        })
        self.assertEqual(len(sent), 1)
        self.assertIn("Technicien de Maintenance", sent[0][1])
        self.assertIn("Today Company", sent[0][1])
        self.assertNotIn("Old Job", sent[0][1])
        self.assertNotIn("Legacy Job", sent[0][1])
        self.assertIn("سجلات إرسال قديمة بلا توقيت محفوظ؛ ليست طلبات اليوم", sent[0][1])

    def test_sent_shows_legacy_undated_records_when_no_dated_records_exist(self):
        bot, sent = self.build_bot()
        bot.state["sent_applications_jsonl"] = json.dumps({
            "key": "legacy",
            "application_job_title": "Legacy Job",
            "company": "Legacy Company",
        })
        bot._handle_message({
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 12345},
            "text": "/sent",
        })
        self.assertEqual(len(sent), 1)
        self.assertIn("لا توجد طلبات مسجلة اليوم بوقت إرسال محفوظ", sent[0][1])
        self.assertIn("سجلات إرسال قديمة بلا توقيت: 1", sent[0][1])
        self.assertIn("محفوظة فقط لمنع تكرار التقديم", sent[0][1])
        self.assertNotIn("Legacy Job", sent[0][1])
        self.assertNotIn("Legacy Company", sent[0][1])
        self.assertNotIn("أول سجلات قديمة", sent[0][1])
        self.assertNotIn("تُعرض أول 5 سجلات", sent[0][1])

    def test_daily_summary_distinguishes_reviews_and_manual_rejections(self):
        bot, sent = self.build_bot()
        today = now_local().date().isoformat()
        bot.state["daily_stats"] = {
            "date": today,
            "analyzed": 155,
            "sent": 0,
            "review": 4,
            "rejected": 151,
            "manual_rejected": 4,
            "duplicates": 0,
            "send_failed": 0,
            "manual_rejections_reconciled": True,
        }
        bot._handle_message({
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 12345},
            "text": "/today",
        })
        report = sent[-1][1]
        self.assertIn("الوظائف التي جرى تقييمها اليوم: 155", report)
        self.assertIn("مراجعات جديدة اليوم: 4", report)
        self.assertIn("المرفوضة تلقائيًا اليوم: 151", report)
        self.assertIn("مراجعات رُفضت يدويًا اليوم: 4", report)
        self.assertNotIn("ملاحظة:", report)
        self.assertNotIn("الرفض اليدوي يُحسب منفصلًا", report)
        self.assertNotIn("السجلات القديمة بلا توقيت لا تُنسب", report)

    def test_start_dashboard_displays_key_metrics_and_persistent_menu(self):
        bot, sent = self.build_bot()
        bot._handle_message({
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 12345},
            "text": "/start",
        })
        self.assertEqual(len(sent), 1)
        self.assertIn("لوحة التحكم", sent[0][1])
        self.assertIn("المراجعات المعلقة", sent[0][1])
        self.assertIn("طلبات مسجلة اليوم", sent[0][1])
        self.assertIn("سجلات إرسال قديمة بلا توقيت", sent[0][1])
        self.assertTrue(sent[0][2]["one_time_keyboard"])

    def test_main_menu_button_routes_to_status_command(self):
        bot, sent = self.build_bot()
        bot._handle_message({
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 12345},
            "text": "📡 حالة النظام",
        })
        self.assertEqual(len(sent), 1)
        self.assertIn("حالة JobFinder", sent[0][1])
        self.assertIsNone(sent[0][2])

    def test_manual_apply_menu_command_explains_direct_submission(self):
        bot, sent = self.build_bot()
        bot._handle_message({
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 12345},
            "text": "/manual_apply",
        })
        self.assertEqual(len(sent), 1)
        self.assertIn("أرسل نص الإعلان مباشرة", sent[0][1])
        self.assertIn("تشابه اسم الشركة والمسمى وحده لا يعني أن العرض مكرر", sent[0][1])

    def test_plain_owner_message_is_processed_as_manual_application(self):
        fake = FakeProcessor()
        bot, _sent = self.build_bot(fake)
        ad = "EURL Example recrute un Technicien de maintenance — jobs@example.org"
        bot._handle_message({
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 12345},
            "message_id": 991,
            "text": ad,
        })
        self.assertEqual(len(fake.manual_calls), 1)
        post, manual_apply = fake.manual_calls[0]
        self.assertTrue(manual_apply)
        self.assertTrue(post["manual_submission"])
        self.assertEqual(post["message_id"], "991")
        self.assertEqual(post["text"], ad)

    def test_webhook_manual_job_event_preserves_forwarded_origin_identity(self):
        fake = FakeProcessor()
        bot, _sent = self.build_bot(fake)
        bot.handle_webhook_event({
            "update_type": "manual_job",
            "chat_id": "12345",
            "user_id": "12345",
            "message_id": "23226",
            "source": "rcrdz1",
            "message_text": "Technicien de maintenance — jobs@example.org",
        })
        self.assertEqual(len(fake.manual_calls), 1)
        post, manual_apply = fake.manual_calls[0]
        self.assertTrue(manual_apply)
        self.assertEqual(post["source"], "rcrdz1")
        self.assertEqual(post["message_id"], "23226")

    def test_normalized_arabic_and_french_unrelated_titles_are_rejected(self):
        excluded_titles = (
            "أستاذ",
            "أساتذة",
            "كيميائي",
            "كهربائي",
            "تقني صيانة كهربائية",
            "صيانة طائرات",
            "Magasinier",
            "أمين مخزن",
            "المخازن",
        )
        for title in excluded_titles:
            with self.subTest(title=title):
                final, reason = processor.enforce_candidate_fit_rule(
                    {"job_title": title, "score": 95},
                    "APPLY",
                    title,
                    cv_match_score=95,
                )
                self.assertEqual(final, "REJECT", reason)
                self.assertIn("خارج المسارات المتفق عليها", reason)

    def test_mechanical_maintenance_titles_remain_eligible_after_arabic_exclusion_fix(self):
        eligible_titles = (
            "تقني صيانة ميكانيكية",
            "فني صيانة ميكانيكية",
            "Technicien de maintenance mécanique",
        )
        for title in eligible_titles:
            with self.subTest(title=title):
                final, reason = processor.enforce_candidate_fit_rule(
                    {"job_title": title, "score": 75},
                    "REVIEW",
                    title,
                    cv_match_score=65,
                )
                self.assertNotEqual(final, "REJECT", reason)

    def test_candidate_fit_gate_rejects_low_score_and_unrelated_roles(self):
        cases = [
            ({"job_title": "Agent de sécurité", "score": 0}, "REVIEW", "REJECT"),
            ({"job_title": "Spécialiste en toxicologie", "score": 60}, "REVIEW", "REJECT"),
            ({"job_title": "Commercial(e)", "score": 91}, "APPLY", "REJECT"),
            # A broad generalist role is not auto-applied or hard-rejected by title alone.
            ({"job_title": "Agents Polyvalents", "score": 10}, "REJECT", "REVIEW"),
        ]
        for job, decision, expected in cases:
            with self.subTest(job=job["job_title"]):
                final, reason = processor.enforce_candidate_fit_rule(job, decision)
                self.assertEqual(final, expected)
                self.assertTrue(reason)

    def test_borderline_cnc_rejection_without_explicit_requirement_becomes_review(self):
        job = {
            "job_title": "Opérateur de Machine CNC",
            "score": 30,
            "reason": (
                "The role requires professional experience or training in CNC "
                "machining, which the candidate lacks."
            ),
        }
        advertisement = (
            "Recrutement: Opérateur de Machine CNC. "
            "Envoyez votre CV à jobs@example.org."
        )

        final, reason = processor.enforce_candidate_fit_rule(
            job, "REJECT", advertisement
        )

        self.assertEqual(final, "REVIEW")
        self.assertIn("مراجعة بشرية", reason)
        self.assertIn("مراجعة بشرية", reason)

    def test_experience_range_parser_preserves_lower_endpoint_in_english_french_and_arabic(self):
        cases = (
            ("Experience required: between 2 and 5 years.", 2),
            ("Expérience professionnelle obligatoire : entre 2 et 5 ans.", 2),
            ("Expérience exigée : de 2 à 5 ans.", 2),
            ("الخبرة المطلوبة: من 2 إلى 5 سنوات.", 2),
            ("الخبرة المطلوبة: ما بين 2 و5 سنوات.", 2),
            ("خبرة مهنية لا تقل عن ٤ سنوات.", 4),
        )
        for advertisement, expected in cases:
            with self.subTest(advertisement=advertisement):
                self.assertEqual(
                    processor._experience_requirement_years(advertisement),
                    expected,
                )

    def test_experience_upper_bounds_are_not_misread_as_minimum_requirements(self):
        advertisements = (
            "Experience up to 5 years.",
            "Expérience professionnelle jusqu'à 5 ans.",
            "الخبرة حتى 5 سنوات.",
            "5 years maximum experience.",
        )
        for advertisement in advertisements:
            with self.subTest(advertisement=advertisement):
                self.assertIsNone(
                    processor._experience_requirement_years(advertisement)
                )
                self.assertTrue(
                    processor._advertisement_has_experience_upper_bound(advertisement)
                )

    def test_two_year_experience_requirement_does_not_block_experience_only_application(self):
        job = {
            "job_title": "Opérateur de Machine CNC",
            "score": 30,
            "reason": (
                "The role requires professional experience in CNC machining "
                "and the candidate lacks it."
            ),
        }
        advertisement = (
            "Recrutement: Opérateur de Machine CNC. "
            "Expérience professionnelle obligatoire, minimum 2 ans en usinage CNC."
        )

        self.assertEqual(processor._experience_requirement_years(advertisement), 2)
        self.assertFalse(
            processor._advertisement_explicitly_requires_missing_qualification(job, advertisement)
        )
        final, reason = processor.enforce_candidate_fit_rule(
            job, "REJECT", advertisement, cv_match_score=40
        )

        self.assertEqual(final, "APPLY")
        self.assertIn("تجاوز شرط الخبرة", reason)

    def test_relevant_role_with_low_score_is_manual_review_not_auto_rejection(self):
        job = {
            "job_title": "Technicien de maintenance",
            "score": 25,
            "reason": "The candidate's experience is not confirmed.",
        }

        final, reason = processor.enforce_candidate_fit_rule(
            job, "APPLY", "Technicien de maintenance — Oran."
        )

        self.assertEqual(final, "REVIEW")
        self.assertTrue(reason)

    def test_low_scoring_local_agent_polyvalent_goes_to_manual_review(self):
        job = {
            "job_title": "Agents polyvalents",
            "application_title_fr": "Agents polyvalents",
            "application_title_en": "Multi-purpose workers",
            "score": 10,
            "reason": "Low relevance to the candidate's primary discipline.",
            "location": "Mostaganem",
        }
        ad = (
            "SARL BMD recrute des agents polyvalents pour son usine de biscuits. "
            "Lieu de travail: Vallée des Jardins, Dabdaba, Mostaganem. "
            "Candidatures par email."
        )
        final, reason = processor.enforce_candidate_fit_rule(
            job, "REJECT", ad, cv_match_score=0
        )
        self.assertEqual(final, "REVIEW")
        self.assertIn("منصب عام متعدد المهام", reason)

        final, location_status, _location_reason = processor.enforce_location_rule(
            job, final, ad, section_verified=True
        )
        self.assertEqual(final, "REVIEW")
        self.assertEqual(location_status, "allowed_local")

    def test_generalist_manual_review_does_not_override_out_of_area_location(self):
        job = {
            "job_title": "Agent polyvalent",
            "application_title_fr": "Agent polyvalent",
            "score": 10,
            "location": "Blida",
            "accommodation_provided": "unknown",
        }
        final, _reason = processor.enforce_candidate_fit_rule(
            job, "REJECT", "Agent polyvalent.", cv_match_score=0
        )
        self.assertEqual(final, "REVIEW")
        final, status, _location_reason = processor.enforce_location_rule(
            job, final, "Agent polyvalent. Work location: Blida.",
            section_verified=True,
        )
        self.assertEqual(final, "REJECT")
        self.assertEqual(status, "rejected_location")

    def test_agent_de_conditionnement_is_hard_rejected_not_sent_to_production_review(self):
        job = {
            "job_title": "Agent de conditionnement",
            "application_title_fr": "Agent de conditionnement",
            "application_title_en": "Production Worker",
            "score": 10,
            "reason": "This is a production role and needs review.",
        }
        final, reason = processor.enforce_candidate_fit_rule(
            job,
            "REVIEW",
            "Agent de conditionnement; packing and packaging line work.",
            cv_match_score=0,
        )
        self.assertEqual(final, "REJECT")
        self.assertIn("تخصصها خارج المسارات", reason)

    def test_plural_engineer_title_is_rejected_before_four_year_review_rule(self):
        job = {
            "job_title": "Ingénieurs techniques - Bureau technique",
            "application_title_fr": "Ingénieurs techniques - Bureau technique",
            "application_title_en": "Technical Office Engineers",
            "score": 0,
            "reason": "The role requires 4 years of experience.",
        }
        final, reason = processor.enforce_candidate_fit_rule(
            job,
            "REVIEW",
            "Ingénieurs techniques - Bureau technique. Expérience minimale: 4 ans.",
            cv_match_score=0,
        )
        self.assertEqual(final, "REJECT")
        self.assertIn("Licence/Bac+3", reason)

    def test_administrative_writing_trainer_with_zero_cv_match_is_rejected(self):
        job = {
            "job_title": "Formateur en techniques de rédaction administrative et professionnelle",
            "application_title_fr": "Formateur en techniques de rédaction administrative et professionnelle",
            "score": 10,
            "reason": "The role may be technical; needs review.",
        }
        final, reason = processor.enforce_candidate_fit_rule(
            job,
            "REVIEW",
            "Training, administrative writing, professional French and teaching skills.",
            cv_match_score=0,
        )
        self.assertEqual(final, "REJECT")
        self.assertIn("تخصصها خارج المسارات", reason)

    def test_low_ai_and_low_cv_match_cannot_survive_as_generic_review(self):
        final, reason = processor.enforce_candidate_fit_rule(
            {"job_title": "Technicien", "score": 10, "reason": "Potential technical role."},
            "REVIEW",
            "A generic technician role with no position-specific tasks.",
            cv_match_score=0,
        )
        self.assertEqual(final, "REJECT")
        self.assertIn("درجة AI منخفضة جدًا", reason)

    def test_work_location_fallback_uses_employer_hiring_intro_not_transport_pickups(self):
        ad = (
            "شركة في حي الفحص الاربعاء تبحث عن عمال في المناصب التالية\n"
            "توفر النقل صوالحي مفتاح الكاليتوس براقي بوفاريك سيدي موسى بوعينان"
        )
        location = processor.infer_explicit_work_location(ad)
        self.assertEqual(location, "حي الفحص الاربعاء")
        # Transport pickup municipalities must not replace the worksite or count as housing.
        self.assertEqual(
            processor.infer_explicit_work_location("توفر النقل من بوفاريك وبوعينان"),
            "",
        )
        final, status, _reason = processor.enforce_location_rule(
            {"location": location, "accommodation_provided": "unknown"},
            "REVIEW",
            ad,
            section_verified=True,
        )
        self.assertEqual(final, "REJECT")
        self.assertEqual(status, "rejected_location")

    def test_senior_technical_role_remains_rejected(self):
        final, _reason = processor.enforce_candidate_fit_rule(
            {
                "job_title": "Chef d'atelier tuyauterie",
                "score": 20,
                "reason": "The candidate lacks leadership experience.",
            },
            "REJECT",
            "Recrutement: Chef d'atelier tuyauterie.",
        )

        self.assertEqual(final, "REJECT")

    def test_cv_keyword_match_scores_mechanical_maintenance_at_least_thirty(self):
        score, groups = processor.calculate_candidate_cv_match(
            {"job_title": "Technicien de maintenance"},
            "Maintenance des équipements, pompes centrifuges, systèmes fluides et plans techniques.",
        )
        self.assertGreaterEqual(score, 30)
        self.assertIn("industrial_maintenance", groups)
        self.assertIn("pumps_fluids_hydraulics", groups)

        final, reason = processor.enforce_candidate_fit_rule(
            {
                "job_title": "Technicien de maintenance",
                "score": 5,
                "reason": "Professional experience is not confirmed.",
            },
            "REJECT",
            "Poste de technicien de maintenance des équipements.",
            cv_match_score=score,
        )
        self.assertEqual(final, "APPLY")
        self.assertIn("خبرة", reason)

    def test_fuel_station_pompiste_does_not_match_industrial_pump_skill_group(self):
        job = {
            "job_title": "Pompiste Encaisseur",
            "score": 10,
        }
        advertisement = (
            "Station-service; distribution de carburant; encaissement des paiements; "
            "service aux clients."
        )

        score, groups = processor.calculate_candidate_cv_match(job, advertisement)
        self.assertEqual(score, 0)
        self.assertEqual(groups, [])

        decision, _reason = processor.enforce_candidate_fit_rule(
            job, "REVIEW", advertisement, cv_match_score=score
        )
        self.assertEqual(decision, "REJECT")

        pump_job = {"job_title": "Technicien des pompes"}
        pump_advertisement = (
            "Maintenance des pompes centrifuges et des circuits hydrauliques."
        )
        pump_score, pump_groups = processor.calculate_candidate_cv_match(
            pump_job, pump_advertisement
        )
        self.assertGreaterEqual(pump_score, 30)
        self.assertIn("pumps_fluids_hydraulics", pump_groups)

    def test_engineer_maintenance_title_can_be_reviewed_when_ad_explicitly_accepts_licence(self):
        advertisement = """🔸 هندسة صيانة (Maintenance)
✅ شروط التوظيف :
حاملو شهادة ليسانس في أحد التخصصات المذكورة.
القبول ممكن حتى بدون خبرة مهنية (sans expérience).
📍 مكان العمل : oran
📩 للمهتمين، يُرجى إرسال السيرة الذاتية
Kaader5881@gmail.com
"""
        job = {
            "job_title": "Ingénieur Maintenance",
            "application_title_fr": "Ingénieur Maintenance",
            "application_title_en": "Maintenance Engineer",
            "score": 0,
            "reason": "The title suggests an engineer role; the candidate has no professional experience.",
        }
        score, groups = processor.calculate_candidate_cv_match(job, advertisement)
        self.assertGreaterEqual(score, 30)
        self.assertIn("industrial_maintenance", groups)
        self.assertTrue(processor._advertisement_explicitly_accepts_licence_bac3(advertisement))

        final, reason = processor.enforce_candidate_fit_rule(
            job, "REJECT", advertisement, cv_match_score=score
        )
        self.assertEqual(final, "REVIEW")
        self.assertTrue(reason or final == "REVIEW")

    def test_multirole_maintenance_electronics_quality_titles_map_to_their_own_blocks(self):
        advertisement = """🔹 إعلان توظيف – مهندسين إلكترونيك / صيانة / مراقبة الجودة
🔸 هندسة إلكترونية (Électronique)
🔸 هندسة صيانة (Maintenance)
🔸 مراقبة الجودة (Contrôle Qualité)
✅ شروط التوظيف :
حاملو شهادة ليسانس في أحد التخصصات المذكورة.
القبول ممكن حتى بدون خبرة مهنية (sans expérience).
الجدية والانضباط في العمل.
📍 مكان العمل : oran
📩 للمهتمين، يُرجى إرسال السيرة الذاتية
Kaader5881@gmail.com
"""
        electronics = {
            "job_title": "Ingénieur électronique",
            "application_title_fr": "Ingénieur électronique",
            "application_title_en": "Electronics Engineer",
        }
        maintenance = {
            "job_title": "Ingénieur Maintenance",
            "application_title_fr": "Ingénieur Maintenance",
            "application_title_en": "Maintenance Engineer",
        }
        quality = {
            "job_title": "Contrôle Qualité",
            "application_title_fr": "Contrôle Qualité",
            "application_title_en": "Quality Control",
        }
        jobs = [electronics, maintenance, quality]
        for job in jobs:
            with self.subTest(role=job["job_title"]):
                scoped, matched, _reason = processor.resolve_job_position_scope(
                    job, advertisement, jobs
                )
                self.assertTrue(matched)
                self.assertIn("حاملو شهادة ليسانس", scoped)
                self.assertIn("sans expérience", scoped)

        maintenance_text, matched, _reason = processor.resolve_job_position_scope(
            maintenance, advertisement, jobs
        )
        self.assertTrue(matched)
        self.assertTrue(processor._advertisement_explicitly_accepts_licence_bac3(maintenance_text))

    def test_engineer_title_is_rejected_even_when_mechanical_keywords_overlap(self):
        titles = [
            "Ingénieur Électromécanique",
            "Ingénieur Génie Mécanique",
            "Ingénieur Génie Civil",
            "Ingénieur Électricité",
            "Ingénieur Irrigation et Hydraulique",
            "Ingénieur HSE",
            "Aircraft Maintenance Engineer",
        ]
        for title in titles:
            with self.subTest(title=title):
                score, groups = processor.calculate_candidate_cv_match(
                    {"job_title": title},
                    "Maintenance, pumps, fluids, hydraulics, industrial equipment, energy.",
                )
                self.assertEqual(score, 0)
                self.assertEqual(groups, [])
                final, reason = processor.enforce_candidate_fit_rule(
                    {"job_title": title, "score": 80},
                    "REVIEW",
                    "Diplôme Licence/Bac+3 en génie mécanique.",
                )
                self.assertEqual(final, "REJECT")
                self.assertIn("Licence/Bac+3", reason)

    def test_engineer_maintenance_title_is_reviewed_when_licence_is_explicitly_accepted_and_bac5_is_not_required(self):
        job = {
            "job_title": "Ingénieur Maintenance Mécanique",
            "score": 15,
            "reason": "The candidate may fit the role, but the job title needs manual review.",
        }
        advertisement = (
            "Offre d'emploi: Ingénieur Maintenance Mécanique. "
            "Diplôme: Licence / Bac+3 accepté. Bac+5 non requis. "
            "Missions: maintenance préventive des pompes et compresseurs."
        )
        self.assertTrue(processor._advertisement_explicitly_accepts_licence_bac3(advertisement))
        self.assertFalse(processor._advertisement_explicitly_requires_missing_qualification(job, advertisement))
        cv_score, _groups = processor.calculate_candidate_cv_match(job, advertisement)
        self.assertGreaterEqual(cv_score, 30)
        final, _reason = processor.enforce_candidate_fit_rule(
            job, "REJECT", advertisement, cv_match_score=cv_score
        )
        self.assertEqual(final, "REVIEW")

    def test_refrigeration_and_thermal_roles_match_mechanical_energy_studies(self):
        titles = (
            "Technicien supérieur en froid",
            "Frigoriste débutant",
            "Technicien thermique",
            "Refrigeration Technician",
        )
        ad = (
            "Licence en Génie Mécanique et Énergétique. "
            "Connaissances académiques en thermodynamique et transfert de chaleur. "
            "Débutant accepté; stage pratique, formation ou test technique acceptés. "
            "Missions: maintenance des installations frigorifiques."
        )
        for title in titles:
            with self.subTest(title=title):
                job = {
                    "job_title": title,
                    "score": 15,
                    "reason": "The candidate lacks professional experience.",
                }
                cv_score, groups = processor.calculate_candidate_cv_match(job, ad)
                self.assertGreaterEqual(cv_score, 30)
                final, _reason = processor.enforce_candidate_fit_rule(
                    job, "REJECT", ad, cv_match_score=cv_score
                )
                self.assertEqual(final, "APPLY")

    def test_refrigeration_roles_with_explicit_unmet_minimum_experience_still_follow_experience_gate(self):
        ad = (
            "Technicien supérieur en froid. Expérience professionnelle minimum: 5 ans. "
            "Missions: maintenance des installations frigorifiques."
        )
        job = {
            "job_title": "Technicien supérieur en froid",
            "score": 85,
            "reason": "Candidate matches thermal and mechanical duties.",
        }
        cv_score, _groups = processor.calculate_candidate_cv_match(job, ad)
        final, reason = processor.enforce_candidate_fit_rule(
            job, "APPLY", ad, cv_match_score=cv_score
        )
        self.assertEqual(final, "REJECT")
        self.assertIn("5 سنوات خبرة", reason)
        self.assertIn("4 سنوات", reason)

    def test_chiali_operator_qualification_lines_are_not_recovered_as_job_titles(self):
        ad = (
            "🚨 مجموعة Chiali تعلن عن توظيف مشغلَين اثنين (02 Opérateurs) "
            "في الكهرباء والسباكة والتدفئة – ولاية سيدي بلعباس\n"
            "🔹 مشغل تقني (02 Opérateurs)\n"
            "📍 مكان الإقامة والعمل: ولاية سيدي بلعباس (Sidi Bel Abbès).\n"
            "📝 البروفايل والشروط المطلوبة (Profil recherché) :\n"
            "🎓 التكوين والشهادة:\n"
            "الحيازة على شهادة تقني (Technicien) أو تقني سامٍ "
            "(TS - Technicien Supérieur) في إحدى التخصصات التالية:\n"
            "كهربائي (Électricien).\n"
            "سباك ومصلح أجهزة التدفئة (Plombier chauffagiste).\n"
            "📩 طريقة التقديم (How to Apply) :\n"
            "إرسال السيرة الذاتية CV عبر nabil.mrabent@groupe-chiali.com"
        )
        titles = processor.extract_compact_listed_role_titles(ad)
        # Only one actual post title appears before the candidate-profile section.
        # Electrician and plumber are listed as qualification specialities, not
        # three independent vacancies and certainly not "Technicien Maintenance".
        self.assertEqual(titles, [])
        recovered, count = processor._recover_missing_compact_list_roles(titles, [])
        self.assertEqual(count, 0)
        self.assertEqual(recovered, [])

    def test_application_title_never_fabricates_technicien_maintenance_from_arabic_role(self):
        # In the Bayat Catering list, "رئيس فريق صيانة" is a leadership title.
        # If the French title cannot be cleaned, preserve the source title rather
        # than silently displaying "Technicien Maintenance".
        job = {
            "job_title": "رئيس فريق صيانة",
            "application_title_fr": "رئيس فريق صيانة",
            "application_title_en": "رئيس فريق صيانة",
        }
        application_title = processor.get_application_job_title(job, "fr")
        self.assertEqual(application_title, "رئيس فريق صيانة")
        self.assertNotEqual(application_title, "Technicien Maintenance")
        self.assertTrue(processor._is_senior_role_title(processor.normalize_text(application_title)))

        final, reason = processor.enforce_candidate_fit_rule(
            job,
            "REVIEW",
            "رئيس فريق صيانة. Hassi Messaoud.",
            cv_match_score=0,
        )
        self.assertEqual(final, "REJECT")
        self.assertIn("إشرافي/قيادي", reason)

    def test_application_title_without_any_source_is_marked_unconfirmed(self):
        self.assertEqual(
            processor.get_application_job_title({}, "fr"),
            "Intitulé du poste non confirmé",
        )
        self.assertEqual(
            processor.get_application_job_title({}, "en"),
            "Job title not confirmed",
        )

    def test_recovered_compact_titles_have_no_fabricated_ai_score(self):
        recovered, count = processor._recover_missing_compact_list_roles(
            ["Technicien supérieur en froid"],
            [],
        )
        self.assertEqual(count, 1)
        self.assertIsNone(recovered[0]["score"])
        self.assertEqual(recovered[0]["decision"], "REVIEW")

    def test_arabic_numbered_maintenance_notice_recovers_all_fourteen_role_groups(self):
        ad = (
            "🚨 عرض توظيف | 30 منصبًا في قطاع الصناعات الغذائية – تيبازة\n"
            "📌 المناصب المطلوبة:\n"
            "🔹 الأمن والصحة والبيئة (HSE):\n"
            "• 02 مشرفين HSE\n"
            "• 01 عون HSE\n"
            "• 01 عون مراقبة بالفيديو\n"
            "🔹 الصيانة (Maintenance):\n"
            "• 01 مسؤول صيانة\n"
            "• 08 مهندسين وتقنيين في الصيانة\n"
            "🔹 الطرق والعمليات (Méthodes & Process):\n"
            "• 03 مهندسي عمليات (Process)\n"
            "• 02 مهندسين في الطرق (Méthodes)\n"
            "🔹 الموارد البشرية (RH):\n"
            "• 01 مسؤول موارد بشرية\n"
            "🔹 المخزون واللوجستيك (Stock & Logistique):\n"
            "• 02 مسيّري مخزون\n"
            "• سائقا رافعة شوكية (Caristes)\n"
            "🔹 الإنتاج والجودة (Production & Qualité):\n"
            "• 01 مسؤول إنتاج\n"
            "• 01 مراقب جودة\n"
            "🔹 المرافق التقنية (Utilités):\n"
            "• 03 أعوان تشغيل\n"
            "🔹 الاستقبال (Accueil):\n"
            "• 02 موظفي استقبال\n"
        )
        titles = processor.extract_compact_listed_role_titles(ad)
        self.assertEqual(len(titles), 14)
        self.assertTrue(any("مهندسين وتقنيين في الصيانة" in title for title in titles))
        self.assertTrue(any("مشرفين HSE" in title for title in titles))
        self.assertTrue(any("موظفي استقبال" in title for title in titles))

    def test_explicit_global_application_email_can_be_recovered_when_position_scope_is_ambiguous(self):
        ad = (
            "عرض توظيف: 30 منصبًا في الصناعات الغذائية.\n"
            "الصيانة: 01 مسؤول صيانة و08 مهندسين وتقنيين في الصيانة.\n"
            "طريقة التقديم:\n"
            "إرسال السيرة الذاتية حصريًا عبر البريد الإلكتروني التالي:\n"
            "ciberodz@gmail.com\n"
            "خدمات RECRUTEMENT DZ: إعداد السير الذاتية ATS."
        )
        self.assertEqual(
            processor.extract_explicit_global_application_emails(ad),
            ["ciberodz@gmail.com"],
        )
        ambiguous = ad.replace(
            "ciberodz@gmail.com",
            "ciberodz@gmail.com and another@example.org",
        )
        self.assertEqual(processor.extract_explicit_global_application_emails(ambiguous), [])
        non_global = ad.replace(
            "إرسال السيرة الذاتية حصريًا عبر البريد الإلكتروني التالي:",
            "يمكنكم التواصل عند الحاجة عبر:",
        )
        self.assertEqual(processor.extract_explicit_global_application_emails(non_global), [])

    def test_sinohydro_arabic_plural_operator_titles_are_recovered_with_company_and_location(self):
        ad = (
            "🚨 إعلان توظيف | SINOHYDRO SCL\n"
            "تعلن الشركة الصينية 🇨🇳\n"
            "SINOHYDRO Corporation Limited\n"
            "(SCL)\n"
            "عن توظيف 12 عاملًا مؤهلًا للعمل ضمن مشروع مصفاة حاسي مسعود.\n"
            "📌 المناصب المطلوبة:\n"
            "🔹 04 مشغلي شاحنات الرافعة (Boom Truck Operators).\n"
            "🔹 02 مشغلي الرافعات الشوكية (Forklift Operators).\n"
            "🔹 02 مشغلي الجرافات الحفارة (Backhoe Loader Operators).\n"
            "🔹 02 مشغلي منصات رفع الأفراد (Manlift Operators).\n"
            "🔹 02 مشغلي شاحنات المياه (Water Truck Operators).\n"
            "☑️ شروط التوظيف:\n"
            "- شهادة أو دبلوم معتمد وساري المفعول.\n"
            "- خبرة مهنية لا تقل عن 3 سنوات في المجال.\n"
            "📍 مكان العمل: حاسي مسعود – مشروع المصفاة.\n"
            "📩 طريقة التقديم: إرسال السيرة الذاتية عبر البريد الإلكتروني:\n"
            "Arabihadjer557@gmail.com"
        )
        titles = processor.extract_compact_listed_role_titles(ad)
        self.assertEqual(len(titles), 5)
        self.assertTrue(all("مشغلي" in title for title in titles))

        recovered, count = processor._recover_missing_compact_list_roles(titles, [], ad)
        self.assertEqual(count, 5)
        self.assertEqual(len(recovered), 5)
        self.assertEqual(recovered[0]["job_title"], "مشغلي شاحنات الرافعة")
        self.assertTrue(all(job["company"] == "SINOHYDRO Corporation Limited" for job in recovered))
        self.assertEqual(processor.infer_explicit_work_location(ad), "حاسي مسعود – مشروع المصفاة")
        self.assertTrue(all(job["score"] is None for job in recovered))
        self.assertTrue(all(job["decision"] == "REVIEW" for job in recovered))

    def test_unparsed_vacancy_fallback_keeps_explicit_company_and_work_location(self):
        ad = (
            "تعلن الشركة الصينية 🇨🇳\n"
            "SINOHYDRO Corporation Limited\n"
            "عرض توظيف ضمن مشروع مصفاة حاسي مسعود.\n"
            "مكان العمل: حاسي مسعود – مشروع المصفاة.\n"
            "إرسال السيرة الذاتية إلى Arabihadjer557@gmail.com"
        )
        events = []
        with (
            patch.object(processor, "save_result"),
            patch.object(processor, "JOB_EVENT_CALLBACK", new=events.append),
            patch.object(processor, "JOB_DECISION_AUDIT_CALLBACK", new=None),
        ):
            ok = processor.emit_unparsed_vacancy_review(
                {"source": "rcrdz1", "channel": "rcrdz1", "message_id": 23229},
                ad,
            )

        self.assertTrue(ok)
        self.assertEqual(len(events), 1)
        record = events[0]["record"]
        self.assertEqual(record["company"], "SINOHYDRO Corporation Limited")
        self.assertEqual(record["location"], "حاسي مسعود – مشروع المصفاة")
        self.assertIsNone(record["score"])
        self.assertFalse(record["sent"])

    def test_compact_cvdzjobs_role_list_recovers_all_twelve_titles(self):
        ad = (
            "الصيانة والتقنية : (Maintenance & Technique)\n"
            "Chef d'équipe technique.\n"
            "Chef d'équipe maintenance.\n"
            "Gestionnaire de matériel.\n"
            "Gestionnaire de patrimoine.\n"
            "Acheteur technique.\n"
            "Responsable de fabrication de cabines sahariennes.\n"
            "Électromécanicien.\n"
            "Électricien.\n"
            "Plombier.\n"
            "Soudeur.\n"
            "Peintre.\n"
            "Technicien supérieur en froid."
        )
        titles = processor.extract_compact_listed_role_titles(ad)
        self.assertEqual(len(titles), 12)
        self.assertIn("Technicien supérieur en froid", titles)
        ai_jobs = [{"job_title": "Technicien supérieur en froid", "decision": "APPLY"}]
        full_jobs, recovered_count = processor._recover_missing_compact_list_roles(titles, ai_jobs)
        self.assertEqual(len(full_jobs), 12)
        self.assertEqual(recovered_count, 11)
        self.assertTrue(all(job["decision"] == "REVIEW" for job in full_jobs[1:]))
        self.assertEqual(full_jobs[0]["decision"], "APPLY")

    def test_electrical_and_electromechanical_trades_are_excluded(self):
        titles = [
            "Électricien Industriel",
            "Electrical Technician",
            "Électromécanicien",
            "Ingénieur Électromécanique",
        ]
        for title in titles:
            with self.subTest(title=title):
                final, _reason = processor.enforce_candidate_fit_rule(
                    {"job_title": title, "score": 90},
                    "APPLY",
                    "Maintenance, industrial equipment and pumps.",
                )
                self.assertEqual(final, "REJECT")

    def test_maintenance_technician_review_for_experience_only_is_applied_directly(self):
        job = {
            "job_title": "Technicien de Maintenance",
            "application_title_fr": "Technicien de Maintenance",
            "score": 85,
            "reason": "The candidate lacks previous professional experience.",
        }
        final, reason = processor.enforce_candidate_fit_rule(
            job,
            "REVIEW",
            "Technicien de Maintenance. Previous experience preferred.",
            cv_match_score=55,
        )
        self.assertEqual(final, "APPLY")
        self.assertIn("خبرة", reason)

    def test_production_technician_is_reviewed_not_rejected_or_auto_sent(self):
        titles = (
            "Technicien de production",
            "Production Technician",
            "تقني إنتاج",
        )
        shared_post_text = (
            "Technicien de production. Industrial maintenance, pumps, fluids, "
            "mechanical equipment and maintenance technician vacancies."
        )
        for title in titles:
            with self.subTest(title=title):
                job = {
                    "job_title": title,
                    "application_title_fr": title,
                    "application_title_en": (
                        "Production Technician" if "production" in title.lower() else title
                    ),
                    "score": 95,
                }
                score, groups = processor.calculate_candidate_cv_match(job, shared_post_text)
                self.assertGreater(score, 0)
                # Shared keywords may inform the CV score, but production titles
                # must remain in manual review even with an inflated AI/CV score.
                final, reason = processor.enforce_candidate_fit_rule(
                    job,
                    "APPLY",
                    shared_post_text,
                    cv_match_score=95,
                )
                self.assertEqual(final, "REVIEW")
                self.assertIn("مراجعة يدوية", reason)

    def test_stock_and_laboratory_positions_are_excluded_despite_shared_post_keywords(self):
        for title in ("Gestionnaire des Stocks", "Technologist – Laboratory, Assoc"):
            with self.subTest(title=title):
                score, groups = processor.calculate_candidate_cv_match(
                    {"job_title": title},
                    "Industrial maintenance, pumps, fluids, production and mechanical equipment.",
                )
                self.assertEqual(score, 0)
                self.assertEqual(groups, [])
                final, _reason = processor.enforce_candidate_fit_rule(
                    {"job_title": title, "score": 95},
                    "REVIEW",
                    "Industrial maintenance, pumps, fluids, production and mechanical equipment.",
                )
                self.assertEqual(final, "REJECT")

    def test_arabic_industrial_maintenance_is_relevant_when_experience_is_not_required_or_is_at_most_three_years(self):
        job = {
            "job_title": "الصيانة الصناعية",
            "score": 10,
            "reason": "The candidate lacks professional experience.",
        }
        cv_score, groups = processor.calculate_candidate_cv_match(
            job, "الصيانة الصناعية (Maintenance industrielle)"
        )
        self.assertGreaterEqual(cv_score, 30)
        self.assertIn("industrial_maintenance", groups)

        advertisements = (
            "الصيانة الصناعية (Maintenance industrielle)",
            "الصيانة الصناعية (Maintenance industrielle)\\nشرط أساسي: خبرة 3 سنوات أو أقل",
        )
        for advertisement in advertisements:
            with self.subTest(advertisement=advertisement):
                final, reason = processor.enforce_candidate_fit_rule(
                    job,
                    "REJECT",
                    advertisement,
                    cv_match_score=cv_score,
                )
                self.assertEqual(final, "APPLY")
                self.assertIn("بقية حواجز", reason)

    def test_six_months_experience_requirement_is_waived_if_experience_is_the_only_issue(self):
        title = "Service Operator I – Surface Solutions / Baroid"
        advertisement = (
            "Service Operator I – Surface Solutions / Baroid\\n"
            "المستوى المطلوب: شهادة ثانوية أو ما يعادلها.\\n"
            "الخبرة: 6 أشهر على الأقل في المجال.\\n"
            "تشغيل ومتابعة معدات معالجة سوائل الحفر."
        )
        job = {
            "job_title": title,
            "score": 30,
            "reason": (
                "The position requires at least 6 months of experience in the field, "
                "whereas the candidate has no professional experience."
            ),
        }
        self.assertAlmostEqual(processor._experience_requirement_years(advertisement), 0.5)
        self.assertFalse(
            processor._advertisement_explicitly_requires_missing_qualification(job, advertisement)
        )
        final, reason = processor.enforce_candidate_fit_rule(
            job, "REVIEW", advertisement, cv_match_score=45
        )
        self.assertEqual(final, "APPLY")
        self.assertIn("بقية حواجز", reason)

    def test_halliburton_arabic_role_headings_bind_experience_to_the_correct_position(self):
        advertisement = """إعلان توظيف | Halliburton
المناصب المطلوبة:
1️⃣ مشرف خدمات السمنتة
🔢 الرقم المرجعي: 209555
الخبرة: سنتان على الأقل في منصب Service Supervisor – Cementing II.
2️⃣ مساعد تقني مخبر
🔢 الرقم المرجعي: 211980
الخبرة: 4 سنوات في التكنولوجيا الكيميائية أو الهندسية.
3️⃣ مشغل خدمات – معالجة سوائل الحفر
🔹 تشغيل ومتابعة معدات معالجة سوائل الحفر والمواد الصلبة وإعداد التقارير الفنية.
الخبرة: 6 أشهر على الأقل في المجال.
تنبيه: اختر المنصب الصحيح.
🔹 209555 – Service Supervisor III – Cementing
🔹 211980 – Technologist – Laboratory, Assoc
🔹 211974 – Service Operator I – SS
"""
        supervisor = {
            "job_title": "Service Supervisor III – Cementing",
            "application_title_fr": "Superviseur de services – Cimentation",
            "application_title_en": "Service Supervisor III – Cementing",
        }
        laboratory = {
            "job_title": "Technologist – Laboratory, Assoc",
            "application_title_fr": "Technologue de laboratoire associé",
            "application_title_en": "Technologist – Laboratory, Assoc",
        }
        operator = {
            "job_title": "Service Operator I – Surface Solutions / Baroid",
            "application_title_fr": "Opérateur de services – Traitement des fluides de forage",
            "application_title_en": "Service Operator I – Surface Solutions / Baroid",
        }
        jobs = [supervisor, laboratory, operator]

        supervisor_text, supervisor_ok, _ = processor.resolve_job_position_scope(
            supervisor, advertisement, jobs
        )
        laboratory_text, laboratory_ok, _ = processor.resolve_job_position_scope(
            laboratory, advertisement, jobs
        )
        operator_text, operator_ok, _ = processor.resolve_job_position_scope(
            operator, advertisement, jobs
        )

        self.assertTrue(supervisor_ok)
        self.assertTrue(laboratory_ok)
        self.assertTrue(operator_ok)
        self.assertIn("سنتان على الاقل", processor.normalize_text(supervisor_text))
        self.assertNotIn("4 سنوات", processor.normalize_text(supervisor_text))
        self.assertNotIn("6 اشهر", processor.normalize_text(supervisor_text))
        self.assertIn("4 سنوات", laboratory_text)
        self.assertNotIn("6 اشهر", processor.normalize_text(laboratory_text))
        self.assertIn("6 اشهر على الاقل", processor.normalize_text(operator_text))
        self.assertNotIn("4 سنوات", processor.normalize_text(operator_text))
        operator_job = {
            **operator,
            "score": 30,
            "reason": (
                "The position requires at least 6 months of experience in the field, "
                "whereas the candidate has no professional experience."
            ),
        }
        self.assertFalse(
            processor._advertisement_explicitly_requires_missing_qualification(
                operator_job, operator_text
            )
        )
        final, reason = processor.enforce_candidate_fit_rule(
            operator_job,
            "REVIEW",
            operator_text,
            cv_match_score=45,
        )
        self.assertEqual(final, "APPLY")
        self.assertIn("بقية حواجز", reason)

    def test_shared_global_three_year_experience_footer_applies_to_each_position(self):
        advertisement = """🔴فرص توظيف مميزة – شركة Dsolution (وهران)
✅ الأتمتة والضبط (Automatisme et régulation)
✅ الهندسة الكهربائية (Électrotechnique)
✅ القياس والأجهزة (Mesure et instrumentation)
✅ الصيانة الصناعية (Maintenance industrielle)
✅ الكهروميكانيك (Électromécanique)
📍 مكان العمل: ولاية وهران
📌 شرط أساسي: خبرة 3 سنوات او اقل
📧 إرسال السيرة الذاتية إلى:
Kaader5881@gmail.com
"""
        jobs = [
            {"job_title": "Automatisme et régulation"},
            {"job_title": "Électrotechnique"},
            {"job_title": "Mesure et instrumentation"},
            {"job_title": "Maintenance industrielle"},
            {"job_title": "Électromécanique"},
        ]

        for job in jobs:
            with self.subTest(role=job["job_title"]):
                scoped_text, matched, _reason = processor.resolve_job_position_scope(
                    job, advertisement, jobs
                )
                self.assertTrue(matched)
                self.assertIn("خبرة 3 سنوات او اقل", scoped_text)
                self.assertEqual(
                    processor._experience_requirement_policy(scoped_text),
                    (3, "waive_experience"),
                )

        # The relevant mechanical-maintenance role must no longer be rejected
        # solely because the shared three-year condition sat in the post footer.
        maintenance = jobs[3]
        maintenance_text, matched, _reason = processor.resolve_job_position_scope(
            maintenance, advertisement, jobs
        )
        self.assertTrue(matched)
        maintenance_job = {
            **maintenance,
            "score": 45,
            "reason": (
                "The role requires experience in industrial maintenance, "
                "which the candidate lacks."
            ),
        }
        cv_match_score, _matched_groups = processor.calculate_candidate_cv_match(
            maintenance_job, maintenance_text
        )
        final, reason = processor.enforce_candidate_fit_rule(
            maintenance_job,
            "REJECT",
            maintenance_text,
            cv_match_score=cv_match_score,
        )
        self.assertEqual(final, "APPLY")
        self.assertIn("تجاوز شرط الخبرة", reason)

    def test_arabic_batelec_maintenance_title_does_not_borrow_stock_manager_experience(self):
        advertisement = """SARL BATELEC – plusieurs postes
1️⃣ Opérateur de Ligne
Missions: conduite de ligne, contrôle qualité, nettoyage et maintenance de premier niveau.
Niveau: CAP/BEP ou bac professionnel technique.
Expérience: débutant accepté.
2️⃣ Gestionnaire des Stocks
Missions: inventaire et gestion du stock.
Expérience pratique de 2 à 5 ans en logistique.
3️⃣ تقني صيانة
"""
        operator = {
            "job_title": "Opérateur de Ligne",
            "application_title_fr": "Opérateur de Ligne",
        }
        stock = {
            "job_title": "Gestionnaire des Stocks",
            "application_title_fr": "Gestionnaire des Stocks",
        }
        maintenance = {
            "job_title": "Technicien Maintenance",
            "application_title_fr": "Technicien Maintenance",
        }
        jobs = [operator, stock, maintenance]
        maintenance_text, matched, _ = processor.resolve_job_position_scope(
            maintenance, advertisement, jobs
        )
        self.assertTrue(matched)
        self.assertIn("تقني صيانة", processor.normalize_text(maintenance_text))
        self.assertNotIn("2 a 5 ans", processor.normalize_text(maintenance_text))
        self.assertFalse(
            processor._advertisement_explicitly_requires_missing_qualification(
                maintenance, maintenance_text
            )
        )

    def test_range_two_to_five_uses_lower_minimum_two_years_for_policy(self):
        advertisement = (
            "Technicien Maintenance\\n"
            "Expérience pratique de 2 à 5 ans dans un environnement industriel."
        )
        self.assertEqual(processor._experience_requirement_years(advertisement), 2)
        self.assertEqual(
            processor._experience_requirement_policy(advertisement),
            (2, "waive_experience"),
        )
        self.assertFalse(
            processor._advertisement_explicitly_requires_missing_qualification(
                {"job_title": "Technicien Maintenance"}, advertisement
            )
        )

    def test_combined_ad_resolves_position_blocks_without_borrowing_other_job_experience(self):
        advertisement = """SARL BATELEC – recrutement de plusieurs postes
1️⃣ Opérateur de Ligne
Missions: conduite de ligne, contrôle qualité, nettoyage et maintenance de premier niveau.
Niveau: CAP/BEP ou bac professionnel technique.
Expérience: débutant accepté.
2️⃣ Gestionnaire des Stocks
Missions: inventaire et gestion du stock.
Expérience pratique de 2 à 5 ans en logistique.
3️⃣ Technicien Maintenance
"""
        operator = {
            "job_title": "Opérateur de Ligne",
            "application_title_fr": "Opérateur de Ligne",
        }
        stocks = {
            "job_title": "Gestionnaire des Stocks",
            "application_title_fr": "Gestionnaire des Stocks",
        }
        maintenance = {
            "job_title": "Technicien Maintenance",
            "application_title_fr": "Technicien Maintenance",
        }
        jobs = [operator, stocks, maintenance]
        op_text, op_ok, _ = processor.resolve_job_position_scope(operator, advertisement, jobs)
        stock_text, stock_ok, _ = processor.resolve_job_position_scope(stocks, advertisement, jobs)
        maint_text, maint_ok, _ = processor.resolve_job_position_scope(maintenance, advertisement, jobs)

        self.assertTrue(op_ok)
        self.assertTrue(stock_ok)
        self.assertTrue(maint_ok)
        self.assertIn("debutant accepte", processor.normalize_text(op_text))
        self.assertNotIn("2 a 5 ans", processor.normalize_text(op_text))
        self.assertIn("2 a 5 ans", processor.normalize_text(stock_text))
        self.assertNotIn("2 a 5 ans", processor.normalize_text(maint_text))
        self.assertFalse(
            processor._advertisement_explicitly_requires_missing_qualification(
                maintenance, maint_text
            )
        )

    def test_experience_thresholds_follow_owner_rule_through_four_years(self):
        cases = [
            ("Minimum 3 years of professional experience in mechanical maintenance.", 3, "waive_experience"),
            ("Expérience professionnelle obligatoire de 4 ans en maintenance mécanique.", 4, "waive_experience"),
            ("At least 5 years of experience in mechanical maintenance.", 5, "reject"),
            ("الخبرة: 3 سنوات على الأقل في الصيانة الميكانيكية.", 3, "waive_experience"),
            ("الخبرة المطلوبة: 4 سنوات في الصيانة الميكانيكية.", 4, "waive_experience"),
            ("خبرة مهنية لا تقل عن 6 أشهر في الصيانة.", 0.5, "waive_experience"),
        ]
        for advertisement, expected_years, expected_policy in cases:
            with self.subTest(advertisement=advertisement):
                years, policy = processor._experience_requirement_policy(advertisement)
                self.assertEqual(years, expected_years)
                self.assertEqual(policy, expected_policy)

    def test_four_year_minimum_does_not_block_an_otherwise_matching_maintenance_application(self):
        job = {
            "job_title": "Technicien de maintenance",
            "score": 70,
            "reason": "The candidate lacks professional experience.",
        }
        advertisement = (
            "Technicien de maintenance. Expérience professionnelle minimum: 4 ans. "
            "Missions: maintenance mécanique des pompes et équipements."
        )
        decision, reason = processor.enforce_candidate_fit_rule(
            job, "REJECT", advertisement, cv_match_score=45
        )
        self.assertEqual(decision, "APPLY")
        self.assertIn("تجاوز شرط الخبرة", reason)

    def test_unquantified_mandatory_experience_requires_review_not_automatic_rejection(self):
        job = {
            "job_title": "Technicien de maintenance",
            "score": 75,
            "reason": "The employer requires professional experience but gives no number.",
        }
        advertisement = (
            "Technicien de maintenance. Expérience professionnelle obligatoire. "
            "Missions: maintenance mécanique des pompes et équipements."
        )
        self.assertTrue(
            processor._advertisement_has_unquantified_mandatory_experience(advertisement)
        )
        decision, reason = processor.enforce_candidate_fit_rule(
            job, "APPLY", advertisement, cv_match_score=45
        )
        self.assertEqual(decision, "REVIEW")
        self.assertIn("لم يحدد عدد السنوات", reason)

    def test_optional_five_year_experience_is_not_a_mandatory_minimum(self):
        advertisement = (
            "Technicien de maintenance. Expérience souhaitée: 5 ans. "
            "La connaissance des pompes est un atout."
        )
        self.assertIsNone(processor._experience_requirement_years(advertisement))
        self.assertEqual(processor._experience_requirement_policy(advertisement), (None, None))
        self.assertFalse(
            processor._advertisement_has_unquantified_mandatory_experience(advertisement)
        )

    def test_experience_upper_bounds_are_not_misread_as_minimums(self):
        cases = [
            "Technicien de maintenance. Expérience exigée: 4 ans maximum.",
            "Maintenance technician. Up to 3 years of professional experience.",
            "Mechanical maintenance. Experience: no more than 4 years.",
            "الصيانة الميكانيكية. الخبرة: 4 سنوات كحد أقصى.",
            "Maintenance mécanique. Expérience: 3 ans au maximum.",
        ]
        for advertisement in cases:
            with self.subTest(advertisement=advertisement):
                years, policy = processor._experience_requirement_policy(advertisement)
                self.assertIsNone(years)
                self.assertIsNone(policy)

        job = {
            "job_title": "Technicien Maintenance Mécanique",
            "score": 15,
            "reason": "The candidate lacks professional experience.",
        }
        advertisement = (
            "Offre de recrutement: Technicien Maintenance Mécanique. "
            "Expérience exigée: 4 ans maximum. "
            "Maintenance préventive des pompes et moteurs."
        )
        self.assertTrue(processor._advertisement_has_experience_upper_bound(advertisement))
        self.assertFalse(processor._advertisement_explicitly_requires_missing_qualification(job, advertisement))
        final, reason = processor.enforce_candidate_fit_rule(
            job, "REJECT", advertisement, cv_match_score=60
        )
        self.assertEqual(final, "APPLY", reason)
        self.assertIn("بقية حواجز", reason)
    
    def test_more_than_four_years_is_hard_rejected_for_relevant_roles(self):
        job = {
            "job_title": "Technicien de maintenance",
            "score": 85,
            "reason": "Strong technical match, but the role requires 5 years of experience.",
        }
        final, reason = processor.enforce_candidate_fit_rule(
            job,
            "REVIEW",
            "Technicien de maintenance. Minimum 5 years of professional experience.",
            cv_match_score=60,
        )
        self.assertEqual(final, "REJECT", reason)
        self.assertIn("5", reason)
        self.assertIn("4", reason)

    def test_four_year_minimum_is_not_an_experience_only_blocker(self):
        job = {
            "job_title": "Technicien de maintenance",
            "score": 85,
            "reason": "Strong technical match, but the role requires 4 years of experience.",
        }
        final, reason = processor.enforce_candidate_fit_rule(
            job,
            "REJECT",
            "Technicien de maintenance. Minimum 4 years of professional experience.",
            cv_match_score=60,
        )
        self.assertEqual(final, "APPLY")
        self.assertIn("تم تجاوز شرط الخبرة", reason)

    def test_three_year_experience_waiver_does_not_override_degree_mismatch(self):
        job = {
            "job_title": "Technicien de maintenance",
            "score": 85,
            "reason": "The candidate lacks an engineering degree and the required 3 years of experience.",
        }
        final, _reason = processor.enforce_candidate_fit_rule(
            job,
            "REJECT",
            "Technicien de maintenance. Master degree required. Minimum 3 years of experience.",
            cv_match_score=60,
        )
        self.assertEqual(final, "REJECT")

    def test_experience_waiver_does_not_override_missing_training(self):
        job = {
            "job_title": "Opérateur de Machine CNC",
            "score": 30,
            "reason": (
                "The role requires professional experience or training in CNC machining, "
                "which the candidate lacks."
            ),
        }
        final, _reason = processor.enforce_candidate_fit_rule(
            job,
            "REJECT",
            "Opérateur de Machine CNC. Minimum 2 years of professional experience.",
            cv_match_score=40,
        )
        self.assertEqual(final, "REVIEW")

    def test_experience_waiver_does_not_override_unrelated_reason(self):
        job = {
            "job_title": "Technicien de maintenance",
            "score": 25,
            "reason": "The candidate has no experience and the required electrical certification is missing.",
        }
        final, _reason = processor.enforce_candidate_fit_rule(
            job,
            "REJECT",
            "Technicien de maintenance. Minimum 2 years of professional experience.",
            cv_match_score=60,
        )
        self.assertEqual(final, "REVIEW")

    def test_no_experience_required_must_not_be_treated_as_a_hard_mismatch(self):
        self.assertFalse(
            processor._advertisement_explicitly_requires_missing_qualification(
                {
                    "job_title": "Junior Maintenance Technician",
                    "reason": "The candidate has no professional experience.",
                },
                "Débutant accepté. Aucune expérience professionnelle exigée.",
            )
        )

    def test_unrelated_mandatory_licence_does_not_make_at_ex_a_hard_mismatch(self):
        self.assertFalse(
            processor._advertisement_explicitly_requires_missing_qualification(
                {
                    "job_title": "Technicien de maintenance",
                    "reason": "ATEX is not listed in the CV.",
                },
                "Expérience appréciée. Certification ATEX souhaitée; permis de conduire obligatoire.",
            )
        )

    def test_licence_requirement_is_not_mistaken_for_missing_engineer_degree(self):
        self.assertFalse(
            processor._advertisement_explicitly_requires_missing_qualification(
                {
                    "job_title": "Technicien mécanique",
                    "reason": "The model says a qualification is missing.",
                },
                "Licence/Bac+3 en génie mécanique obligatoire.",
            )
        )

    def test_explicit_master_or_engineer_state_diploma_is_a_hard_mismatch(self):
        self.assertTrue(
            processor._advertisement_explicitly_requires_missing_qualification(
                {
                    "job_title": "Ingénieur en mécanique",
                    "reason": "The candidate has only Licence/Bac+3.",
                },
                "Diplôme d'ingénieur d'État ou Master/Bac+5 obligatoire.",
            )
        )

    def test_unspecified_experience_is_not_a_hard_mismatch(self):
        self.assertFalse(
            processor._advertisement_explicitly_requires_missing_qualification(
                {
                    "job_title": "Technicien de maintenance",
                    "reason": "Professional experience could not be verified.",
                },
                "Recrutement d'un technicien de maintenance industrielle.",
            )
        )

    def test_residency_wording_is_not_employer_provided_housing(self):
        advertisement = (
            "Poste basé à Alger. Candidats résidant dans la wilaya d'Alger exigés."
        )
        self.assertIsNone(processor.accommodation_signal_in_text(advertisement))
        self.assertEqual(
            processor.scoped_accommodation_value(
                {"accommodation_provided": "true"},
                advertisement,
                has_multiple_sections=False,
            ),
            "unknown",
        )
        decision, status, _reason = processor.enforce_location_rule(
            {
                "location": "Alger",
                "accommodation_provided": "unknown",
            },
            "APPLY",
            advertisement,
        )
        self.assertEqual(decision, "REJECT")
        self.assertEqual(status, "rejected_location")

    def test_explicitly_provided_housing_allows_other_algerian_location(self):
        advertisement = "Poste à Alger; logement fourni et pris en charge par l'employeur."
        self.assertTrue(processor.accommodation_signal_in_text(advertisement))
        housing = processor.scoped_accommodation_value(
            {"accommodation_provided": "unknown"},
            advertisement,
            has_multiple_sections=False,
        )
        self.assertEqual(housing, "true")
        decision, status, _reason = processor.enforce_location_rule(
            {"location": "Alger", "accommodation_provided": housing},
            "REVIEW",
            advertisement,
        )
        self.assertEqual(decision, "REVIEW")
        self.assertEqual(status, "allowed_housing")

    def test_known_saharan_locations_are_recognized_in_latin_and_arabic(self):
        for location in (
            "Tindouf, Algeria",
            "غارا جبيلات - ولاية تندوف",
            "Gara Djebilet, Tindouf",
            "Hassi Tiririne, South Algeria",
            "الجنوب الجزائري",
            "أدرار",
            "بشار",
            "تمنراست",
            "تامنراست",
            "ورقلة",
            "الوادي",
            "غرداية",
            "إليزي",
            "جانت",
            "تيميمون",
            "برج باجي مختار",
            "عين صالح",
            "عين قزام",
            "المنيعة",
            "تقرت",
            "توقرت",
            "حاسي مسعود",
            "حاسي الرمل",
            "عين أميناس",
        ):
            with self.subTest(location=location):
                self.assertEqual(
                    processor.job_location_category({"location": location}),
                    "south",
                )

    def test_known_northern_locations_do_not_match_southern_aliases(self):
        for location in (
            "الجزائر العاصمة",
            "القليعة، ولاية تيبازة",
            "بومرداس",
            "سطيف",
        ):
            with self.subTest(location=location):
                self.assertEqual(
                    processor.job_location_category({"location": location}),
                    "other",
                )

    def test_remote_work_explicitly_based_in_algeria_is_local_eligible(self):
        for location in (
            "Algeria (100% Remote)",
            "الجزائر - عمل عن بعد 100%",
            "100% télétravail depuis l'Algérie",
        ):
            with self.subTest(location=location):
                job = {"location": location, "accommodation_provided": "unknown"}
                self.assertEqual(processor.job_location_category(job), "local")
                final, status, _reason = processor.enforce_location_rule(
                    job, "REVIEW", location
                )
                self.assertEqual(final, "REVIEW")
                self.assertEqual(status, "allowed_local")

    def test_remote_work_without_a_stated_country_is_review_not_rejected(self):
        for location in ("100% remote", "Télétravail", "عمل عن بعد"):
            with self.subTest(location=location):
                job = {"location": location, "accommodation_provided": "unknown"}
                self.assertEqual(processor.job_location_category(job), "unknown")
                final, status, _reason = processor.enforce_location_rule(
                    job, "APPLY", location
                )
                self.assertEqual(final, "REVIEW")
                self.assertEqual(status, "unknown_location")

    def test_algerian_employer_paid_residence_wording_is_detected(self):
        advertisement = "الإقامة والإطعام على عاتق الشركة بالكامل."
        self.assertTrue(processor.accommodation_signal_in_text(advertisement))

    def test_global_benefits_housing_is_shared_with_each_position(self):
        advertisement = """تعلن الشركة عن توظيف:
Technicien de Maintenance
Ouvrier Montage Panneaux PV
مزايا العمل:
الإقامة والإطعام على عاتق الشركة بالكامل.
"""
        jobs = [
            {"job_title": "Technicien de Maintenance"},
            {"job_title": "Ouvrier Montage Panneaux PV"},
        ]
        for job in jobs:
            with self.subTest(title=job["job_title"]):
                scoped, matched, reason = processor.resolve_job_position_scope(
                    job, advertisement, jobs
                )
                self.assertTrue(matched, reason)
                self.assertIn("الإقامة والإطعام على عاتق الشركة بالكامل", scoped)
                self.assertTrue(processor.accommodation_signal_in_text(scoped))

    def test_unscoped_multi_position_tipaza_without_housing_is_hard_rejected(self):
        job = {
            "location": "القليعة، ولاية تيبازة",
            "accommodation_provided": "unknown",
        }
        self.assertEqual(processor.job_location_category(job), "other")

        # This is the regression seen in production: section/title matching can
        # be ambiguous, but it must not override the hard location requirement.
        for original_decision in ("APPLY", "REVIEW"):
            with self.subTest(original_decision=original_decision):
                decision, status, reason = processor.enforce_location_rule(
                    job,
                    original_decision,
                    "",
                    section_verified=False,
                )
                self.assertEqual(decision, "REJECT")
                self.assertEqual(status, "rejected_location")
                self.assertIn("accommodation", reason.lower())

    def test_no_housing_provided_in_french_is_not_a_positive_signal(self):
        self.assertFalse(
            processor.accommodation_signal_in_text(
                "Poste à Alger, aucun logement fourni par l'employeur."
            )
        )
        self.assertFalse(
            processor.accommodation_signal_in_text(
                "Poste à Alger, hébergement non assuré."
            )
        )

    def test_ai_claimed_housing_without_explicit_ad_evidence_is_ignored(self):
        advertisement = "Poste basé à Alger. Résidence exigée pour les candidats."
        housing = processor.scoped_accommodation_value(
            {"accommodation_provided": "true"},
            advertisement,
            has_multiple_sections=False,
        )
        self.assertEqual(housing, "unknown")
        decision, status, _reason = processor.enforce_location_rule(
            {"location": "Alger", "accommodation_provided": housing},
            "APPLY",
            advertisement,
        )
        self.assertEqual(decision, "REJECT")
        self.assertEqual(status, "rejected_location")

    def test_candidate_fit_gate_keeps_strong_mechanical_role(self):
        final, reason = processor.enforce_candidate_fit_rule(
            {"job_title": "Junior Mechanical Maintenance Technician", "score": 75},
            "APPLY",
        )
        self.assertEqual(final, "APPLY")
        self.assertEqual(reason, "")

    def test_senior_application_title_variant_is_hard_rejected_even_if_primary_title_is_generic(self):
        job = {
            # The parser's primary title may be a broad section label, while
            # the localized title shown in the review card names the real role.
            "job_title": "Maintenance & Technique",
            "application_title_fr": "Chef d'équipe technique",
            "application_title_en": "Technical Team Leader",
            "score": 10,
            "reason": "The role is close to the candidate's path.",
        }
        final, reason = processor.enforce_candidate_fit_rule(
            job,
            "REVIEW",
            advertisement=(
                "Bayat Catering — Hassi Messaoud. "
                "Maintenance & Technique: Chef d'équipe technique."
            ),
            cv_match_score=0,
        )
        self.assertEqual(final, "REJECT")
        self.assertIn("قيادي", reason)
        self.assertIn("دون خبرة", reason)

    def test_generic_technician_title_cannot_auto_send(self):
        final, reason = processor.enforce_candidate_fit_rule(
            {"job_title": "Technicien", "score": 75},
            "APPLY",
        )
        self.assertEqual(final, "REVIEW")
        self.assertTrue(reason)

    def test_review_explains_a_global_application_email_without_claiming_it_is_missing(self):
        bot, _sent = TelegramControlTests().build_bot()
        event = sample_event("REVIEW")
        event["record"]["emails"] = ["ciberodz@gmail.com"]
        event["record"]["global_application_email"] = True
        event["record"]["contact_scope_matched"] = False
        event["advertisement"] = (
            "عرض توظيف. طريقة التقديم: إرسال السيرة الذاتية حصريًا عبر البريد الإلكتروني التالي: "
            "ciberodz@gmail.com"
        )
        item = {
            "record": event["record"],
            "advertisement": event["advertisement"],
            "post": event["post"],
            "can_auto_send": False,
        }
        rendered = bot._review_text(item)
        self.assertIn("ciberodz@gmail.com", rendered)
        self.assertIn("بريد التقديم العام المعلن في الإعلان", rendered)
        self.assertIn("عند قبولك يدويًا", rendered)
        self.assertIn("سيرسل JobFinder", rendered)
        self.assertNotIn("تعذّر ربط أيٍّ منها", rendered)

    def test_global_application_email_never_enables_auto_send_when_section_scope_is_unverified(self):
        bot, _sent = self.build_bot()
        event = sample_event("REVIEW")
        record = event["record"]
        record["emails"] = ["ciberodz@gmail.com"]
        record["global_application_email"] = True
        record["contact_scope_matched"] = True
        record["cv"] = "cv_ats_fr.pdf"
        record["location_status"] = "allowed_local"
        bot.on_job_event(event)
        pending = next(iter(bot.state["pending_reviews"].values()))
        self.assertFalse(pending["can_auto_send"])
        self.assertIn("بريد التقديم العام", bot._review_text(pending))

    def test_review_shows_unscoped_ad_emails_without_claiming_no_email_exists(self):
        bot, _sent = self.build_bot()
        event = sample_event("REVIEW")
        event["record"]["emails"] = []
        event["record"]["contact_scope_matched"] = False
        event["advertisement"] = (
            "Technicien de Maintenance Mécanique. "
            "Contacts: hiring-a@example.org and hiring-b@example.org. "
            "Verify which address is linked to the role."
        )
        item = {
            "record": event["record"],
            "advertisement": event["advertisement"],
            "post": event["post"],
            "can_auto_send": False,
        }
        rendered = bot._review_text(item)
        self.assertIn("hiring-a@example.org", rendered)
        self.assertIn("hiring-b@example.org", rendered)
        self.assertIn("تعذّر ربط", rendered)
        self.assertNotIn("لم يُعثر على بريد واضح مرتبط بهذه الوظيفة", rendered)

    def test_manual_accept_keeps_review_pending_when_recipient_is_unscoped(self):
        processor = FakeProcessor()
        bot, sent_messages = self.build_bot(processor)
        event = sample_event("REVIEW")
        event["record"]["emails"] = []
        event["record"]["contact_scope_matched"] = False
        event["advertisement"] = (
            "Technicien de Maintenance Mécanique. "
            "Contacts: hiring-a@example.org and hiring-b@example.org."
        )
        bot.on_job_event(event)
        pending_id = next(iter(bot.state["pending_reviews"]))
        bot._handle_callback({
            "id": "manual-unscoped-emails",
            "from": {"id": 12345},
            "message": {"chat": {"id": 12345}, "message_id": 42},
            "data": f"jf:manual:{pending_id}",
        })
        self.assertEqual(processor.calls, [])
        self.assertEqual(len(processor.manual_calls), 1)
        self.assertIn(pending_id, bot.state["pending_reviews"])
        self.assertNotIn(pending_id, bot.state["review_history"])
        self.assertTrue(any(
            "بقيت البطاقة معلقة" in message
            for _chat, message, _keyboard in sent_messages
        ))

    def test_review_shows_explicit_application_form_url_when_no_email_is_available(self):
        bot, _sent = self.build_bot()
        event = sample_event("REVIEW")
        event["record"]["emails"] = []
        event["record"]["contact_scope_matched"] = True
        ad = (
            "Technicien Maintenance. Les candidatures doivent être déposées "
            "uniquement via le formulaire de recrutement: "
            "https://www.example.com/postuler"
        )
        item = {
            "record": event["record"],
            "advertisement": ad,
            "post": event["post"],
            "can_auto_send": False,
        }
        rendered = bot._review_text(item)
        self.assertIn("https://www.example.com/postuler", rendered)
        self.assertIn("رابط التقديم الظاهر في الإعلان", rendered)
        self.assertIn("لا يوجد بريد مباشر؛ رابط التقديم موجود أدناه", rendered)

    def test_review_is_queued_and_shows_controls(self):
        bot, sent = self.build_bot()
        bot.on_job_event(sample_event())
        self.assertEqual(len(bot.state["pending_reviews"]), 1)
        self.assertEqual(len(sent), 1)
        keyboard = sent[0][2]["inline_keyboard"][0]
        self.assertIn("jf:approve:", keyboard[0]["callback_data"])
        self.assertIn("jf:reject:", keyboard[1]["callback_data"])

    def test_apply_duplicate_increments_daily_duplicate_counter(self):
        bot, _ = self.build_bot()
        event = sample_event("APPLY")
        event["record"]["job_duplicate"] = True
        bot.on_job_event(event)
        stats = bot._today_stats()
        self.assertEqual(stats["analyzed"], 1)
        self.assertEqual(stats["duplicates"], 1)
        self.assertEqual(stats["send_failed"], 0)
        self.assertEqual(stats["sent"], 0)

    def test_same_day_legacy_stats_migrate_five_unclassified_apply_duplicates(self):
        bot, _ = self.build_bot()
        today = now_local().date().isoformat()
        bot.state["daily_stats"] = {
            "date": today,
            "analyzed": 109,
            "sent": 0,
            "review": 9,
            "rejected": 95,
            "send_failed": 0,
        }
        stats = bot._today_stats()
        self.assertEqual(stats["duplicates"], 5)
        self.assertEqual(
            stats["sent"] + stats["review"] + stats["rejected"]
            + stats["send_failed"] + stats["duplicates"],
            stats["analyzed"],
        )

    def test_manual_review_rejection_does_not_inflate_automatic_rejects(self):
        bot, _ = self.build_bot()
        bot.on_job_event(sample_event("REVIEW"))
        pending_id = next(iter(bot.state["pending_reviews"]))
        before = dict(bot._today_stats())
        self.assertEqual(before["analyzed"], 1)
        self.assertEqual(before["review"], 1)
        self.assertEqual(before["rejected"], 0)

        bot._handle_callback({
            "id": "manual-reject-counter",
            "from": {"id": 12345},
            "message": {"chat": {"id": 12345}, "message_id": 42},
            "data": f"jf:reject:{pending_id}",
        })
        stats = bot._today_stats()
        self.assertEqual(stats["analyzed"], 1)
        self.assertEqual(stats["review"], 1)
        self.assertEqual(stats["rejected"], 0)
        self.assertEqual(stats["manual_rejected"], 1)

    def test_legacy_manual_rejections_are_reconciled_once(self):
        bot, _ = self.build_bot()
        today = now_local().date().isoformat()
        timestamp = now_local().isoformat(timespec="seconds")
        bot.state["daily_stats"] = {
            "date": today,
            "analyzed": 155,
            "sent": 0,
            "review": 4,
            "rejected": 155,
            "duplicates": 0,
            "send_failed": 0,
        }
        bot.state["review_history"] = {
            f"manual-{index}": {"status": "rejected", "at": timestamp}
            for index in range(4)
        }

        first = bot._today_stats()
        self.assertEqual(first["analyzed"], 155)
        self.assertEqual(first["review"], 4)
        self.assertEqual(first["rejected"], 151)
        self.assertEqual(first["manual_rejected"], 4)
        self.assertTrue(first["manual_rejections_reconciled"])

        second = bot._today_stats()
        self.assertEqual(second["rejected"], 151)
        self.assertEqual(second["manual_rejected"], 4)

    def test_known_non_job_review_is_dismissed_without_rejection_or_email(self):
        bot, _ = self.build_bot()
        event = sample_event("REVIEW")
        event["post"]["source"] = "ajob58dz"
        event["post"]["message_id"] = 7654
        event["record"]["source"] = "ajob58dz"
        event["record"]["message_id"] = 7654
        bot.on_job_event(event)
        pending_id = next(iter(bot.state["pending_reviews"]))
        edits = []
        bot._edit_message = lambda query, text: edits.append((query, text))

        dismissed = bot.dismiss_non_job_reviews_for_post(
            "ajob58dz",
            7654,
            "تصحيح: هذا المنشور ليس إعلان توظيف.",
        )

        self.assertEqual(dismissed, 1)
        self.assertNotIn(pending_id, bot.state["pending_reviews"])
        self.assertEqual(
            bot.state["review_history"][pending_id]["status"],
            "ignored_non_job",
        )
        self.assertEqual(bot.state.get("rejected_job_history", []), [])
        self.assertEqual(bot._today_stats()["rejected"], 0)
        self.assertEqual(bot._today_stats()["analyzed"], 0)
        self.assertEqual(bot._today_stats()["review"], 0)
        self.assertEqual(len(edits), 1)
        self.assertIn("ليس إعلان توظيف", edits[0][1])

    def test_reject_callback_resolves_review(self):
        bot, _ = self.build_bot()
        bot.on_job_event(sample_event())
        pending_id = next(iter(bot.state["pending_reviews"]))
        bot._handle_callback({
            "id": "callback-1",
            "from": {"id": 12345},
            "message": {"chat": {"id": 12345}, "message_id": 42},
            "data": f"jf:reject:{pending_id}",
        })
        self.assertNotIn(pending_id, bot.state["pending_reviews"])
        self.assertEqual(bot.state["review_history"][pending_id]["status"], "rejected")
        self.assertEqual(len(bot.state["rejected_job_history"]), 1)

    def test_manual_review_accept_sends_cv_and_email_when_location_is_uncertain(self):
        processor = FakeProcessor()
        bot, _sent = self.build_bot(processor)
        event = sample_event("REVIEW")
        event["record"]["location_status"] = "unknown_location"

        rendered = bot._review_text({
            "record": event["record"],
            "can_auto_send": False,
            "advertisement": event["advertisement"],
            "post": event["post"],
        })
        self.assertIn("عند قبولك يدويًا", rendered)
        self.assertIn("jobs@example.org", rendered)
        self.assertIn("تتجاوز عدم اليقين", rendered)

        edits = []
        bot._edit_message = lambda _query, text: edits.append(text)
        bot.on_job_event(event)
        pending_id = next(iter(bot.state["pending_reviews"]))
        self.assertFalse(bot.state["pending_reviews"][pending_id]["can_auto_send"])
        bot._handle_callback({
            "id": "manual-accept-with-email",
            "from": {"id": 12345},
            "message": {"chat": {"id": 12345}, "message_id": 42},
            "data": f"jf:manual:{pending_id}",
        })

        self.assertEqual(processor.calls, [])
        self.assertEqual(len(processor.manual_calls), 1)
        self.assertEqual(bot.state["review_history"][pending_id]["status"], "sent")
        self.assertIn(pending_id, bot.state["review_history"])
        self.assertIn("إرسال السيرة الذاتية ورسالة الترشح", edits[0])
        self.assertIn("jobs@example.org", edits[0])

    def test_previously_rejected_job_is_blocked_across_reposts(self):
        bot, sent = self.build_bot()
        first = sample_event("REVIEW")
        bot.on_job_event(first)
        pending_id = next(iter(bot.state["pending_reviews"]))
        bot._handle_callback({
            "id": "reject-first",
            "from": {"id": 12345},
            "message": {"chat": {"id": 12345}, "message_id": 42},
            "data": f"jf:reject:{pending_id}",
        })

        repost = sample_event("APPLY")
        repost["post"]["message_id"] = 99
        repost["record"]["message_id"] = 99
        reason = bot.pre_send_guard_for_job(
            repost["job"],
            repost["record"]["application_job_title"],
            repost["record"]["emails"],
            repost["post"],
        )
        self.assertIn("سبق رفضها", reason)
        before = len(sent)
        bot.on_job_event(repost)
        self.assertEqual(len(bot.state["pending_reviews"]), 0)
        self.assertEqual(len(sent), before)

    def test_rejection_of_same_title_does_not_block_different_employer_using_shared_inbox(self):
        bot, _sent = self.build_bot()
        first = sample_event("REVIEW")
        bot.on_job_event(first)
        pending_id = next(iter(bot.state["pending_reviews"]))
        bot._handle_callback({
            "id": "reject-company-a",
            "from": {"id": 12345},
            "message": {"chat": {"id": 12345}, "message_id": 42},
            "data": f"jf:reject:{pending_id}",
        })

        repost = sample_event("REVIEW")
        repost["post"]["message_id"] = 99
        repost["record"]["message_id"] = 99
        repost["record"]["company"] = "Different Company"
        repost["job"]["company"] = "Different Company"
        self.assertEqual(
            bot.pre_send_guard_for_job(
                repost["job"],
                repost["record"]["application_job_title"],
                repost["record"]["emails"],
                repost["post"],
            ),
            "",
        )
        bot.on_job_event(repost)
        self.assertEqual(len(bot.state["pending_reviews"]), 1)

    def test_unauthorized_user_cannot_approve(self):
        processor = FakeProcessor()
        bot, _ = self.build_bot(processor)
        bot.on_job_event(sample_event())
        pending_id = next(iter(bot.state["pending_reviews"]))
        bot._handle_callback({
            "id": "callback-2",
            "from": {"id": 99999},
            "message": {"chat": {"id": 12345}, "message_id": 42},
            "data": f"jf:approve:{pending_id}",
        })
        self.assertEqual(processor.calls, [])
        self.assertIn(pending_id, bot.state["pending_reviews"])

    def test_approved_application_is_processed_once_and_resolved(self):
        processor = FakeProcessor("sent")
        bot, _ = self.build_bot(processor)
        bot.on_job_event(sample_event())
        pending_id = next(iter(bot.state["pending_reviews"]))
        bot._handle_callback({
            "id": "callback-3",
            "from": {"id": 12345},
            "message": {"chat": {"id": 12345}, "message_id": 42},
            "data": f"jf:approve:{pending_id}",
        })
        self.assertEqual(len(processor.calls), 1)
        self.assertNotIn(pending_id, bot.state["pending_reviews"])
        self.assertEqual(bot.state["review_history"][pending_id]["status"], "sent")

    def test_public_workflow_logs_redact_job_identity_and_reasons(self):
        output = StringIO()
        record = {
            "job_title": "Highly Private Test Role",
            "application_job_title": "Confidential Application Title",
            "company": "Private Employer Name",
            "location": "Private City Name",
            "location_status": "allowed_local",
            "accommodation_provided": "provided",
            "decision": "REVIEW",
            "original_ai_decision": "APPLY",
            "score": 75,
            "language": "fr",
            "application_language": "fr",
            "application_language_reason": "Private employer instructions",
            "application_cv_language": "fr",
            "cv": "/private/cvs/private-cv.pdf",
            "emails": ["private-contact@example.org"],
            "job_duplicate": False,
            "sent": False,
            "reason": "Private candidate-specific rejection reason",
            "location_reason": "Private location details",
        }
        with redirect_stdout(output):
            log_job_result_safely(record, "Private contact review details")

        rendered = output.getvalue()
        for secret_detail in (
            "Highly Private Test Role",
            "Confidential Application Title",
            "Private Employer Name",
            "Private City Name",
            "private-contact@example.org",
            "Private candidate-specific rejection reason",
            "Private location details",
            "Private contact review details",
        ):
            self.assertNotIn(secret_detail, rendered)
        self.assertIn("DECISION: REVIEW", rendered)
        self.assertIn("SCORE: 75", rendered)
        self.assertIn("SCOPED EMAIL COUNT: 1", rendered)
        self.assertIn("SENT: False", rendered)

    def test_previously_dismissed_non_job_history_reconciles_today_counters_once(self):
        bot, _ = self.build_bot()
        today = now_local().date().isoformat()
        bot.state["review_history"]["old-false-review"] = {
            "status": "ignored_non_job",
            "at": now_local().isoformat(),
            "source": "ajob58dz",
            "message_id": "7654",
        }
        bot.state["daily_stats"] = {
            "date": today,
            "analyzed": 1,
            "sent": 0,
            "review": 1,
            "rejected": 0,
            "manual_rejected": 0,
            "duplicates": 0,
            "send_failed": 0,
            "manual_rejections_reconciled": True,
        }

        first = bot.dismiss_non_job_reviews_for_post(
            "ajob58dz",
            7654,
            "تصحيح: هذا المنشور ليس إعلان توظيف.",
        )
        self.assertEqual(first, 0)
        self.assertEqual(bot.state["daily_stats"]["analyzed"], 0)
        self.assertEqual(bot.state["daily_stats"]["review"], 0)
        self.assertTrue(
            bot.state["review_history"]["old-false-review"]["counters_reconciled"]
        )

        second = bot.dismiss_non_job_reviews_for_post(
            "ajob58dz",
            7654,
            "تصحيح: هذا المنشور ليس إعلان توظيف.",
        )
        self.assertEqual(second, 0)
        self.assertEqual(bot.state["daily_stats"]["analyzed"], 0)
        self.assertEqual(bot.state["daily_stats"]["review"], 0)

    def test_vacancy_signal_detects_french_and_arabic_job_posts(self):
        self.assertTrue(processor.looks_like_vacancy_ad(
            "OFFRE D’EMPLOI — Technicien de Maintenance à Oran"
        ))
        self.assertTrue(processor.looks_like_vacancy_ad(
            "إعلان توظيف: مطلوب تقني صيانة ميكانيكية"
        ))
        self.assertFalse(processor.looks_like_vacancy_ad(
            "Discussion générale sur les transports et la météo"
        ))
        self.assertFalse(processor.looks_like_vacancy_ad("عروض عمل"))
        self.assertFalse(processor.looks_like_vacancy_ad(
            "رايح نحط مجموعه عروض عمل تخص ولايات الشرق والغرب"
        ))


    def test_inline_arabic_single_position_heading_is_recovered_and_grounded(self):
        ad = (
            "📢 إعلان توظيف | منصب موظفة استقبال\n"
            "يعلن معرض تجاري (Showroom) يقع بمنطقة دالي إبراهيم، الشراقة – الجزائر العاصمة، "
            "عن توظيف موظفتين (02) في منصب الاستقبال.\n"
            "📍 مكان العمل:دالي إبراهيم، الشراقة – الجزائر العاصمة.\n"
            "📧 البريد الإلكتروني: mg20005000@gmail.com"
        )

        recovered = processor.recover_explicit_single_position(ad)

        self.assertIsNotNone(recovered)
        self.assertEqual(recovered["job_title"], "موظفة استقبال")
        self.assertEqual(
            recovered["location"],
            "دالي إبراهيم، الشراقة – الجزائر العاصمة",
        )
        self.assertIsNone(recovered["score"])
        self.assertEqual(recovered["decision"], "REVIEW")

        # The model may quote the explicit label together with the exact title.
        labelled_evidence = {
            "job_title": "موظفة استقبال",
            "application_title_fr": "موظفة استقبال",
            "title_evidence": "منصب موظفة استقبال",
        }
        self.assertTrue(
            processor._job_title_evidence_is_grounded(labelled_evidence, ad)
        )

    def test_extraction_fallback_card_displays_recovered_fields_without_unlocking_send(self):
        bot, _sent = self.build_bot()
        event = sample_event("REVIEW")
        event["record"].update({
            "job_title": "موظفة استقبال",
            "application_job_title": "موظفة استقبال",
            "company": "",
            "location": "دالي إبراهيم، الشراقة – الجزائر العاصمة",
            "score": None,
            "analysis_fallback": True,
            "emails": ["mg20005000@gmail.com"],
        })
        event["job"] = {
            "job_title": "موظفة استقبال",
            "company": "",
            "location": "دالي إبراهيم، الشراقة – الجزائر العاصمة",
        }
        event["can_auto_send"] = False

        rendered = bot._review_text(event)

        self.assertIn("💼 الوظيفة: موظفة استقبال", rendered)
        self.assertIn("📍 الموقع: دالي إبراهيم، الشراقة – الجزائر العاصمة", rendered)
        self.assertIn("🏢 الشركة: اسم الشركة غير مذكور في الإعلان", rendered)
        self.assertIn("📊 درجة تقييم AI للعرض: لم تُحتسب بسبب تعذّر الاستخراج", rendered)
        self.assertIn("هذه بطاقة استرداد للمراجعة فقط", rendered)
        self.assertNotIn("القبول سيرسل طلبًا بالبريد", rendered)

    def test_job_title_evidence_rejects_section_heading_and_preserves_real_role(self):
        source_text = (
            "Maintenance & Technique\n"
            "🔹 رئيس فريق صيانة\n"
            "🔹 كهربائي\n"
            "إرسال السيرة الذاتية إلى jobs@example.org"
        )
        fake_section_heading = {
            "job_title": "Technicien Maintenance",
            "title_evidence": "Maintenance & Technique",
        }
        actual_leader_title = {
            "job_title": "رئيس فريق صيانة",
            "title_evidence": "رئيس فريق صيانة",
        }
        self.assertFalse(
            processor._job_title_evidence_is_grounded(fake_section_heading, source_text)
        )
        self.assertTrue(
            processor._job_title_evidence_is_grounded(actual_leader_title, source_text)
        )
        result = {
            "post_type": "actual_vacancy",
            "post_type_evidence": ["رئيس فريق صيانة"],
            "jobs": [fake_section_heading, actual_leader_title],
        }
        self.assertEqual(
            processor._validated_job_records(result, source_text),
            [actual_leader_title],
        )

    def test_grounded_ai_post_classification_ignores_rumour_without_fallback_card(self):
        post_text = (
            "تتداول معلومات حول إمكانية فتح مناصب توظيف جديدة في سوناطراك. "
            "هذه المعلومات غير مؤكدة رسميا ولا يعد هذا المنشور إعلان توظيف رسمي. "
            "يرجى انتظار الإعلانات الرسمية الصادرة عن الشركات. "
            "خدماتنا تشمل إعداد وتحسين السير الذاتية، تواصل معنا عبر واتساب."
        )
        result = {
            "post_type": "unconfirmed_rumour",
            "post_type_evidence": [
                "هذه المعلومات غير مؤكدة رسميا",
                "لا يعد هذا المنشور إعلان توظيف رسمي",
            ],
            "jobs": [],
        }
        self.assertTrue(processor._trusted_non_vacancy_classification(result, post_text))

        post = {"source": "test", "channel": "test", "message_id": 99001, "text": post_text}
        events = []
        with (
            patch.object(processor, "looks_like_unconfirmed_recruitment_rumor", return_value=False),
            patch.object(processor, "looks_like_non_job_service_promotion", return_value=False),
            patch.object(processor, "looks_like_non_job_job_teaser", return_value=False),
            patch.object(processor, "looks_like_non_job_social_post", return_value=False),
            patch.object(processor, "analyze_offer", return_value=result),
            patch.object(processor, "save_result") as save_result,
            patch.object(processor, "JOB_EVENT_CALLBACK", new=events.append),
        ):
            ok = processor.process_post(post)

        self.assertTrue(ok)
        save_result.assert_not_called()
        self.assertEqual(events, [])

    def test_untrusted_ai_non_vacancy_label_is_not_accepted_without_source_evidence(self):
        post_text = "إعلان توظيف: مطلوب تقني صيانة في وهران. أرسل سيرتك الذاتية jobs@example.org."
        result = {
            "post_type": "unconfirmed_rumour",
            "post_type_evidence": ["This post is not a real vacancy."],
            "jobs": [],
        }
        self.assertFalse(processor._trusted_non_vacancy_classification(result, post_text))

    def test_grounded_actual_source_overrides_non_vacancy_label_even_when_jobs_empty(self):
        post_text = (
            "تتداول معلومات غير مؤكدة، لكن شركة Example تعلن عن توظيف تقني صيانة ميكانيكية "
            "في وهران. أرسل سيرتك الذاتية إلى jobs@example.org."
        )
        result = {
            "post_type": "unconfirmed_rumour",
            "post_type_evidence": ["تتداول معلومات غير مؤكدة"],
            "jobs": [],
        }
        self.assertFalse(processor._trusted_non_vacancy_classification(result, post_text))

    def test_grounded_actual_job_title_and_route_override_wrong_non_vacancy_label(self):
        post_text = (
            "تتداول معلومات غير مؤكدة، لكن شركة Example تعلن عن توظيف تقني صيانة ميكانيكية "
            "في وهران. أرسل سيرتك الذاتية إلى jobs@example.org."
        )
        result = {
            "post_type": "unconfirmed_rumour",
            "post_type_evidence": ["تتداول معلومات غير مؤكدة"],
            "jobs": [{
                "job_title": "تقني صيانة ميكانيكية",
                "title_evidence": "تقني صيانة ميكانيكية",
            }],
        }
        self.assertTrue(
            processor._has_grounded_actual_vacancy_signal(post_text, result=result)
        )
        self.assertFalse(processor._trusted_non_vacancy_classification(result, post_text))

    def test_empty_extraction_without_grounded_role_does_not_create_review_card(self):
        post_text = (
            "تنبيه للباحثين عن العمل. تتداول معلومات حول إمكانية فتح مناصب قريبا. "
            "هذه المعلومات غير مؤكدة رسميا ولا يوجد إعلان توظيف رسمي. "
            "يرجى انتظار الإعلانات الرسمية وتحضير السيرة الذاتية."
        )
        post = {"source": "test", "channel": "test", "message_id": 99002, "text": post_text}
        events = []
        with (
            patch.object(processor, "looks_like_unconfirmed_recruitment_rumor", return_value=False),
            patch.object(processor, "looks_like_non_job_service_promotion", return_value=False),
            patch.object(processor, "looks_like_non_job_job_teaser", return_value=False),
            patch.object(processor, "looks_like_non_job_social_post", return_value=False),
            patch.object(processor, "analyze_offer", return_value={"jobs": []}) as analyze,
            patch.object(processor, "save_result") as save_result,
            patch.object(processor, "JOB_EVENT_CALLBACK", new=events.append),
        ):
            ok = processor.process_post(post)

        self.assertTrue(ok)
        analyze.assert_called_once()
        save_result.assert_not_called()
        self.assertEqual(events, [])

    def test_unconfirmed_sonatrach_rumor_with_cv_services_is_ignored_before_ai(self):
        # Regression for @rcrdz1/23066: the post itself explicitly says the
        # information is unconfirmed and not an official recruitment notice;
        # the trailing CV-service advertisement must not create vacancy signals.
        post_text = (
            "📢 تنبيه للباحثين عن العمل في ورقلة والجنوب الجزائري\n"
            "تتداول معلومات حول إمكانية فتح مناصب توظيف جديدة في الشركات الوطنية والبترولية، "
            "بما فيها سوناطراك، مع بداية العام الجديد بإذن الله.\n"
            "📌 نصائح للباحثين عن العمل:\n"
            "✅ تسوية ملف الإقامة عند الحاجة.\n"
            "✅ التسجيل أو تحيين الملف لدى وكالة التشغيل ANEM بورقلة.\n"
            "✅ متابعة عروض العمل الرسمية باستمرار.\n"
            "✅ تحضير سيرة ذاتية احترافية والوثائق المطلوبة مسبقًا.\n"
            "⚠️ ملاحظة مهمة: هذه المعلومات غير مؤكدة رسميًا حتى الآن، "
            "ولا يُعدّ هذا المنشور إعلان توظيف رسميًا. يُرجى انتظار الإعلانات "
            "الصادرة عن الشركات ووكالات التشغيل المعنية.\n"
            "📲 تابعوا قناة RECRUTEMENT DZ لمتابعة عروض العمل داخل الجزائر وخارجها:\n"
            "https://t.me/recrdz1\n"
            "━━━━━━━━━━━━━━━━━━\n"
            "🚀 خدمات RECRUTEMENT DZ\n"
            "☑️ إعداد وتحسين السير الذاتية المتوافقة مع أنظمة ATS.\n"
            "☑️ تصميم السير الذاتية بالفرنسية والإنجليزية.\n"
            "☑️ إعداد رسائل تحفيزية.\n"
            "☑️ المساعدة في التقديم على عروض العمل داخل الجزائر وخارجها."
        )
        self.assertTrue(processor.looks_like_unconfirmed_recruitment_rumor(post_text))
        self.assertTrue(processor.looks_like_non_job_service_promotion(post_text))

        post = {"source": "rcrdz1", "channel": "rcrdz1", "message_id": 23066, "text": post_text}
        events = []
        with (
            patch.object(processor, "analyze_offer") as analyze,
            patch.object(processor, "save_result") as save_result,
            patch.object(processor, "JOB_EVENT_CALLBACK", new=events.append),
            patch.object(processor, "send_application") as send_application,
        ):
            ok = processor.process_post(post)

        self.assertTrue(ok)
        analyze.assert_not_called()
        save_result.assert_not_called()
        send_application.assert_not_called()
        self.assertEqual(events, [])

    def test_unconfirmed_rumor_filter_does_not_hide_specific_job_with_application_route(self):
        actual_job = (
            "معلومات غير مؤكدة رسميا في أول المنشور، لكن إعلان التوظيف التفصيلي "
            "يطلب تقني صيانة ميكانيكية في وهران. أرسل سيرتك الذاتية إلى jobs@example.org."
        )
        self.assertFalse(processor.looks_like_unconfirmed_recruitment_rumor(actual_job))
        self.assertFalse(processor.looks_like_non_job_service_promotion(actual_job))

    def test_upcoming_job_offers_teaser_is_ignored_before_ai_or_review(self):
        # Regression for @rcrdz1/22650: the author promises to post offers later.
        post_text = (
            "الله يبارك، راكم اغلبيتكم جامعيين و من كل ولايات، "
            "شوفو خاوتي خواتاتي، رايح نحط مجموعه عروض عمل، تخص ولايات "
            "الشرق و الغرب و الوسط و الصحراء، نحتاج منكم التفاعل، "
            "كيما راكم تتفاعلو فالتعليقات، جاهزيين شباااب ♥؟"
        )
        self.assertTrue(processor.looks_like_non_job_job_teaser(post_text))
        self.assertFalse(processor.looks_like_vacancy_ad(post_text))

        post = {
            "source": "rcrdz1",
            "channel": "rcrdz1",
            "message_id": 22650,
            "text": post_text,
        }
        events = []
        with (
            patch.object(processor, "analyze_offer") as analyze,
            patch.object(processor, "save_result") as save_result,
            patch.object(processor, "JOB_EVENT_CALLBACK", new=events.append),
            patch.object(processor, "send_application") as send_application,
        ):
            ok = processor.process_post(post)

        self.assertTrue(ok)
        analyze.assert_not_called()
        save_result.assert_not_called()
        send_application.assert_not_called()
        self.assertEqual(events, [])

    def test_obvious_social_migration_post_is_not_sent_to_ai_or_review(self):
        post_text = (
            "عروض عمل\\n"
            "اللهم ☝️ في ليلة الجمعة لنا أصدقاء خرجو في قوارب 🚣الهجرة "
            "يوم الاثنين مازال مابان عليهم والو دعواتكم لهم ربي يسمع "
            "عائلاتهم خبر الخير 🤲"
        )
        self.assertFalse(processor.looks_like_vacancy_ad(post_text))
        self.assertTrue(processor.looks_like_non_job_social_post(post_text))
        self.assertFalse(processor.looks_like_non_job_social_post(
            "إعلان توظيف: مطلوب تقني صيانة ميكانيكية في وهران"
        ))

        post = {
            "source": "ajob58dz",
            "channel": "ajob58dz",
            "message_id": 7654,
            "text": post_text,
        }
        events = []
        with (
            patch.object(processor, "analyze_offer") as analyze,
            patch.object(processor, "save_result") as save_result,
            patch.object(processor, "JOB_EVENT_CALLBACK", new=events.append),
        ):
            ok = processor.process_post(post)

        self.assertTrue(ok)
        analyze.assert_not_called()
        save_result.assert_not_called()
        self.assertEqual(events, [])

    def test_cv_service_promotion_is_ignored_before_ai_or_review(self):
        post_text = (
            "✨ حاب تطوّر من روحك ومن مستواك المهني؟ 💼💵❤️\n"
            "حاب يكون عندك CV احترافي يفتحلك أبواب فرص جديدة؟ 📄🤍\n\n"
            "💡 مع Recrutement DZ، نرافقوك باش تطوّر ملفك المهني "
            "وتقدّم روحك بطريقة احترافية تليق بطموحاتك!\n\n"
            "📲 عندك هدف وحاب تبدأ أول خطوة؟ تواصل معنا عبر WhatsApp "
            "واكتشف خدماتنا! 💬\n\n"
            "Recrutement DZ 💙\n"
            "طوّر من نفسك، واستثمر في مستقبلك! ✨"
        )
        self.assertFalse(processor.looks_like_vacancy_ad(post_text))
        self.assertTrue(processor.looks_like_non_job_service_promotion(post_text))

        post = {
            "source": "rcrdz1",
            "channel": "rcrdz1",
            "message_id": 22606,
            "text": post_text,
        }
        events = []
        with (
            patch.object(processor, "analyze_offer") as analyze,
            patch.object(processor, "save_result") as save_result,
            patch.object(processor, "JOB_EVENT_CALLBACK", new=events.append),
        ):
            ok = processor.process_post(post)

        self.assertTrue(ok)
        analyze.assert_not_called()
        save_result.assert_not_called()
        self.assertEqual(events, [])

    def test_cv_discount_promotion_with_opportunity_slogan_is_not_a_job(self):
        # Regression for @rcrdz1/22642: generic "فرصة عمل أفضل" is marketing,
        # not proof that the publisher is hiring.
        post_text = (
            "📢✨ خبر سار لأعضاء جروب Recrutement DZ! 🎉💼\n\n"
            "❤️ لأن نجاحكم يهمّنا، حضّرنا لكم PROMOTION خاصة وتخفيضات على خدماتنا! 🎁🔥\n\n"
            "🌟 خدماتنا تشمل:\n"
            "📄 إنشاء وتصميم CV professionnel بالفرنسية أو الإنجليزية.\n"
            "☑️ إعداد CV متوافق مع أنظمة الفرز الآلي ATS.\n"
            "✍️ كتابة Lettre de motivation / Cover Letter.\n"
            "🔗 إنشاء وتحسين حساب LinkedIn.\n"
            "💻 المساعدة في إنشاء وتفعيل حسابات Emploitic وLinkedIn.\n"
            "🌍 المساعدة في التقديم على عروض العمل والمنح الدولية.\n"
            "📢 نشر السير الذاتية والمساعدة في الوصول إلى فرص عمل مناسبة.\n\n"
            "🥰 الحمد لله، ثقتكم ورضاكم هما أكبر حافز لينا باش نطوّروا خدماتنا "
            "ونقدّموا لكم الأفضل. شكرًا لكل من اختار Recrutement DZ! ❤️🤝\n\n"
            "🎯 ما تفوّتوش فرصة الاستفادة من التخفيضات!\n\n"
            "📲 للاستفسار وطلب الخدمات، تواصلوا معنا عبر واتساب:\n"
            "📞 0776 837 862\n"
            "💬 ابعثولنا رسالة ونعطوكم تفاصيل البروموسيون والخدمات المناسبة لاحتياجاتكم.\n\n"
            "❤️ Recrutement DZ 🇩🇿 — معكم نحو فرصة عمل أفضل! 🚀"
        )
        self.assertFalse(processor.looks_like_vacancy_ad(post_text))
        self.assertTrue(processor.looks_like_non_job_service_promotion(post_text))

        post = {
            "source": "rcrdz1",
            "channel": "rcrdz1",
            "message_id": 22642,
            "text": post_text,
        }
        events = []
        with (
            patch.object(processor, "analyze_offer") as analyze,
            patch.object(processor, "save_result") as save_result,
            patch.object(processor, "JOB_EVENT_CALLBACK", new=events.append),
            patch.object(processor, "send_application") as send_application,
        ):
            ok = processor.process_post(post)

        self.assertTrue(ok)
        analyze.assert_not_called()
        save_result.assert_not_called()
        send_application.assert_not_called()
        self.assertEqual(events, [])

    def test_service_promotion_filter_does_not_hide_an_actual_job_offer(self):
        actual_job = (
            "Offre d'emploi: Recrutement d'un Technicien de Maintenance "
            "à Oran. Envoyez votre CV pour postuler."
        )
        self.assertFalse(processor.looks_like_non_job_service_promotion(actual_job))

        arabic_actual_job = (
            "فرصة عمل: مطلوب مهندس صيانة في وهران. "
            "أرسل سيرتك الذاتية إلى jobs@example.org."
        )
        self.assertFalse(
            processor.looks_like_non_job_service_promotion(arabic_actual_job)
        )

    def test_appended_personal_service_email_is_excluded_from_job_contact_scope(self):
        advertisement = (
            "📢 Offre d'emploi | إعلان توظيف\n"
            "Entreprise : EURL El Amana Maintenance\n"
            "Lieu de travail : Oran\n"
            "Poste : Technicien de Maintenance Industrielle\n"
            "L'entreprise cherche un technicien de maintenance industrielle à Oran.\n"
            "Candidature : Envoyez votre CV au service recrutement.\n"
            "━━━━━━━━━━━━━━━━━━\n"
            "📌 خدمات شخصية إضافية من صاحب الحساب\n"
            "En parallèle des annonces d'emploi, je propose mes services personnels aux chercheurs d'emploi :\n"
            "Création et amélioration de CV professionnel.\n"
            "Rédaction de lettres de motivation en français et en arabe.\n"
            "Contact services : personal.services@example.org"
        )

        # The combined post remains a real-vacancy post, not a standalone service ad.
        self.assertFalse(processor.looks_like_non_job_service_promotion(advertisement))

        contact_text = processor.strip_appended_service_promotion(advertisement)
        self.assertIn("Technicien de Maintenance Industrielle", contact_text)
        self.assertNotIn("personal.services@example.org", contact_text)

        job = {
            "job_title": "Technicien de Maintenance Industrielle",
            "company": "EURL El Amana Maintenance",
            "location": "Oran",
        }
        sections = processor.split_advertisement_sections(contact_text)
        section_text, matched, _reason = processor.resolve_job_section(
            job, contact_text, sections, total_jobs=1
        )
        self.assertTrue(matched)
        self.assertEqual(processor.extract_emails(section_text), [])

    def test_cv_promotion_footer_after_divider_does_not_steal_job_email(self):
        advertisement = (
            "📢 Offre d'emploi | إعلان توظيف\n"
            "Entreprise : EURL El Amana Maintenance\n"
            "Lieu de travail : Oran\n"
            "Poste : Technicien de Maintenance Industrielle\n"
            "L'entreprise cherche un technicien de maintenance industrielle à Oran.\n"
            "Candidature : envoyer le CV à jobs@example.org\n"
            "━━━━━━━━━━━━━━━━━━\n"
            "📄 حاب/ة تزيد فرصك في التوظيف؟ حضّر CV احترافي مع RECRUTEMENT DZ!\n"
            "☑️ إعداد وتحسين CV متوافق مع ATS\n"
            "☑️ تصميم CV بالفرنسية والإنجليزية\n"
            "☑️ رسائل تحفيزية وMail d’accompagnement\n"
            "Contact services : personal.services@example.org"
        )

        contact_text = processor.strip_appended_service_promotion(advertisement)

        self.assertIn("Technicien de Maintenance Industrielle", contact_text)
        self.assertIn("jobs@example.org", contact_text)
        self.assertNotIn("personal.services@example.org", contact_text)
        sections = processor.split_advertisement_sections(contact_text)
        section_text, matched, _reason = processor.resolve_job_section(
            {
                "job_title": "Technicien de Maintenance Industrielle",
                "company": "EURL El Amana Maintenance",
                "location": "Oran",
            },
            contact_text,
            sections,
            total_jobs=1,
        )
        self.assertTrue(matched)
        self.assertEqual(
            processor.extract_emails(section_text),
            ["jobs@example.org"],
        )

    def test_extraction_fallback_card_is_not_presented_as_confirmed_job(self):
        bot, _sent = self.build_bot()
        event = sample_event("REVIEW")
        event["record"].update({
            "job_title": "إعلان توظيف يحتاج إلى مراجعة يدوية",
            "application_job_title": "إعلان توظيف يحتاج إلى مراجعة يدوية",
            "company": "",
            "location": "",
            "score": None,
            "analysis_fallback": True,
        })
        event["can_auto_send"] = False

        rendered = bot._review_text(event)

        self.assertIn("🟠 تعذّر تحليل إعلان توظيف", rendered)
        self.assertIn("لم يُستخرج المسمى الوظيفي", rendered)
        self.assertIn("اسم الشركة غير مذكور في الإعلان", rendered)
        self.assertIn("لم يُستخرج الموقع", rendered)
        self.assertIn("هذه بطاقة استرداد للمراجعة فقط", rendered)
        self.assertNotIn("القبول سيرسل طلبًا بالبريد", rendered)

    def test_rejecting_one_fallback_card_does_not_hide_later_unparsed_ads(self):
        bot, _sent = self.build_bot()

        def fallback_event(message_id):
            event = sample_event("REVIEW")
            event["post"]["message_id"] = message_id
            event["record"]["message_id"] = message_id
            event["record"].update({
                "job_title": "إعلان توظيف يحتاج إلى مراجعة يدوية",
                "application_job_title": "إعلان توظيف يحتاج إلى مراجعة يدوية",
                "company": "",
                "location": "",
                "emails": ["jobs@example.org"],
                "cv": "",
                "location_status": "unknown_location",
                "contact_scope_matched": False,
                "analysis_fallback": True,
            })
            event["job"] = {
                "job_title": "إعلان توظيف يحتاج إلى مراجعة يدوية",
                "company": "",
                "location": "",
            }
            return event

        bot.on_job_event(fallback_event(100))
        first_pending_id = next(iter(bot.state["pending_reviews"]))
        bot._handle_callback({
            "id": "reject-fallback-1",
            "from": {"id": 12345},
            "message": {"chat": {"id": 12345}, "message_id": 42},
            "data": f"jf:reject:{first_pending_id}",
        })

        second = fallback_event(101)
        bot.on_job_event(second)

        self.assertEqual(second["record"]["decision"], "REVIEW")
        self.assertEqual(len(bot.state["pending_reviews"]), 1)
        remaining = next(iter(bot.state["pending_reviews"].values()))
        self.assertTrue(remaining["record"]["analysis_fallback"])

    def test_extraction_fallback_never_gets_auto_send_button_even_with_complete_fields(self):
        bot, _sent = self.build_bot()
        event = sample_event("REVIEW")
        # Simulate stale/populated fields so the explicit fallback guard is
        # exercised instead of relying on missing CV/location/contact details.
        event["record"]["analysis_fallback"] = True

        bot.on_job_event(event)
        pending_id = next(iter(bot.state["pending_reviews"]))
        item = bot.state["pending_reviews"][pending_id]
        keyboard = bot._review_keyboard(item)
        callback_data = [
            button["callback_data"]
            for row in keyboard["inline_keyboard"]
            for button in row
        ]

        self.assertFalse(item["can_auto_send"])
        self.assertIn(f"jf:manual:{pending_id}", callback_data)
        self.assertNotIn(f"jf:approve:{pending_id}", callback_data)

    def test_empty_ai_extraction_is_retried_and_queued_for_manual_review(self):
        # Only explicit recruitment-like text may use the empty-extraction fallback.
        post = {
            "source": "rcrdz1",
            "channel": "rcrdz1",
            "message_id": 7654,
            "date": "2026-10-15T22:21:14+00:00",
            "text": "إعلان توظيف: Technicien de Maintenance mécanique — Alger. CV: jobs@example.org",
        }
        events = []
        with (
            patch.object(
                processor,
                "analyze_offer",
                side_effect=[{"jobs": []}, {"jobs": []}],
            ) as analyze,
            patch.object(processor, "save_result") as save_result,
            patch.object(processor, "JOB_EVENT_CALLBACK", new=events.append),
            patch.object(processor, "send_application") as send_application,
        ):
            ok = processor.process_post(post)

        self.assertTrue(ok)
        self.assertEqual(analyze.call_count, 2)
        self.assertFalse(analyze.call_args_list[0].kwargs.get("vacancy_rescue", False))
        self.assertTrue(analyze.call_args_list[1].kwargs["vacancy_rescue"])
        save_result.assert_called_once()
        send_application.assert_not_called()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["post"]["message_id"], 7654)
        fallback = events[0]["record"]
        self.assertEqual(fallback["decision"], "REVIEW")
        self.assertEqual(fallback["original_ai_decision"], "REVIEW")
        self.assertIsNone(fallback["score"])
        self.assertFalse(fallback["sent"])
        self.assertFalse(fallback["contact_scope_matched"])
        self.assertEqual(fallback["emails"], ["jobs@example.org"])
        self.assertIn("لن يُرسل أي بريد تلقائي", fallback["reason"])

    def test_provider_rate_limit_during_vacancy_rescue_keeps_post_for_retry(self):
        post = {
            "source": "rcrdz1",
            "channel": "rcrdz1",
            "message_id": 7655,
            "date": "2026-10-19T12:00:00+00:00",
            "text": "إعلان توظيف: Technicien de Maintenance mécanique — Alger. CV: jobs@example.org",
        }
        events = []
        with (
            patch.object(
                processor,
                "analyze_offer",
                side_effect=[
                    {"jobs": []},
                    processor.AIProviderRateLimited(240),
                ],
            ) as analyze,
            patch.object(processor, "save_result") as save_result,
            patch.object(processor, "JOB_EVENT_CALLBACK", new=events.append),
            patch.object(processor, "send_application") as send_application,
        ):
            ok = processor.process_post(post)

        self.assertFalse(ok)
        self.assertEqual(analyze.call_count, 2)
        save_result.assert_not_called()
        send_application.assert_not_called()
        self.assertEqual(events, [])

    def test_event_key_is_stable(self):
        record = sample_event()["record"]
        self.assertEqual(event_key(record), event_key(dict(record)))

    def test_webhook_test_button_edits_message_without_real_job_action(self):
        processor = FakeProcessor()
        bot, _ = self.build_bot(processor)
        edits = []
        bot._edit_message = lambda query, text: edits.append((query, text))
        bot.handle_webhook_event({
            "update_type": "callback",
            "action": "test",
            "pending_id": "accept",
            "chat_id": "12345",
            "user_id": "12345",
            "message_id": "42",
        })
        self.assertEqual(processor.calls, [])
        self.assertTrue(any("نجح اختبار زر القبول" in text for _, text in edits))

    def test_webhook_status_command_replies_to_owner(self):
        bot, sent = self.build_bot()
        bot.handle_webhook_event({
            "update_type": "command",
            "command": "/status",
            "chat_id": "12345",
            "user_id": "12345",
        })
        self.assertTrue(any("حالة JobFinder" in text for _, text, _ in sent))

    def test_webhook_event_rejects_unauthorized_user(self):
        bot, sent = self.build_bot()
        bot.handle_webhook_event({
            "update_type": "command",
            "command": "/status",
            "chat_id": "12345",
            "user_id": "99999",
        })
        self.assertEqual(sent, [])

    def test_empty_callback_id_is_not_answered_twice(self):
        bot, _ = self.build_bot()
        with patch.object(bot, "_api") as api:
            TelegramJobBot._answer_callback(bot, "", "already acknowledged")
        api.assert_not_called()

    def test_test_accept_button_never_calls_email_sender(self):
        processor = FakeProcessor()
        bot, _ = self.build_bot(processor, allow_review_actions=False)
        bot._handle_callback({
            "id": "test-callback-accept",
            "from": {"id": 12345},
            "message": {"chat": {"id": 12345}, "message_id": 42},
            "data": "jf:test:accept",
        })
        self.assertEqual(processor.calls, [])
        self.assertEqual(bot.state["pending_reviews"], {})

    def test_test_reject_button_never_changes_real_review_state(self):
        processor = FakeProcessor()
        bot, _ = self.build_bot(processor, allow_review_actions=False)
        bot._handle_callback({
            "id": "test-callback-reject",
            "from": {"id": 12345},
            "message": {"chat": {"id": 12345}, "message_id": 43},
            "data": "jf:test:reject",
        })
        self.assertEqual(processor.calls, [])
        self.assertEqual(bot.state["pending_reviews"], {})
        self.assertEqual(bot.state["review_history"], {})

    def test_real_approval_is_blocked_in_test_only_mode(self):
        processor = FakeProcessor()
        bot, _ = self.build_bot(processor, allow_review_actions=False)
        bot.state["pending_reviews"]["real-review"] = {
            "id": "real-review",
            "can_auto_send": True,
            "record": {"application_job_title": "Test"},
        }
        bot._handle_callback({
            "id": "test-callback-real",
            "from": {"id": 12345},
            "message": {"chat": {"id": 12345}, "message_id": 44},
            "data": "jf:approve:real-review",
        })
        self.assertEqual(processor.calls, [])
        self.assertIn("real-review", bot.state["pending_reviews"])

    def sample_review_item(self, can_auto_send=True):
        event = sample_event()
        return {
            "id": "review123",
            "can_auto_send": can_auto_send,
            "record": event["record"],
            "job": event["job"],
            "post": event["post"],
            "advertisement": event["advertisement"],
        }

    def test_processor_blocks_unsafe_review_before_any_send(self):
        with self.assertRaisesRegex(RuntimeError, "not safe"):
            processor.send_approved_review(self.sample_review_item(False))

    def test_manual_review_sender_overrides_uncertain_location_after_owner_acceptance(self):
        item = self.sample_review_item(False)
        item["record"]["location_status"] = "unknown_location"
        with (
            patch.object(processor.os.path, "isfile", return_value=True),
            patch.object(processor, "already_sent_same_offer", return_value=(False, None)),
            patch.object(processor, "send_application") as send,
            patch.object(processor, "save_sent") as save_sent,
            patch.object(processor, "save_result") as save_result,
        ):
            result = processor.send_manually_approved_review(item)

        self.assertEqual(result["status"], "sent")
        send.assert_called_once_with(
            "jobs@example.org",
            item["job"],
            "/tmp/cv_ats_fr.pdf",
            "fr",
            item["advertisement"],
            "Technicien de Maintenance",
        )
        saved = save_sent.call_args.args[1]
        self.assertTrue(saved["manual_approval"])
        self.assertEqual(saved["manual_approval_mode"], "owner_review_manual")
        self.assertTrue(saved["manual_location_override"])
        sent_record = save_result.call_args.args[0]
        self.assertTrue(sent_record["sent"])
        self.assertTrue(sent_record["manual_location_override"])

    def test_manual_review_sender_allows_explicit_global_application_email(self):
        item = self.sample_review_item(False)
        item["record"]["contact_scope_matched"] = False
        item["record"]["global_application_email"] = True
        item["record"]["location_status"] = "unknown_location"
        with (
            patch.object(processor.os.path, "isfile", return_value=True),
            patch.object(processor, "already_sent_same_offer", return_value=(False, None)),
            patch.object(processor, "send_application") as send,
            patch.object(processor, "save_sent"),
            patch.object(processor, "save_result"),
        ):
            result = processor.send_manually_approved_review(item)
        self.assertEqual(result["status"], "sent")
        self.assertEqual(send.call_args.args[0], "jobs@example.org")

    def test_manual_review_sender_refuses_unscoped_or_ambiguous_recipients(self):
        item = self.sample_review_item(False)
        item["record"]["contact_scope_matched"] = False
        item["record"]["global_application_email"] = False
        with (
            patch.object(processor.os.path, "isfile", return_value=True),
            patch.object(processor, "send_application") as send,
        ):
            with self.assertRaisesRegex(RuntimeError, "not safely associated"):
                processor.send_manually_approved_review(item)
            item["record"]["contact_scope_matched"] = True
            item["record"]["emails"] = ["first@example.org", "second@example.org"]
            with self.assertRaisesRegex(RuntimeError, "single unambiguous"):
                processor.send_manually_approved_review(item)
        send.assert_not_called()

    def test_manual_review_sender_skips_duplicate_without_sending(self):
        item = self.sample_review_item(False)
        item["record"]["location_status"] = "unknown_location"
        with (
            patch.object(processor.os.path, "isfile", return_value=True),
            patch.object(processor, "already_sent_same_offer", return_value=(True, {})),
            patch.object(processor, "send_application") as send,
            patch.object(processor, "save_result") as save_result,
        ):
            result = processor.send_manually_approved_review(item)
        self.assertEqual(result["status"], "duplicate")
        send.assert_not_called()
        self.assertEqual(
            save_result.call_args.args[0]["manual_approval_status"],
            "duplicate_skipped",
        )

    def test_manual_review_sender_refuses_extraction_fallback_cards(self):
        item = self.sample_review_item(False)
        item["record"]["analysis_fallback"] = True
        with patch.object(processor, "send_application") as send:
            with self.assertRaisesRegex(RuntimeError, "extraction-fallback"):
                processor.send_manually_approved_review(item)
        send.assert_not_called()

    def test_processor_skips_already_sent_duplicate(self):
        item = self.sample_review_item(True)
        with (
            patch.object(processor.os.path, "isfile", return_value=True),
            patch.object(processor, "already_sent_same_offer", return_value=(True, {})),
            patch.object(processor, "send_application") as send,
            patch.object(processor, "save_sent"),
            patch.object(processor, "save_result"),
        ):
            result = processor.send_approved_review(item)
        self.assertEqual(result["status"], "duplicate")
        send.assert_not_called()

    def test_manual_apply_overrides_eligibility_and_location_but_keeps_hard_role_exclusions(self):
        advertisement = (
            "EURL Example recrute un Technicien de Maintenance. "
            "Lieu de travail: Tamanrasset. "
            "Exigences: Master obligatoire, 6 ans d'expérience et âge maximum 35 ans. "
            "Envoyez votre CV à jobs@example.org."
        )
        job = {
            "job_title": "Technicien de Maintenance",
            "title_evidence": "Technicien de Maintenance",
            "company": "EURL Example",
            "location": "Tamanrasset",
            "decision": "REJECT",
            "score": 0,
            "reason": "Degree, experience, age, and location fail normal candidate rules.",
        }
        events = []
        with (
            patch.object(processor, "analyze_offer", return_value={"jobs": [job], "post_type": "actual_vacancy"}) as analyze,
            patch.object(processor, "_validated_job_records", return_value=[job]),
            patch.object(processor, "resolve_job_section", return_value=(advertisement, True, "matched")),
            patch.object(processor, "resolve_job_position_scope", return_value=(advertisement, True, "matched")),
            patch.object(processor, "determine_application_language", return_value=("fr", "test")),
            patch.object(processor, "get_application_job_title", return_value="Technicien de Maintenance"),
            patch.object(processor, "scoped_accommodation_value", return_value="unknown"),
            patch.object(processor, "choose_cv", return_value="/tmp/cv_ats_fr.pdf"),
            patch.object(processor, "already_sent_same_offer", return_value=(False, None)),
            patch.object(processor, "send_application") as send,
            patch.object(processor, "save_sent"),
            patch.object(processor, "save_result"),
            patch.object(processor, "JOB_EVENT_CALLBACK", new=events.append),
            patch.object(processor, "JOB_DECISION_AUDIT_CALLBACK", new=None),
        ):
            ok = processor.process_post(
                {
                    "source": "",
                    "message_id": "manual-991",
                    "channel": "manual_submission",
                    "text": advertisement,
                },
                manual_apply=True,
            )

        self.assertTrue(ok)
        self.assertTrue(analyze.call_args.kwargs["manual_apply"])
        send.assert_called_once()
        self.assertEqual(len(events), 1)
        record = events[0]["record"]
        self.assertEqual(record["decision"], "APPLY")
        self.assertEqual(record["location_status"], "manual_owner_override")
        self.assertTrue(record["manual_apply"])
        self.assertTrue(record["sent"])

    def test_manual_submission_applies_to_owner_selected_electric_and_manual_labour_roles(self):
        selected_titles = ("Électriciens", "Ouvriers / Manœuvres")
        for index, title in enumerate(selected_titles, start=1):
            with self.subTest(title=title):
                advertisement = (
                    f"EURL Example recrute {title}. "
                    "Lieu de travail: Tamanrasset. "
                    "Exigences: Master obligatoire, 6 ans d'expérience et âge maximum 35 ans. "
                    "Envoyez votre CV à jobs@example.org."
                )
                job = {
                    "job_title": title,
                    "title_evidence": title,
                    "company": "EURL Example",
                    "location": "Tamanrasset",
                    "decision": "REJECT",
                    "score": 0,
                    "reason": "Normal automatic candidate-profile rules would reject this role.",
                }
                events = []
                with (
                    patch.object(processor, "analyze_offer", return_value={"jobs": [job], "post_type": "actual_vacancy"}),
                    patch.object(processor, "_validated_job_records", return_value=[job]),
                    patch.object(processor, "resolve_job_section", return_value=(advertisement, True, "matched")),
                    patch.object(processor, "resolve_job_position_scope", return_value=(advertisement, True, "matched")),
                    patch.object(processor, "determine_application_language", return_value=("fr", "test")),
                    patch.object(processor, "get_application_job_title", return_value=title),
                    patch.object(processor, "scoped_accommodation_value", return_value="unknown"),
                    patch.object(processor, "choose_cv", return_value="/tmp/cv_ats_fr.pdf"),
                    patch.object(processor, "already_sent_same_offer", return_value=(False, None)),
                    patch.object(processor, "send_application") as send,
                    patch.object(processor, "save_sent"),
                    patch.object(processor, "save_result"),
                    patch.object(processor, "JOB_EVENT_CALLBACK", new=events.append),
                    patch.object(processor, "JOB_DECISION_AUDIT_CALLBACK", new=None),
                ):
                    ok = processor.process_post(
                        {
                            "source": "",
                            "message_id": f"manual-selected-{index}",
                            "channel": "manual_submission",
                            "text": advertisement,
                        },
                        manual_apply=True,
                    )

                self.assertTrue(ok)
                send.assert_called_once()
                self.assertEqual(len(events), 1)
                record = events[0]["record"]
                self.assertEqual(record["decision"], "APPLY")
                self.assertTrue(record["manual_apply"])
                self.assertTrue(record["sent"])
                self.assertIn("اختيارك وإرسالك اليدوي", record["reason"])

    def test_processor_sends_only_after_validated_approval(self):
        item = self.sample_review_item(True)
        with (
            patch.object(processor.os.path, "isfile", return_value=True),
            patch.object(processor, "already_sent_same_offer", return_value=(False, None)),
            patch.object(processor, "send_application") as send,
            patch.object(processor, "save_sent") as save_sent,
            patch.object(processor, "save_result"),
        ):
            result = processor.send_approved_review(item)
        self.assertEqual(result["status"], "sent")
        send.assert_called_once()
        save_sent.assert_called_once()




class JobIdentityAndGroqFallbackTests(unittest.TestCase):
    def test_same_offer_content_is_duplicate_but_same_title_company_new_ad_is_not(self):
        email = "recruitment@example.com"
        title = "Technicien de Maintenance"
        old_ad = (
            "EURL Example recrute un Technicien de Maintenance. "
            "Trois postes disponibles à Oran. Envoyez CV à recruitment@example.com."
        )
        new_ad = (
            "EURL Example lance une nouvelle campagne et recrute un Technicien de Maintenance. "
            "Cinq postes supplémentaires à Oran pour une nouvelle équipe. "
            "Envoyez CV à recruitment@example.com."
        )
        old_fingerprint = processor.application_offer_fingerprint(old_ad, title, email)
        same_fingerprint = processor.application_offer_fingerprint(old_ad, title, email)
        new_fingerprint = processor.application_offer_fingerprint(new_ad, title, email)
        self.assertEqual(old_fingerprint, same_fingerprint)
        self.assertNotEqual(old_fingerprint, new_fingerprint)

        old_record = {"key": "old-key", "offer_fingerprint": old_fingerprint}
        with patch.object(processor, "load_sent_records", return_value=[old_record]):
            duplicate_same, matched_same = processor.already_sent_same_offer(
                "another-message-id", same_fingerprint
            )
            duplicate_new, matched_new = processor.already_sent_same_offer(
                "new-campaign-message-id", new_fingerprint
            )

        self.assertTrue(duplicate_same)
        self.assertEqual(matched_same, old_record)
        self.assertFalse(duplicate_new)
        self.assertIsNone(matched_new)

    def test_legacy_company_and_title_match_alone_do_not_block_new_offer(self):
        old_record = {
            "key": "different-post",
            "application_job_title": "Technicien de Maintenance",
            "company": "EURL Example",
            "email": "recruitment@example.com",
        }
        current_key = "new-post-same-company-title"
        fingerprint = processor.application_offer_fingerprint(
            "EURL Example recruits another Technicien de Maintenance for a new team.",
            "Technicien de Maintenance",
            "recruitment@example.com",
        )
        with patch.object(processor, "load_sent_records", return_value=[old_record]):
            duplicate, matched = processor.already_sent_same_offer(current_key, fingerprint)
        self.assertFalse(duplicate)
        self.assertIsNone(matched)

    def test_exact_telegram_application_key_is_still_a_permanent_duplicate(self):
        post = {"source": "rcrdz1", "message_id": 22606}
        job = {"job_title": "Technicien de Maintenance"}
        email = "recruitment@example.com"
        key = processor.application_key(post, job, email)
        with patch.object(processor, "load_sent_records", return_value=[{"key": key}]):
            duplicate, matched = processor.already_sent_same_offer(key, "")
        self.assertTrue(duplicate)
        self.assertEqual(matched, {"key": key})

    def test_singular_and_plural_technician_titles_share_identity_tokens(self):
        self.assertEqual(
            processor.canonical_title_tokens("Technicien"),
            processor.canonical_title_tokens("Techniciens"),
        )

    def test_singular_and_plural_mechanic_titles_detect_same_sent_job(self):
        email = "hmd.recruit.30@gmail.com"
        old_job = {
            "company": "",
            "location": "Hassi Messaoud, Ouargla, Algeria",
        }
        old_record = {
            "application_job_title": "Mécanicien",
            "email": email,
            "company": "",
            "location": "Hassi Messaoud, Ouargla, Algeria",
            "identity_key": processor.job_identity_key(
                old_job, "Mécanicien", email
            ),
        }
        current_job = {"company": "", "location": "Hassi Messaoud"}

        self.assertTrue(
            processor.same_job_identity(
                current_job, "Mécaniciens", email, old_record
            )
        )

    def test_same_email_and_title_do_not_deduplicate_different_known_companies(self):
        email = "recruitment@example.com"
        old_record = {
            "application_job_title": "Technicien Maintenance Mécanique",
            "email": email,
            "company": "Company A",
            "location": "Oran",
            "identity_key": processor.job_identity_key(
                {"company": "Company A", "location": "Oran"},
                "Technicien Maintenance Mécanique",
                email,
            ),
        }
        current_job = {"company": "Company B", "location": "Oran"}
        self.assertFalse(
            processor.same_job_identity(
                current_job,
                "Technicien Maintenance Mécanique",
                email,
                old_record,
            )
        )

    def test_exact_same_telegram_post_key_remains_a_permanent_duplicate_guard(self):
        post = {"source": "rcrdz1", "message_id": 22606}
        job = {"job_title": "Technicien de Maintenance"}
        email = "recruitment@example.com"
        key = processor.application_key(post, job, email)

        with patch.object(processor, "load_sent_records", return_value=[{"key": key}]):
            duplicate, matched = processor.already_sent_same_offer(key, "")
        self.assertTrue(duplicate)
        self.assertEqual(matched, {"key": key})

    def test_gemini_only_is_accepted_as_valid_runner_configuration(self):
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "gemini-test-key", "GROQ_API_KEY": "", "OPENROUTER_API_KEY": ""},
        ):
            self.assertEqual(require_ai_provider(), "Gemini (free tier)")

    def test_openrouter_only_is_accepted_as_valid_runner_configuration(self):
        with patch.dict(
            os.environ,
            {
                "GEMINI_API_KEY": "",
                "GROQ_API_KEY": "",
                "OPENROUTER_API_KEY": "openrouter-test-key",
            },
        ):
            self.assertEqual(require_ai_provider(), "OpenRouter (free fallback)")

    def test_runner_fails_fast_when_no_ai_provider_key_is_configured(self):
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "", "GROQ_API_KEY": "", "OPENROUTER_API_KEY": ""},
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "GEMINI_API_KEY, GROQ_API_KEY, or OPENROUTER_API_KEY",
            ):
                require_ai_provider()

    def test_short_gemini_overload_and_recovery_do_not_spam_telegram(self):
        bot = TelegramJobBot({}, FakeProcessor(), lambda _reason: None)
        record_ai_provider_status(
            bot.state,
            {
                "status": "degraded",
                "provider": "gemini",
                "model": "gemini-3.6-flash",
                "reason": "gemini-3.8-flash: HTTP 503: high demand",
                "gemini_configured": True,
                "checked_at_utc": "2026-10-19T10:00:00Z",
            },
            bot,
        )
        self.assertEqual(len(bot.state["telegram_outbox"]), 0)
        self.assertEqual(bot.state["ai_provider_degraded_since_utc"], "2026-10-19T10:00:00+00:00")

        record_ai_provider_status(
            bot.state,
            {
                "status": "degraded",
                "provider": "gemini",
                "model": "gemini-3.6-flash",
                "reason": "gemini-3.8-flash: HTTP 503: high demand",
                "gemini_configured": True,
                "checked_at_utc": "2026-10-19T10:04:00Z",
            },
            bot,
        )
        self.assertEqual(len(bot.state["telegram_outbox"]), 0)

        record_ai_provider_status(
            bot.state,
            {
                "status": "healthy",
                "provider": "gemini",
                "model": "gemini-3.8-flash",
                "reason": "",
                "gemini_configured": True,
                "checked_at_utc": "2026-10-19T10:06:00Z",
            },
            bot,
        )
        self.assertEqual(len(bot.state["telegram_outbox"]), 0)
        self.assertNotIn("ai_provider_degraded_since_utc", bot.state)
        self.assertNotIn("ai_provider_degraded_alert_sent", bot.state)

    def test_sustained_degradation_alerts_once_and_recovery_is_reported_once(self):
        bot = TelegramJobBot({}, FakeProcessor(), lambda _reason: None)
        first = {
            "status": "degraded",
            "provider": "gemini",
            "model": "gemini-3.6-flash",
            "reason": "gemini-3.8-flash: HTTP 503: high demand",
            "gemini_configured": True,
            "checked_at_utc": "2026-10-19T10:00:00Z",
        }
        record_ai_provider_status(bot.state, first, bot)
        self.assertEqual(len(bot.state["telegram_outbox"]), 0)

        persistent = dict(first, checked_at_utc="2026-10-19T10:16:00Z")
        record_ai_provider_status(bot.state, persistent, bot)
        self.assertEqual(len(bot.state["telegram_outbox"]), 1)
        self.assertIn("استمر تعذّر المسار الأساسي لمدة 15 دقيقة", bot.state["telegram_outbox"][0]["text"])

        repeated = dict(
            persistent,
            provider="groq",
            model="openai/gpt-oss-120b",
            checked_at_utc="2026-10-19T10:21:00Z",
        )
        record_ai_provider_status(bot.state, repeated, bot)
        self.assertEqual(len(bot.state["telegram_outbox"]), 1)

        record_ai_provider_status(
            bot.state,
            {
                "status": "healthy",
                "provider": "gemini",
                "model": "gemini-3.8-flash",
                "reason": "",
                "gemini_configured": True,
                "checked_at_utc": "2026-10-19T10:25:00Z",
            },
            bot,
        )
        self.assertEqual(len(bot.state["telegram_outbox"]), 2)
        self.assertIn("استقر مسار الذكاء الاصطناعي", bot.state["telegram_outbox"][1]["text"])
        self.assertNotIn("ai_provider_degraded_since_utc", bot.state)
        self.assertNotIn("ai_provider_degraded_alert_sent", bot.state)

    def test_gemini_activation_after_groq_only_sends_owner_notification(self):
        bot = TelegramJobBot({}, FakeProcessor(), lambda _reason: None)
        bot.state["ai_provider_status"] = {
            "status": "groq_only",
            "provider": "groq",
            "model": "openai/gpt-oss-120b",
            "reason": "GEMINI_API_KEY is not configured.",
            "gemini_configured": False,
            "checked_at_utc": "2026-10-19T09:00:00Z",
        }

        record_ai_provider_status(
            bot.state,
            {
                "status": "healthy",
                "provider": "gemini",
                "model": "gemini-3.8-flash",
                "reason": "",
                "gemini_configured": True,
                "checked_at_utc": "2026-10-19T10:00:00Z",
            },
            bot,
        )

        self.assertEqual(len(bot.state["telegram_outbox"]), 1)
        self.assertIn("تم تفعيل Gemini بنجاح", bot.state["telegram_outbox"][0]["text"])

    def test_dashboard_displays_active_fallback_provider_and_reason(self):
        bot = TelegramJobBot({}, FakeProcessor(), lambda _reason: None)
        bot.state["ai_provider_status"] = {
            "status": "degraded",
            "provider": "groq",
            "model": "openai/gpt-oss-120b",
            "reason": "Gemini HTTP 503: high demand",
            "gemini_configured": True,
            "checked_at_utc": "2026-10-19T10:00:00Z",
        }

        dashboard = bot._dashboard_text()

        self.assertIn("البديل النشط: GROQ", dashboard)
        self.assertIn("Gemini HTTP 503", dashboard)

    def test_provider_cooldown_is_read_from_persisted_encrypted_state(self):
        now = datetime(2026, 10, 19, 12, 0, tzinfo=timezone.utc)
        state = {"ai_provider_retry_after_utc": "2026-10-19T12:07:30+00:00"}
        self.assertEqual(provider_cooldown_remaining_seconds(state, now), 450)
        self.assertEqual(provider_cooldown_remaining_seconds(state, now + timedelta(minutes=8)), 0)

    def test_provider_outage_alert_is_sent_once_across_retry_extensions(self):
        bot = TelegramJobBot({}, FakeProcessor(), lambda _reason: None)
        first_now = datetime(2026, 10, 19, 12, 0, tzinfo=timezone.utc)
        first_retry = record_ai_provider_cooldown(
            bot.state,
            300,
            "Gemini/Groq rate limits; OpenRouter returned empty JSON content",
            bot,
            now=first_now,
        )
        incident_id = bot.state["ai_provider_cooldown_started_at_utc"]
        self.assertEqual(len(bot.state["telegram_outbox"]), 1)
        self.assertIn("لن تتكرر هذه الرسالة", bot.state["telegram_outbox"][0]["text"])

        second_retry = record_ai_provider_cooldown(
            bot.state,
            900,
            "The same routes are still unavailable",
            bot,
            now=first_now + timedelta(minutes=10),
        )
        self.assertGreater(second_retry, first_retry)
        self.assertEqual(bot.state["ai_provider_cooldown_started_at_utc"], incident_id)
        self.assertEqual(len(bot.state["telegram_outbox"]), 1)
        self.assertEqual(
            bot.state["ai_provider_retry_after_utc"],
            second_retry.isoformat(timespec="seconds"),
        )

    def test_cooldown_expiry_does_not_claim_recovery_before_a_provider_succeeds(self):
        bot = TelegramJobBot({}, FakeProcessor(), lambda _reason: None)
        bot.state.update({
            "ai_provider_retry_after_utc": "2026-10-19T12:07:30+00:00",
            "ai_provider_cooldown_reason": "quota exhausted",
            "ai_provider_cooldown_started_at_utc": "2026-10-19T12:00:00+00:00",
            "ai_provider_cooldown_alert_sent": True,
        })

        expired = clear_expired_ai_provider_retry_window(bot.state)

        self.assertEqual(expired, "2026-10-19T12:07:30+00:00")
        self.assertNotIn("ai_provider_retry_after_utc", bot.state)
        self.assertNotIn("ai_provider_cooldown_reason", bot.state)
        self.assertIn("ai_provider_cooldown_started_at_utc", bot.state)
        self.assertEqual(len(bot.state["telegram_outbox"]), 0)

    def test_successful_fallback_requires_two_consecutive_requests_to_confirm_recovery(self):
        bot = TelegramJobBot({}, FakeProcessor(), lambda _reason: None)
        bot.state.update({
            "ai_provider_retry_after_utc": "2026-10-19T12:07:30+00:00",
            "ai_provider_cooldown_reason": "quota exhausted",
            "ai_provider_cooldown_started_at_utc": "2026-10-19T12:00:00+00:00",
            "ai_provider_cooldown_alert_sent": True,
        })

        snapshot = {
            "status": "degraded",
            "provider": "groq",
            "model": "openai/gpt-oss-120b",
            "reason": "Gemini remains overloaded; Groq returned valid JSON.",
            "gemini_configured": True,
            "checked_at_utc": "2026-10-19T12:10:00Z",
        }
        record_ai_provider_status(bot.state, snapshot, bot)

        # A single successful post must not announce a full recovery because
        # the next post may fail immediately on the same fallback route.
        self.assertEqual(len(bot.state["telegram_outbox"]), 0)
        self.assertEqual(bot.state["ai_provider_recovery_success_count"], 1)
        self.assertIn("ai_provider_cooldown_started_at_utc", bot.state)
        self.assertNotIn("ai_provider_retry_after_utc", bot.state)

        snapshot = dict(snapshot, checked_at_utc="2026-10-19T12:12:00Z")
        record_ai_provider_status(bot.state, snapshot, bot)

        self.assertEqual(len(bot.state["telegram_outbox"]), 1)
        self.assertIn("بعد نجاح طلبين متتاليين", bot.state["telegram_outbox"][0]["text"])
        self.assertIn("GROQ", bot.state["telegram_outbox"][0]["text"])
        self.assertNotIn("ai_provider_retry_after_utc", bot.state)
        self.assertNotIn("ai_provider_cooldown_reason", bot.state)
        self.assertNotIn("ai_provider_cooldown_started_at_utc", bot.state)
        self.assertNotIn("ai_provider_cooldown_alert_sent", bot.state)
        self.assertNotIn("ai_provider_recovery_success_count", bot.state)

    def test_new_provider_failure_resets_tentative_recovery_streak_without_duplicate_alert(self):
        bot = TelegramJobBot({}, FakeProcessor(), lambda _reason: None)
        first_now = datetime(2026, 10, 19, 12, 0, tzinfo=timezone.utc)
        record_ai_provider_cooldown(bot.state, 300, "all routes exhausted", bot, now=first_now)
        incident_id = bot.state["ai_provider_cooldown_started_at_utc"]

        first_success = {
            "status": "degraded",
            "provider": "openrouter",
            "model": "nvidia/nemotron-3.5-super-vl:free",
            "reason": "Gemini/Groq rate limited; OpenRouter returned valid JSON.",
            "gemini_configured": True,
            "checked_at_utc": "2026-10-19T12:10:00Z",
        }
        record_ai_provider_status(bot.state, first_success, bot)
        self.assertEqual(bot.state["ai_provider_recovery_success_count"], 1)
        self.assertEqual(len(bot.state["telegram_outbox"]), 1)

        # Another exhausted request before the second success keeps the same
        # outage incident and resets the tentative recovery streak.
        record_ai_provider_cooldown(
            bot.state,
            300,
            "OpenRouter returned malformed JSON again",
            bot,
            now=datetime(2026, 10, 19, 12, 11, tzinfo=timezone.utc),
        )
        self.assertEqual(bot.state["ai_provider_recovery_success_count"], 0)
        self.assertEqual(bot.state["ai_provider_cooldown_started_at_utc"], incident_id)
        self.assertEqual(len(bot.state["telegram_outbox"]), 1)

        clear_expired_ai_provider_retry_window(bot.state)
        record_ai_provider_status(
            bot.state,
            dict(first_success, checked_at_utc="2026-10-19T12:20:00Z"),
            bot,
        )
        self.assertEqual(bot.state["ai_provider_recovery_success_count"], 1)
        self.assertEqual(len(bot.state["telegram_outbox"]), 1)
        record_ai_provider_status(
            bot.state,
            dict(first_success, checked_at_utc="2026-10-19T12:22:00Z"),
            bot,
        )
        self.assertEqual(len(bot.state["telegram_outbox"]), 2)
        self.assertIn("بعد نجاح طلبين متتاليين", bot.state["telegram_outbox"][-1]["text"])


    def test_rate_limit_duration_parser_handles_provider_reset_headers(self):
        self.assertEqual(processor._parse_rate_limit_duration("2m59.5s"), 179.5)
        self.assertEqual(processor._parse_rate_limit_duration("1h 2m"), 3720)

    def test_exhausted_groq_models_persist_cooldown_from_retry_after(self):
        errors = []
        for seconds in (120, 240):
            error = RuntimeError("429 rate limit exceeded")
            error.status_code = 429
            error.headers = {"Retry-After": str(seconds)}
            errors.append(error)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=Mock(side_effect=errors))))
        callbacks = []
        messages = [{"role": "user", "content": "Return a JSON object."}]
        with (
            patch.object(processor, "client", fake_client),
            patch.object(processor, "GROQ_MODEL_FALLBACKS", ("test/model-a", "test/model-b")),
            patch.object(processor, "_RATE_LIMITED_GROQ_MODELS", set()),
            patch.object(processor, "JOB_AI_RATE_LIMIT_CALLBACK", lambda seconds, provider: callbacks.append((seconds, provider))),
            patch.dict(os.environ, {"GEMINI_API_KEY": ""}),
        ):
            with self.assertRaises(processor.AIProviderRateLimited) as raised:
                processor.groq_json_request(messages)
        self.assertEqual(raised.exception.retry_after_seconds, 255)
        self.assertEqual(callbacks[0][0], 255)
        self.assertIn("Groq", callbacks[0][1])

    def test_gemini_is_used_when_groq_model_pool_is_rate_limited(self):
        errors = []
        for _ in range(2):
            error = RuntimeError("429 rate limit exceeded")
            error.status_code = 429
            errors.append(error)
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=Mock(side_effect=errors))))
        api_response = {"candidates": [{"content": {"parts": [{"text": '{"jobs": []}'}]}}]}
        fake_http_response = Mock()
        fake_http_response.__enter__ = Mock(return_value=fake_http_response)
        fake_http_response.__exit__ = Mock(return_value=False)
        fake_http_response.read.return_value = json.dumps(api_response).encode("utf-8")
        messages = [{"role": "system", "content": "Return JSON."}, {"role": "user", "content": "Analyze."}]
        with (
            patch.object(processor, "client", fake_client),
            patch.object(processor, "GROQ_MODEL_FALLBACKS", ("test/model-a", "test/model-b")),
            patch.object(processor, "_RATE_LIMITED_GROQ_MODELS", set()),
            patch.object(processor, "JOB_AI_RATE_LIMIT_CALLBACK", None),
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-gemini-key"}),
            patch.object(processor.urllib.request, "urlopen", return_value=fake_http_response) as urlopen,
        ):
            result = processor.groq_json_request(messages)
        self.assertEqual(result, {"jobs": []})
        urlopen.assert_called_once()
        self.assertIn("models/gemini-3.8-flash:generateContent", urlopen.call_args.args[0].full_url)

    def test_rate_limited_primary_model_falls_back_without_retrying_it(self):
        rate_limit_error = RuntimeError("429 rate limit exceeded")
        rate_limit_error.status_code = 429
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='{"ok": true}')
                )
            ]
        )
        create = Mock(side_effect=[rate_limit_error, response])
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create)
            )
        )
        messages = [{"role": "user", "content": "Return a JSON object."}]

        with (
            patch.object(processor, "client", fake_client),
            patch.object(processor, "_RATE_LIMITED_GROQ_MODELS", set()),
        ):
            result = processor.groq_json_request(messages)

        self.assertEqual(result, {"ok": True})
        self.assertEqual(create.call_count, 2)
        self.assertEqual(
            create.call_args_list[0].kwargs["model"],
            "openai/gpt-oss-120b",
        )
        self.assertEqual(
            create.call_args_list[1].kwargs["model"],
            "openai/gpt-oss-20b",
        )


    def test_email_attachment_uses_named_english_ats_filename(self):
        self.assertEqual(
            processor.cv_attachment_filename("/runner/cvs/cv_ats_en.pdf"),
            "DJEZIRI_ABDELKADER_CV_ATS_EN.pdf",
        )

    def test_email_attachment_uses_named_french_ats_filename(self):
        self.assertEqual(
            processor.cv_attachment_filename("/runner/cvs/cv_ats_fr.pdf"),
            "DJEZIRI_ABDELKADER_CV_ATS_FR.pdf",
        )

    def test_email_attachment_fallback_keeps_original_filename(self):
        self.assertEqual(
            processor.cv_attachment_filename("/runner/cvs/other_cv.pdf"),
            "other_cv.pdf",
        )

    def test_save_sent_adds_algeria_local_timestamp(self):
        from datetime import datetime
        from tempfile import TemporaryDirectory
        from zoneinfo import ZoneInfo

        with TemporaryDirectory() as temp_dir:
            sent_path = os.path.join(temp_dir, "sent_applications.jsonl")
            with patch.object(processor, "SENT_FILE", sent_path):
                processor.save_sent("timestamp-test", {
                    "application_job_title": "Test Job",
                })
            with open(sent_path, "r", encoding="utf-8") as handle:
                record = json.loads(handle.readline())
        sent_at = datetime.fromisoformat(record["sent_at"])
        self.assertIsNotNone(sent_at.tzinfo)
        self.assertEqual(
            sent_at.astimezone(ZoneInfo("Africa/Algiers")).date(),
            now_local().date(),
        )


    def test_title_evidence_accepts_real_professions_outside_old_marker_whitelist(self):
        titles = (
            "Chargé des Moyens Généraux - MGX",
            "Professeur d'Espagnol",
            "Professeur d'Allemand",
            "Délégué(e) commercial(e) IVD",
            "Stagiaire Assistant(e)",
            "Délégué(e) Commercial(e)",
            "Infographe",
        )
        source = "\n".join(f"🔹 {title}" for title in titles)
        jobs = [
            {"job_title": title, "title_evidence": title}
            for title in titles
        ]

        for job in jobs:
            with self.subTest(title=job["job_title"]):
                self.assertTrue(
                    processor._job_title_evidence_is_grounded(job, source)
                )

        validated = processor._validated_job_records(
            {
                "post_type": "actual_vacancy",
                "jobs": jobs,
            },
            source,
        )
        self.assertEqual(validated, jobs)

    def test_application_job_title_is_included_in_engineering_hard_gate(self):
        jobs = (
            {
                "job_title": "Irrigation et Hydraulique",
                "application_job_title": "Ingénieur Irrigation et Hydraulique",
                "score": 85,
            },
            {
                "job_title": "Health Safety Environment",
                "application_job_title": "Ingénieur HSE",
                "score": 85,
            },
        )
        advertisement = (
            "المناصب المطلوبة: Ingénieur Irrigation et Hydraulique; Ingénieur HSE. "
            "الشروط: الإقامة في ولاية وهران. خبرة في إعداد الكشوف الكمية والتقديرية."
        )

        for job in jobs:
            with self.subTest(title=job["application_job_title"]):
                score, groups = processor.calculate_candidate_cv_match(
                    job,
                    "Hydraulique, pumps, fluids, mechanical maintenance, industrial equipment.",
                )
                self.assertEqual(score, 0)
                self.assertEqual(groups, [])
                decision, reason = processor.enforce_candidate_fit_rule(
                    job,
                    "REVIEW",
                    advertisement,
                    cv_match_score=score,
                )
                self.assertEqual(decision, "REJECT")
                self.assertIn("Ingénieur/Engineer", reason)

    def test_model_generated_job_requirements_cannot_borrow_sibling_role_keywords(self):
        job = {
            "job_title": "Assistant administratif",
            "job_description": "Mechanical maintenance, pumps, hydraulic systems and compressors.",
            "requirements": "Industrial maintenance and fluid systems.",
            "skills": ["centrifugal pumps", "mechanical equipment"],
        }
        score, groups = processor.calculate_candidate_cv_match(job, "")
        self.assertEqual(score, 0)
        self.assertEqual(groups, [])

    def test_plain_arabic_common_requirements_heading_is_shared_across_positions(self):
        advertisement = """المناصب المطلوبة:
🔹 Ingénieur Irrigation et Hydraulique
🔹 Ingénieur HSE
📌 الشروط:
الإقامة في ولاية وهران شرط أساسي.
خبرة في إعداد الكشوف الكمية والتقديرية (DQE – Devis).
إعداد دفاتر الشروط الخاصة بالمناقصات وطلبات العروض.
خبرة ميدانية في الورشات ومواقع العمل.
"""
        irrigation = {
            "job_title": "Ingénieur Irrigation et Hydraulique",
            "application_job_title": "Ingénieur Irrigation et Hydraulique",
        }
        hse = {
            "job_title": "Ingénieur HSE",
            "application_job_title": "Ingénieur HSE",
        }
        jobs = [irrigation, hse]

        irrigation_scope, irrigation_ok, _ = processor.resolve_job_position_scope(
            irrigation, advertisement, jobs
        )
        hse_scope, hse_ok, _ = processor.resolve_job_position_scope(
            hse, advertisement, jobs
        )

        self.assertTrue(irrigation_ok)
        self.assertTrue(hse_ok)
        for required in (
            "الإقامة في ولاية وهران",
            "خبرة في إعداد الكشوف الكمية",
            "دفاتر الشروط الخاصة بالمناقصات",
        ):
            self.assertIn(required, irrigation_scope)
            self.assertIn(required, hse_scope)

        self.assertNotIn("Ingénieur HSE", irrigation_scope)
        self.assertNotIn("Ingénieur Irrigation et Hydraulique", hse_scope)


    def test_title_evidence_accepts_real_professions_without_a_closed_whitelist(self):
        titles = (
            "Chargé des Moyens Généraux - MGX",
            "Professeur d'Espagnol",
            "Professeur d'Allemand",
            "Délégué(e) commercial(e) IVD",
            "Stagiaire Assistant(e)",
            "Délégué(e) Commercial(e)",
            "Infographe",
        )
        source = "\n".join(f"🔹 {title}" for title in titles)
        jobs = [
            {
                "job_title": title,
                "application_title_en": f"Source-grounded translation: {index}",
                "title_evidence": title,
            }
            for index, title in enumerate(titles)
        ]

        for job in jobs:
            with self.subTest(title=job["job_title"]):
                self.assertTrue(
                    processor._job_title_evidence_is_grounded(job, source)
                )

        validated = processor._validated_job_records(
            {"post_type": "actual_vacancy", "jobs": jobs},
            source,
        )
        self.assertEqual(validated, jobs)

    def test_qualification_and_section_headings_cannot_become_job_titles(self):
        source = (
            "Maintenance & Technique\n"
            "Profil recherché:\n"
            "Diplôme requis: Technicien supérieur en maintenance industrielle.\n"
            "🔹 Chef d'équipe maintenance.\n"
        )
        section_heading = {
            "job_title": "Maintenance & Technique",
            "title_evidence": "Maintenance & Technique",
        }
        qualification = {
            "job_title": "Technicien",
            "title_evidence": "Technicien",
        }
        actual_role = {
            "job_title": "Chef d'équipe maintenance",
            "title_evidence": "Chef d'équipe maintenance",
        }

        self.assertFalse(
            processor._job_title_evidence_is_grounded(section_heading, source)
        )
        self.assertFalse(
            processor._job_title_evidence_is_grounded(qualification, source)
        )
        self.assertTrue(
            processor._job_title_evidence_is_grounded(actual_role, source)
        )

    def test_kabima_six_engineer_roles_are_scoped_separately_and_hard_rejected(self):
        advertisement = """🔴 توظيف | EURL KABIMA BTPH
📍 الموقع: ميلينيوم، بئر الجير – ولاية وهران
🔹 Ingénieur Électromécanique
🔹 Ingénieur Génie Civil
🔹 Ingénieur Électricité
🔹 Ingénieur Irrigation et Hydraulique
🔹 Ingénieur HSE
🔹 Ingénieur Génie Mécanique
📌 الشروط:
الإقامة في ولاية وهران شرط أساسي.
خبرة في إعداد الكشوف الكمية والتقديرية (DQE – Devis).
إعداد دفاتر الشروط الخاصة بالمناقصات وطلبات العروض.
خبرة ميدانية في الورشات ومواقع العمل.
إتقان اللغة الفرنسية والإعلام الآلي والبرامج الهندسية المتخصصة.
📩 ingenieur.entreprise.btph@gmail.com
"""
        titles = (
            "Ingénieur Électromécanique",
            "Ingénieur Génie Civil",
            "Ingénieur Électricité",
            "Ingénieur Irrigation et Hydraulique",
            "Ingénieur HSE",
            "Ingénieur Génie Mécanique",
        )
        jobs = [
            {
                "job_title": title,
                "application_job_title": title,
                "application_title_fr": title,
                "score": 85,
                "decision": "REVIEW",
            }
            for title in titles
        ]

        scopes = {}
        for job in jobs:
            with self.subTest(title=job["job_title"]):
                scope, matched, reason = processor.resolve_job_position_scope(
                    job, advertisement, jobs
                )
                self.assertTrue(matched, reason)
                self.assertIn(job["job_title"], scope)
                self.assertIn("ميلينيوم", scope)
                self.assertIn("الإقامة في ولاية وهران", scope)
                self.assertIn("الكشوف الكمية والتقديرية", scope)
                scopes[job["job_title"]] = scope

                score, groups = processor.calculate_candidate_cv_match(job, scope)
                self.assertEqual(score, 0)
                self.assertEqual(groups, [])

                final, explanation = processor.enforce_candidate_fit_rule(
                    job, "REVIEW", scope, cv_match_score=score
                )
                self.assertEqual(final, "REJECT")
                self.assertIn("Licence/Bac+3", explanation)

        hse_scope = scopes["Ingénieur HSE"]
        self.assertNotIn("Irrigation et Hydraulique", hse_scope)
        self.assertNotIn("Électromécanique", hse_scope)
        self.assertNotIn("pumps", processor.normalize_text(hse_scope))
        self.assertNotIn("hydraulique", processor.normalize_text(hse_scope))

    def test_independent_apply_reviewer_cannot_borrow_evidence_from_sibling_position(self):
        maintenance_quote = "Maintenance préventive des pompes centrifuges."
        maintenance_scope = (
            "Technicien de maintenance.\n"
            "Missions: " + maintenance_quote
        )
        hse_scope = (
            "Ingénieur HSE.\n"
            "Missions: prévention des risques, sécurité au travail et audits HSE."
        )
        jobs = [
            {
                "job_title": "Technicien de maintenance",
                "title_evidence": "Technicien de maintenance",
                "decision": "APPLY",
            },
            {
                "job_title": "Ingénieur HSE",
                "title_evidence": "Ingénieur HSE",
                "decision": "APPLY",
            },
        ]
        contexts = [
            {
                "position_scope_text": maintenance_scope,
                "position_scope_matched": True,
            },
            {
                "position_scope_text": hse_scope,
                "position_scope_matched": True,
            },
        ]
        review_result = {
            "reviews": [
                {
                    "job_index": 0,
                    "job_title": "Technicien de maintenance",
                    "verdict": "safe_to_keep_apply",
                    "evidence_quotes": [maintenance_quote],
                    "reason": "The position-specific maintenance duties are source-grounded.",
                },
                {
                    "job_index": 1,
                    "job_title": "Ingénieur HSE",
                    "verdict": "safe_to_keep_apply",
                    "evidence_quotes": [maintenance_quote],
                    "reason": "This quote belongs to a sibling maintenance position.",
                },
            ]
        }

        with (
            patch.dict(
                os.environ,
                {},
                clear=False,
            ),
            patch.object(processor, "_pace_ai_provider"),
            patch.object(processor, "groq_json_request", return_value=review_result) as reviewer,
        ):
            verified = processor.verify_apply_decisions(
                maintenance_scope + "\n" + hse_scope,
                jobs,
                job_contexts=contexts,
            )

        self.assertEqual(verified[0]["verification_gate"], "passed")
        self.assertEqual(verified[1]["verification_gate"], "forced_review")

        reviewer_payload = reviewer.call_args.kwargs["messages"][1]["content"]
        marker_text = "Proposed APPLY decisions to audit:\n"
        before, _, after = reviewer_payload.partition(marker_text)
        payload_text, _, _tail = after.partition("\n\nFor every proposed job")
        proposed = json.loads(payload_text)
        self.assertEqual(proposed[0]["position_advertisement"], maintenance_scope)
        self.assertEqual(proposed[1]["position_advertisement"], hse_scope)
        self.assertNotIn("pumps", processor.normalize_text(proposed[1]["position_advertisement"]))
        self.assertNotIn("requirements", proposed[0])
        self.assertNotIn("experience", proposed[0])


    def test_compact_role_recovery_preserves_osco_company_department_and_qualifications(self):
        advertisement = """🚨 شركة EURL OSCO Services النفطية تعلن عن حملة توظيف واسعة في عدة أقسام وتخصصات متعددة
في إطار تعزيز وتطوير أنشطتها الميدانية والإدارية في خدمات قطاع النفط والغاز، تعلن شركة EURL OSCO – Oil Services Company عن فتح باب التوظيف المباشر واستقبال السير الذاتية لشغل المناصب التالية:
🟢 الأقسام والمناصب المطلوبة (Postes à pourvoir) :
1️⃣ قسم الإعلام الآلي والمواصلات (Informatique & Télécommunications) :
Ingénieur Systèmes d’Information (Ingénieur d’État / Master en informatique, SI ou équivalent).
Ingénieur Infrastructure & Support IT (Ingénieur d’État / Master en informatique, systèmes, réseaux ou équivalent).
Technicien Support Informatique (TS en informatique, systèmes et réseaux ou équivalent).
Technicien Réseaux & Télécoms (TS en télécommunications, électronique, réseaux ou équivalent).
Agent de Communication & Standard (Niveau Terminal avec formation qualifiante en téléphonie/standard).
2️⃣ قسم المالية والمحاسبة (Finances & Comptabilité) :
Cadre Comptable Fin (01 poste - Licence / Master en comptabilité, finance, sciences financières).
3️⃣ قسم المشتريات، العقود واللوجستيك (Approvisionnements, Contrats & Logistique) :
Chargé Gestion Appros (01 poste - Licence / Master en gestion d'approvisionnement, logistique, commerce).
Ingénieur Levage (01 poste - Ingénieur d’État / Master en mécanique, génie industriel).
📩 contact@osco-oil.com
"""
        titles = processor.extract_compact_listed_role_titles(advertisement)
        self.assertIn(
            "Technicien Support Informatique (TS en informatique, systèmes et réseaux ou équivalent)",
            [processor._clean_compact_role_list_line(title) for title in titles],
        )
        self.assertIn(
            "Technicien Réseaux & Télécoms (TS en télécommunications, électronique, réseaux ou équivalent)",
            [processor._clean_compact_role_list_line(title) for title in titles],
        )

        recovered, count = processor._recover_missing_compact_list_roles(
            titles,
            [],
            advertisement,
        )
        self.assertGreaterEqual(count, 7)

        by_title = {job["job_title"]: job for job in recovered}
        support = by_title["Technicien Support Informatique"]
        networks = by_title["Technicien Réseaux & Télécoms"]

        for job in (support, networks):
            with self.subTest(title=job["job_title"]):
                self.assertEqual(job["company"], "EURL OSCO Services")
                self.assertTrue(job["department"].startswith("1️⃣ قسم الإعلام الآلي"))
                self.assertIn("TS en ", job["requirements"])
                self.assertTrue(job["recovered_from_compact_role_list"])
                self.assertIsNone(job["score"])
                self.assertTrue(
                    processor._job_title_evidence_is_grounded(
                        job,
                        advertisement,
                    )
                )

                position_scope, matched, reason = processor.resolve_job_position_scope(
                    job,
                    advertisement,
                    recovered,
                )
                self.assertTrue(matched, reason)
                self.assertIn("Informatique & Télécommunications", position_scope)
                self.assertIn(job["job_title"], position_scope)
                self.assertIn(job["requirements"], position_scope)

                decision, explanation = processor.enforce_candidate_fit_rule(
                    job,
                    "REVIEW",
                    position_scope,
                    cv_match_score=0,
                )
                self.assertEqual(decision, "REJECT")
                self.assertIn("خارج المسارات المتفق عليها", explanation)

        self.assertEqual(support["requirements"], "TS en informatique, systèmes et réseaux ou équivalent")
        self.assertEqual(networks["requirements"], "TS en télécommunications, électronique, réseaux ou équivalent")

    def test_it_role_exclusion_does_not_reject_mechanical_support_or_maintenance(self):
        mechanical_job = {
            "job_title": "Technicien de maintenance mécanique",
            "decision": "REVIEW",
            "score": None,
            "reason": "Recovered from a compact role list.",
        }
        decision, _reason = processor.enforce_candidate_fit_rule(
            mechanical_job,
            "REVIEW",
            "Technicien de maintenance mécanique. Maintenance des pompes et équipements.",
            cv_match_score=45,
        )
        self.assertNotEqual(decision, "REJECT")


    def test_single_position_label_recovery_preserves_ledgold_fields_and_rejects_accounting(self):
        advertisement = """🚨 شركة SPA LED GOLD SK تعلن عن فتح باب التوظيف لشغل منصب محاسب(ة) (Comptable) – حاسي عامر / وهران
في إطار تطوير وتوسيع أنشطتها الميدانية والإدارية، تعلن شركة SPA LED GOLD SK عن فتح باب التوظيف المباشر واستقبال الترشيحات لشغل المنصب التالي:
🔹 المسمى الوظيفي: Comptable (محاسب / محاسبة).
📍 مكان العمل: حاسي عامر، وهران – الجزائر (Hassi Ameur, Oran – Algérie).
🏢 القطاع: الصناعة، التجهيزات الإلكترونية والكهربائية، والمحاسبة المالية (Industrie & Finance).
🟢 المهام والمسؤوليات الرئيسية (Missions principales) :
تسجيل ومراقبة العمليات المحاسبية اليومية.
معالجة ومتابعة فواتير الزبائن والموردين.
متابعة التسويات المالية، المقبوضات، وتواريخ استحقاق الدفع.
📩 طريقة التقديم:
📧 البريد الإلكتروني: career@ledgoldsk.com
"""
        job = processor.recover_explicit_single_position(advertisement)
        self.assertIsNotNone(job)
        self.assertEqual(job["job_title"], "Comptable")
        self.assertEqual(job["company"], "SPA LED GOLD SK")
        self.assertIn("حاسي عامر", job["location"])
        self.assertIn("وهران", job["location"])
        self.assertEqual(job["score"], None)
        self.assertEqual(job["source_recovery"], "explicit_single_position_title")
        self.assertTrue(processor._job_title_evidence_is_grounded(job, advertisement))

        sections = processor.split_advertisement_sections(advertisement)
        section, section_matched, _ = processor.resolve_job_section(
            job, advertisement, sections, 1
        )
        self.assertTrue(section_matched)
        position_scope, position_matched, _ = processor.resolve_job_position_scope(
            job, section, [job]
        )
        self.assertTrue(position_matched)
        cv_match_score, _ = processor.calculate_candidate_cv_match(job, position_scope)
        decision, _reason = processor.enforce_candidate_fit_rule(
            job, "REVIEW", position_scope, cv_match_score=cv_match_score
        )
        self.assertEqual(decision, "REJECT")

    def test_single_position_recovery_accepts_bare_arabic_position_label(self):
        advertisement = """📢 فرصة توظيف | CM Manager
تعلن شركة EURL PROTECH SERVICE عن توظيف:
🔹 المنصب:مدير الصيانة التصحيحية
📍 المجال: الاتصالات
🎓 الشروط المطلوبة:
- شهادة جامعية في الاتصالات أو الشبكات.
- خبرة في صيانة شبكات الاتصالات.
- خبرة في تسيير الفرق التشغيلية.
📩 إرسال CV إلى:
contact@protech-algerie.com
"""
        job = processor.recover_explicit_single_position(advertisement)
        self.assertIsNotNone(job)
        self.assertEqual(job["job_title"], "مدير الصيانة التصحيحية")
        self.assertEqual(job["company"], "EURL PROTECH SERVICE")
        self.assertEqual(job["source_recovery"], "explicit_single_position_title")
        self.assertTrue(processor._job_title_evidence_is_grounded(job, advertisement))

    def test_process_post_recovers_bare_arabic_position_label_after_empty_ai_output(self):
        advertisement = """📢 فرصة توظيف | CM Manager
تعلن شركة EURL PROTECH SERVICE عن توظيف:
🔹 المنصب:مدير الصيانة التصحيحية
📍 المجال: الاتصالات
🎓 الشروط المطلوبة:
- شهادة جامعية في الاتصالات أو الشبكات.
- خبرة في صيانة شبكات الاتصالات.
- خبرة في تسيير الفرق التشغيلية.
📋 المهام:
الإشراف على فرق الصيانة
متابعة الأعطال وضمان جودة الخدمة وتحقيق مؤشرات الأداء.
📩 إرسال CV إلى:
contact@protech-algerie.com
📌 الموضوع: CM Manager
"""
        post = {
            "source": "RECRUTEMENT_DZ",
            "channel": "RECRUTEMENT_DZ",
            "message_id": 23226,
            "text": advertisement,
        }
        events = []
        with (
            patch.object(processor, "analyze_offer", side_effect=[{"jobs": []}, {"jobs": []}]) as analyze,
            patch.object(processor, "save_result") as save_result,
            patch.object(processor, "JOB_EVENT_CALLBACK", new=events.append),
            patch.object(processor, "JOB_DECISION_AUDIT_CALLBACK", new=None),
            patch.object(processor, "send_application") as send_application,
        ):
            ok = processor.process_post(post)

        self.assertTrue(ok)
        self.assertEqual(analyze.call_count, 2)
        self.assertEqual(len(events), 1)
        record = events[0]["record"]
        self.assertEqual(record["job_title"], "مدير الصيانة التصحيحية")
        self.assertEqual(record["company"], "EURL PROTECH SERVICE")
        self.assertFalse(record.get("analysis_fallback", False))
        self.assertEqual(record["emails"], ["contact@protech-algerie.com"])
        save_result.assert_called_once()
        send_application.assert_not_called()

    def test_single_position_recovery_refuses_multiple_explicit_title_labels(self):
        advertisement = """شركة TEST تعلن عن توظيف
المسمى الوظيفي: Comptable
المسمى الوظيفي: Technicien de Maintenance
📍 مكان العمل: وهران
"""
        self.assertIsNone(processor.recover_explicit_single_position(advertisement))


    def test_multilingual_compact_role_parser_handles_numbered_arabic_and_french_lists(self):
        two_role_ad = """🚨 شركة خاصة تقع في باب الزوار تعلن عن توظيف محاسب و إلكتروميكانيكي – الجزائر العاصمة
في إطار تعزيز فريقها الميداني والإداري، تعلن مؤسسة خاصة كائن مقرها في باب الزوار عن فتح باب التوظيف المباشر لشغل المناصب التالية:
🔹 المناصب المطلوبة:
محاسب مؤهل (Comptable qualifié): إدارة الحسابات، متابعة التصريحات الجبائية وإعداد القوائم المالية.
كهروميكانيكي (Électromécanicien): صيانة وإصلاح المعدات والأنظمة الكهروميكانيكية والتركيبات التقنية.
📍 مكان العمل: باب الزوار، الجزائر العاصمة.
📩 طريقة التقديم:
recrutement.dz30@yahoo.com
"""
        two_titles = processor.extract_compact_listed_role_titles(two_role_ad)
        self.assertEqual(len(two_titles), 2)
        self.assertIn(processor.normalize_text("محاسب مؤهل"), processor.normalize_text(two_titles[0]))
        self.assertIn("كهروميكانيكي", processor.normalize_text(two_titles[1]))

        osco_rh_ad = """🚨 شركة EURL OSCO – Oil Services Company تعلن عن توظيف في قسم الموارد البشرية
🟢 المناصب المطلوبة والشروط التعليمية (Profils recherchés) :
1️⃣ مسؤول الرحلات والتنقلات المهنية (Gestionnaire Voyages Professionnels)
2️⃣ مكلف بمساعدة ومرافقة العمال الأجانب (Chargé Assistance Personnel Expatrié)
3️⃣ مسؤول إدارة بيانات الموارد البشرية (Gestionnaire Données RH)
4️⃣ مكلف بالتطوير والتدريب في الموارد البشرية (Chargé Développement et Formation RH)
📝 الخبرة والشروط العامة :
الخبرة المهنية: خبرة عمل لا تقل عن 05 سنوات في وظيفة مشابهة.
📩 contact@osco-oil.com
"""
        osco_titles = processor.extract_compact_listed_role_titles(osco_rh_ad)
        self.assertEqual(len(osco_titles), 4)
        self.assertTrue(all(
            title.startswith(("مسؤول", "مكلف"))
            for title in [processor._split_compact_role_title_and_requirement(item)[0] for item in osco_titles]
        ))

        setif_ad = """🚨 شركة DIGITAL TRANSPORT LOGISTIQUE تعلن عن فتح باب التوظيف في سطيف
🔹 المناصب المطلوبة (Postes à pourvoir) :
1️⃣ رئيس ورشة ميكانيكا (Chef d'atelier mécanique)
2️⃣ ميكانيكيي وزن هائل / شاحنات (Mécaniciens poids lourds)
2️⃣ عمال غسيل، تغيير الزيوت والتشحيم (Agents de lavage vidange et graissage)
1️⃣ رئيس حظيرة / أسطول (Chef de flotte)
📍 مكان العمل: سطيف، الجزائر.
📧 drhsetif1919@gmail.com
"""
        setif_titles = processor.extract_compact_listed_role_titles(setif_ad)
        self.assertEqual(len(setif_titles), 4)
        self.assertIn("ميكانيكيي", processor.normalize_text(setif_titles[1]))
        self.assertIn("عمال غسيل", processor.normalize_text(setif_titles[2]))

        alrayane_ad = """🚨 Alrayane Healthcare تعلن عن توظيف واسع في برج الكيفان
🟢 المناصب المطلوبة (Postes à pourvoir) :
1️⃣ طبيب(ة) أخصائي(ة) في أمراض النساء والتوليد (Médecin Gynécologue)
2️⃣ طبيب(ة) عام (Médecin Généraliste)
3️⃣ عامل(ة) متعدد المهام (Agent Polyvalent)
4️⃣ مصمم(ة) جرافيك / إنفوغراف (Infographe)
5️⃣ مساعدة ممرضة (Aide-Soignante)
6️⃣ تقني في المعلوماتية (Technicien Informatique)
7️⃣ مكلف بالوسائل العامة (Chargé MGX - Moyens Généraux)
8️⃣ مسؤول / رئيس الحظيرة (Chef de Parc)
📍 مكان العمل: برج الكيفان، الجزائر العاصمة.
📧 recrutement@alrayane-healthcare.com
"""
        alrayane_titles = processor.extract_compact_listed_role_titles(alrayane_ad)
        self.assertEqual(len(alrayane_titles), 8)
        self.assertTrue(any("informatique" in processor.normalize_text(item) for item in alrayane_titles))
        alrayane_jobs, recovered_count = processor._recover_missing_compact_list_roles(
            alrayane_titles,
            [],
            alrayane_ad,
        )
        self.assertEqual(recovered_count, 8)
        self.assertEqual(len({processor.normalize_text(job["job_title"]) for job in alrayane_jobs}), 8)
        for job in alrayane_jobs:
            with self.subTest(recovered_title=job["job_title"]):
                self.assertTrue(processor._job_title_evidence_is_grounded(job, alrayane_ad))
        self.assertTrue(
            any("امراض النساء" in processor.normalize_text(job["job_title"]) for job in alrayane_jobs)
        )
        self.assertTrue(
            any("طبيب" in processor.normalize_text(job["job_title"]) and "عام" in processor.normalize_text(job["job_title"]) for job in alrayane_jobs)
        )


    def test_process_post_uses_single_position_recovery_instead_of_generic_ledgold_card(self):
        advertisement = """🚨 شركة SPA LED GOLD SK تعلن عن فتح باب التوظيف لشغل منصب محاسب(ة) (Comptable) – حاسي عامر / وهران
في إطار تطوير وتوسيع أنشطتها الميدانية والإدارية، تعلن شركة SPA LED GOLD SK عن فتح باب التوظيف المباشر واستقبال الترشيحات لشغل المنصب التالي:
🔹 المسمى الوظيفي: Comptable (محاسب / محاسبة).
📍 مكان العمل: حاسي عامر، وهران – الجزائر (Hassi Ameur, Oran – Algérie).
🏢 القطاع: الصناعة، التجهيزات الإلكترونية والكهربائية، والمحاسبة المالية (Industrie & Finance).
🟢 المهام والمسؤوليات الرئيسية (Missions principales) :
تسجيل ومراقبة العمليات المحاسبية اليومية.
📩 طريقة التقديم:
📧 البريد الإلكتروني: career@ledgoldsk.com
"""
        post = {
            "source": "CVDZJOBS",
            "channel": "CVDZJOBS",
            "message_id": 2164,
            "text": advertisement,
        }
        events = []
        with (
            patch.object(processor, "analyze_offer", side_effect=[{"jobs": []}, {"jobs": []}]) as analyze,
            patch.object(processor, "save_result") as save_result,
            patch.object(processor, "JOB_EVENT_CALLBACK", new=events.append),
            patch.object(processor, "JOB_DECISION_AUDIT_CALLBACK", new=None),
            patch.object(processor, "send_application") as send_application,
        ):
            ok = processor.process_post(post)

        self.assertTrue(ok)
        self.assertEqual(analyze.call_count, 2)
        analyze.assert_called_with(advertisement, vacancy_rescue=True, manual_apply=False)
        save_result.assert_called_once()
        self.assertEqual(len(events), 1)
        record = events[0]["record"]
        self.assertEqual(record["job_title"], "Comptable")
        self.assertEqual(record["company"], "SPA LED GOLD SK")
        self.assertIn("حاسي عامر", record["location"])
        self.assertEqual(record["decision"], "REJECT")
        self.assertFalse(record.get("analysis_fallback", False))
        self.assertEqual(record["emails"], ["career@ledgoldsk.com"])
        send_application.assert_not_called()



if __name__ == "__main__":
    unittest.main()
