"""Explicit action sequences are compiled locally and validated as a unit."""
import json
import unittest

from ai_assistant.orchestration.intents import compile_request


def _force_ui(messages, _temp):
    clauses = json.loads(messages[-1]["content"])
    return json.dumps({"steps": clauses, "step_kinds": ["application_action"] * len(clauses),
                       "requires_plan": len(clauses) > 1}, ensure_ascii=False)


class ActionSequenceTests(unittest.TestCase):
    def test_exact_actions(self):
        task = "Giúp tôi tải ảnh chụp và tái tạo 3d và ẩn mô hình 3d và xem mô hình 3d."
        actions, error = compile_request(task, self.fail)
        self.assertFalse(error)
        self.assertEqual([a["kind"] for a in actions], ["application_action"] * 4)
        self.assertEqual([a["params"]["action"] for a in actions], [
            "reconstruction.load_images", "reconstruction.start_reconstruction",
            "reconstruction.close_3d_model", "reconstruction.view_3d_model"])
        self.assertEqual([a["depends_on"] for a in actions], [[], [0], [1], [2]])

    def test_question_or_negation_does_not_authorize_partial_execution(self):
        for task in ("Tải ảnh chụp và xem mô hình 3D?", "Tải ảnh chụp và không xem mô hình 3D"):
            self.assertEqual(compile_request(task, lambda *_: "{}")[0], [])

    def test_mixed_request(self):
        task = "Tải ảnh chụp và giải thích cách tái tạo 3D"
        actions, error = compile_request(task, self.fail)
        self.assertFalse(error)
        self.assertEqual([a["tool"] for a in actions], ["application_action", "answer_direct"])

    def test_post_verb_polite_and_shared_verb_across_coordinated_actions(self):
        for task in (
            "Tải giúp tôi ảnh 2d và mô hình 3d và ảnh DICOM",
            "Tải ảnh 2D, mô hình 3D và ảnh DICOM",
            "Giúp tôi tải ảnh 2d và mô hình 3d và ảnh DICOM",
        ):
            with self.subTest(task=task):
                actions, error = compile_request(task, self.fail)
                self.assertFalse(error)
                self.assertEqual([a["text"] for a in actions], ["Tải ảnh 2D", "Tải mô hình 3D", "Tải ảnh DICOM"])
                self.assertEqual([a["params"]["action"] for a in actions], [
                    "viewer.load_2d", "viewer.load_3d", "viewer.load_dicom"])
                self.assertEqual([a["depends_on"] for a in actions], [[], [0], [1]])

        actions, error = compile_request("Load 2D image and 3D model and DICOM", self.fail)
        self.assertFalse(error)
        self.assertEqual([a["params"]["action"] for a in actions], [
            "viewer.load_2d", "viewer.load_3d", "viewer.load_dicom"])

        actions, error = compile_request("Tải lại model và rag và server", self.fail)
        self.assertFalse(error)
        self.assertEqual([a["params"]["action"] for a in actions], [
            "assistant.reload_model", "assistant.reload_rag", "assistant.reload_server"])

        actions, error = compile_request("Tải giúp tôi ảnh 2D và cho tôi mô hình 3D", self.fail)
        self.assertFalse(error)
        self.assertEqual([a["params"]["action"] for a in actions], ["viewer.load_2d", "viewer.load_3d"])

        actions, error = compile_request("Đổi giúp tôi ngôn ngữ sang tiếng Anh", self.fail)
        self.assertFalse(error)
        self.assertEqual([a["params"] for a in actions], [{"action": "language.change", "language": "en"}])

        for request, language in (("Đổi sang tiếng Việt", "vi"), ("Chuyển sang tiếng Anh", "en")):
            actions, error = compile_request(request, self.fail)
            self.assertFalse(error)
            self.assertEqual([a["params"] for a in actions], [{"action": "language.change", "language": language}])

        actions, error = compile_request("Chạy giúp tôi quy trình tái tạo 3D từ ảnh", self.fail)
        self.assertFalse(error)
        self.assertEqual([a["params"]["action"] for a in actions], [
            "reconstruction.load_images", "reconstruction.start_reconstruction"])
        self.assertEqual([a["text"] for a in actions], ["Chạy quy trình tái tạo 3D từ ảnh"] * 2)

        actions, error = compile_request("Chạy nhận diện và quy trình tái tạo 3D từ ảnh", self.fail)
        self.assertFalse(error)
        self.assertEqual([a["params"]["action"] for a in actions], [
            "ai.run_detection", "reconstruction.load_images", "reconstruction.start_reconstruction"])

    def test_shared_verb_guards_against_diacritic_repeat_non_ui_and_polite_extra(self):
        for task in (
            "Tái tạo 3D và mô hình 3D",
            "Tái tạo 3D rồi mô hình 3D",
            "Tải ảnh 2D và cài đặt",
            "Tải giúp tôi ảnh 2D bất kỳ",
            "Đừng tải giúp tôi ảnh 2D",
            "Tải ảnh 2D và mô hình 3D?",
            "Tải ảnh 2D và không mô hình 3D",
            "Tải ảnh 2D và Chính sách công ty và mô hình 3D",
            "reconstruction.load_and_start và mô hình 3D",
            "Đổi ngôn ngữ sang tiếng Anh và tiếng Việt",
            "Tải hay ảnh 2D",
        ):
            with self.subTest(task=task):
                actions, error = compile_request(task, _force_ui)
                self.assertEqual(actions, [])
                self.assertTrue(error)

        actions, error = compile_request("Tải ảnh 2D và giải thích cách tái tạo 3D", self.fail)
        self.assertFalse(error)
        self.assertEqual([a["tool"] for a in actions], ["application_action", "answer_direct"])
        self.assertEqual(compile_request("Tải giúp tôi ảnh 2D bất kỳ", self.fail)[0], [])
        self.assertEqual(compile_request("Đừng tải giúp tôi ảnh 2D", self.fail)[0], [])
