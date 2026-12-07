import unittest

from wildlife12.performance import hardware_settings


class HardwareTests(unittest.TestCase):
    def test_unsupported_gpu_has_clear_error(self):
        with self.assertRaisesRegex(ValueError, "chưa có cấu hình"):
            hardware_settings("Unknown GPU", 50, 4)

    def test_low_ram_disables_cache_and_caps_workers(self):
        settings = hardware_settings("Tesla T4", 12, 2)
        self.assertFalse(settings["cache_images"])
        self.assertEqual(settings["num_workers"], 2)

    def test_auto_uses_actual_gpu_and_available_ram(self):
        settings = hardware_settings("NVIDIA L4", 50, 8)
        self.assertEqual(settings["hardware_profile"], "l4")
        self.assertTrue(settings["cache_images"])
        self.assertLessEqual(settings["num_workers"], 8)


if __name__ == "__main__":
    unittest.main()
