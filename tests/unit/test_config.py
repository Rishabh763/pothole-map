from pothole.config import env_overrides, load_settings


def test_env_overrides_nested_and_typed():
    o = env_overrides({"POTHOLE__INGEST__SAMPLE_FPS": "3", "POTHOLE__GEO__SNAP__ENABLED": "false", "OTHER": "x"})
    assert o == {"ingest": {"sample_fps": 3}, "geo": {"snap": {"enabled": False}}}


def test_load_settings_defaults_and_override():
    s = load_settings(environ={"POTHOLE__INGEST__SAMPLE_FPS": "2.5", "POTHOLE__DATABASE__URL": "postgresql://x"})
    assert s.ingest.sample_fps == 2.5
    assert s.database.url == "postgresql://x"
    assert s.ingest.min_speed_kmh == 2.0
    assert s.detect.keep_classes == ["D00", "D10", "D20", "D40"]
