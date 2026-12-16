"""``pothole`` command line.

  pothole migrate                         apply Alembic migrations
  pothole ensure-bucket                   create the object-storage bucket if missing
  pothole worker                          run the job worker
  pothole ingest VIDEO GPS [--device ID]  upload a drive and enqueue processing
  pothole process VIDEO GPS               process locally, synchronously (no queue)
  pothole preview VIDEO [--out F]         annotated MP4 + CSV of detections (no database)
  pothole fetch-roads                     download/cache the OSM drive network
  pothole load-wards FILE --name-field F  load ward polygons
  pothole report WARD                     enqueue a ward report
  pothole calibrate ...                   camera calibration: checkerboard, or quick from the
                                          phone's field of view (see pothole.geo.calibrate)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pothole.config import REPO_ROOT, get_settings
from pothole.logging import configure_logging


def _factory():  # type: ignore[no-untyped-def]
    from pothole.db.session import session_factory

    st = get_settings()
    return session_factory(st.database.url, st.database.echo)


def cmd_migrate(_: argparse.Namespace) -> None:
    from alembic import command
    from alembic.config import Config

    cfg = Config(str(REPO_ROOT / "worker" / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "worker" / "migrations"))
    cfg.set_main_option("sqlalchemy.url", get_settings().database.url)
    command.upgrade(cfg, "head")


def cmd_ensure_bucket(_: argparse.Namespace) -> None:
    from pothole.storage import make_storage

    make_storage(get_settings()).ensure_bucket()


def cmd_worker(_: argparse.Namespace) -> None:
    from pothole.storage import make_storage
    from pothole.worker import Worker, wait_for_db

    st = get_settings()
    f = _factory()
    wait_for_db(f)
    storage = make_storage(st)
    storage.ensure_bucket()
    Worker(st, f, storage).run_forever()


def create_drive(factory, storage, video: Path, gps: Path, device_id: str | None) -> int:  # type: ignore[no-untyped-def]
    from pothole import queue
    from pothole.db.models import Drive

    fmt = gps.suffix.lower().lstrip(".")
    if fmt not in ("srt", "gpx"):
        raise SystemExit("GPS file must be .srt or .gpx")
    with factory() as s:
        d = Drive(device_id=device_id, status="uploaded", gps_format=fmt, stats={})
        s.add(d)
        s.flush()
        d.video_key = f"raw/{d.id}/video{video.suffix.lower()}"
        d.gps_key = f"raw/{d.id}/gps.{fmt}"
        storage.put_file(d.video_key, video, "video/mp4")
        storage.put_file(d.gps_key, gps, "text/plain")
        queue.enqueue(s, "process_drive", {"drive_id": d.id}, max_attempts=get_settings().queue.max_attempts)
        s.commit()
        return d.id


def cmd_ingest(a: argparse.Namespace) -> None:
    from pothole.storage import make_storage

    st = get_settings()
    storage = make_storage(st)
    storage.ensure_bucket()
    print(create_drive(_factory(), storage, Path(a.video), Path(a.gps), a.device))


def cmd_process(a: argparse.Namespace) -> None:
    from pothole.storage import make_storage
    from pothole.worker import Worker

    st = get_settings()
    f = _factory()
    storage = make_storage(st)
    storage.ensure_bucket()
    drive_id = create_drive(f, storage, Path(a.video), Path(a.gps), a.device)
    w = Worker(st, f, storage)
    while w.run_once():
        pass
    print(f"processed drive {drive_id}")


def cmd_preview(a: argparse.Namespace) -> None:
    from pothole.detect.factory import build_detector
    from pothole.pipeline import camera_for
    from pothole.preview import run_preview
    from pothole.privacy.blur import build_anonymizer

    st = get_settings()
    if a.conf is not None:
        st.detect.conf_threshold = a.conf
    if a.fps is not None:
        st.ingest.sample_fps = a.fps
    video = Path(a.video)
    out = Path(a.out) if a.out else video.with_name(video.stem + "_preview")
    try:
        cam = camera_for(st, a.device)
    except FileNotFoundError:
        cam = None
        print("no device calibration found: distances and horizon line are not drawn")
    res = run_preview(st, video, out, build_detector(st), build_anonymizer(st), cam, a.start, a.duration)
    counts = ", ".join(f"{k}={v}" for k, v in sorted(res.detections.items())) or "none"
    print(f"{res.frames} frames analysed, {res.frames_with_damage} with damage; detections: {counts}")
    print(f"wrote {res.video_path} and {res.csv_path}")


def cmd_fetch_roads(a: argparse.Namespace) -> None:
    import osmnx as ox

    st = get_settings()
    sc = st.geo.snap
    path = st.resolve_path(sc.graph_path)
    assert path is not None
    path.parent.mkdir(parents=True, exist_ok=True)
    if a.osm_xml:
        G = ox.graph_from_xml(a.osm_xml)
    elif a.bbox:
        left, bottom, right, top = (float(x) for x in a.bbox.split(","))
        G = ox.graph_from_bbox((left, bottom, right, top), network_type=sc.network_type)
    else:
        G = ox.graph_from_place(a.place or sc.place, network_type=sc.network_type)
    ox.io.save_graphml(G, path)
    print(f"saved {len(G.edges)} edges to {path}")


def cmd_load_wards(a: argparse.Namespace) -> None:
    from pothole.reports.wards import load_wards_geojson

    with _factory()() as s:
        n = load_wards_geojson(s, a.file, a.name_field)
        s.commit()
    print(f"loaded {n} wards")


def cmd_report(a: argparse.Namespace) -> None:
    from pothole import queue

    with _factory()() as s:
        job = queue.enqueue(s, "ward_report", {"ward": a.ward})
        s.commit()
        print(f"enqueued job {job.id}")


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "calibrate":
        from pothole.geo.calibrate import main as cal

        cal(argv[1:])
        return
    st = get_settings()
    configure_logging(st.logging.level, st.logging.json_)
    ap = argparse.ArgumentParser(prog="pothole", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("migrate").set_defaults(fn=cmd_migrate)
    sub.add_parser("ensure-bucket").set_defaults(fn=cmd_ensure_bucket)
    sub.add_parser("worker").set_defaults(fn=cmd_worker)
    for name, fn in (("ingest", cmd_ingest), ("process", cmd_process)):
        p = sub.add_parser(name)
        p.add_argument("video")
        p.add_argument("gps")
        p.add_argument("--device", default=None)
        p.set_defaults(fn=fn)
    p = sub.add_parser("preview", help="annotated preview of detections, no database needed")
    p.add_argument("video")
    p.add_argument("--out", default=None, help="output path without extension (default VIDEO_preview)")
    p.add_argument("--device", default=None, help="device id for configs/devices/<id>.yaml")
    p.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    p.add_argument("--duration", type=float, default=None, help="seconds to analyse (default: all)")
    p.add_argument("--conf", type=float, default=None, help="override detect.conf_threshold")
    p.add_argument("--fps", type=float, default=None, help="override ingest.sample_fps")
    p.set_defaults(fn=cmd_preview)
    p = sub.add_parser("fetch-roads")
    p.add_argument("--place", default=None)
    p.add_argument("--bbox", default=None, help="left,bottom,right,top (lon/lat)")
    p.add_argument("--osm-xml", default=None, help="offline .osm extract")
    p.set_defaults(fn=cmd_fetch_roads)
    p = sub.add_parser("load-wards")
    p.add_argument("file")
    p.add_argument("--name-field", default=st.reports.ward_name_field)
    p.set_defaults(fn=cmd_load_wards)
    p = sub.add_parser("report")
    p.add_argument("ward")
    p.set_defaults(fn=cmd_report)
    sub.add_parser("calibrate", help="see: pothole calibrate --help")
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
