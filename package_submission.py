"""Create or verify the course submission ZIP with a SHA-256 manifest."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parent
ARCHIVE_ROOT = "ec-recommend-engine"
MANIFEST = "SHA256SUMS"
REPORT_STEM = "submission/深度强化学习_期末项目报告"
DEFAULT_OUTPUT = ROOT / "submission/电商推荐引擎_提交包.zip"
ALGORITHMS = ("actor_critic", "ppo", "trpo")
RUN_FILES = ("checkpoint.pt", "summary.json", "training.csv")
TRAINING_DIRS = ("artifacts/part3", *(f"artifacts/part5/seeds/{seed}" for seed in range(43, 47)))
REQUIRED_FILES = (
    "README.md",
    "SUBMISSION.md",
    "01_problem_model.md",
    "03_algorithm_training.md",
    "04_ppo_clip_operator.md",
    "05_experiment_evaluation.md",
    "06_interface_demo.md",
    "requirements.txt",
    "demo_server.py",
    "environment.py",
    "evaluation.py",
    "package_submission.py",
    "plot_training.py",
    "prepare_data.py",
    "rl_core.py",
    "run_evaluation.py",
    "test_environment.py",
    "test_evaluation.py",
    "test_ppo_clip.py",
    "train.py",
    "validate_environment.py",
    "algorithms/__init__.py",
    *(f"algorithms/{algorithm}.py" for algorithm in ALGORITHMS),
    "web/app.css",
    "web/app.js",
    "web/index.html",
    "data/simulation_data.json",
    "artifacts/part3/training_curves.svg",
    "artifacts/part5/aggregate_metrics.csv",
    "artifacts/part5/per_seed_metrics.csv",
    "artifacts/part5/protocol.json",
    "artifacts/part5/training_curves.svg",
    "artifacts/part6/demo_comparison.png",
    "artifacts/part6/demo_training.png",
    *(f"{directory}/{algorithm}/{file_name}" for directory in TRAINING_DIRS
      for algorithm in ALGORITHMS for file_name in RUN_FILES),
    f"{REPORT_STEM}.docx",
    f"{REPORT_STEM}.pdf",
)
OPTIONAL_FILES = (
    "07_final_report.md",
    "run_report_extensions.py",
    "artifacts/report_extensions/fixed_policy_sensitivity.csv",
    "artifacts/report_extensions/feedback_seed_replay.csv",
    "artifacts/report_extensions/preference_cohorts.csv",
    "artifacts/report_extensions/session_phase_metrics.csv",
    "artifacts/report_extensions/session_phase_metrics.png",
    "artifacts/report_extensions/paired_feedback_variance.csv",
    "submission/仿真数据.csv",
    "artifacts/part7/recommendation_comparison.png",
    "artifacts/part7/xuetangx_course_score.png",
    "artifacts/part8/项目全过程演示.mp4",
    "artifacts/part8/screenshots/01_environment.png",
    "artifacts/part8/screenshots/02_unit_tests.png",
    "artifacts/part8/screenshots/03_actor_critic_training.png",
    "artifacts/part8/screenshots/04_ppo_training.png",
    "artifacts/part8/screenshots/05_trpo_training.png",
    "artifacts/part8/screenshots/06_evaluation.png",
    "artifacts/part8/screenshots/07_replay_check.png",
    "artifacts/part8/screenshots/08_browser_exposure.png",
    "artifacts/part8/screenshots/09_browser_return.png",
    "artifacts/part8/screenshots/10_browser_entropy.png",
)


def source_files() -> list[str]:
    missing = [name for name in REQUIRED_FILES if not (ROOT / name).is_file()]
    if missing:
        raise ValueError("提交包缺少以下文件：\n  " + "\n  ".join(missing))
    names = [*REQUIRED_FILES, *(name for name in OPTIONAL_FILES if (ROOT / name).is_file())]
    for name in names:
        path = ROOT / name
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"提交文件须位于项目内且为普通文件：{name}")
    return sorted(names)


def write_member(archive: ZipFile, name: str, content: bytes) -> None:
    # Fixed metadata makes the archive reproducible for the same source bytes.
    info = ZipInfo(f"{ARCHIVE_ROOT}/{name}", date_time=(2020, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    archive.writestr(info, content, compress_type=ZIP_DEFLATED, compresslevel=9)


def create_archive(output: Path) -> int:
    names = source_files()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".submission-", dir=output.parent) as temporary:
        draft = Path(temporary) / "submission.zip"
        entries = []
        with ZipFile(draft, "w") as archive:
            for name in names:
                content = (ROOT / name).read_bytes()
                entries.append(f"{hashlib.sha256(content).hexdigest()}  {name}")
                write_member(archive, name, content)
            write_member(archive, MANIFEST, ("\n".join(entries) + "\n").encode("utf-8"))
        verified = verify_archive(draft)
        draft.replace(output)
    return verified


def verify_archive(path: Path) -> int:
    prefix = f"{ARCHIVE_ROOT}/"
    with ZipFile(path) as archive:
        members = archive.namelist()
        if len(members) != len(set(members)):
            raise ValueError("ZIP 含有重复成员")
        manifest_name = prefix + MANIFEST
        if manifest_name not in members:
            raise ValueError("ZIP 未包含 SHA256SUMS")
        manifest = {}
        for line in archive.read(manifest_name).decode("utf-8").splitlines():
            checksum, separator, name = line.partition("  ")
            if not separator or not name or name in manifest:
                raise ValueError("SHA256SUMS 含有无效或重复条目")
            manifest[name] = checksum
        if set(members) != {manifest_name, *(prefix + name for name in manifest)}:
            raise ValueError("ZIP 成员与 SHA256SUMS 的文件清单不一致")
        required = set(REQUIRED_FILES)
        if not required <= manifest.keys() or manifest.keys() - required - set(OPTIONAL_FILES):
            raise ValueError("SHA256SUMS 与提交范围不一致")
        for name, checksum in manifest.items():
            content = archive.read(prefix + name)
            if hashlib.sha256(content).hexdigest() != checksum:
                raise ValueError(f"校验失败：{name}")
    return len(manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, metavar="ZIP")
    parser.add_argument("--verify", type=Path, metavar="ZIP", help="verify an existing archive instead")
    args = parser.parse_args()
    path = args.verify if args.verify is not None else args.output
    if path.suffix.lower() != ".zip":
        parser.error("提交包路径须以 .zip 结尾")
    try:
        count = verify_archive(path) if args.verify is not None else create_archive(path)
    except (OSError, ValueError, BadZipFile) as error:
        parser.exit(1, f"{error}\n")
    action = "已验证" if args.verify is not None else "已生成并验证"
    print(f"{action} {path}，{count} 个文件及 SHA256SUMS")


if __name__ == "__main__":
    main()
