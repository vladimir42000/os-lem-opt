from pathlib import Path

from os_lem_opt.opt_dev_004.run_search import build_parser



def test_build_parser_accepts_expected_arguments(tmp_path: Path):
    parser = build_parser()
    args = parser.parse_args([
        '--os-lem-repo', str(tmp_path / 'os-lem'),
        '--output-dir', str(tmp_path / 'out'),
    ])
    assert args.os_lem_repo.endswith('os-lem')
    assert args.output_dir.endswith('out')
