from src.main import main, run_experiment


def test_full_run_on_csv(nasdaq_csv, tmp_path, capsys):
    out = tmp_path / "out"
    result = run_experiment("TEST", nasdaq_csv, 0.8, out)
    text = capsys.readouterr().out
    for expected in [
        "Raw data range",
        "Features (9)",
        "Train:",
        "Test :",
        "Always guessing",
    ]:
        assert expected in text
    assert (out / "TEST_report.txt").exists()
    for chart in ["accuracy_by_quarter", "accuracy_overall", "confusion_matrices"]:
        assert (out / f"TEST_{chart}.png").exists()
    assert result["train"]["Date"].max() < result["test"]["Date"].min()


def test_main_command_line(nasdaq_csv, tmp_path, capsys):
    main(
        [
            "--ticker",
            "TEST",
            "--csv",
            str(nasdaq_csv),
            "--output-dir",
            str(tmp_path / "o"),
        ]
    )
    assert "TEST next-day direction experiment" in capsys.readouterr().out
