from pipeline.history.show_diagnosis import core, supported


def test_start_times():
    row = {
        "date": "2015-01-19",
        "show": "the-kelly-file",
        "times_et": "00:00:00|04:00:00",
    }
    assert not core(row)
    row["times_et"] += "|21:00:00"
    assert core(row)
    row.update(date="2015-01-18")
    assert not core(row)


def test_credits():
    assert supported("MEGYN KELLY, HOST: Welcome back.")
    assert supported("SHANNON BREAM, GUEST HOST: Welcome to The Kelly File.")
    assert not supported("NEIL CAVUTO, HOST: Welcome back. The Kelly File airs later.")
    assert not supported("SEAN HANNITY, HOST: Welcome to Hannity.")
    assert not supported("KELLY: Hi.")


def test_phrase_thresholds():
    from pipeline.history.show_diagnosis import passes

    assert passes(100, 500, 25)
    assert not passes(99, 300, 0)
    assert not passes(100, 501, 0)
    assert not passes(100, 500, 26)
