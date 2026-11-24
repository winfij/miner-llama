def pytest_configure(config):
    for name, desc in (
        ("strict", "slot-pick arm with --cache-ram 0: a wrong pick shows as a re-read"),
        ("ram", "slot-pick arm with --cache-ram 256: restores are reported"),
        ("hybrid", "slot-pick arm on a recurrent/hybrid model (SLOTPICK_HYBRID_MODEL)"),
        ("rig", "scenarios safe at rig scale (S2, S3, S6, S7, S8): select with -m rig"),
    ):
        config.addinivalue_line("markers", f"{name}: {desc}")
