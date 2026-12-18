"""A tiny original synthetic demonstration, independent of any benchmark."""

from .core import Event, Ledger, LedgerError, Scope


def demonstration() -> dict[str, object]:
    panel = Scope("exhibit", "north-panel", "finish")
    lamp = Scope("exhibit", "reading-lamp", "finish")
    log = Ledger()
    log.append(Event("panel-initial", panel, "set", "satin"))
    log.append(Event("panel-outdated-proposal", panel, "propose", "gloss"))
    log.append(Event("panel-correction", panel, "set", "matte"))
    stale = "unexpected_acceptance"
    try:
        log.append(Event("try-outdated", panel, "confirm", target="panel-outdated-proposal"))
    except LedgerError as exc:
        stale = exc.code

    log.append(Event("lamp-proposal", lamp, "propose", "brushed"))
    tentative_only = log.resolve(lamp).status == "unknown"
    log.append(Event("lamp-confirmed", lamp, "confirm", target="lamp-proposal"))
    reopened = Ledger.from_bytes(log.to_bytes())
    same = all(reopened.resolve(scope) == log.resolve(scope) for scope in (panel, lamp))
    panel_after = reopened.resolve(panel)
    if (stale != "stale_target" or not tentative_only or not same
            or panel_after.status != "known" or panel_after.value != "matte"):
        raise RuntimeError("reference demo invariant failed")
    return {
        "stale_confirmation": stale, "proposal_was_not_a_fact": tentative_only,
        "same_after_reopen": same, "events_committed": len(reopened.events),
        "panel": panel_after.as_dict(), "lamp": reopened.resolve(lamp).as_dict(),
    }
