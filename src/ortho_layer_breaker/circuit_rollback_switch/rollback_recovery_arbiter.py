"""Pure ruling logic arbitrating partially completed circuit fallback rollbacks.

A fallback rollback saga spans three stores that must agree after a clean trip:

1. ``layer_versions`` (registry): the ACTIVE version is a ``circuit_tripped`` fallback
   version, so online traffic is routed to the fallback arm.
2. ``circuit_states`` (breaker): the persisted state machine row is ``TRIPPED_FALLBACK``.
3. ``circuit_audit_log`` (ledger): a hash-chained ``TRIP_FALLBACK`` receipt exists whose
   ``new_version`` matches a tripped version in registry history.

A crash between the saga steps leaves a partial divergence. The arbiter rules, from the
existing version, the actual traffic destination, and whether receipts reconcile, whether
recovery should continue completing the trip (补齐) or append a compensating withdrawal
(补偿撤回):

- Config already switched to fallback: fallback traffic has entered downstream, so a full
  withdrawal would drag it back into the pollution surface. Recovery completes the missing
  breaker state and/or receipt against the existing version, never creating a new one.
- Old config still active but an unmatched receipt exists: backfilling records per the
  current config would let the sick experiment arms keep splitting traffic while the books
  claim fallback. Recovery voids the orphan receipt with a compensating ``TRIP_WITHDRAWN``
  entry and resets any tripped breaker state, touching no registry version.
"""

from __future__ import annotations

from dataclasses import dataclass

ACTION_RECOVERED_COMPLETE_TRIP = "RECOVERED_COMPLETE_TRIP"
ACTION_RECOVERED_COMPENSATE_WITHDRAW = "RECOVERED_COMPENSATE_WITHDRAW"
ACTION_ALREADY_CONSISTENT = "ALREADY_CONSISTENT"
ACTION_NO_PENDING_ROLLBACK = "NO_PENDING_ROLLBACK"

DIVERGENCE_NONE = "NONE"
DIVERGENCE_STATE_AND_RECEIPT_MISSING = "CONFIG_TRIPPED_STATE_AND_RECEIPT_MISSING"
DIVERGENCE_STATE_MISSING = "CONFIG_TRIPPED_STATE_MISSING"
DIVERGENCE_RECEIPT_MISSING = "CONFIG_TRIPPED_RECEIPT_MISSING"
DIVERGENCE_ORPHAN_RECEIPT = "ORPHAN_RECEIPT_WITHOUT_CONFIG"
DIVERGENCE_ORPHAN_RECEIPT_AND_STATE = "ORPHAN_RECEIPT_WITH_TRIPPED_STATE"
DIVERGENCE_STATE_WITHOUT_CONFIG = "TRIPPED_STATE_WITHOUT_CONFIG_OR_RECEIPT"


@dataclass(frozen=True)
class RollbackDivergenceProbe:
    """Observed cross-store evidence for one layer's fallback rollback saga."""

    layer_id: str
    config_switched: bool
    breaker_tripped: bool
    receipt_pending: bool
    receipt_matched: bool
    receipt_covers_active: bool


@dataclass(frozen=True)
class RecoveryRuling:
    """Decision on how to reconcile a partially completed fallback rollback."""

    action: str
    divergence: str
    complete_breaker_state: bool = False
    complete_receipt: bool = False
    withdraw_orphan_receipt: bool = False
    reset_breaker_state: bool = False


def rule_partial_rollback(probe: RollbackDivergenceProbe) -> RecoveryRuling:
    """Rule continue-complete vs compensate-withdraw from version, traffic, and receipt evidence."""
    if probe.config_switched:
        # Traffic already flows to the fallback arm; only missing records may be backfilled.
        complete_state = not probe.breaker_tripped
        complete_receipt = not probe.receipt_covers_active
        if complete_state and complete_receipt:
            divergence = DIVERGENCE_STATE_AND_RECEIPT_MISSING
        elif complete_state:
            divergence = DIVERGENCE_STATE_MISSING
        elif complete_receipt:
            divergence = DIVERGENCE_RECEIPT_MISSING
        else:
            return RecoveryRuling(action=ACTION_ALREADY_CONSISTENT, divergence=DIVERGENCE_NONE)
        return RecoveryRuling(
            action=ACTION_RECOVERED_COMPLETE_TRIP,
            divergence=divergence,
            complete_breaker_state=complete_state,
            complete_receipt=complete_receipt,
        )

    # Traffic still flows to experiment arms; records must not claim a fallback that never served.
    orphan_receipt = probe.receipt_pending and not probe.receipt_matched
    if orphan_receipt and probe.breaker_tripped:
        divergence = DIVERGENCE_ORPHAN_RECEIPT_AND_STATE
    elif orphan_receipt:
        divergence = DIVERGENCE_ORPHAN_RECEIPT
    elif probe.breaker_tripped:
        divergence = DIVERGENCE_STATE_WITHOUT_CONFIG
    else:
        return RecoveryRuling(action=ACTION_NO_PENDING_ROLLBACK, divergence=DIVERGENCE_NONE)
    return RecoveryRuling(
        action=ACTION_RECOVERED_COMPENSATE_WITHDRAW,
        divergence=divergence,
        withdraw_orphan_receipt=orphan_receipt,
        reset_breaker_state=probe.breaker_tripped,
    )
