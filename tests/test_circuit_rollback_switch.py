"""Unit tests for M6 circuit_rollback_switch."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from ortho_layer_breaker.circuit_rollback_switch.breaker_state_machine import (
    BreakerStateMachine,
)
from ortho_layer_breaker.circuit_rollback_switch.contracts import (
    CircuitBreakerPolicy,
    CircuitRecoveryCommand,
    CircuitResetCommand,
)
from ortho_layer_breaker.circuit_rollback_switch.service import CircuitRollbackSwitchService
from ortho_layer_breaker.core.exp_state_db import (
    CircuitBreakerStateError,
    ExpStateDatabase,
)
from ortho_layer_breaker.exp_verdict_ledger.service import ExpVerdictLedgerService
from ortho_layer_breaker.layer_config_registry.contracts import (
    BucketArmSpec,
    PublishLayerCommand,
    RollbackLayerCommand,
)
from ortho_layer_breaker.layer_config_registry.service import LayerConfigRegistryService
from ortho_layer_breaker.srm_chisq_monitor.service import SrmChisqMonitorService


class TestCircuitRollbackSwitch(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = ExpStateDatabase(Path(self._tmp.name) / "breaker.sqlite3")
        self.registry = LayerConfigRegistryService(self.db)
        self.srm = SrmChisqMonitorService()
        self.ledger = ExpVerdictLedgerService(self.db)
        self.breaker = CircuitRollbackSwitchService(
            db=self.db,
            registry=self.registry,
            srm_monitor=self.srm,
            ledger=self.ledger,
            policy=CircuitBreakerPolicy(consecutive_breaches_to_trip=1, cooldown_seconds=300),
        )
        self.registry.publish_layer(
            PublishLayerCommand(
                layer_id="rank_layer",
                layer_name="Rank Layer",
                layer_salt="rank-salt",
                expected_version=0,
                effective_from=1000,
                effective_to=9000,
                fallback_arm_id="ctrl_gbdt",
                arms=(
                    BucketArmSpec("ctrl_gbdt", "control", 0.0, 0.5),
                    BucketArmSpec("treat_dcn", "treatment", 0.0, 0.5),
                ),
            )
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_healthy_srm_keeps_circuit_closed(self) -> None:
        report, outcome = self.breaker.evaluate_srm_and_enforce(
            layer_id="rank_layer",
            observed_counts={"ctrl_gbdt": 1020, "treat_dcn": 980},
            evaluated_ts=2000,
        )
        self.assertFalse(report.srm_detected)
        self.assertFalse(outcome.tripped_now)
        self.assertEqual(outcome.action, "NOOP_HEALTHY")
        self.assertEqual(self.breaker.get_state("rank_layer").state, "CLOSED")

    def test_srm_breach_trips_circuit_updates_registry_and_records_audit(self) -> None:
        report, outcome = self.breaker.evaluate_srm_and_enforce(
            layer_id="rank_layer",
            observed_counts={"ctrl_gbdt": 1600, "treat_dcn": 400},
            evaluated_ts=2100,
        )
        self.assertTrue(report.srm_detected)
        self.assertTrue(outcome.tripped_now)
        self.assertEqual(outcome.action, "TRIPPED_TO_FALLBACK")
        self.assertEqual(outcome.previous_version, 1)
        self.assertEqual(outcome.new_version, 2)

        active = self.registry.require_active_layer("rank_layer")
        self.assertTrue(active.circuit_tripped)
        self.assertEqual(active.version, 2)
        audits = self.ledger.query_circuit_audits(layer_id="rank_layer")
        self.assertEqual(len(audits), 1)
        self.assertEqual(audits[0].action, "TRIP_FALLBACK")

    def test_consecutive_breach_threshold_and_zero_exposure_instant_trip(self) -> None:
        strict_policy = CircuitBreakerPolicy(
            consecutive_breaches_to_trip=2,
            cooldown_seconds=300,
            zero_exposure_instant_trip=True,
        )
        # First ordinary SRM breach does not trip when threshold=2
        _, first = self.breaker.evaluate_srm_and_enforce(
            layer_id="rank_layer",
            observed_counts={"ctrl_gbdt": 1500, "treat_dcn": 500},
            breaker_policy=strict_policy,
            evaluated_ts=2200,
        )
        self.assertFalse(first.tripped_now)
        self.assertEqual(first.action, "BREACH_RECORDED_PENDING_TRIP")
        self.assertEqual(first.state_snapshot.consecutive_breaches, 1)

        # Zero-exposure critical condition trips immediately even with threshold=2
        _, second = self.breaker.evaluate_srm_and_enforce(
            layer_id="rank_layer",
            observed_counts={"ctrl_gbdt": 1000, "treat_dcn": 0},
            breaker_policy=strict_policy,
            evaluated_ts=2210,
        )
        self.assertTrue(second.tripped_now)
        self.assertEqual(second.state_snapshot.state, "TRIPPED_FALLBACK")

    def test_repeated_srm_while_tripped_is_idempotent(self) -> None:
        self.breaker.evaluate_srm_and_enforce(
            layer_id="rank_layer",
            observed_counts={"ctrl_gbdt": 1700, "treat_dcn": 300},
            evaluated_ts=2300,
        )
        _, repeat = self.breaker.evaluate_srm_and_enforce(
            layer_id="rank_layer",
            observed_counts={"ctrl_gbdt": 1700, "treat_dcn": 300},
            evaluated_ts=2310,
        )
        self.assertFalse(repeat.tripped_now)
        self.assertTrue(repeat.already_tripped)
        self.assertEqual(repeat.action, "ALREADY_TRIPPED")
        self.assertEqual(self.registry.require_active_layer("rank_layer").version, 2)

    def test_cooldown_guards_reset_and_recovery_restores_original_version(self) -> None:
        self.breaker.evaluate_srm_and_enforce(
            layer_id="rank_layer",
            observed_counts={"ctrl_gbdt": 1700, "treat_dcn": 300},
            evaluated_ts=2400,
        )
        with self.assertRaises(CircuitBreakerStateError):
            self.breaker.reset_circuit(
                CircuitResetCommand(layer_id="rank_layer", restore_version=1, now_ts=2500, force=False)
            )
        recovered = self.breaker.reset_circuit(
            CircuitResetCommand(layer_id="rank_layer", restore_version=1, now_ts=2750, force=False)
        )
        self.assertEqual(recovered.action, "RESET_TO_ACTIVE")
        self.assertEqual(recovered.state_snapshot.state, "CLOSED")
        active = self.registry.require_active_layer("rank_layer")
        self.assertFalse(active.circuit_tripped)
        self.assertEqual(active.version, 3)


if __name__ == "__main__":
    unittest.main()


class TestCircuitRollbackRecovery(unittest.TestCase):
    """Recovery arbitration for partially completed fallback rollbacks (crash mid-saga)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = ExpStateDatabase(Path(self._tmp.name) / "breaker_recovery.sqlite3")
        self.registry = LayerConfigRegistryService(self.db)
        self.srm = SrmChisqMonitorService()
        self.ledger = ExpVerdictLedgerService(self.db)
        self.machine = BreakerStateMachine(self.db)
        self.breaker = CircuitRollbackSwitchService(
            db=self.db,
            registry=self.registry,
            srm_monitor=self.srm,
            ledger=self.ledger,
            policy=CircuitBreakerPolicy(consecutive_breaches_to_trip=1, cooldown_seconds=300),
        )
        self.registry.publish_layer(
            PublishLayerCommand(
                layer_id="rank_layer",
                layer_name="Rank Layer",
                layer_salt="rank-salt",
                expected_version=0,
                effective_from=1000,
                effective_to=9000,
                fallback_arm_id="ctrl_gbdt",
                arms=(
                    BucketArmSpec("ctrl_gbdt", "control", 0.0, 0.5),
                    BucketArmSpec("treat_dcn", "treatment", 0.0, 0.5),
                ),
            )
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _recover(self, recovery_id: str = "rec-1", now_ts: int = 3100):
        return self.breaker.recover_partial_rollback(
            CircuitRecoveryCommand(layer_id="rank_layer", recovery_id=recovery_id, now_ts=now_ts)
        )

    def _simulate_config_only_trip(self, tripped_ts: int = 3000):
        """Crash after registry fallback switch but before breaker state and receipt persist."""
        return self.registry.apply_circuit_fallback(
            RollbackLayerCommand(
                layer_id="rank_layer",
                reason="SRM_DETECTED: simulated crash mid saga",
                tripped_ts=tripped_ts,
            )
        )

    def _write_orphan_receipt(self, trip_id: str = "trip:rank_layer:v1->v2:4000", ts: int = 4000):
        """Crash after receipt append but before registry fallback switch."""
        return self.ledger.record_circuit_transition(
            trip_id=trip_id,
            layer_id="rank_layer",
            action="TRIP_FALLBACK",
            prev_version=1,
            new_version=2,
            fallback_arm_id="ctrl_gbdt",
            chi2_stat=18.4,
            p_value=0.0001,
            trigger_reason="SRM_DETECTED: receipt written before config switch",
            created_ts=ts,
        )

    def test_complete_when_config_switched_but_state_and_receipt_missing(self) -> None:
        _, fallback_cfg = self._simulate_config_only_trip(tripped_ts=3000)
        outcome = self._recover(recovery_id="rec-complete", now_ts=3100)

        self.assertEqual(outcome.action, "RECOVERED_COMPLETE_TRIP")
        self.assertEqual(outcome.divergence, "CONFIG_TRIPPED_STATE_AND_RECEIPT_MISSING")
        self.assertEqual(outcome.traffic_destination, "fallback_arm:ctrl_gbdt")
        self.assertTrue(outcome.config_switched)
        self.assertEqual(outcome.active_version, 2)
        self.assertEqual(outcome.state_snapshot.state, "TRIPPED_FALLBACK")
        self.assertEqual(outcome.state_snapshot.active_fallback_arm, "ctrl_gbdt")

        state = self.breaker.get_state("rank_layer")
        self.assertEqual(state.state, "TRIPPED_FALLBACK")
        self.assertEqual(state.trip_count, 1)
        audits = self.ledger.query_circuit_audits(layer_id="rank_layer")
        self.assertEqual(len(audits), 1)
        self.assertEqual(audits[0].action, "TRIP_FALLBACK")
        self.assertEqual(audits[0].new_version, fallback_cfg.version)
        self.assertEqual(audits[0].trip_id, f"trip:rank_layer:v1->v2:{fallback_cfg.created_ts}")
        # Recovery must not create new config versions
        self.assertEqual(len(self.registry.get_version_history("rank_layer")), 2)
        self.assertTrue(self.ledger.verify_chain()[0])

    def test_recovery_retry_is_idempotent_without_new_versions_or_receipts(self) -> None:
        self._simulate_config_only_trip(tripped_ts=3000)
        first = self._recover(recovery_id="rec-retry", now_ts=3100)
        self.assertEqual(first.action, "RECOVERED_COMPLETE_TRIP")

        second = self._recover(recovery_id="rec-retry", now_ts=3200)
        self.assertEqual(second.action, "ALREADY_CONSISTENT")
        third = self._recover(recovery_id="rec-retry-again", now_ts=3300)
        self.assertEqual(third.action, "ALREADY_CONSISTENT")

        self.assertEqual(len(self.ledger.query_circuit_audits(layer_id="rank_layer")), 1)
        self.assertEqual(len(self.registry.get_version_history("rank_layer")), 2)
        self.assertEqual(self.breaker.get_state("rank_layer").trip_count, 1)
        self.assertTrue(self.ledger.verify_chain()[0])

    def test_complete_only_breaker_state_when_receipt_already_present(self) -> None:
        _, fallback_cfg = self._simulate_config_only_trip(tripped_ts=3000)
        self.ledger.record_circuit_transition(
            trip_id=f"trip:rank_layer:v1->v2:{fallback_cfg.created_ts}",
            layer_id="rank_layer",
            action="TRIP_FALLBACK",
            prev_version=1,
            new_version=2,
            fallback_arm_id="ctrl_gbdt",
            chi2_stat=12.0,
            p_value=0.0004,
            trigger_reason="SRM_DETECTED: receipt survived the crash",
            created_ts=fallback_cfg.created_ts,
        )
        outcome = self._recover(recovery_id="rec-state-only", now_ts=3100)

        self.assertEqual(outcome.action, "RECOVERED_COMPLETE_TRIP")
        self.assertEqual(outcome.divergence, "CONFIG_TRIPPED_STATE_MISSING")
        self.assertEqual(self.breaker.get_state("rank_layer").state, "TRIPPED_FALLBACK")
        # No additional receipt beyond the surviving one
        self.assertEqual(len(self.ledger.query_circuit_audits(layer_id="rank_layer")), 1)
        self.assertEqual(len(self.registry.get_version_history("rank_layer")), 2)

    def test_complete_only_receipt_when_breaker_state_already_tripped(self) -> None:
        _, fallback_cfg = self._simulate_config_only_trip(tripped_ts=3000)
        self.machine.mark_tripped(
            layer_id="rank_layer",
            fallback_arm_id="ctrl_gbdt",
            reason="SRM_DETECTED: state survived the crash",
            chi2_stat=9.5,
            p_value=0.002,
            cooldown_seconds=300,
            now_ts=3000,
        )
        outcome = self._recover(recovery_id="rec-receipt-only", now_ts=3100)

        self.assertEqual(outcome.action, "RECOVERED_COMPLETE_TRIP")
        self.assertEqual(outcome.divergence, "CONFIG_TRIPPED_RECEIPT_MISSING")
        audits = self.ledger.query_circuit_audits(layer_id="rank_layer")
        self.assertEqual(len(audits), 1)
        self.assertEqual(audits[0].trip_id, f"trip:rank_layer:v1->v2:{fallback_cfg.created_ts}")
        # Breaker state was already tripped; recovery must not double-count the trip
        self.assertEqual(self.breaker.get_state("rank_layer").trip_count, 1)
        self.assertEqual(len(self.registry.get_version_history("rank_layer")), 2)

    def test_compensate_withdraw_when_orphan_receipt_but_old_config_active(self) -> None:
        self._write_orphan_receipt()
        outcome = self._recover(recovery_id="rec-withdraw", now_ts=4100)

        self.assertEqual(outcome.action, "RECOVERED_COMPENSATE_WITHDRAW")
        self.assertEqual(outcome.divergence, "ORPHAN_RECEIPT_WITHOUT_CONFIG")
        self.assertEqual(outcome.traffic_destination, "experiment_arms")
        self.assertFalse(outcome.config_switched)
        self.assertEqual(outcome.trip_id, "withdraw:trip:rank_layer:v1->v2:4000")

        audits = self.ledger.query_circuit_audits(layer_id="rank_layer")
        self.assertEqual(len(audits), 2)
        self.assertEqual(audits[1].action, "TRIP_WITHDRAWN")
        self.assertEqual(audits[1].prev_version, 2)
        self.assertEqual(audits[1].new_version, 1)
        # Old config keeps serving; no new version, no tripped breaker state
        active = self.registry.require_active_layer("rank_layer")
        self.assertEqual(active.version, 1)
        self.assertFalse(active.circuit_tripped)
        self.assertEqual(len(self.registry.get_version_history("rank_layer")), 1)
        self.assertEqual(self.breaker.get_state("rank_layer").state, "CLOSED")
        self.assertTrue(self.ledger.verify_chain()[0])

    def test_compensate_withdraw_retry_does_not_duplicate_receipts(self) -> None:
        self._write_orphan_receipt()
        first = self._recover(recovery_id="rec-withdraw-retry", now_ts=4100)
        self.assertEqual(first.action, "RECOVERED_COMPENSATE_WITHDRAW")

        second = self._recover(recovery_id="rec-withdraw-retry", now_ts=4200)
        self.assertEqual(second.action, "NO_PENDING_ROLLBACK")
        third = self._recover(recovery_id="rec-withdraw-other", now_ts=4300)
        self.assertEqual(third.action, "NO_PENDING_ROLLBACK")

        audits = self.ledger.query_circuit_audits(layer_id="rank_layer")
        self.assertEqual(len(audits), 2)
        self.assertEqual(len(self.registry.get_version_history("rank_layer")), 1)
        self.assertTrue(self.ledger.verify_chain()[0])

    def test_compensate_withdraw_resets_tripped_state_when_config_never_switched(self) -> None:
        self._write_orphan_receipt()
        self.machine.mark_tripped(
            layer_id="rank_layer",
            fallback_arm_id="ctrl_gbdt",
            reason="SRM_DETECTED: state written before config switch",
            chi2_stat=18.4,
            p_value=0.0001,
            cooldown_seconds=300,
            now_ts=4000,
        )
        outcome = self._recover(recovery_id="rec-withdraw-state", now_ts=4100)

        self.assertEqual(outcome.action, "RECOVERED_COMPENSATE_WITHDRAW")
        self.assertEqual(outcome.divergence, "ORPHAN_RECEIPT_WITH_TRIPPED_STATE")
        self.assertEqual(outcome.state_snapshot.state, "CLOSED")
        self.assertEqual(self.breaker.get_state("rank_layer").state, "CLOSED")
        active = self.registry.require_active_layer("rank_layer")
        self.assertEqual(active.version, 1)
        self.assertFalse(active.circuit_tripped)
        self.assertEqual(len(self.registry.get_version_history("rank_layer")), 1)

    def test_no_pending_rollback_on_clean_layer(self) -> None:
        outcome = self._recover(recovery_id="rec-clean", now_ts=3100)
        self.assertEqual(outcome.action, "NO_PENDING_ROLLBACK")
        self.assertEqual(outcome.divergence, "NONE")
        self.assertEqual(outcome.traffic_destination, "experiment_arms")
        self.assertEqual(len(self.ledger.query_circuit_audits(layer_id="rank_layer")), 0)
        self.assertEqual(len(self.registry.get_version_history("rank_layer")), 1)

    def test_already_consistent_after_fully_completed_trip(self) -> None:
        _, trip = self.breaker.evaluate_srm_and_enforce(
            layer_id="rank_layer",
            observed_counts={"ctrl_gbdt": 1600, "treat_dcn": 400},
            evaluated_ts=3000,
        )
        self.assertTrue(trip.tripped_now)
        outcome = self._recover(recovery_id="rec-settled", now_ts=3100)

        self.assertEqual(outcome.action, "ALREADY_CONSISTENT")
        self.assertEqual(outcome.divergence, "NONE")
        self.assertEqual(len(self.ledger.query_circuit_audits(layer_id="rank_layer")), 1)
        self.assertEqual(len(self.registry.get_version_history("rank_layer")), 2)
        self.assertEqual(self.breaker.get_state("rank_layer").trip_count, 1)


if __name__ == "__main__":
    unittest.main()
